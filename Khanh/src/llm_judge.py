import json
import re

import torch

JUDGE_SYSTEM_PROMPT = (
    "You are a concise medical VQA evaluator. "
    "Focus ONLY on the final clinical answer/conclusion and ignore any verbose reasoning or extra explanation. "
    "Output ONLY valid JSON."
)


def build_judge_messages(question: str, ground_truth: str, predicted: str) -> list[dict]:
    return [
        {
            "role": "system",
            "content": JUDGE_SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": (
                "Compare ONLY the core final answer in the Predicted Answer against the Ground Truth Answer.\n"
                "Rules:\n"
                "1. IGNORE verbose reasoning, background explanation, or filler text in the Predicted Answer — extract and judge ONLY its final conclusion.\n"
                "2. Allow singular/plural differences (e.g., 'lung' vs 'lungs'), abbreviations, and standard medical synonyms.\n"
                "3. Mark match=true if the core final answer matches the Ground Truth Answer; mark match=false only if the core final answer is factually wrong or misses what is asked.\n"
                'Output ONLY valid JSON (keep "reason" under 32 words): {"match": true/false, "score": 1.0 or 0.0, "reason": "short reason"}.\n\n'
                f"Question: {question}\n"
                f"Ground Truth Answer: {ground_truth}\n"
                f"Predicted Answer: {predicted}"
            ),
        },
    ]


def norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9\s]", " ", str(s).lower()).strip()


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def parse_judge_json(text: str) -> tuple[bool, float, str]:
    _txt = strip_think(text)
    _m = re.search(r"\{.*\}", _txt, re.DOTALL)
    if _m:
        try:
            _obj = json.loads(_m.group(0))
            _match = bool(_obj.get("match", False))
            _score = float(_obj.get("score", 1.0 if _match else 0.0))
            _score = max(0.0, min(1.0, _score))
            return _match, _score, str(_obj.get("reason", "")).strip()
        except Exception:
            pass
    _upper = _txt.upper()
    if "MATCH" in _upper and "MISMATCH" not in _upper and "NOT MATCH" not in _upper:
        return True, 1.0, _txt[:200]
    return False, 0.0, _txt[:200]


def render_chat(tokenizer, msgs: list[dict]) -> str:
    try:
        return tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
        )


def prepare_judge_tokenizer(tokenizer):
    # Left padding for batched generation; left truncation keeps the predicted
    # answer (last field in the prompt) intact when prompts exceed max_length.
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    return tokenizer


def judge_dataframe(
    model,
    tokenizer,
    df,
    batch_size: int = 64,
    max_new_tokens: int = 128,
    max_length: int = 1536,
    on_progress=None,
):
    """Judge free-form answers against ground truth.

    Exact normalized matches skip the LLM; everything else is judged in batches.
    Returns (verdicts, scores, reasons) aligned with df row order.
    """
    _preds = df["final_answer"].fillna("").astype(str).tolist()
    _gts = df["ground_truth_raw"].fillna("").astype(str).tolist()
    _qs = df["question"].fillna("").astype(str).tolist()

    verdicts = [False] * len(df)
    scores = [0.0] * len(df)
    reasons = [""] * len(df)
    need_idx = []

    for _i, (_p, _g) in enumerate(zip(_preds, _gts)):
        _np, _ng = norm_text(_p), norm_text(_g)
        if _np and _ng and _np == _ng:
            verdicts[_i] = True
            scores[_i] = 1.0
            reasons[_i] = "Normalized exact match"
        elif not _np or _np == "n a":
            verdicts[_i] = False
            scores[_i] = 0.0
            reasons[_i] = "Empty or N/A prediction"
        else:
            need_idx.append(_i)

    _fast = len(df) - len(need_idx)
    if _fast > 0 and on_progress:
        on_progress(increment=_fast, subtitle="fast-path exact match")

    _dev = next(model.parameters()).device
    for _s in range(0, len(need_idx), batch_size):
        _batch_ids = need_idx[_s : _s + batch_size]
        _texts = [render_chat(tokenizer, build_judge_messages(_qs[_idx], _gts[_idx], _preds[_idx])) for _idx in _batch_ids]
        _enc = tokenizer(_texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        _enc = {k: v.to(_dev) for k, v in _enc.items()}
        with torch.inference_mode():
            _out_ids = model.generate(
                **_enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        _gen_ids = [o[len(inp) :] for inp, o in zip(_enc["input_ids"], _out_ids)]
        for _idx, _dec in zip(_batch_ids, tokenizer.batch_decode(_gen_ids, skip_special_tokens=True)):
            _m, _sc, _rs = parse_judge_json(_dec)
            verdicts[_idx] = _m
            scores[_idx] = _sc
            reasons[_idx] = _rs

        if on_progress:
            on_progress(
                increment=len(_batch_ids),
                subtitle=f"judged {min(_s + batch_size, len(need_idx))}/{len(need_idx)}",
            )

    return verdicts, scores, reasons
