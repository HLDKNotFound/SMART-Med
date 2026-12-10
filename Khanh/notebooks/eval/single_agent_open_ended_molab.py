# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "torch>=2.6.0",
#     "transformers>=4.57.0",
#     "modelscope>=1.37.1",
#     "peft>=0.14.0",
#     "accelerate",
#     "qwen-vl-utils==0.0.14",
#     "pillow>=10.4.0",
#     "huggingface_hub",
#     "datasets",
#     "numpy>=1.26.0",
#     "pandas",
#     "pyarrow",
# ]
# ///

import marimo

__generated_with = "0.20.4"
app = marimo.App(width="medium")


@app.cell
def _():
    import os

    os.environ["USE_TRITON_FP8"] = "0"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import gc
    import json
    import re
    import subprocess
    import sys
    import time
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import pandas as pd
    import torch
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    from PIL import Image
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    _possible_roots = [
        *Path(__file__).resolve().parents,
        Path.cwd() / "Khanh",
        Path.cwd(),
        Path("/marimo"),
        Path("/workspace"),
        Path("/content"),
        Path.cwd().parent,
    ]
    _workspace_root = next(
        (
            r.resolve()
            for r in _possible_roots
            if (r / "SMART-Med" / "src" / "my_utils.py").exists()
            or (r / "src" / "my_utils.py").exists()
        ),
        Path.cwd().resolve(),
    )

    if (_workspace_root / "src" / "my_utils.py").exists():
        REPO_DIR = _workspace_root
    elif (_workspace_root / "SMART-Med" / "src" / "my_utils.py").exists():
        REPO_DIR = _workspace_root / "SMART-Med"
    else:
        REPO_DIR = _workspace_root / "SMART-Med"
        if not REPO_DIR.exists():
            subprocess.run(
                ["git", "clone", "https://github.com/JayceonHo/SMART-Med.git", str(REPO_DIR)],
                check=True,
            )

    _src_dir = str(REPO_DIR / "src")
    if _src_dir not in sys.path:
        sys.path.insert(0, _src_dir)

    from my_utils import (
        MultiModalAgent,
        extract_new_answer,
    )

    PAPER_MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
    OPEN_ENDED_DATASETS = ["Slake", "VQA-RAD", "PathQA"]
    PAPER_FF_REF = {
        "Slake": {"single_4b": "75.4 ± 0.8%", "smart_med": "78.2 ± 1.3%", "smart_med_star": "84.3 ± 2.5%"},
        "PathQA": {"single_4b": "44.3 ± 2.5%", "smart_med": "48.7 ± 0.2%", "smart_med_star": "58.5 ± 3.5%"},
        "VQA-RAD": {"single_4b": "62.6 ± 4.2%", "smart_med": "64.1 ± 3.2%", "smart_med_star": "69.4 ± 3.7%"},
    }

    return (
        AutoModelForCausalLM,
        AutoTokenizer,
        Image,
        MultiModalAgent,
        OPEN_ENDED_DATASETS,
        PAPER_FF_REF,
        PAPER_MODEL_ID,
        REPO_DIR,
        extract_new_answer,
        gc,
        json,
        load_dataset,
        mo,
        pd,
        re,
        snapshot_download,
        time,
        torch,
    )


@app.cell
def _(OPEN_ENDED_DATASETS, PAPER_MODEL_ID, mo, torch):
    _gpu_info = (
        f"CUDA: {torch.cuda.get_device_name(0)}"
        if torch.cuda.is_available()
        else "CPU (khuyến nghị bật GPU trên Molab để chạy SMART-Med & LLM Judge)"
    )

    datasets_selected = mo.ui.multiselect(
        options=OPEN_ENDED_DATASETS,
        value=OPEN_ENDED_DATASETS,
        label="Chọn tập Test Open-Ended (PMC-VQA chỉ có A/B/C/D nên không nằm trong FF)",
    )
    lora_path_input = mo.ui.text(
        value="",
        placeholder="Để trống = SMART-Med (zero-shot); nhập đường dẫn LoRA = SMART-Med *",
        label="LoRA Adapter Path (tuỳ chọn cho SMART-Med *)",
    )
    sample_limit = mo.ui.number(
        start=0,
        stop=50000,
        value=0,
        step=1,
        label="Số mẫu mỗi repeat (--size, 0 = toàn bộ full open-ended test)",
    )
    repeat_count = mo.ui.number(
        start=1,
        stop=10,
        value=3,
        step=1,
        label="Số lần lặp (--repeat)",
    )
    batch_size_input = mo.ui.number(
        start=1,
        stop=256,
        value=64,
        step=1,
        label="VLM Batch Size",
    )
    save_every = mo.ui.number(
        start=1,
        stop=500,
        value=128,
        step=1,
        label="Checkpoint Parquet mỗi N mẫu",
    )

    enable_llm_judge = mo.ui.checkbox(
        value=True,
        label="Chạy LLM Judge trên Molab để chấm khớp ngữ nghĩa với Ground Truth",
    )
    judge_model_id = mo.ui.dropdown(
        options=[
            "Qwen/Qwen2.5-3B-Instruct",
            "Qwen/Qwen2.5-7B-Instruct",
            "Qwen/Qwen2.5-1.5B-Instruct",
        ],
        value="Qwen/Qwen2.5-3B-Instruct",
        label="Local LLM Judge Model (chạy sau khi giải phóng SMART-Med)",
    )
    judge_batch_size = mo.ui.number(
        start=1,
        stop=128,
        value=32,
        step=1,
        label="Judge Batch Size",
    )

    mo.vstack(
        [
            mo.md(
                f"### SMART-Med — Open-Ended (Free-form) Inference & Local LLM Judge trên Molab\n"
                f"**Backbone chuẩn Paper:** `{PAPER_MODEL_ID}` (`src/smart_agent.py`) | **Thiết bị:** `{_gpu_info}`"
            ),
            datasets_selected,
            mo.hstack([sample_limit, repeat_count, batch_size_input, save_every], justify="start", wrap=True),
            lora_path_input,
            mo.hstack([enable_llm_judge, judge_model_id, judge_batch_size], justify="start", wrap=True),
        ]
    )
    return (
        batch_size_input,
        datasets_selected,
        enable_llm_judge,
        judge_batch_size,
        judge_model_id,
        lora_path_input,
        repeat_count,
        sample_limit,
        save_every,
    )


@app.cell
def _(REPO_DIR, datasets_selected, json, load_dataset, mo, sample_limit):
    mo.stop(not datasets_selected.value, mo.md("⚠️ Vui lòng chọn ít nhất 1 bộ dữ liệu."))

    _data_root = REPO_DIR / "dataset"
    _data_root.mkdir(parents=True, exist_ok=True)
    _limit = int(sample_limit.value)

    def _save_pil_image(img_obj, out_path):
        if not out_path.exists():
            out_path.parent.mkdir(parents=True, exist_ok=True)
            img_obj.convert("RGB").save(out_path, format="JPEG")
        return str(out_path)

    def _load_hf_open_ended(dataset_name: str, hf_repo: str):
        _ds = load_dataset(hf_repo, split="test")
        _img_dir = _data_root / dataset_name / "test_images"
        _rows = []
        for _idx, _item in enumerate(_ds):
            _ans = str(_item.get("answer", "")).strip()
            _ans_upper = _ans.upper()
            # Lọc câu hỏi Open-ended (không phải YES/NO) theo logic src/dataset.py
            if not _ans or _ans_upper in ("YES", "NO"):
                continue
            _q = str(_item.get("question", "")).strip()
            _img_obj = _item.get("image")
            if not _q or _img_obj is None:
                continue
            _img_path = _save_pil_image(_img_obj, _img_dir / f"test_{_idx:05d}.jpg")
            _extra = {
                k: v
                for k, v in _item.items()
                if k not in ("image", "question", "answer")
            }
            _rows.append(
                {
                    "index": _idx,
                    "dataset": dataset_name,
                    "hf_source": hf_repo,
                    "split": "test",
                    "answer_type": "Free-form",
                    "image_path": _img_path,
                    "question": _q,
                    "ground_truth_label": _ans_upper,
                    "ground_truth_raw": _ans,
                    "extra_metadata_json": json.dumps(_extra, ensure_ascii=False) if _extra else "",
                }
            )
            if _limit > 0 and len(_rows) >= _limit:
                break
        return _rows

    _loaders = {
        "Slake": lambda: _load_hf_open_ended("Slake", "mdwiratathya/SLAKE-vqa-english"),
        "VQA-RAD": lambda: _load_hf_open_ended("VQA-RAD", "flaviagiammarino/vqa-rad"),
        "PathQA": lambda: _load_hf_open_ended("PathQA", "flaviagiammarino/path-vqa"),
    }

    dataset_samples = {}
    _summary_lines = []
    for _ds_name in datasets_selected.value:
        _loaded = _loaders[_ds_name]()
        dataset_samples[_ds_name] = _loaded
        _summary_lines.append(f"- **{_ds_name}** (Open-ended / Free-form): {len(_loaded)} mẫu test")

    mo.md("### Đã chuẩn bị dữ liệu Test Open-Ended\n" + "\n".join(_summary_lines))
    return (dataset_samples,)


@app.cell
def _(
    Image,
    MultiModalAgent,
    PAPER_MODEL_ID,
    REPO_DIR,
    batch_size_input,
    dataset_samples,
    extract_new_answer,
    gc,
    lora_path_input,
    mo,
    pd,
    repeat_count,
    save_every,
    snapshot_download,
    time,
    torch,
):
    _repeats = max(1, int(repeat_count.value))
    _total_items = sum(len(v) for v in dataset_samples.values()) * _repeats
    mo.stop(_total_items == 0, mo.md("⚠️ Không có mẫu Open-ended hợp lệ nào để inference."))

    _loaded_lora_path = lora_path_input.value.strip() or None
    _model_dir = REPO_DIR / "models" / "Qwen3-VL-4B-Instruct"

    if not (_model_dir / "config.json").exists():
        with mo.status.spinner(title=f"Đang tải {PAPER_MODEL_ID} từ Hugging Face Hub..."):
            snapshot_download(repo_id=PAPER_MODEL_ID, local_dir=str(_model_dir))

    with mo.status.spinner(title=f"Đang nạp SMART-Med ({PAPER_MODEL_ID}) vào GPU/RAM..."):
        _specialist = MultiModalAgent(str(_model_dir), lora=_loaded_lora_path)

    _specialist.agent.eval()
    if hasattr(_specialist.processor, "tokenizer"):
        _specialist.processor.tokenizer.padding_side = "left"
        if _specialist.processor.tokenizer.pad_token_id is None:
            _specialist.processor.tokenizer.pad_token_id = (
                _specialist.processor.tokenizer.eos_token_id
            )
    if hasattr(_specialist.processor, "image_processor") and hasattr(
        _specialist.processor.image_processor, "max_pixels"
    ):
        _cur_max = getattr(_specialist.processor.image_processor, "max_pixels", None)
        if not _cur_max or _cur_max > 1024 * 1024:
            _specialist.processor.image_processor.max_pixels = 1024 * 1024

    _system_prompt = (
        "You are a professional and experienced medical expert. "
        "Please analyze the given image to answer the question."
    )

    def _smart_med_template(question: str, answer_type: str) -> str:
        return f"""
Analyze the provided medical image and answer the following {answer_type} question: <image> {question}

## Instructions
1. **Visual Analysis**: Thoroughly examine the image and identify all anatomical structures, abnormalities, or features relevant to the question.
2. **Evidence-Based Reasoning**: Base your conclusion strictly on the visual evidence. Cite specific observations that support your analysis.
3. **Uncertainty Annotation**: If the evidence is genuinely ambiguous or critical features are obscured, return UNCERTAIN in your response.
## Output Format
<reason>[Your visual analysis citing specific evidence]</reason><certainty>[CERTAIN/UNCERTAIN]</certainty><answer>[Your definitive best-effort answer: {answer_type}]</answer>
·
## Examples

**High Confidence Case:**
<reason>The CT slice clearly shows a hyperdense, well-circumscribed lesion in the right lung base with characteristics typical of a hamartoma.</reason><certainty>CERTAIN</certainty><answer>Benign</answer>

**Low Confidence Case:**
<reason>The image shows a possible mass in the mediastinum, but the slice level appears to be above the cardiac silhouette and the structure boundaries are poorly defined due to motion artifact.</reason><certainty>UNCERTAIN</certainty><answer>Malignant</answer>

## Critical Rules
1. The `<certainty>` tag MUST be either `CERTAIN` or `UNCERTAIN` (no other values allowed).
2. The `<answer>` tag MUST always contain a specific {answer_type} value, regardless of certainty level.
"""

    def _try_run_once(batch_items, prompts, max_image_side=None):
        _device = next(_specialist.agent.parameters()).device
        _pil_images = []
        _inputs = None
        _generated_ids = None
        _trimmed = None
        try:
            _messages_batch = []
            for _item, _prompt in zip(batch_items, prompts):
                _img = Image.open(_item["image_path"]).convert("RGB")
                if max_image_side and max(_img.size) > max_image_side:
                    _img.thumbnail((max_image_side, max_image_side), Image.Resampling.LANCZOS)
                _pil_images.append(_img)
                _messages_batch.append(
                    [
                        {
                            "role": "system",
                            "content": [{"type": "text", "text": _system_prompt}],
                        },
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": _img},
                                {"type": "text", "text": _prompt},
                            ],
                        },
                    ]
                )

            _inputs = _specialist.processor.apply_chat_template(
                _messages_batch,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                padding=True,
            )
            _inputs = {
                k: v.to(_device) if hasattr(v, "to") else v
                for k, v in _inputs.items()
            }
            with torch.inference_mode():
                _generated_ids = _specialist.agent.generate(**_inputs, max_new_tokens=512)
            _trimmed = [
                _out[len(_inp) :]
                for _inp, _out in zip(_inputs["input_ids"], _generated_ids)
            ]
            return _specialist.processor.batch_decode(
                _trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
        except torch.cuda.OutOfMemoryError:
            return None
        finally:
            del _inputs, _generated_ids, _trimmed
            for _im in _pil_images:
                _im.close()

    def _run_batch(batch_items, prompts):
        _pending = [(batch_items, prompts, None)]
        _outputs = []
        while _pending:
            _items, _prms, _max_side = _pending.pop(0)
            _res = _try_run_once(_items, _prms, max_image_side=_max_side)
            if _res is not None:
                _outputs.extend(_res)
                continue
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if len(_items) > 1:
                _mid = len(_items) // 2
                _pending.insert(0, (_items[_mid:], _prms[_mid:], _max_side))
                _pending.insert(0, (_items[:_mid], _prms[:_mid], _max_side))
            elif _max_side is None:
                _pending.insert(0, (_items, _prms, 768))
            else:
                raise torch.cuda.OutOfMemoryError(
                    f"CUDA OOM even at batch_size=1 and max_image_side={_max_side}"
                )
        return _outputs

    _out_dir = REPO_DIR / "log"
    _out_dir.mkdir(parents=True, exist_ok=True)
    _step = max(1, int(save_every.value))
    _batch_size = max(1, int(batch_size_input.value))
    _method_tag = "smart_med_star" if _loaded_lora_path else "smart_med"

    raw_parquet_map = {}

    with mo.status.progress_bar(
        total=_total_items,
        title=f"Stage 1/2: SMART-Med Open-Ended Inference ({_method_tag}, batch_size={_batch_size})",
        subtitle="Bắt đầu...",
        completion_title="Hoàn tất SMART-Med Inference",
        show_eta=True,
        show_rate=True,
    ) as _bar:
        for _ds_name, _samples in dataset_samples.items():
            if not _samples:
                continue
            _slug = _ds_name.lower().replace("-", "_")
            _parquet_path = _out_dir / f"{_method_tag}_{_slug}_freeform_test.parquet"
            _rows = []
            _last_saved = 0

            for _r in range(_repeats):
                for _start in range(0, len(_samples), _batch_size):
                    _chunk = _samples[_start : _start + _batch_size]
                    _prompts = [_smart_med_template(_s["question"], "Free-form") for _s in _chunk]
                    _batch_t0 = time.time()
                    _responses = _run_batch(_chunk, _prompts)
                    _per_sample_sec = round((time.time() - _batch_t0) / max(1, len(_chunk)), 3)

                    for _offset, (_s, _initial_response) in enumerate(
                        zip(_chunk, _responses), start=1
                    ):
                        _i = _start + _offset
                        _initial_answer, _certainty = extract_new_answer(
                            _initial_response, "Free-form"
                        )
                        _gt_label = _s["ground_truth_label"]
                        _pred_upper = str(_initial_answer).strip().upper()

                        _rows.append(
                            {
                                "repeat": _r,
                                "sample_id": _i,
                                "index": _s["index"],
                                "dataset": _s["dataset"],
                                "hf_source": _s["hf_source"],
                                "split": _s["split"],
                                "answer_type": "Free-form",
                                "image_path": _s["image_path"],
                                "model_name": PAPER_MODEL_ID,
                                "method": _method_tag,
                                "lora_path": _loaded_lora_path or "",
                                "question": _s["question"],
                                "ground_truth_label": _gt_label,
                                "ground_truth_raw": _s["ground_truth_raw"],
                                "initial_answer": _initial_answer,
                                "certainty": _certainty,
                                "routed_to_multi_agent": 0,
                                "model_calls": 1,
                                "llm_prediction": str(_initial_answer).strip(),
                                "llm_raw_output": _initial_response,
                                "exact_match": int(_pred_upper == _gt_label),
                                "inference_time_sec": _per_sample_sec,
                                "extra_metadata_json": _s["extra_metadata_json"],
                            }
                        )

                    if len(_rows) - _last_saved >= _step:
                        pd.DataFrame(_rows).to_parquet(_parquet_path, index=False, engine="pyarrow")
                        _last_saved = len(_rows)

                    _bar.update(
                        increment=len(_chunk),
                        subtitle=(
                            f"{_ds_name} r{_r + 1}/{_repeats} "
                            f"[{_start + len(_chunk)}/{len(_samples)}] | {_per_sample_sec:.2f}s/mẫu"
                        ),
                    )

            pd.DataFrame(_rows).to_parquet(_parquet_path, index=False, engine="pyarrow")
            raw_parquet_map[_ds_name] = _parquet_path

    # Giải phóng VRAM của SMART-Med trước khi nạp LLM Judge
    del _specialist
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    mo.md(
        "✅ Hoàn tất Stage 1 (SMART-Med Open-Ended Inference) & đã giải phóng VRAM.\n"
        + "\n".join(f"- **{k}**: `{v}`" for k, v in raw_parquet_map.items())
    )
    return (raw_parquet_map,)


@app.cell
def _(
    AutoModelForCausalLM,
    AutoTokenizer,
    PAPER_FF_REF,
    REPO_DIR,
    enable_llm_judge,
    gc,
    json,
    judge_batch_size,
    judge_model_id,
    mo,
    pd,
    raw_parquet_map,
    re,
    snapshot_download,
    torch,
):
    mo.stop(not raw_parquet_map, mo.md("Chưa có file Parquet từ Stage 1."))

    def _normalize_text(s: str) -> str:
        return re.sub(r"[^a-z0-9\s]", " ", str(s).lower()).strip()

    def _parse_judge_output(text: str):
        _txt = text.strip()
        _m_json = re.search(r"\{.*\}", _txt, re.DOTALL)
        if _m_json:
            try:
                _obj = json.loads(_m_json.group(0))
                _match = bool(_obj.get("match", False))
                _score = float(_obj.get("score", 1.0 if _match else 0.0))
                _score = max(0.0, min(1.0, _score))
                _reason = str(_obj.get("reason", "")).strip()
                return _match, _score, _reason
            except Exception:
                pass
        _upper = _txt.upper()
        if "MATCH" in _upper and "MISMATCH" not in _upper and "NOT MATCH" not in _upper:
            return True, 1.0, _txt[:200]
        if "YES" in _upper and "NO" not in _upper:
            return True, 1.0, _txt[:200]
        return False, 0.0, _txt[:200]

    evaluated_parquet_map = {}
    summary_rows = []
    preview_dfs = {}

    if enable_llm_judge.value:
        _j_model_id = judge_model_id.value
        _j_slug = _j_model_id.split("/")[-1]
        _j_dir = REPO_DIR / "models" / _j_slug
        if not (_j_dir / "config.json").exists():
            with mo.status.spinner(title=f"Đang tải LLM Judge {_j_model_id}..."):
                snapshot_download(repo_id=_j_model_id, local_dir=str(_j_dir))

        with mo.status.spinner(title=f"Đang nạp LLM Judge {_j_model_id} vào GPU/RAM..."):
            _j_tok = AutoTokenizer.from_pretrained(str(_j_dir))
            _j_tok.padding_side = "left"
            if _j_tok.pad_token_id is None:
                _j_tok.pad_token_id = _j_tok.eos_token_id
            _j_model = AutoModelForCausalLM.from_pretrained(
                str(_j_dir),
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
            )
            _j_model.eval()

        _j_bs = max(1, int(judge_batch_size.value))
        _total_judge = sum(len(pd.read_parquet(p)) for p in raw_parquet_map.values())

        with mo.status.progress_bar(
            total=_total_judge,
            title=f"Stage 2/2: LLM Judge ({_j_slug}, batch_size={_j_bs})",
            subtitle="Đang chấm khớp ngữ nghĩa...",
            completion_title="Hoàn tất LLM Judge",
            show_eta=True,
        ) as _jbar:
            for _ds_name, _pq_path in raw_parquet_map.items():
                _df = pd.read_parquet(_pq_path)
                _preds = _df["llm_prediction"].fillna("").astype(str).tolist()
                _gts = _df["ground_truth_raw"].fillna("").astype(str).tolist()
                _qs = _df["question"].fillna("").astype(str).tolist()

                _verdicts = [False] * len(_df)
                _scores = [0.0] * len(_df)
                _reasons = [""] * len(_df)

                _need_idx = []
                for _i, (_p, _g) in enumerate(zip(_preds, _gts)):
                    _np, _ng = _normalize_text(_p), _normalize_text(_g)
                    if _np and _ng and _np == _ng:
                        _verdicts[_i] = True
                        _scores[_i] = 1.0
                        _reasons[_i] = "Normalized exact match"
                    elif not _np or _np == "n a":
                        _verdicts[_i] = False
                        _scores[_i] = 0.0
                        _reasons[_i] = "Empty or N/A prediction"
                    else:
                        _need_idx.append(_i)

                _fast_done = len(_df) - len(_need_idx)
                if _fast_done > 0:
                    _jbar.update(increment=_fast_done, subtitle=f"{_ds_name}: fast-path {_fast_done}")

                for _s in range(0, len(_need_idx), _j_bs):
                    _batch_ids = _need_idx[_s : _s + _j_bs]
                    _msgs_batch = []
                    for _idx in _batch_ids:
                        _prompt_j = (
                            "You are a strict medical VQA evaluator.\n"
                            "Determine whether the Predicted Answer is semantically equivalent / medically correct compared to the Ground Truth Answer for the given Question.\n"
                            "Allow minor wording differences, synonyms, or extra clarifying words if the core medical answer matches.\n"
                            "Output ONLY a valid JSON object: "
                            '{"match": true/false, "score": 1.0 or 0.0, "reason": "short explanation"}.\n\n'
                            f"Question: {_qs[_idx]}\n"
                            f"Ground Truth Answer: {_gts[_idx]}\n"
                            f"Predicted Answer: {_preds[_idx]}"
                        )
                        _msgs_batch.append(
                            [
                                {"role": "system", "content": "You are a precise medical VQA judge."},
                                {"role": "user", "content": _prompt_j},
                            ]
                        )

                    _texts = [
                        _j_tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                        for m in _msgs_batch
                    ]
                    _enc = _j_tok(_texts, return_tensors="pt", padding=True, truncation=True, max_length=1024)
                    _dev = next(_j_model.parameters()).device
                    _enc = {k: v.to(_dev) for k, v in _enc.items()}
                    with torch.inference_mode():
                        _out_ids = _j_model.generate(
                            **_enc,
                            max_new_tokens=96,
                            do_sample=False,
                            pad_token_id=_j_tok.pad_token_id,
                        )
                    _gen_ids = [
                        o[len(inp) :] for inp, o in zip(_enc["input_ids"], _out_ids)
                    ]
                    _decoded = _j_tok.batch_decode(_gen_ids, skip_special_tokens=True)
                    for _idx, _dec in zip(_batch_ids, _decoded):
                        _m, _sc, _rs = _parse_judge_output(_dec)
                        _verdicts[_idx] = _m
                        _scores[_idx] = _sc
                        _reasons[_idx] = _rs

                    _jbar.update(
                        increment=len(_batch_ids),
                        subtitle=f"{_ds_name}: judged {min(_s + _j_bs, len(_need_idx))}/{len(_need_idx)}",
                    )

                _df_eval = _df.copy()
                _df_eval["judge_model"] = _j_model_id
                _df_eval["judge_match"] = [int(v) for v in _verdicts]
                _df_eval["judge_score"] = _scores
                _df_eval["judge_reason"] = _reasons

                _eval_path = _pq_path.with_name(_pq_path.stem + "_judged.parquet")
                _df_eval.to_parquet(_eval_path, index=False, engine="pyarrow")
                evaluated_parquet_map[_ds_name] = _eval_path
                preview_dfs[_ds_name] = _df_eval.head(20)

                _rep_exact = _df_eval.groupby("repeat")["exact_match"].mean() * 100
                _rep_judge = _df_eval.groupby("repeat")["judge_match"].mean() * 100
                _ref = PAPER_FF_REF.get(_ds_name, {})
                summary_rows.append(
                    {
                        "dataset": _ds_name,
                        "method": str(_df_eval["method"].iloc[0]),
                        "samples_per_repeat": int(len(_df_eval) / max(1, _df_eval["repeat"].nunique())),
                        "repeats": int(_df_eval["repeat"].nunique()),
                        "certain_rate_pct": f"{(_df_eval['certainty'].astype(str).str.upper() == 'CERTAIN').mean() * 100:.1f}%",
                        "avg_model_calls": round(float(_df_eval["model_calls"].mean()), 2),
                        "exact_match_pct": f"{_rep_exact.mean():.2f}% ± {_rep_exact.std(ddof=0):.2f}%",
                        "llm_judge_pct": f"{_rep_judge.mean():.2f}% ± {_rep_judge.std(ddof=0):.2f}%",
                        "paper_smart_med_ff": _ref.get("smart_med", "N/A"),
                        "paper_smart_med_star_ff": _ref.get("smart_med_star", "N/A"),
                        "parquet_file": str(_eval_path),
                    }
                )

        del _j_model, _j_tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        for _ds_name, _pq_path in raw_parquet_map.items():
            _df = pd.read_parquet(_pq_path)
            evaluated_parquet_map[_ds_name] = _pq_path
            preview_dfs[_ds_name] = _df.head(20)
            _rep_exact = _df.groupby("repeat")["exact_match"].mean() * 100
            _ref = PAPER_FF_REF.get(_ds_name, {})
            summary_rows.append(
                {
                    "dataset": _ds_name,
                    "method": str(_df["method"].iloc[0]),
                    "samples_per_repeat": int(len(_df) / max(1, _df["repeat"].nunique())),
                    "repeats": int(_df["repeat"].nunique()),
                    "certain_rate_pct": f"{(_df['certainty'].astype(str).str.upper() == 'CERTAIN').mean() * 100:.1f}%",
                    "avg_model_calls": round(float(_df["model_calls"].mean()), 2),
                    "exact_match_pct": f"{_rep_exact.mean():.2f}% ± {_rep_exact.std(ddof=0):.2f}%",
                    "llm_judge_pct": "Disabled",
                    "paper_smart_med_ff": _ref.get("smart_med", "N/A"),
                    "paper_smart_med_star_ff": _ref.get("smart_med_star", "N/A"),
                    "parquet_file": str(_pq_path),
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    mo.vstack(
        [
            mo.md("### Kết quả SMART-Med Open-Ended (Free-form) & So sánh với Paper (Table 1 - FF)"),
            mo.ui.table(summary_df),
        ]
    )
    return evaluated_parquet_map, preview_dfs, summary_df


@app.cell
def _(evaluated_parquet_map, mo):
    mo.stop(not evaluated_parquet_map, mo.md("Chưa có file Parquet nào để tải xuống."))
    _buttons = [
        mo.download(
            data=_path.read_bytes(),
            filename=_path.name,
            mimetype="application/octet-stream",
            label=f"⬇️ Tải Parquet {_ds} ({_path.name})",
        )
        for _ds, _path in evaluated_parquet_map.items()
        if _path.exists()
    ]
    mo.vstack(
        [
            mo.md("### Tải xuống kết quả SMART-Med Open-Ended (Parquet)"),
            mo.hstack(_buttons, wrap=True),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
