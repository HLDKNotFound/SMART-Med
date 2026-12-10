# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "torch>=2.6.0",
#     "transformers>=4.51.0",
#     "accelerate",
#     "bitsandbytes",
#     "huggingface_hub",
#     "datasets",
#     "numpy>=1.26.0",
#     "pandas",
#     "pyarrow",
#     "python-dotenv",
#     "tqdm",
# ]
# ///

import marimo

__generated_with = "0.20.4"
app = marimo.App(width="medium")


@app.cell
def _():
    import os

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import gc
    import json
    import re
    import time
    from collections import Counter, defaultdict
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import pandas as pd
    import torch
    from datasets import load_dataset
    from dotenv import load_dotenv
    from huggingface_hub import HfApi
    from tqdm.auto import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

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
            if (r / "SMART-Med" / "src" / "dataset.py").exists()
            or (r / "src" / "dataset.py").exists()
        ),
        Path.cwd().resolve(),
    )

    if (_workspace_root / "src" / "dataset.py").exists():
        REPO_DIR = _workspace_root
    elif (_workspace_root / "SMART-Med" / "src" / "dataset.py").exists():
        REPO_DIR = _workspace_root / "SMART-Med"
    else:
        REPO_DIR = _workspace_root / "SMART-Med"
        REPO_DIR.mkdir(parents=True, exist_ok=True)

    _env_loaded_from = None
    for _env_candidate in (
        REPO_DIR / ".env",
        REPO_DIR.parent / ".env",
        Path.cwd() / ".env",
    ):
        if _env_candidate.exists():
            load_dotenv(dotenv_path=_env_candidate, override=False)
            _env_loaded_from = str(_env_candidate)
            break

    ENV_HF_TOKEN = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or ""
    _env_hf_un = os.environ.get("HF_UN") or os.environ.get("HF_USERNAME") or "HLDKNotFound"
    ENV_SOURCE_HF_REPO = (
        os.environ.get("HF_REPO_ID")
        or os.environ.get("HF_DATASET_REPO_ID")
        or os.environ.get("HF_DATASET_REPO")
        or f"{_env_hf_un}/smart-med-extracted-features"
    )
    ENV_TARGET_HF_REPO = (
        os.environ.get("HF_VERIFIED_REPO_ID")
        or ENV_SOURCE_HF_REPO
    )
    ENV_PATH = _env_loaded_from or ""

    ALL_DATASETS = ["Slake", "VQA-RAD", "PathQA"]
    ALL_SPLITS = ["train", "test"]
    LOCAL_EXTRACTED_DIR = REPO_DIR / "outputs" / "extracted_features"
    LOCAL_VERIFIED_DIR = REPO_DIR / "outputs" / "features" / "gemma4_verified_features"

    return (
        ALL_DATASETS,
        ALL_SPLITS,
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Counter,
        ENV_HF_TOKEN,
        ENV_PATH,
        ENV_SOURCE_HF_REPO,
        ENV_TARGET_HF_REPO,
        HfApi,
        LOCAL_EXTRACTED_DIR,
        LOCAL_VERIFIED_DIR,
        Path,
        REPO_DIR,
        defaultdict,
        gc,
        json,
        load_dataset,
        mo,
        np,
        os,
        pd,
        re,
        time,
        torch,
        tqdm,
    )


@app.cell
def _(
    ALL_DATASETS,
    ALL_SPLITS,
    ENV_HF_TOKEN,
    ENV_PATH,
    ENV_SOURCE_HF_REPO,
    ENV_TARGET_HF_REPO,
    LOCAL_EXTRACTED_DIR,
    mo,
    torch,
):
    _gpu_info = (
        f"CUDA: {torch.cuda.get_device_name(0)} "
        f"({torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB VRAM)"
        if torch.cuda.is_available()
        else "CPU (khuyến nghị bật GPU trên Molab để chạy Gemma 4 12B)"
    )
    _env_status = (
        f"✅ Đã nạp `.env` (`{ENV_PATH}`) | HF_TOKEN: `{'có' if ENV_HF_TOKEN else 'trống'}` | Source HF: `{ENV_SOURCE_HF_REPO}`"
        if ENV_PATH
        else f"ℹ️ Không tìm thấy `.env` | HF_TOKEN env: `{'có' if ENV_HF_TOKEN else 'trống'}`"
    )

    _has_local = LOCAL_EXTRACTED_DIR.exists() and (
        any(LOCAL_EXTRACTED_DIR.glob("*/*.jsonl"))
        or any(LOCAL_EXTRACTED_DIR.glob("*/*.parquet"))
    )
    _default_source = "Local (outputs/extracted_features)" if _has_local else "Hugging Face Dataset"

    source_mode = mo.ui.dropdown(
        options=["Local (outputs/extracted_features)", "Hugging Face Dataset"],
        value=_default_source,
        label="Nguồn dữ liệu đã gen",
    )
    source_hf_repo_input = mo.ui.text(
        value=ENV_SOURCE_HF_REPO,
        placeholder="vd: username/smart-med-extracted-features",
        label="HF Dataset Repo nguồn",
    )
    datasets_selected = mo.ui.multiselect(
        options=ALL_DATASETS,
        value=ALL_DATASETS,
        label="Chọn Datasets",
    )
    splits_selected = mo.ui.multiselect(
        options=ALL_SPLITS,
        value=ALL_SPLITS,
        label="Chọn Splits",
    )
    sample_limit_input = mo.ui.number(
        start=0,
        stop=100000,
        value=0,
        step=10,
        label="Số samples mỗi tập (0 = toàn bộ, >0 = test thử)",
    )
    _vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    batch_size_input = mo.ui.number(
        start=1,
        stop=512,
        value=192,
        step=8,
        label="Batch Size",
    )
    use_4bit_input = mo.ui.checkbox(
        value=bool(torch.cuda.is_available() and _vram_gb < 32.0),
        label="Dùng 4-bit NF4 quantization (tự động tắt khi VRAM >= 32GB)",
    )
    enable_thinking_input = mo.ui.checkbox(
        value=True,
        label="Bật Thinking Mode (Gemma 4 reasoning)",
    )
    max_new_tokens_input = mo.ui.number(
        start=64,
        stop=2048,
        value=256,
        step=32,
        label="Max New Tokens (>=256 khi bật thinking để không bị cắt ngang)",
    )
    resume_checkpoint = mo.ui.checkbox(
        value=True,
        label="Resume từ checkpoint đã đánh giá (nếu có)",
    )
    model_id_input = mo.ui.text(
        value="google/gemma-4-12B-it",
        label="Gemma 4 12B Model ID",
    )
    hf_token_input = mo.ui.text(
        value=ENV_HF_TOKEN,
        kind="password",
        placeholder="hf_xxx... (cần cho Gemma gated & upload HF)",
        label="Hugging Face Token",
    )
    target_hf_repo_input = mo.ui.text(
        value=ENV_TARGET_HF_REPO,
        placeholder="vd: username/smart-med-extracted-features",
        label="HF Dataset Repo đích (mặc định overwrite dataset cũ)",
    )
    hf_private_input = mo.ui.checkbox(
        value=True,
        label="Repo HF Private",
    )
    auto_upload_hf = mo.ui.checkbox(
        value=True,
        label="Tự động upload dataset mới lên Hugging Face sau khi đánh giá",
    )
    push_hf_btn = mo.ui.run_button(label="☁️ Upload Dataset Đã Lọc Lên Hugging Face")

    mo.vstack(
        [
            mo.md(
                f"### SMART-Med — Đánh Giá Label (Question, Answer, Label) Với Gemma 4 12B\n"
                f"**Thiết bị:** `{_gpu_info}`  \n"
                f"**Môi trường:** {_env_status}"
            ),
            mo.hstack([source_mode, source_hf_repo_input], justify="start", wrap=True),
            mo.hstack([datasets_selected, splits_selected], justify="start", wrap=True),
            mo.hstack(
                [sample_limit_input, batch_size_input, max_new_tokens_input, model_id_input],
                justify="start",
                wrap=True,
            ),
            mo.hstack([enable_thinking_input, use_4bit_input, resume_checkpoint], justify="start", wrap=True),
            mo.hstack(
                [hf_token_input, target_hf_repo_input, hf_private_input, auto_upload_hf],
                justify="start",
                wrap=True,
            ),
            push_hf_btn,
        ]
    )
    return (
        auto_upload_hf,
        batch_size_input,
        datasets_selected,
        enable_thinking_input,
        hf_private_input,
        hf_token_input,
        max_new_tokens_input,
        model_id_input,
        push_hf_btn,
        resume_checkpoint,
        sample_limit_input,
        source_hf_repo_input,
        source_mode,
        splits_selected,
        target_hf_repo_input,
        use_4bit_input,
    )


@app.cell
def _(
    LOCAL_EXTRACTED_DIR,
    datasets_selected,
    hf_token_input,
    json,
    load_dataset,
    mo,
    pd,
    sample_limit_input,
    source_hf_repo_input,
    source_mode,
    splits_selected,
):
    mo.stop(
        not datasets_selected.value or not splits_selected.value,
        mo.md("⚠️ Vui lòng chọn ít nhất 1 dataset và 1 split."),
    )

    _limit = int(sample_limit_input.value)
    _mode = source_mode.value
    _source_repo = source_hf_repo_input.value.strip()
    _token = hf_token_input.value.strip() or None

    def _safe_json_loads(val, default):
        if isinstance(val, (dict, list)):
            return val
        if isinstance(val, str) and val.strip():
            try:
                return json.loads(val)
            except Exception:
                return default
        return default

    def _to_py_list(val) -> list:
        if val is None:
            return []
        if hasattr(val, "tolist"):
            return list(val.tolist())
        if isinstance(val, (list, tuple)):
            return list(val)
        return []

    def _normalize_record(raw: dict, default_ds: str, default_sp: str, idx: int) -> dict:
        _ds = str(raw.get("dataset") or default_ds).strip()
        _sp = str(raw.get("split") or default_sp).strip()
        _f_yes = [str(x).strip() for x in _to_py_list(raw.get("features_yes")) if str(x).strip()]
        _f_no = [str(x).strip() for x in _to_py_list(raw.get("features_no")) if str(x).strip()]
        _f_labels = _safe_json_loads(
            raw.get("feature_labels") if "feature_labels" in raw else raw.get("feature_labels_json"),
            {},
        )
        if not _f_labels:
            _f_labels = {f: 1 for f in _f_yes}
            for _fn in _f_no:
                _f_labels[_fn] = -1
        _f_cats = _safe_json_loads(
            raw.get("feature_categories") if "feature_categories" in raw else raw.get("feature_categories_json"),
            {},
        )
        _ans = str(raw.get("raw_answer") if raw.get("raw_answer") is not None else raw.get("answer", "")).strip()
        return {
            "sample_id": str(raw.get("sample_id") or f"{_ds}_{_sp}_{idx:05d}"),
            "dataset": _ds,
            "split": _sp,
            "image_path": str(raw.get("image_path", "")),
            "question": str(raw.get("question", "")).strip(),
            "raw_answer": _ans,
            "q_type": str(raw.get("q_type", "unknown")),
            "features_yes": _f_yes,
            "features_no": _f_no,
            "feature_labels": _f_labels,
            "feature_categories": _f_cats,
            "is_negated_question": bool(raw.get("is_negated_question", False)),
            "parse_ok": bool(raw.get("parse_ok", True)),
            "has_unseen_label": bool(raw.get("has_unseen_label", False)),
            "unseen_labels": [str(x) for x in _to_py_list(raw.get("unseen_labels"))],
            "label_ids_pos": [int(x) for x in _to_py_list(raw.get("label_ids_pos"))],
            "label_ids_neg": [int(x) for x in _to_py_list(raw.get("label_ids_neg"))],
            "primary_label": str(raw.get("primary_label", "")),
            "primary_label_id": int(raw.get("primary_label_id", -1)) if raw.get("primary_label_id") is not None else -1,
        }

    loaded_datasets = {}
    _summary_rows = []

    for _sp in splits_selected.value:
        _sp_records_by_ds = {ds: [] for ds in datasets_selected.value}

        if _mode.startswith("Local"):
            for _ds_name in datasets_selected.value:
                _jsonl_p = LOCAL_EXTRACTED_DIR / _sp / f"{_ds_name}.jsonl"
                _parquet_p = LOCAL_EXTRACTED_DIR / _sp / f"{_ds_name}.parquet"
                if _jsonl_p.exists():
                    with open(_jsonl_p, "r", encoding="utf-8") as _rf:
                        for _i, _line in enumerate(_rf):
                            if _line.strip():
                                _sp_records_by_ds[_ds_name].append(
                                    _normalize_record(json.loads(_line), _ds_name, _sp, _i)
                                )
                elif _parquet_p.exists():
                    _df = pd.read_parquet(_parquet_p)
                    for _i, _row in enumerate(_df.to_dict(orient="records")):
                        _sp_records_by_ds[_ds_name].append(
                            _normalize_record(_row, _ds_name, _sp, _i)
                        )
        else:
            mo.stop(
                not _source_repo,
                mo.md("⚠️ Vui lòng nhập HF Dataset Repo nguồn."),
            )
            _hf_loaded = False
            try:
                _hf_ds = load_dataset(
                    _source_repo,
                    data_files={_sp: f"{_sp}/all.parquet"},
                    split=_sp,
                    token=_token,
                )
                _hf_loaded = True
            except Exception:
                _hf_ds = None

            if not _hf_loaded:
                try:
                    _hf_ds = load_dataset(_source_repo, split=_sp, token=_token)
                    _hf_loaded = True
                except Exception as _e:
                    mo.stop(True, mo.md(f"❌ Không thể tải `{_source_repo}` (split `{_sp}`): `{_e}`"))

            if _hf_ds is not None:
                for _i, _row in enumerate(_hf_ds):
                    _ds_val = str(_row.get("dataset", "")).strip()
                    if _ds_val in _sp_records_by_ds:
                        _sp_records_by_ds[_ds_val].append(
                            _normalize_record(dict(_row), _ds_val, _sp, _i)
                        )

        for _ds_name, _recs in _sp_records_by_ds.items():
            if _limit > 0:
                _recs = _recs[:_limit]
            if _recs:
                loaded_datasets.setdefault(_ds_name, {})[_sp] = _recs
                _summary_rows.append(
                    {
                        "dataset": _ds_name,
                        "split": _sp,
                        "num_samples": len(_recs),
                        "source": _mode,
                    }
                )

    mo.stop(
        not _summary_rows,
        mo.md("⚠️ Không tìm thấy dữ liệu nào khớp với bộ lọc đã chọn."),
    )

    mo.vstack(
        [
            mo.md(f"✅ **Đã tải dữ liệu đầu vào** (`{sum(r['num_samples'] for r in _summary_rows)}` mẫu):"),
            mo.ui.table(pd.DataFrame(_summary_rows)),
        ]
    )
    return (loaded_datasets,)


@app.cell
def _(
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    hf_token_input,
    loaded_datasets,
    mo,
    model_id_input,
    torch,
    use_4bit_input,
):
    mo.stop(not loaded_datasets, mo.md("Chờ dữ liệu đầu vào..."))

    _model_id = model_id_input.value.strip()
    _token = hf_token_input.value.strip() or None
    _use_4bit = bool(use_4bit_input.value and torch.cuda.is_available())
    _compute_dtype = (
        torch.bfloat16
        if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    with mo.status.spinner(title=f"Đang tải {_model_id} (4-bit={_use_4bit})..."):
        gemma_tokenizer = AutoTokenizer.from_pretrained(
            _model_id,
            trust_remote_code=True,
            token=_token,
        )
        gemma_tokenizer.padding_side = "left"
        if gemma_tokenizer.pad_token is None:
            gemma_tokenizer.pad_token = gemma_tokenizer.eos_token

        _model_kwargs = {
            "trust_remote_code": True,
            "device_map": "auto" if torch.cuda.is_available() else None,
            "token": _token,
        }
        if torch.cuda.is_available():
            _model_kwargs["attn_implementation"] = "sdpa"
        if _use_4bit:
            _model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=_compute_dtype,
            )
        else:
            _model_kwargs["torch_dtype"] = (
                _compute_dtype if torch.cuda.is_available() else torch.float32
            )

        gemma_model = AutoModelForCausalLM.from_pretrained(_model_id, **_model_kwargs)
        gemma_model.eval()

    mo.md(
        f"✅ Đã tải model `{_model_id}` | Device: `{gemma_model.device}` | 4-bit: `{_use_4bit}`"
    )
    return gemma_model, gemma_tokenizer


@app.cell
def _(
    LOCAL_VERIFIED_DIR,
    batch_size_input,
    enable_thinking_input,
    gc,
    gemma_model,
    gemma_tokenizer,
    json,
    loaded_datasets,
    max_new_tokens_input,
    mo,
    re,
    resume_checkpoint,
    time,
    torch,
    tqdm,
):
    _ckpt_dir = LOCAL_VERIFIED_DIR / "_eval_checkpoints"
    _ckpt_dir.mkdir(parents=True, exist_ok=True)
    _batch_size = max(1, int(batch_size_input.value))
    _use_resume = bool(resume_checkpoint.value)
    _enable_thinking = bool(enable_thinking_input.value)
    _max_new_tokens = max(32, int(max_new_tokens_input.value))

    _SYSTEM_PROMPT = (
        "You are an expert medical VQA label verifier.\n"
        "Given a medical Question, the ground-truth Answer, and the extracted structured Label, "
        "determine whether the Label is CORRECT or INCORRECT.\n\n"
        "Evaluation criteria:\n"
        "1. Semantic accuracy & Canonical prefixes: Labels use canonical snake_case names (e.g. modality_mri, organ_liver, location_abdomen, t2_weighted, healthy). "
        "Prefixes like organ_, location_, modality_, disease_ are expected and valid. Contextual entities clearly implied by the Question + Answer (e.g. Q='Where is the liver?', A='Right' -> ['location_right', 'organ_liver']) are CORRECT.\n"
        "2. Polarity & Negation: Positive/present findings must be in features_yes (+1), and negated/absent findings must be in features_no (-1). "
        "For example, if Question='Is there pneumonia?' and Answer='No', then 'pneumonia' MUST be in features_no (-1), NOT features_yes (+1).\n"
        "3. No hallucination or contradiction: Mark INCORRECT if the label invents unrelated concepts, has the wrong polarity (+1 vs -1), contradicts the Answer, or is empty when a clear concept exists.\n\n"
        "Keep your thinking very brief (1-2 short sentences), then output ONLY a single word: CORRECT or INCORRECT."
    )

    def _build_eval_prompt(sample: dict) -> str:
        _label_obj = {
            "primary_label": sample.get("primary_label", ""),
            "features_yes": sample.get("features_yes", []),
            "features_no": sample.get("features_no", []),
            "feature_labels": sample.get("feature_labels", {}),
        }
        return (
            f"Question: {sample['question']}\n"
            f"Answer: {sample['raw_answer']}\n"
            f"Label: {json.dumps(_label_obj, ensure_ascii=False)}\n\n"
            "Verdict (output ONLY CORRECT or INCORRECT):"
        )

    def _format_chat(user_prompt: str) -> str:
        _msgs = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        try:
            return gemma_tokenizer.apply_chat_template(
                _msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=_enable_thinking,
            )
        except TypeError:
            return gemma_tokenizer.apply_chat_template(
                _msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            _merged = [
                {"role": "user", "content": f"{_SYSTEM_PROMPT}\n\n{user_prompt}"}
            ]
            try:
                return gemma_tokenizer.apply_chat_template(
                    _merged,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=_enable_thinking,
                )
            except TypeError:
                return gemma_tokenizer.apply_chat_template(
                    _merged,
                    tokenize=False,
                    add_generation_prompt=True,
                )

    def _parse_verdict(raw_text: str) -> dict:
        _thinking_parts = []
        for _pat in (
            r"<think>(.*?)</think>",
            r"<thought>(.*?)</thought>",
            r"<\|channel>thought\n?(.*?)<channel\|>",
        ):
            for _tm in re.findall(_pat, raw_text, flags=re.DOTALL | re.IGNORECASE):
                if _tm.strip():
                    _thinking_parts.append(_tm.strip())

        _clean = re.sub(
            r"<(?:think|thought)>.*?</(?:think|thought)>|<\|channel>thought\n?.*?<channel\|>",
            "",
            raw_text,
            flags=re.DOTALL | re.IGNORECASE,
        )
        # If generation was truncated inside an unclosed thinking block, don't parse thinking text as verdict
        if re.search(r"<(?:think|thought)>|<\|channel>thought", _clean, flags=re.IGNORECASE):
            _unclosed = re.sub(r"^.*?(?:<(?:think|thought)>|<\|channel>thought\n?)", "", _clean, flags=re.DOTALL | re.IGNORECASE).strip()
            return {
                "gemma_is_correct": False,
                "gemma_verdict": "INCORRECT",
                "gemma_thinking": ("\n".join(_thinking_parts) or _unclosed)[:500],
                "gemma_parse_ok": False,
            }

        _thinking = "\n".join(_thinking_parts)
        _clean = re.sub(r"<\|?/?[a-zA-Z0-9_]+\|?>", "", _clean).strip()
        _clean = re.sub(r"```(?:json)?", "", _clean).replace("```", "").strip()
        _m = re.search(r"\{.*\}", _clean, flags=re.DOTALL)
        if _m:
            try:
                _obj = json.loads(_m.group(0))
                if isinstance(_obj, dict):
                    _verdict_str = str(_obj.get("verdict", "")).strip().upper()
                    _is_ok_val = _obj.get("is_correct")
                    if isinstance(_is_ok_val, bool):
                        _is_correct = _is_ok_val
                    elif _verdict_str in ("CORRECT", "TRUE", "YES", "1"):
                        _is_correct = True
                    elif _verdict_str in ("INCORRECT", "FALSE", "NO", "0"):
                        _is_correct = False
                    else:
                        _is_correct = None

                    if _is_correct is not None:
                        return {
                            "gemma_is_correct": _is_correct,
                            "gemma_verdict": "CORRECT" if _is_correct else "INCORRECT",
                            "gemma_thinking": _thinking,
                            "gemma_parse_ok": True,
                        }
            except Exception:
                pass

        _upper = _clean.upper()
        if re.search(r"\bINCORRECT\b|\bWRONG\b|\bFALSE\b", _upper):
            return {
                "gemma_is_correct": False,
                "gemma_verdict": "INCORRECT",
                "gemma_thinking": _thinking,
                "gemma_parse_ok": True,
            }
        if re.search(r"\bCORRECT\b|\bTRUE\b", _upper):
            return {
                "gemma_is_correct": True,
                "gemma_verdict": "CORRECT",
                "gemma_thinking": _thinking,
                "gemma_parse_ok": True,
            }
        return {
            "gemma_is_correct": False,
            "gemma_verdict": "INCORRECT",
            "gemma_thinking": _thinking,
            "gemma_parse_ok": False,
        }

    def _run_eval_batch(batch_samples: list[dict]) -> list[dict]:
        _texts = [_format_chat(_build_eval_prompt(s)) for s in batch_samples]
        _inputs = gemma_tokenizer(
            _texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        ).to(gemma_model.device)
        with torch.inference_mode():
            _gen_ids = gemma_model.generate(
                **_inputs,
                max_new_tokens=_max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=gemma_tokenizer.pad_token_id,
            )
        _in_len = _inputs["input_ids"].shape[1]
        _decoded = gemma_tokenizer.batch_decode(
            _gen_ids[:, _in_len:],
            skip_special_tokens=False,
        )
        _out = []
        for _sample, _raw in zip(batch_samples, _decoded):
            _v = _parse_verdict(_raw)
            _rec = dict(_sample)
            _rec.update(_v)
            _out.append(_rec)
        return _out

    evaluated_results = {}
    _run_logs = []
    _t0 = time.time()

    for _ds_name, _splits_dict in loaded_datasets.items():
        evaluated_results[_ds_name] = {}
        for _sp, _samples in _splits_dict.items():
            _ckpt_path = _ckpt_dir / f"{_sp}_{_ds_name}.jsonl"
            _existing = {}
            if _use_resume and _ckpt_path.exists():
                with open(_ckpt_path, "r", encoding="utf-8") as _rf:
                    for _line in _rf:
                        if _line.strip():
                            _obj = json.loads(_line)
                            _existing[_obj["sample_id"]] = _obj

            _todo = sorted(
                (s for s in _samples if s["sample_id"] not in _existing),
                key=lambda s: len(s["question"]) + len(s["raw_answer"]),
            )
            _done_records = [_existing[s["sample_id"]] for s in _samples if s["sample_id"] in _existing]

            if _todo:
                _mode_open = "a" if (_use_resume and _ckpt_path.exists()) else "w"
                with open(_ckpt_path, _mode_open, encoding="utf-8") as _wf:
                    for _start in tqdm(
                        range(0, len(_todo), _batch_size),
                        desc=f"Gemma4 Eval {_ds_name}/{_sp}",
                    ):
                        _batch = _todo[_start : _start + _batch_size]
                        _batch_out = _run_eval_batch(_batch)
                        for _r in _batch_out:
                            _wf.write(json.dumps(_r, ensure_ascii=False) + "\n")
                            _done_records.append(_r)
                        _wf.flush()

                _order = {s["sample_id"]: i for i, s in enumerate(_samples)}
                _done_records.sort(key=lambda r: _order.get(r["sample_id"], 10**9))

            evaluated_results[_ds_name][_sp] = _done_records
            _n_ok = sum(1 for r in _done_records if r.get("gemma_is_correct"))
            _n_parse_ok = sum(1 for r in _done_records if r.get("gemma_parse_ok", True))
            _n_tot = len(_done_records)
            _n_fail = _n_tot - _n_ok
            _acc = round(100.0 * _n_ok / _n_tot, 2) if _n_tot else 0.0
            tqdm.write(
                f"[{_ds_name}/{_sp}] True (CORRECT): {_n_ok}/{_n_tot} ({_acc:.2f}%) | False: {_n_fail} | parse_ok: {_n_parse_ok}/{_n_tot}"
            )
            _run_logs.append(
                f"- `{_ds_name}/{_sp}`: **{_n_ok}/{_n_tot}** True (**{_acc:.2f}%**) | `parse_ok`: `{_n_parse_ok}/{_n_tot}` | mới đánh giá: `{len(_todo)}`"
            )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    _elapsed = time.time() - _t0
    mo.md(
        f"### ✅ Hoàn Tất Đánh Giá Với Gemma 4 12B ({_elapsed:.1f}s)\n"
        + "\n".join(_run_logs)
    )
    return (evaluated_results,)


@app.cell
def _(
    Counter,
    LOCAL_VERIFIED_DIR,
    defaultdict,
    evaluated_results,
    json,
    mo,
    pd,
):
    LOCAL_VERIFIED_DIR.mkdir(parents=True, exist_ok=True)
    _CAT_PRIORITY = {"pathology": 0, "anatomy": 1, "modality": 2, "attribute": 3}

    def _to_parquet_df(records: list[dict]) -> pd.DataFrame:
        _rows = []
        for _r in records:
            _rows.append(
                {
                    "sample_id": _r["sample_id"],
                    "dataset": _r["dataset"],
                    "split": _r["split"],
                    "image_path": _r["image_path"],
                    "question": _r["question"],
                    "raw_answer": _r["raw_answer"],
                    "q_type": _r["q_type"],
                    "features_yes": _r["features_yes"],
                    "features_no": _r["features_no"],
                    "feature_labels_json": json.dumps(_r["feature_labels"], ensure_ascii=False),
                    "feature_categories_json": json.dumps(_r["feature_categories"], ensure_ascii=False),
                    "is_negated_question": _r["is_negated_question"],
                    "parse_ok": _r["parse_ok"],
                    "has_unseen_label": _r.get("has_unseen_label", False),
                    "unseen_labels": _r.get("unseen_labels", []),
                    "label_ids_pos": _r["label_ids_pos"],
                    "label_ids_neg": _r["label_ids_neg"],
                    "primary_label": _r["primary_label"],
                    "primary_label_id": _r["primary_label_id"],
                    "gemma_verdict": _r.get("gemma_verdict", "CORRECT"),
                }
            )
        return pd.DataFrame(_rows)

    def _build_image_level_cls(records: list[dict], ds_name: str, split: str) -> pd.DataFrame:
        _img_groups = defaultdict(
            lambda: {"pos": set(), "neg": set(), "unseen": set(), "cats": {}, "sample_ids": [], "pos_ids": {}, "neg_ids": {}}
        )
        for _r in records:
            _g = _img_groups[_r["image_path"]]
            _g["sample_ids"].append(_r["sample_id"])
            _g["pos"].update(_r["features_yes"])
            _g["neg"].update(_r["features_no"])
            _g["unseen"].update(_r.get("unseen_labels", []))
            _g["cats"].update(_r.get("feature_categories", {}))
            for _f, _cid in zip(_r.get("features_yes", []), _r.get("label_ids_pos", [])):
                _g["pos_ids"][_f] = _cid
            for _f, _cid in zip(_r.get("features_no", []), _r.get("label_ids_neg", [])):
                _g["neg_ids"][_f] = _cid

        _cls_rows = []
        for _img_path, _g in _img_groups.items():
            _f_yes = sorted(_g["pos"])
            _f_no = sorted(_g["neg"] - _g["pos"])
            _unseen = sorted(_g["unseen"])
            _labels = {f: 1 for f in _f_yes}
            for f in _f_no:
                _labels[f] = -1
            _pos_ids = [_g["pos_ids"][f] for f in _f_yes if f in _g["pos_ids"]]
            _neg_ids = [_g["neg_ids"][f] for f in _f_no if f in _g["neg_ids"]]
            if _f_yes:
                _primary = sorted(
                    _f_yes,
                    key=lambda f: (_CAT_PRIORITY.get(_g["cats"].get(f, "attribute"), 3), _g["pos_ids"].get(f, 10**9)),
                )[0]
                _primary_id = _g["pos_ids"].get(_primary, -1)
            elif _unseen:
                _primary, _primary_id = "unseen_label", -1
            else:
                _primary, _primary_id = "", -1
            _cls_rows.append(
                {
                    "dataset": ds_name,
                    "split": split,
                    "image_path": _img_path,
                    "num_questions": len(_g["sample_ids"]),
                    "sample_ids": _g["sample_ids"],
                    "features_yes": _f_yes,
                    "features_no": _f_no,
                    "has_unseen_label": len(_unseen) > 0,
                    "unseen_labels": _unseen,
                    "feature_labels_json": json.dumps(_labels, ensure_ascii=False),
                    "feature_categories_json": json.dumps(_g["cats"], ensure_ascii=False),
                    "label_ids_pos": _pos_ids,
                    "label_ids_neg": _neg_ids,
                    "primary_label": _primary,
                    "primary_label_id": _primary_id,
                }
            )
        return pd.DataFrame(_cls_rows)

    verified_results = {}
    _eval_summary_rows = []
    _rejected_preview = []
    _accepted_preview = []
    _split_all_records = defaultdict(list)
    _split_all_cls_dfs = defaultdict(list)
    _split_stats_map = defaultdict(lambda: defaultdict(lambda: {"yes_count": 0, "no_count": 0, "categories": Counter()}))

    for _ds_name, _splits_dict in evaluated_results.items():
        verified_results[_ds_name] = {}
        for _sp, _records in _splits_dict.items():
            _correct = [r for r in _records if r.get("gemma_is_correct")]
            _incorrect = [r for r in _records if not r.get("gemma_is_correct")]
            verified_results[_ds_name][_sp] = _correct

            _eval_summary_rows.append(
                {
                    "dataset": _ds_name,
                    "split": _sp,
                    "total": len(_records),
                    "correct_kept": len(_correct),
                    "incorrect_dropped": len(_incorrect),
                    "pass_rate_%": round(100.0 * len(_correct) / len(_records), 2) if _records else 0.0,
                }
            )

            for _r in _incorrect:
                if len(_rejected_preview) < 20:
                    _rejected_preview.append(
                        {
                            "sample_id": _r["sample_id"],
                            "question": _r["question"],
                            "raw_answer": _r["raw_answer"],
                            "features_yes": ", ".join(_r["features_yes"]),
                            "features_no": ", ".join(_r["features_no"]),
                            "gemma_verdict": _r.get("gemma_verdict", "INCORRECT"),
                        }
                    )

            for _r in _correct:
                if len(_accepted_preview) < 20:
                    _accepted_preview.append(
                        {
                            "sample_id": _r["sample_id"],
                            "question": _r["question"],
                            "raw_answer": _r["raw_answer"],
                            "features_yes": ", ".join(_r["features_yes"]),
                            "features_no": ", ".join(_r["features_no"]),
                            "gemma_verdict": _r.get("gemma_verdict", "CORRECT"),
                        }
                    )

            _sp_dir = LOCAL_VERIFIED_DIR / _sp
            _sp_dir.mkdir(parents=True, exist_ok=True)
            with open(_sp_dir / f"{_ds_name}.jsonl", "w", encoding="utf-8") as _wf:
                for _r in _correct:
                    _wf.write(json.dumps(_r, ensure_ascii=False) + "\n")

            if _correct:
                _to_parquet_df(_correct).to_parquet(_sp_dir / f"{_ds_name}.parquet", index=False)
                _cls_df = _build_image_level_cls(_correct, _ds_name, _sp)
                _cls_df.to_parquet(_sp_dir / f"{_ds_name}_classification.parquet", index=False)
                _split_all_records[_sp].extend(_correct)
                _split_all_cls_dfs[_sp].append(_cls_df)

                for _r in _correct:
                    _cats = _r.get("feature_categories", {})
                    for _f in _r.get("features_yes", []):
                        _split_stats_map[_sp][_f]["yes_count"] += 1
                        if _f in _cats:
                            _split_stats_map[_sp][_f]["categories"][_cats[_f]] += 1
                    for _f in _r.get("features_no", []):
                        _split_stats_map[_sp][_f]["no_count"] += 1
                        if _f in _cats:
                            _split_stats_map[_sp][_f]["categories"][_cats[_f]] += 1

    for _sp, _recs in _split_all_records.items():
        _sp_dir = LOCAL_VERIFIED_DIR / _sp
        if _recs:
            _to_parquet_df(_recs).to_parquet(_sp_dir / "all.parquet", index=False)
        if _split_all_cls_dfs[_sp]:
            pd.concat(_split_all_cls_dfs[_sp], ignore_index=True).to_parquet(
                _sp_dir / "all_classification.parquet", index=False
            )
        _sp_rows = []
        for _fname, _d in _split_stats_map[_sp].items():
            _tot = _d["yes_count"] + _d["no_count"]
            _top_cat = _d["categories"].most_common(1)[0][0] if _d["categories"] else "unknown"
            _sp_rows.append(
                {
                    "feature": _fname,
                    "category": _top_cat,
                    "total_samples": _tot,
                    "yes_count": _d["yes_count"],
                    "no_count": _d["no_count"],
                    "yes_ratio": round(_d["yes_count"] / _tot, 4) if _tot else 0.0,
                }
            )
        _stat_df = pd.DataFrame(_sp_rows).sort_values("total_samples", ascending=False) if _sp_rows else pd.DataFrame()
        _stat_df.to_csv(_sp_dir / "feature_stats.csv", index=False)

    eval_summary_df = pd.DataFrame(_eval_summary_rows)
    eval_summary_df.to_csv(LOCAL_VERIFIED_DIR / "_eval_summary.csv", index=False)

    mo.vstack(
        [
            mo.md(f"### Kết Quả Lọc Dataset Đúng (`{LOCAL_VERIFIED_DIR}`)"),
            mo.ui.table(eval_summary_df),
            mo.md("#### Ví Dụ Các Câu Gemma 4 12B Đánh Giá ĐÚNG (Được Giữ Lại)"),
            mo.ui.table(pd.DataFrame(_accepted_preview)),
            mo.md("#### Ví Dụ Các Câu Gemma 4 12B Đánh Giá SAI (Đã Loại Bỏ)"),
            mo.ui.table(pd.DataFrame(_rejected_preview)),
        ]
    )
    return eval_summary_df, verified_results


@app.cell
def _(
    HfApi,
    LOCAL_VERIFIED_DIR,
    auto_upload_hf,
    eval_summary_df,
    hf_private_input,
    hf_token_input,
    mo,
    model_id_input,
    push_hf_btn,
    target_hf_repo_input,
    verified_results,
):
    _is_script = mo.app_meta().mode == "script"
    mo.stop(
        not _is_script and not bool(auto_upload_hf.value) and not push_hf_btn.value,
        mo.md("☁️ Kiểm tra kết quả ở trên. Khi sẵn sàng, nhấn **☁️ Upload Dataset Đã Lọc Lên Hugging Face**."),
    )

    _token = hf_token_input.value.strip()
    _repo_id = target_hf_repo_input.value.strip()
    mo.stop(
        not _token or not _repo_id,
        mo.md("⚠️ Thiếu `HF_TOKEN` hoặc `HF Dataset Repo đích`."),
    )

    _total_kept = int(eval_summary_df["correct_kept"].sum()) if not eval_summary_df.empty else 0
    _total_all = int(eval_summary_df["total"].sum()) if not eval_summary_df.empty else 0
    _pass_pct = round(100.0 * _total_kept / _total_all, 2) if _total_all else 0.0

    _readme_lines = [
        "---",
        "license: apache-2.0",
        "task_categories:",
        "- image-classification",
        "- visual-question-answering",
        "---",
        "# SMART-Med Verified Medical Features (Gemma 4 12B Filtered)",
        "",
        f"Evaluated by `{model_id_input.value.strip()}` on `(question, answer, label)` pairs.",
        f"- Kept (CORRECT): **{_total_kept} / {_total_all}** (**{_pass_pct}%**)",
        "",
        "## Folder Structure",
    ]
    for _sp in ("train", "test"):
        _sp_counts = ", ".join(
            f"{ds}: {len(verified_results[ds][_sp])}"
            for ds in verified_results
            if _sp in verified_results[ds]
        )
        if _sp_counts:
            _readme_lines.append(
                f"- `{_sp}/` (`Slake.*`, `VQA-RAD.*`, `PathQA.*`, `all.parquet`, `all_classification.parquet`, `feature_stats.csv`) — {_sp_counts}"
            )

    (LOCAL_VERIFIED_DIR / "README.md").write_text("\n".join(_readme_lines), encoding="utf-8")

    _api = HfApi(token=_token)
    with mo.status.spinner(title=f"Đang overwrite dataset đã lọc lên Hugging Face Hub: {_repo_id}..."):
        _api.create_repo(
            repo_id=_repo_id,
            repo_type="dataset",
            private=bool(hf_private_input.value),
            exist_ok=True,
        )
        _commit_info = _api.upload_folder(
            folder_path=str(LOCAL_VERIFIED_DIR),
            repo_id=_repo_id,
            repo_type="dataset",
            ignore_patterns=["_eval_checkpoints/**"],
            delete_patterns="*",
            commit_message=f"Overwrite with Gemma 4 12B verified dataset ({_total_kept}/{_total_all} correct)",
        )

    mo.md(
        f"✅ Đã overwrite thành công dataset đã lọc (chỉ gồm các câu Gemma đánh giá đúng) lên Hugging Face: "
        f"[https://huggingface.co/datasets/{_repo_id}](https://huggingface.co/datasets/{_repo_id})\n\n"
        f"Commit: `{_commit_info.oid if hasattr(_commit_info, 'oid') else _commit_info}`"
    )
    return


if __name__ == "__main__":
    app.run()
