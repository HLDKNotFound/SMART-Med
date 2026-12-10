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
#     "pillow>=10.4.0",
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
    import subprocess
    import sys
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
    from PIL import Image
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
    ENV_HF_REPO = (
        os.environ.get("HF_REPO_ID")
        or os.environ.get("HF_DATASET_REPO_ID")
        or os.environ.get("HF_DATASET_REPO")
        or f"{_env_hf_un}/smart-med-extracted-features"
    )
    ENV_PATH = _env_loaded_from or ""

    ALL_DATASETS = ["Slake", "VQA-RAD", "PathQA"]
    ALL_SPLITS = ["train", "test"]
    HF_DATASET_REPOS = {
        "Slake": "mdwiratathya/SLAKE-vqa-english",
        "VQA-RAD": "flaviagiammarino/vqa-rad",
        "PathQA": "flaviagiammarino/path-vqa",
    }

    return (
        ALL_DATASETS,
        ALL_SPLITS,
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Counter,
        ENV_HF_REPO,
        ENV_HF_TOKEN,
        ENV_PATH,
        HF_DATASET_REPOS,
        HfApi,
        Image,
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
def _(ALL_DATASETS, ALL_SPLITS, ENV_HF_REPO, ENV_HF_TOKEN, ENV_PATH, mo, torch):
    _gpu_info = (
        f"CUDA: {torch.cuda.get_device_name(0)} "
        f"({torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB VRAM)"
        if torch.cuda.is_available()
        else "CPU (khuyến nghị bật GPU trên Molab để chạy Qwen3-14B)"
    )
    _env_status = (
        f"✅ Đã nạp `.env` (`{ENV_PATH}`) | HF_TOKEN: `{'có' if ENV_HF_TOKEN else 'trống'}` | HF_REPO: `{ENV_HF_REPO or 'chưa đặt'}`"
        if ENV_PATH
        else f"ℹ️ Không tìm thấy `.env` | HF_TOKEN env: `{'có' if ENV_HF_TOKEN else 'trống'}`"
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
    batch_size_input = mo.ui.number(
        start=1,
        stop=128,
        value=16,
        step=1,
        label="Batch Size",
    )
    include_free_form = mo.ui.checkbox(
        value=True,
        label="Trích xuất cả Free-form (OPEN / other) bằng Qwen3-14B",
    )
    _vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    use_4bit_input = mo.ui.checkbox(
        value=bool(torch.cuda.is_available() and _vram_gb < 32.0),
        label="Dùng 4-bit NF4 quantization (tự động tắt khi VRAM >= 32GB)",
    )
    resume_checkpoint = mo.ui.checkbox(
        value=True,
        label="Resume từ checkpoint đã lưu (nếu có)",
    )
    model_id_input = mo.ui.text(
        value="Qwen/Qwen3-14B",
        label="Local/HF Model ID",
    )
    hf_token_input = mo.ui.text(
        value=ENV_HF_TOKEN,
        kind="password",
        placeholder="hf_xxx... (tự động đọc từ .env)",
        label="Hugging Face Token (tự động từ .env)",
    )
    hf_repo_input = mo.ui.text(
        value=ENV_HF_REPO,
        placeholder="vd: username/smart-med-features (hoặc đặt HF_REPO_ID trong .env)",
        label="Hugging Face Dataset Repo ID đích",
    )
    hf_private_input = mo.ui.checkbox(
        value=True,
        label="Repo HF Private",
    )
    auto_upload_hf = mo.ui.checkbox(
        value=True,
        label="Tự động upload lên Hugging Face sau khi trích xuất",
    )
    canonicalize_features_input = mo.ui.checkbox(
        value=True,
        label="Chuẩn hóa & gom đồng nghĩa feature bằng Qwen3-14B (khuyến nghị cho Classification)",
    )
    push_hf_btn = mo.ui.run_button(label="☁️ Upload Lên Hugging Face")

    mo.vstack(
        [
            mo.md(
                f"### SMART-Med — Trích Xuất Feature (Yes/No & Free-form) với Qwen3-14B (Auto-Run)\n"
                f"**Thiết bị:** `{_gpu_info}`  \n"
                f"**Môi trường:** {_env_status}"
            ),
            mo.hstack([datasets_selected, splits_selected], justify="start", wrap=True),
            mo.hstack(
                [sample_limit_input, batch_size_input, model_id_input],
                justify="start",
                wrap=True,
            ),
            mo.hstack(
                [include_free_form, use_4bit_input, resume_checkpoint, canonicalize_features_input],
                justify="start",
                wrap=True,
            ),
            mo.hstack(
                [hf_token_input, hf_repo_input, hf_private_input, auto_upload_hf],
                justify="start",
                wrap=True,
            ),
            push_hf_btn,
        ]
    )
    return (
        auto_upload_hf,
        batch_size_input,
        canonicalize_features_input,
        datasets_selected,
        hf_private_input,
        hf_repo_input,
        hf_token_input,
        include_free_form,
        model_id_input,
        push_hf_btn,
        resume_checkpoint,
        sample_limit_input,
        splits_selected,
        use_4bit_input,
    )


@app.cell
def _(
    HF_DATASET_REPOS,
    REPO_DIR,
    datasets_selected,
    include_free_form,
    json,
    load_dataset,
    mo,
    sample_limit_input,
    splits_selected,
):
    mo.stop(
        not datasets_selected.value or not splits_selected.value,
        mo.md("⚠️ Vui lòng chọn ít nhất 1 dataset và 1 split."),
    )

    _data_root = REPO_DIR / "dataset"
    _data_root.mkdir(parents=True, exist_ok=True)
    _limit = int(sample_limit_input.value)
    _keep_free_form = bool(include_free_form.value)

    def _classify_sample(dataset_name: str, row: dict, idx: int, split: str):
        if dataset_name == "PathQA":
            _q = str(row.get("sent", row.get("question", ""))).strip()
            if isinstance(row.get("label"), dict) and row["label"]:
                _ans = str(list(row["label"].keys())[0]).strip()
            else:
                _ans = str(row.get("answer", "")).strip()
            _raw_atype = str(row.get("answer_type", "")).strip().lower()
            _img_id = str(row.get("img_id", f"{split}_{idx:05d}")).strip()
            _img_rel = f"PathQA/raw_data/images/{split}/{_img_id}.jpg"
            _is_closed = _raw_atype == "yes/no" or _ans.upper() in ("YES", "NO")
        elif dataset_name == "VQA-RAD":
            _q = str(row.get("question", "")).strip()
            _ans = str(row.get("answer", "")).strip()
            _raw_atype = str(row.get("answer_type", "")).strip().upper()
            _img_name = str(row.get("image_name", f"{split}_{idx:05d}.jpg")).strip()
            _img_rel = f"VQA-RAD/images/{_img_name}"
            _is_closed = _raw_atype == "CLOSED" or _ans.upper() in ("YES", "NO")
        else:  # Slake
            _q = str(row.get("question", "")).strip()
            _ans = str(row.get("answer", "")).strip()
            _raw_atype = str(row.get("answer_type", "")).strip().upper()
            _img_name = str(row.get("img_name", f"{split}_{idx:05d}/source.jpg")).strip()
            _img_rel = f"Slake/raw_data/imgs/{_img_name}"
            _is_closed = _raw_atype == "CLOSED" or _ans.upper() in ("YES", "NO")

        _ans_upper = _ans.upper()
        if _is_closed and _ans_upper in ("YES", "NO"):
            _q_type = "closed_yes_no"
        elif _is_closed:
            _q_type = "closed_choice"
        else:
            _q_type = "free_form"

        return {
            "sample_id": f"{dataset_name}_{split}_{idx:05d}",
            "index": idx,
            "dataset": dataset_name,
            "split": split,
            "image_path": _img_rel,
            "question": _q,
            "raw_answer": _ans,
            "raw_answer_upper": _ans_upper,
            "q_type": _q_type,
        }

    def _load_local_or_hf(dataset_name: str, split: str):
        _local_jsonl = _data_root / dataset_name / f"{split}.jsonl"
        _rows = []
        if _local_jsonl.exists():
            with open(_local_jsonl, "r", encoding="utf-8") as _f:
                for _idx, _line in enumerate(_f):
                    _item = json.loads(_line)
                    _rec = _classify_sample(dataset_name, _item, _idx, split)
                    if not _rec["question"]:
                        continue
                    if not _keep_free_form and _rec["q_type"] == "free_form":
                        continue
                    _rows.append(_rec)
                    if _limit > 0 and len(_rows) >= _limit:
                        break
            return _rows, "local"

        _hf_repo = HF_DATASET_REPOS[dataset_name]
        _ds = load_dataset(_hf_repo, split=split)
        _img_dir = _data_root / dataset_name / f"{split}_images"
        _img_dir.mkdir(parents=True, exist_ok=True)
        for _idx, _item in enumerate(_ds):
            _rec = _classify_sample(dataset_name, _item, _idx, split)
            if not _rec["question"]:
                continue
            if not _keep_free_form and _rec["q_type"] == "free_form":
                continue
            _img_obj = _item.get("image")
            if _img_obj is not None:
                _out_img = _img_dir / f"{split}_{_idx:05d}.jpg"
                if not _out_img.exists():
                    _img_obj.convert("RGB").save(_out_img, format="JPEG")
                _rec["image_path"] = f"{dataset_name}/{split}_images/{split}_{_idx:05d}.jpg"
            _rows.append(_rec)
            if _limit > 0 and len(_rows) >= _limit:
                break
        return _rows, f"hf:{_hf_repo}"

    prepared_datasets = {}
    _summary = []
    for _ds_name in datasets_selected.value:
        prepared_datasets[_ds_name] = {}
        for _sp in splits_selected.value:
            _samples, _src = _load_local_or_hf(_ds_name, _sp)
            prepared_datasets[_ds_name][_sp] = _samples
            _yn_cnt = sum(1 for r in _samples if r["q_type"] == "closed_yes_no")
            _ff_cnt = sum(1 for r in _samples if r["q_type"] == "free_form")
            _summary.append(
                f"- **{_ds_name}/{_sp}** ({_src}): `{len(_samples)}` mẫu "
                f"(closed_yes_no: `{_yn_cnt}`, free_form: `{_ff_cnt}`)"
            )

    mo.md("### Dữ Liệu Đã Chuẩn Bị\n" + "\n".join(_summary))
    return (prepared_datasets,)


@app.cell
def _(
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    mo,
    model_id_input,
    prepared_datasets,
    torch,
    use_4bit_input,
):
    mo.stop(not prepared_datasets, mo.md("⚠️ Chưa có dữ liệu đầu vào."))

    _model_id = model_id_input.value.strip() or "Qwen/Qwen3-14B"
    _use_4bit = bool(use_4bit_input.value) and torch.cuda.is_available()

    _quant_config = None
    if _use_4bit:
        _quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        )

    with mo.status.spinner(title=f"Đang nạp {_model_id} (4-bit={_use_4bit})..."):
        qwen_tokenizer = AutoTokenizer.from_pretrained(_model_id, padding_side="left")
        if qwen_tokenizer.pad_token is None:
            qwen_tokenizer.pad_token = qwen_tokenizer.eos_token

        _model_kwargs = {
            "device_map": "auto",
            "torch_dtype": torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        }
        if _quant_config is not None:
            _model_kwargs["quantization_config"] = _quant_config

        qwen_model = AutoModelForCausalLM.from_pretrained(_model_id, **_model_kwargs)
        qwen_model.eval()

    mo.md(f"✅ Đã nạp thành công `{_model_id}` (4-bit: `{_use_4bit}`).")
    return qwen_model, qwen_tokenizer


@app.cell
def _(
    REPO_DIR,
    batch_size_input,
    gc,
    json,
    mo,
    prepared_datasets,
    qwen_model,
    qwen_tokenizer,
    re,
    resume_checkpoint,
    time,
    torch,
    tqdm,
):
    _out_root = REPO_DIR / "outputs" / "extracted_features"
    _out_root.mkdir(parents=True, exist_ok=True)
    _batch_size = max(1, int(batch_size_input.value))
    _use_resume = bool(resume_checkpoint.value)

    _SYSTEM_PROMPT = (
        "You are a biomedical information extraction engine. "
        "Extract normalized medical visual features from a VQA (question, answer) pair. "
        "Always output valid JSON only, with no markdown fences or extra commentary."
    )

    def _build_prompt(sample: dict) -> str:
        return (
            "Given a medical VQA pair, extract concise canonical medical features in singular snake_case.\n"
            "Naming conventions:\n"
            "- Use `organ_<name>` (singular) for organs/anatomical structures (e.g., `organ_lung`, `organ_liver`, `organ_colon`).\n"
            "- Use `modality_<name>` for imaging modalities (e.g., `modality_ct`, `modality_mri`, `modality_x_ray`).\n"
            "- Use `location_<side>` for laterality/position answers (e.g., `location_right`, `location_left`, `location_bilateral`).\n"
            "- Use standard medical disease names for pathologies (e.g., `aortic_aneurysm`, `pleural_effusion`, `cardiomegaly`).\n"
            "Rules:\n"
            "1. If q_type is 'closed_yes_no':\n"
            "   - Determine the core feature asked about.\n"
            "   - Set `is_negated_question` to `true` ONLY if the QUESTION TEXT ITSELF contains explicit negation "
            "(e.g., 'is there no X?', 'is X absent?'). NEVER set it to `true` merely because the answer is 'No'.\n"
            "   - If effective meaning is positive (feature present/true), put it in `features_yes`; "
            "if negative (feature absent/false), put it in `features_no`.\n"
            "2. If q_type is 'closed_choice' or 'free_form':\n"
            "   - Preserve the specific answer value! Examples:\n"
            "     * Q: 'What is the mr weighting?' | A: 'T2' -> features_yes: ['modality_mri', 't2_weighted']\n"
            "     * Q: 'Where is the liver?' | A: 'Right' -> features_yes: ['organ_liver', 'location_right']\n"
            "     * Q: 'What modality is used?' | A: 'CT' -> features_yes: ['modality_ct']\n"
            "   - If the answer explicitly negates a finding (e.g., 'no abnormality', 'no fracture'), "
            "put the negated finding in `features_no`.\n"
            "3. Assign each feature a category in: 'pathology', 'anatomy', 'modality', 'attribute'.\n\n"
            f"q_type: {sample['q_type']}\n"
            f"question: {sample['question']}\n"
            f"answer: {sample['raw_answer']}\n\n"
            "Return JSON strictly with keys:\n"
            '{"features_yes": ["..."], "features_no": ["..."], '
            '"feature_categories": {"feature_name": "category"}, "is_negated_question": false}'
        )

    def _normalize_feat(name: str) -> str:
        _s = re.sub(r"[^a-z0-9_]+", "_", str(name).strip().lower())
        return re.sub(r"_+", "_", _s).strip("_")

    def _parse_llm_json(raw_text: str, sample: dict) -> dict:
        _cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
        _cleaned = re.sub(r"^```(?:json)?|```$", "", _cleaned, flags=re.MULTILINE).strip()
        _match = re.search(r"\{.*\}", _cleaned, flags=re.DOTALL)
        _payload = None
        if _match:
            try:
                _payload = json.loads(_match.group(0))
            except Exception:
                _payload = None

        if not isinstance(_payload, dict):
            return {
                "features_yes": [],
                "features_no": [],
                "feature_categories": {},
                "is_negated_question": False,
                "parse_ok": False,
            }

        _f_yes = [_normalize_feat(x) for x in _payload.get("features_yes", []) if _normalize_feat(x)]
        _f_no = [_normalize_feat(x) for x in _payload.get("features_no", []) if _normalize_feat(x)]
        _f_yes = list(dict.fromkeys(_f_yes))
        _f_no = [x for x in dict.fromkeys(_f_no) if x not in _f_yes]

        _cats_raw = _payload.get("feature_categories", {})
        _cats = {}
        if isinstance(_cats_raw, dict):
            for _k, _v in _cats_raw.items():
                _nk = _normalize_feat(_k)
                if _nk:
                    _cats[_nk] = str(_v).strip().lower()

        return {
            "features_yes": _f_yes,
            "features_no": _f_no,
            "feature_categories": _cats,
            "is_negated_question": bool(_payload.get("is_negated_question", False)),
            "parse_ok": True,
        }

    def _format_chat(user_prompt: str) -> str:
        _msgs = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        try:
            return qwen_tokenizer.apply_chat_template(
                _msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return qwen_tokenizer.apply_chat_template(
                _msgs,
                tokenize=False,
                add_generation_prompt=True,
            )

    def _run_batch(batch_samples: list[dict]) -> list[dict]:
        _texts = [_format_chat(_build_prompt(s)) for s in batch_samples]
        _inputs = qwen_tokenizer(
            _texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        ).to(qwen_model.device)
        with torch.no_grad():
            _gen_ids = qwen_model.generate(
                **_inputs,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=qwen_tokenizer.pad_token_id,
            )
        _in_len = _inputs["input_ids"].shape[1]
        _decoded = qwen_tokenizer.batch_decode(
            _gen_ids[:, _in_len:],
            skip_special_tokens=True,
        )
        _results = []
        for _sample, _raw_out in zip(batch_samples, _decoded):
            _parsed = _parse_llm_json(_raw_out, _sample)
            _labels = {f: 1 for f in _parsed["features_yes"]}
            for f in _parsed["features_no"]:
                _labels[f] = -1
            _results.append(
                {
                    "sample_id": _sample["sample_id"],
                    "dataset": _sample["dataset"],
                    "split": _sample["split"],
                    "image_path": _sample["image_path"],
                    "question": _sample["question"],
                    "raw_answer": _sample["raw_answer"],
                    "q_type": _sample["q_type"],
                    "features_yes": _parsed["features_yes"],
                    "features_no": _parsed["features_no"],
                    "feature_labels": _labels,
                    "feature_categories": _parsed["feature_categories"],
                    "is_negated_question": _parsed["is_negated_question"],
                    "parse_ok": _parsed["parse_ok"],
                    "raw_llm_output": _raw_out.strip() if not _parsed["parse_ok"] else "",
                }
            )
        return _results

    extracted_results = {}
    _run_logs = []
    _t0 = time.time()

    for _ds_name, _splits_dict in prepared_datasets.items():
        extracted_results[_ds_name] = {}

        for _sp, _samples in _splits_dict.items():
            _sp_out_dir = _out_root / _sp
            _sp_out_dir.mkdir(parents=True, exist_ok=True)
            _jsonl_path = _sp_out_dir / f"{_ds_name}.jsonl"
            _existing = {}
            if _use_resume and _jsonl_path.exists():
                with open(_jsonl_path, "r", encoding="utf-8") as _rf:
                    for _line in _rf:
                        if _line.strip():
                            _obj = json.loads(_line)
                            _existing[_obj["sample_id"]] = _obj

            _todo = [s for s in _samples if s["sample_id"] not in _existing]
            _records = [_existing[s["sample_id"]] for s in _samples if s["sample_id"] in _existing]

            if _todo:
                _mode = "a" if (_use_resume and _jsonl_path.exists()) else "w"
                with open(_jsonl_path, _mode, encoding="utf-8") as _wf:
                    for _i in tqdm(
                        range(0, len(_todo), _batch_size),
                        desc=f"{_ds_name}/{_sp}",
                    ):
                        _batch = _todo[_i : _i + _batch_size]
                        _batch_out = _run_batch(_batch)
                        for _row in _batch_out:
                            _wf.write(json.dumps(_row, ensure_ascii=False) + "\n")
                            _records.append(_row)
                        _wf.flush()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

            extracted_results[_ds_name][_sp] = _records
            _ok_cnt = sum(1 for r in _records if r["parse_ok"])
            _run_logs.append(
                f"- **{_ds_name}/{_sp}**: `{len(_records)}` mẫu (JSON parse OK: `{_ok_cnt}/{len(_records)}`)"
            )
            gc.collect()

    _elapsed = time.time() - _t0
    mo.md(
        f"### Hoàn Tất Trích Xuất Feature ({_elapsed:.1f}s)\n"
        + "\n".join(_run_logs)
        + f"\n\n📁 Checkpoint lưu tại: `{_out_root}`"
    )
    return (extracted_results,)


@app.cell
def _(
    Counter,
    REPO_DIR,
    canonicalize_features_input,
    extracted_results,
    json,
    mo,
    qwen_model,
    qwen_tokenizer,
    re,
    torch,
):
    _ALLOWED_CATS = {"pathology", "anatomy", "modality", "attribute"}
    _CAT_PRIORITY = {"pathology": 0, "anatomy": 1, "modality": 2, "attribute": 3}

    def _norm_snake(s: str) -> str:
        _x = re.sub(r"[^a-z0-9_]+", "_", str(s).strip().lower())
        return re.sub(r"_+", "_", _x).strip("_")

    _SINGULAR_FIX = {
        "organ_lungs": "organ_lung",
        "lungs": "organ_lung",
        "lung": "organ_lung",
        "organ_kidneys": "organ_kidney",
        "kidneys": "organ_kidney",
        "kidney": "organ_kidney",
        "organ_ribs": "organ_rib",
        "ribs": "organ_rib",
        "tumour": "tumor",
        "tumours": "tumor",
        "tumors": "tumor",
        "modality_mr": "modality_mri",
        "mri": "modality_mri",
        "ct_scan": "modality_ct",
        "ct": "modality_ct",
        "modality_xray": "modality_x_ray",
        "xray": "modality_x_ray",
        "x_ray": "modality_x_ray",
        "cxr": "modality_x_ray",
        "gastrointestinal": "organ_gastrointestinal",
        "organ_gastrointestinal_system": "organ_gastrointestinal",
        "gastrointestinal_system": "organ_gastrointestinal",
    }

    def _rule_norm(name: str) -> str:
        _n = _norm_snake(name)
        return _SINGULAR_FIX.get(_n, _n)

    _out_root = REPO_DIR / "outputs" / "extracted_features"
    _out_root.mkdir(parents=True, exist_ok=True)
    _vocab_file = _out_root / "label_vocab.json"
    _alias_file = _out_root / "train_alias_map.json"

    _has_train = any("train" in _sp_dict and _sp_dict["train"] for _sp_dict in extracted_results.values())

    if _has_train:
        # GIAI ĐOẠN 1: Chỉ xây dựng vocabulary & canonicalization từ tập TRAIN (tránh ontology leakage)
        _train_vocab = sorted(
            {
                _rule_norm(f)
                for _sp_dict in extracted_results.values()
                for _r in _sp_dict.get("train", [])
                for f in (_r.get("features_yes", []) + _r.get("features_no", []))
                if _rule_norm(f)
            }
        )

        # Tự động gộp X -> organ_X chỉ dựa trên train vocab
        _vocab_set = set(_train_vocab)
        _pre_alias = {
            _f: (f"organ_{_f}" if (not _f.startswith("organ_") and f"organ_{_f}" in _vocab_set) else _f)
            for _f in _train_vocab
        }
        _dedup_vocab = sorted(set(_pre_alias.values()))

        # Gom nhóm theo category chỉ từ TRAIN
        _feat_cat_votes = {}
        for _sp_dict in extracted_results.values():
            for _r in _sp_dict.get("train", []):
                for _rf, _rc in _r.get("feature_categories", {}).items():
                    _cf = _pre_alias.get(_rule_norm(_rf), _rule_norm(_rf))
                    _cc = str(_rc).strip().lower()
                    if _cc in _ALLOWED_CATS and _cf:
                        _feat_cat_votes.setdefault(_cf, Counter())[_cc] += 1

        _by_cat = {"pathology": [], "anatomy": [], "modality": [], "attribute": []}
        for _f in _dedup_vocab:
            _top_c = _feat_cat_votes[_f].most_common(1)[0][0] if _f in _feat_cat_votes else "attribute"
            _by_cat[_top_c].append(_f)

        _llm_alias = {f: f for f in _dedup_vocab}
        if bool(canonicalize_features_input.value) and len(_dedup_vocab) > 1:
            _chunk_size = 150
            for _cat_name, _cat_list in _by_cat.items():
                for _idx in range(0, len(_cat_list), _chunk_size):
                    _chunk = _cat_list[_idx : _idx + _chunk_size]
                    if len(_chunk) <= 1:
                        continue
                    _prompt = (
                        f"Normalize medical feature names (category: {_cat_name}) in singular snake_case by merging "
                        "obvious synonyms, spelling variants, or abbreviations "
                        "(e.g., 'enlarged_heart' -> 'cardiomegaly', 'colon' -> 'organ_colon', 'tumour' -> 'tumor'). "
                        "Keep distinct anatomical sides (left vs right) and distinct diseases separate.\n"
                        f"Input list: {json.dumps(_chunk)}\n"
                        'Return JSON object mapping each input name to its canonical snake_case name: {"input": "canonical"}'
                    )
                    _msgs = [
                        {"role": "system", "content": "Output valid JSON dictionary only."},
                        {"role": "user", "content": _prompt},
                    ]
                    try:
                        _txt = qwen_tokenizer.apply_chat_template(
                            _msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                        )
                    except TypeError:
                        _txt = qwen_tokenizer.apply_chat_template(
                            _msgs, tokenize=False, add_generation_prompt=True
                        )
                    _inp = qwen_tokenizer(_txt, return_tensors="pt", truncation=True, max_length=3072).to(qwen_model.device)
                    with torch.no_grad():
                        _out = qwen_model.generate(
                            **_inp, max_new_tokens=1024, do_sample=False, pad_token_id=qwen_tokenizer.pad_token_id
                        )
                    _dec = qwen_tokenizer.decode(_out[0, _inp["input_ids"].shape[1] :], skip_special_tokens=True)
                    _m = re.search(r"\{.*\}", _dec, flags=re.DOTALL)
                    if _m:
                        try:
                            _parsed_map = json.loads(_m.group(0))
                            if isinstance(_parsed_map, dict):
                                for _k, _v in _parsed_map.items():
                                    _nk, _nv = _rule_norm(_k), _rule_norm(_v)
                                    if _nk in _llm_alias and _nv:
                                        _llm_alias[_nk] = _nv
                        except Exception:
                            pass

        _alias_map = {f: _llm_alias.get(_pre_alias[f], _pre_alias[f]) for f in _train_vocab}

        # Đếm tần suất & category CHỈ TỪ TRAIN để xây global_label_vocab
        _train_counts = Counter()
        _train_cat_votes = {}
        for _sp_dict in extracted_results.values():
            for _r in _sp_dict.get("train", []):
                _seen_in_r = set()
                for _f in (_r.get("features_yes", []) + _r.get("features_no", [])):
                    _cf = _alias_map.get(_rule_norm(_f), _rule_norm(_f))
                    if _cf:
                        _seen_in_r.add(_cf)
                for _cf in _seen_in_r:
                    _train_counts[_cf] += 1
                for _rf, _rc in _r.get("feature_categories", {}).items():
                    _cf = _alias_map.get(_rule_norm(_rf), _rule_norm(_rf))
                    _cc = str(_rc).strip().lower()
                    if _cf in _seen_in_r and _cc in _ALLOWED_CATS:
                        _train_cat_votes.setdefault(_cf, Counter())[_cc] += 1

        _sorted_feats = [f for f, _ in _train_counts.most_common()]
        global_label_vocab = {
            f: {
                "class_id": _idx,
                "category": _train_cat_votes[f].most_common(1)[0][0] if f in _train_cat_votes else "attribute",
                "train_total_mentions": _train_counts[f],
            }
            for _idx, f in enumerate(_sorted_feats)
        }
        _vocab_file.write_text(json.dumps(global_label_vocab, ensure_ascii=False, indent=2), encoding="utf-8")
        _alias_file.write_text(json.dumps(_alias_map, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        mo.stop(
            not _vocab_file.exists(),
            mo.md("⚠️ Không có split `train` và chưa có `label_vocab.json`. Vui lòng chạy `train` trước để tránh data leakage khi xây dựng vocabulary!"),
        )
        global_label_vocab = json.loads(_vocab_file.read_text(encoding="utf-8"))
        _alias_map = json.loads(_alias_file.read_text(encoding="utf-8")) if _alias_file.exists() else {}
        _train_vocab = list(_alias_map.keys())

    # GIAI ĐOẠN 2: Áp dụng vocabulary & alias map cố định từ TRAIN lên cả TRAIN và TEST
    # Các feature ở TEST không tồn tại trong train vocab được đánh dấu là `unseen_label` (không thêm class mới)
    normalized_results = {}
    _unseen_test_count = 0

    for _ds_name, _sp_dict in extracted_results.items():
        normalized_results[_ds_name] = {}
        for _sp, _recs in _sp_dict.items():
            _norm_recs = []
            for _r in _recs:
                _mapped_yes = sorted(
                    {
                        _alias_map.get(_rule_norm(f), _rule_norm(f))
                        for f in _r.get("features_yes", [])
                        if _rule_norm(f)
                    }
                )
                _mapped_no = sorted(
                    {
                        _alias_map.get(_rule_norm(f), _rule_norm(f))
                        for f in _r.get("features_no", [])
                        if _rule_norm(f)
                    }
                )
                _mapped_no = [f for f in _mapped_no if f not in _mapped_yes]

                _f_yes = [f for f in _mapped_yes if f in global_label_vocab]
                _f_no = [f for f in _mapped_no if f in global_label_vocab]
                _unseen = sorted(
                    {f for f in (_mapped_yes + _mapped_no) if f not in global_label_vocab}
                )
                _has_unseen = len(_unseen) > 0
                if _has_unseen:
                    _unseen_test_count += 1

                _labels = {f: 1 for f in _f_yes}
                for f in _f_no:
                    _labels[f] = -1

                _cats = {f: global_label_vocab[f]["category"] for f in _labels}
                _pos_ids = [global_label_vocab[f]["class_id"] for f in _f_yes]
                _neg_ids = [global_label_vocab[f]["class_id"] for f in _f_no]

                if _f_yes:
                    _primary = sorted(
                        _f_yes,
                        key=lambda f: (_CAT_PRIORITY.get(_cats.get(f, "attribute"), 3), global_label_vocab[f]["class_id"]),
                    )[0]
                    _primary_id = global_label_vocab[_primary]["class_id"]
                elif _has_unseen:
                    _primary = "unseen_label"
                    _primary_id = -1
                else:
                    _primary = ""
                    _primary_id = -1

                _norm_recs.append(
                    {
                        "sample_id": str(_r["sample_id"]),
                        "dataset": str(_r["dataset"]),
                        "split": str(_r["split"]),
                        "image_path": str(_r["image_path"]).replace("\\", "/"),
                        "question": " ".join(str(_r["question"]).split()),
                        "raw_answer": " ".join(str(_r["raw_answer"]).split()),
                        "q_type": str(_r["q_type"]),
                        "features_yes": _f_yes,
                        "features_no": _f_no,
                        "feature_labels": _labels,
                        "feature_categories": _cats,
                        "is_negated_question": bool(_r.get("is_negated_question", False)),
                        "parse_ok": bool(_r.get("parse_ok", False)),
                        "has_unseen_label": _has_unseen,
                        "unseen_labels": _unseen,
                        "label_ids_pos": _pos_ids,
                        "label_ids_neg": _neg_ids,
                        "primary_label": _primary,
                        "primary_label_id": _primary_id,
                    }
                )
            normalized_results[_ds_name][_sp] = _norm_recs

    mo.md(
        f"✅ Đã chuẩn hóa (Zero Leakage — Train-only Vocab): `{len(_train_vocab)}` train raw features → "
        f"`{len(global_label_vocab)}` canonical classes (`label_vocab.json`). "
        f"Mẫu test chứa `unseen_label`: `{_unseen_test_count}`."
    )
    return global_label_vocab, normalized_results


@app.cell
def _(Counter, REPO_DIR, defaultdict, global_label_vocab, json, mo, normalized_results, pd):
    _out_root = REPO_DIR / "outputs" / "extracted_features"
    _CAT_PRIORITY = {"pathology": 0, "anatomy": 1, "modality": 2, "attribute": 3}
    _stats_map = defaultdict(
        lambda: {
            "yes_count": 0,
            "no_count": 0,
            "categories": Counter(),
            "datasets": Counter(),
            "splits": Counter(),
        }
    )

    _preview_rows = []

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
                }
            )
        return pd.DataFrame(_rows)

    def _build_image_level_cls(records: list[dict], ds_name: str, split: str) -> pd.DataFrame:
        _img_groups = defaultdict(lambda: {"pos": set(), "neg": set(), "unseen": set(), "cats": {}, "sample_ids": []})
        for _r in records:
            _g = _img_groups[_r["image_path"]]
            _g["sample_ids"].append(_r["sample_id"])
            _g["pos"].update(_r["features_yes"])
            _g["neg"].update(_r["features_no"])
            _g["unseen"].update(_r.get("unseen_labels", []))
            _g["cats"].update(_r["feature_categories"])

        _cls_rows = []
        for _img_path, _g in _img_groups.items():
            _f_yes = sorted(_g["pos"])
            _f_no = sorted(_g["neg"] - _g["pos"])
            _unseen = sorted(_g["unseen"])
            _has_unseen = len(_unseen) > 0
            _labels = {f: 1 for f in _f_yes}
            for f in _f_no:
                _labels[f] = -1
            _pos_ids = [global_label_vocab[f]["class_id"] for f in _f_yes if f in global_label_vocab]
            _neg_ids = [global_label_vocab[f]["class_id"] for f in _f_no if f in global_label_vocab]
            if _f_yes:
                _primary = sorted(
                    _f_yes,
                    key=lambda f: (_CAT_PRIORITY.get(_g["cats"].get(f, "attribute"), 3), global_label_vocab[f]["class_id"]),
                )[0]
                _primary_id = global_label_vocab[_primary]["class_id"]
            elif _has_unseen:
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
                    "has_unseen_label": _has_unseen,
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

    _split_all_records = defaultdict(list)
    _split_all_cls_dfs = defaultdict(list)
    _split_stats_map = defaultdict(
        lambda: defaultdict(lambda: {"yes_count": 0, "no_count": 0, "categories": Counter()})
    )

    for _ds_name, _splits_dict in normalized_results.items():
        for _sp, _records in _splits_dict.items():
            _sp_dir = _out_root / _sp
            _sp_dir.mkdir(parents=True, exist_ok=True)

            # Ghi bản JSONL đã chuẩn hóa vào folder train/ hoặc test/
            with open(_sp_dir / f"{_ds_name}.jsonl", "w", encoding="utf-8") as _wf:
                for _r in _records:
                    _wf.write(json.dumps(_r, ensure_ascii=False) + "\n")

            if _records:
                _to_parquet_df(_records).to_parquet(_sp_dir / f"{_ds_name}.parquet", index=False)
                _cls_df = _build_image_level_cls(_records, _ds_name, _sp)
                _cls_df.to_parquet(_sp_dir / f"{_ds_name}_classification.parquet", index=False)
                _split_all_records[_sp].extend(_records)
                _split_all_cls_dfs[_sp].append(_cls_df)

            for _r in _records:
                if len(_preview_rows) < 30:
                    _preview_rows.append(
                        {
                            "sample_id": _r["sample_id"],
                            "dataset": _ds_name,
                            "split": _sp,
                            "image_path": _r["image_path"],
                            "q_type": _r["q_type"],
                            "primary_label": _r["primary_label"],
                            "features_yes": ", ".join(_r["features_yes"]),
                            "features_no": ", ".join(_r["features_no"]),
                        }
                    )
                _cats = _r.get("feature_categories", {})
                for _f in _r.get("features_yes", []):
                    _stats_map[_f]["yes_count"] += 1
                    _stats_map[_f]["datasets"][_ds_name] += 1
                    _stats_map[_f]["splits"][_sp] += 1
                    _split_stats_map[_sp][_f]["yes_count"] += 1
                    if _f in _cats:
                        _stats_map[_f]["categories"][_cats[_f]] += 1
                        _split_stats_map[_sp][_f]["categories"][_cats[_f]] += 1
                for _f in _r.get("features_no", []):
                    _stats_map[_f]["no_count"] += 1
                    _stats_map[_f]["datasets"][_ds_name] += 1
                    _stats_map[_f]["splits"][_sp] += 1
                    _split_stats_map[_sp][_f]["no_count"] += 1
                    if _f in _cats:
                        _stats_map[_f]["categories"][_cats[_f]] += 1
                        _split_stats_map[_sp][_f]["categories"][_cats[_f]] += 1
                for _uf in _r.get("unseen_labels", []):
                    _split_stats_map[_sp][_uf]["yes_count"] += 0
                    _split_stats_map[_sp][_uf]["unseen_count"] = _split_stats_map[_sp][_uf].get("unseen_count", 0) + 1

    # Gộp chung all.parquet, all_classification.parquet và feature_stats.csv trong từng folder train/ và test/
    for _sp, _recs in _split_all_records.items():
        _sp_dir = _out_root / _sp
        if _recs:
            _to_parquet_df(_recs).to_parquet(_sp_dir / "all.parquet", index=False)
        if _split_all_cls_dfs[_sp]:
            pd.concat(_split_all_cls_dfs[_sp], ignore_index=True).to_parquet(
                _sp_dir / "all_classification.parquet", index=False
            )
        _sp_rows = []
        for _fname, _d in _split_stats_map[_sp].items():
            _unseen_cnt = _d.get("unseen_count", 0)
            _tot = _d["yes_count"] + _d["no_count"] + _unseen_cnt
            _is_unseen = _fname not in global_label_vocab
            _top_cat = _d["categories"].most_common(1)[0][0] if _d["categories"] else ("unseen_label" if _is_unseen else "unknown")
            _sp_rows.append(
                {
                    "class_id": global_label_vocab.get(_fname, {}).get("class_id", -1),
                    "feature": _fname,
                    "category": _top_cat,
                    "is_unseen_in_train": _is_unseen,
                    "total_samples": _tot,
                    "yes_count": _d["yes_count"],
                    "no_count": _d["no_count"],
                    "unseen_count": _unseen_cnt,
                    "yes_ratio": round(_d["yes_count"] / (_d["yes_count"] + _d["no_count"]), 4) if (_d["yes_count"] + _d["no_count"]) else 0.0,
                }
            )
        _sp_stat_df = pd.DataFrame(_sp_rows).sort_values("total_samples", ascending=False) if _sp_rows else pd.DataFrame()
        _sp_stat_df.to_csv(_sp_dir / "feature_stats.csv", index=False)

    _all_rows = []
    for _fname, _d in _stats_map.items():
        _tot = _d["yes_count"] + _d["no_count"]
        _top_cat = _d["categories"].most_common(1)[0][0] if _d["categories"] else "unknown"
        _all_rows.append(
            {
                "class_id": global_label_vocab.get(_fname, {}).get("class_id", -1),
                "feature": _fname,
                "category": _top_cat,
                "total_samples": _tot,
                "yes_count": _d["yes_count"],
                "no_count": _d["no_count"],
                "yes_ratio": round(_d["yes_count"] / _tot, 4) if _tot else 0.0,
                "datasets": ", ".join(f"{k}:{v}" for k, v in _d["datasets"].most_common()),
            }
        )

    feature_stats_df = (
        pd.DataFrame(_all_rows).sort_values("total_samples", ascending=False).reset_index(drop=True)
        if _all_rows
        else pd.DataFrame(
            columns=["class_id", "feature", "category", "total_samples", "yes_count", "no_count", "yes_ratio", "datasets"]
        )
    )
    feature_stats_df.to_csv(_out_root / "all_feature_stats.csv", index=False)

    _cat_summary_df = (
        feature_stats_df.groupby("category", as_index=False)[["total_samples", "yes_count", "no_count"]]
        .sum()
        .sort_values("total_samples", ascending=False)
        if not feature_stats_df.empty
        else pd.DataFrame()
    )

    _preview_df = pd.DataFrame(_preview_rows)

    mo.vstack(
        [
            mo.md(
                f"### Thống Kê Đặc Trưng & Dữ Liệu Classification (Tổng: `{len(feature_stats_df)}` classes)\n"
                f"Đã chia thành 2 folder `train/` và `test/` gồm: `<Dataset>.jsonl`, `<Dataset>.parquet`, "
                f"`<Dataset>_classification.parquet`, `all.parquet`, `all_classification.parquet`, `feature_stats.csv`."
            ),
            mo.md("#### Phân Bổ Theo Category"),
            mo.ui.table(_cat_summary_df),
            mo.md("#### Thống Kê Chi Tiết Từng Feature (Yes + No)"),
            mo.ui.table(feature_stats_df.head(200)),
            mo.md("#### Xem Trước Mẫu Dữ Liệu Đã Chuẩn Hóa"),
            mo.ui.table(_preview_df),
        ]
    )
    return (feature_stats_df,)


@app.cell
def _(
    HfApi,
    REPO_DIR,
    auto_upload_hf,
    feature_stats_df,
    hf_private_input,
    hf_repo_input,
    hf_token_input,
    mo,
    normalized_results,
    push_hf_btn,
):
    _is_script = mo.app_meta().mode == "script"
    mo.stop(
        not _is_script and not bool(auto_upload_hf.value) and not push_hf_btn.value,
        mo.md("☁️ Kiểm tra bảng thống kê ở trên. Khi sẵn sàng, nhấn **☁️ Upload Lên Hugging Face** (đã tự đọc token/repo từ `.env`)."),
    )

    _token = hf_token_input.value.strip()
    _repo_id = hf_repo_input.value.strip()
    mo.stop(
        not _token or not _repo_id,
        mo.md("⚠️ Thiếu `HF_TOKEN` hoặc `HF_REPO_ID` (trong `.env` hoặc ô nhập ở trên)."),
    )

    _out_root = REPO_DIR / "outputs" / "extracted_features"
    _readme_lines = [
        "---",
        "license: apache-2.0",
        "task_categories:",
        "- image-classification",
        "- visual-question-answering",
        "---",
        "# SMART-Med Extracted Medical Features (Slake, VQA-RAD, PathQA)",
        "",
        f"Total canonical classes: **{len(feature_stats_df)}**",
        "",
        "## Folder Structure",
    ]
    for _sp in ("train", "test"):
        _sp_counts = ", ".join(
            f"{ds}: {len(normalized_results[ds][_sp])}"
            for ds in normalized_results
            if _sp in normalized_results[ds]
        )
        if _sp_counts:
            _readme_lines.append(
                f"- `{_sp}/` (`Slake.*`, `VQA-RAD.*`, `PathQA.*`, `all.parquet`, `all_classification.parquet`, `feature_stats.csv`) — {_sp_counts}"
            )

    (_out_root / "README.md").write_text("\n".join(_readme_lines), encoding="utf-8")

    _api = HfApi(token=_token)
    with mo.status.spinner(title=f"Đang overwrite & upload lên Hugging Face Hub: {_repo_id}..."):
        _api.create_repo(
            repo_id=_repo_id,
            repo_type="dataset",
            private=bool(hf_private_input.value),
            exist_ok=True,
        )
        _commit_info = _api.upload_folder(
            folder_path=str(_out_root),
            repo_id=_repo_id,
            repo_type="dataset",
            delete_patterns="*",
            commit_message="Overwrite with full train/test normalized medical features & classification datasets",
        )

    mo.md(
        f"✅ Đã upload thành công lên Hugging Face Dataset: "
        f"[https://huggingface.co/datasets/{_repo_id}](https://huggingface.co/datasets/{_repo_id})\n\n"
        f"Commit: `{_commit_info.oid if hasattr(_commit_info, 'oid') else _commit_info}`"
    )
    return


if __name__ == "__main__":
    app.run()
