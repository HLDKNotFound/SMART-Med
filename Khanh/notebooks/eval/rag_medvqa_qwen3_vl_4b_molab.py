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
#     "sentencepiece",
#     "protobuf",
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
    import subprocess
    import sys
    import time
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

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

    from my_utils import MultiModalAgent, extract_answer

    RAG_DATASETS = ["Slake", "VQA-RAD", "PathQA"]
    HF_DATASET_REPOS = {
        "Slake": "mdwiratathya/SLAKE-vqa-english",
        "VQA-RAD": "flaviagiammarino/vqa-rad",
        "PathQA": "flaviagiammarino/path-vqa",
    }
    DEFAULT_VLM_ID = "Qwen/Qwen3-VL-4B-Instruct"

    return (
        AutoImageProcessor,
        AutoModel,
        AutoTokenizer,
        DEFAULT_VLM_ID,
        F,
        HF_DATASET_REPOS,
        Image,
        MultiModalAgent,
        Path,
        RAG_DATASETS,
        REPO_DIR,
        extract_answer,
        gc,
        json,
        load_dataset,
        mo,
        np,
        pd,
        time,
        torch,
    )


@app.cell
def _(DEFAULT_VLM_ID, RAG_DATASETS, mo, torch):
    _gpu_info = (
        f"CUDA: {torch.cuda.get_device_name(0)} "
        f"({torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB)"
        if torch.cuda.is_available()
        else "CPU (khuyến nghị bật GPU RTX PRO 6000 Blackwell 96GB trên Molab)"
    )

    datasets_selected = mo.ui.multiselect(
        options=RAG_DATASETS,
        value=RAG_DATASETS,
        label="Chọn bộ dữ liệu MedVQA (Train làm RAG KB, Test để suy luận)",
    )
    question_scope = mo.ui.dropdown(
        options=["ALL", "Open-Ended (Free-form)", "Closed (YES/NO)"],
        value="ALL",
        label="Phạm vi câu hỏi Test",
    )
    kb_scope = mo.ui.dropdown(
        options=["Per-Dataset Train", "Combined Train (All 3 Datasets)"],
        value="Per-Dataset Train",
        label="Phạm vi Knowledge Base (RAG Index)",
    )
    vision_encoder_id = mo.ui.dropdown(
        options=[
            "google/siglip-base-patch16-384",
            "openai/clip-vit-large-patch14-336",
            "openai/clip-vit-base-patch32",
        ],
        value="google/siglip-base-patch16-384",
        label="Image-to-Image Encoder",
    )
    text_encoder_id = mo.ui.dropdown(
        options=[
            "BAAI/bge-base-en-v1.5",
            "BAAI/bge-large-en-v1.5",
            "sentence-transformers/all-MiniLM-L6-v2",
        ],
        value="BAAI/bge-base-en-v1.5",
        label="Text-to-Text Encoder",
    )
    top_k_img = mo.ui.number(
        start=1,
        stop=5,
        value=2,
        step=1,
        label="Top-K Image-to-Image",
    )
    top_k_txt = mo.ui.number(
        start=1,
        stop=10,
        value=3,
        step=1,
        label="Top-K Text-to-Text",
    )
    vlm_model_id = mo.ui.text(
        value=DEFAULT_VLM_ID,
        label="VLM Model Checkpoint",
    )
    sample_limit = mo.ui.number(
        start=0,
        stop=50000,
        value=0,
        step=1,
        label="Giới hạn mẫu Test mỗi tập (0 = toàn bộ tập test)",
    )
    vlm_batch_size = mo.ui.number(
        start=1,
        stop=128,
        value=16,
        step=1,
        label="VLM Batch Size (multi-image RAG)",
    )
    save_every = mo.ui.number(
        start=16,
        stop=1000,
        value=128,
        step=16,
        label="Checkpoint Parquet mỗi N mẫu",
    )

    mo.vstack(
        [
            mo.md(
                f"### Multimodal RAG (Image-to-Image + Text-to-Text) + Qwen3-VL-4B-Instruct\n"
                f"**Thiết bị:** `{_gpu_info}`"
            ),
            datasets_selected,
            mo.hstack([question_scope, kb_scope], justify="start", wrap=True),
            mo.hstack([vision_encoder_id, text_encoder_id, top_k_img, top_k_txt], justify="start", wrap=True),
            mo.hstack([vlm_model_id, sample_limit, vlm_batch_size, save_every], justify="start", wrap=True),
        ]
    )
    return (
        datasets_selected,
        kb_scope,
        question_scope,
        save_every,
        sample_limit,
        text_encoder_id,
        top_k_img,
        top_k_txt,
        vision_encoder_id,
        vlm_batch_size,
        vlm_model_id,
    )


@app.cell
def _(
    HF_DATASET_REPOS,
    Image,
    REPO_DIR,
    datasets_selected,
    json,
    load_dataset,
    mo,
    question_scope,
    sample_limit,
):
    mo.stop(not datasets_selected.value, mo.md("⚠️ Vui lòng chọn ít nhất 1 bộ dữ liệu."))

    _data_root = REPO_DIR / "dataset"
    _data_root.mkdir(parents=True, exist_ok=True)
    _limit = int(sample_limit.value)
    _q_scope = question_scope.value

    def _save_pil_image(img_obj, out_path):
        if not out_path.exists():
            out_path.parent.mkdir(parents=True, exist_ok=True)
            img_obj.convert("RGB").save(out_path, format="JPEG", quality=95)
        return str(out_path)

    def _match_scope(ans_upper: str, scope: str) -> bool:
        if scope == "ALL":
            return True
        if scope == "Closed (YES/NO)":
            return ans_upper in ("YES", "NO")
        return ans_upper not in ("YES", "NO")

    def _try_load_local_split(ds_name: str, split: str):
        _jsonl_path = _data_root / ds_name / f"{split}.jsonl"
        if not _jsonl_path.exists():
            return None
        _rows = []
        with open(_jsonl_path, "r", encoding="utf-8") as _f:
            for _idx, _line in enumerate(_f):
                _item = json.loads(_line)
                if ds_name == "PathQA":
                    _q = str(_item.get("sent", "")).strip()
                    _ans = str(next(iter(_item.get("label", {}).keys()), "")).strip()
                    _img_path = _data_root / "PathQA" / "raw_data" / "images" / split / f"{_item['img_id']}.jpg"
                elif ds_name == "VQA-RAD":
                    _q = str(_item.get("question", "")).strip()
                    _ans = str(_item.get("answer", "")).strip()
                    _img_path = _data_root / "VQA-RAD" / "images" / _item["image_name"]
                elif ds_name == "Slake":
                    _q = str(_item.get("question", "")).strip()
                    _ans = str(_item.get("answer", "")).strip()
                    _img_path = _data_root / "Slake" / "raw_data" / "imgs" / _item["img_name"]
                else:
                    continue
                if not _q or not _ans or not _img_path.exists():
                    continue
                _ans_upper = _ans.upper()
                if split == "test" and not _match_scope(_ans_upper, _q_scope):
                    continue
                _atype = "YES/NO" if _ans_upper in ("YES", "NO") else "Free-form"
                _rows.append(
                    {
                        "index": _idx,
                        "dataset": ds_name,
                        "split": split,
                        "answer_type": _atype,
                        "image_path": str(_img_path),
                        "question": _q,
                        "answer_raw": _ans,
                        "answer_upper": _ans_upper,
                    }
                )
                if split == "test" and _limit > 0 and len(_rows) >= _limit:
                    break
        return _rows if _rows else None

    def _load_hf_split(ds_name: str, split: str):
        _hf_repo = HF_DATASET_REPOS[ds_name]
        _ds = load_dataset(_hf_repo, split=split)
        _img_dir = _data_root / ds_name / f"rag_{split}_images"
        _rows = []
        for _idx, _item in enumerate(_ds):
            _q = str(_item.get("question", "")).strip()
            _ans = str(_item.get("answer", "")).strip()
            _img_obj = _item.get("image")
            if not _q or not _ans or _img_obj is None:
                continue
            _ans_upper = _ans.upper()
            if split == "test" and not _match_scope(_ans_upper, _q_scope):
                continue
            _img_path = _save_pil_image(_img_obj, _img_dir / f"{split}_{_idx:05d}.jpg")
            _atype = "YES/NO" if _ans_upper in ("YES", "NO") else "Free-form"
            _rows.append(
                {
                    "index": _idx,
                    "dataset": ds_name,
                    "split": split,
                    "answer_type": _atype,
                    "image_path": _img_path,
                    "question": _q,
                    "answer_raw": _ans,
                    "answer_upper": _ans_upper,
                }
            )
            if split == "test" and _limit > 0 and len(_rows) >= _limit:
                break
        return _rows

    train_kb_by_ds = {}
    test_queries_by_ds = {}
    _status_lines = []

    with mo.status.spinner(title="Đang tải dữ liệu Train (RAG KB) & Test (Slake, VQA-RAD, PathQA)..."):
        for _ds_name in datasets_selected.value:
            _tr = _try_load_local_split(_ds_name, "train")
            if _tr is None:
                _tr = _load_hf_split(_ds_name, "train")
            _te = _try_load_local_split(_ds_name, "test")
            if _te is None:
                _te = _load_hf_split(_ds_name, "test")
            train_kb_by_ds[_ds_name] = _tr
            test_queries_by_ds[_ds_name] = _te
            _n_unique_imgs = len({r["image_path"] for r in _tr})
            _status_lines.append(
                f"- **{_ds_name}**: Train KB = `{len(_tr)}` QA (`{_n_unique_imgs}` ảnh duy nhất) | Test = `{len(_te)}` mẫu"
            )

    mo.md("### Dữ liệu đã sẵn sàng\n" + "\n".join(_status_lines))
    return test_queries_by_ds, train_kb_by_ds


@app.cell
def _(
    AutoImageProcessor,
    AutoModel,
    AutoTokenizer,
    F,
    Image,
    REPO_DIR,
    gc,
    kb_scope,
    mo,
    pd,
    test_queries_by_ds,
    text_encoder_id,
    top_k_img,
    top_k_txt,
    torch,
    train_kb_by_ds,
    vision_encoder_id,
):
    _k_img = int(top_k_img.value)
    _k_txt = int(top_k_txt.value)
    _vis_id = vision_encoder_id.value
    _txt_id = text_encoder_id.value
    _use_combined = kb_scope.value == "Combined Train (All 3 Datasets)"
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    _dtype = torch.bfloat16 if _device == "cuda" else torch.float32

    def _encode_images(img_paths: list[str], model, processor, batch_size: int = 128) -> torch.Tensor:
        _embs = []
        for _s in range(0, len(img_paths), batch_size):
            _batch_paths = img_paths[_s : _s + batch_size]
            _imgs = [Image.open(p).convert("RGB") for p in _batch_paths]
            try:
                _inputs = processor(images=_imgs, return_tensors="pt")
                _inputs = {k: v.to(_device) for k, v in _inputs.items()}
                with torch.inference_mode(), torch.autocast(device_type=_device, dtype=_dtype, enabled=(_device == "cuda")):
                    _feat = model.get_image_features(**_inputs)
                    if not isinstance(_feat, torch.Tensor):
                        _feat = _feat.pooler_output if hasattr(_feat, "pooler_output") else _feat[0]
                _feat = F.normalize(_feat.float(), p=2, dim=-1)
                _embs.append(_feat.cpu())
            finally:
                for _im in _imgs:
                    _im.close()
        return torch.cat(_embs, dim=0)

    def _encode_texts(texts: list[str], model, tokenizer, batch_size: int = 256) -> torch.Tensor:
        _embs = []
        _is_bge = "bge" in _txt_id.lower()
        for _s in range(0, len(texts), batch_size):
            _batch = texts[_s : _s + batch_size]
            _inputs = tokenizer(
                _batch,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(_device)
            with torch.inference_mode(), torch.autocast(device_type=_device, dtype=_dtype, enabled=(_device == "cuda")):
                _out = model(**_inputs)
                if _is_bge:
                    _feat = _out.last_hidden_state[:, 0]
                else:
                    _mask = _inputs["attention_mask"].unsqueeze(-1).expand(_out.last_hidden_state.size()).float()
                    _feat = torch.sum(_out.last_hidden_state * _mask, 1) / torch.clamp(_mask.sum(1), min=1e-9)
            _feat = F.normalize(_feat.float(), p=2, dim=-1)
            _embs.append(_feat.cpu())
        return torch.cat(_embs, dim=0)

    # 1) Chuẩn bị tập KB theo cấu hình (Per-dataset hoặc Combined)
    _kb_groups = {}
    if _use_combined:
        _all_tr = [r for _rows in train_kb_by_ds.values() for r in _rows]
        for _ds_name in test_queries_by_ds:
            _kb_groups[_ds_name] = _all_tr
    else:
        for _ds_name in test_queries_by_ds:
            _kb_groups[_ds_name] = train_kb_by_ds[_ds_name]

    # 2) Image-to-Image Encoding
    with mo.status.spinner(title=f"Stage 1a: Image-to-Image Embedding ({_vis_id})..."):
        _vis_proc = AutoImageProcessor.from_pretrained(_vis_id)
        _vis_model = AutoModel.from_pretrained(_vis_id, torch_dtype=_dtype).to(_device).eval()

        _all_unique_imgs = sorted(
            {
                r["image_path"]
                for _rows in list(train_kb_by_ds.values()) + list(test_queries_by_ds.values())
                for r in _rows
            }
        )
        _img_emb_matrix = _encode_images(_all_unique_imgs, _vis_model, _vis_proc, batch_size=128)
        _img_path_to_idx = {p: i for i, p in enumerate(_all_unique_imgs)}

        del _vis_model, _vis_proc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 3) Text-to-Text Encoding
    with mo.status.spinner(title=f"Stage 1b: Text-to-Text Embedding ({_txt_id})..."):
        _txt_tok = AutoTokenizer.from_pretrained(_txt_id)
        _txt_model = AutoModel.from_pretrained(_txt_id, torch_dtype=_dtype).to(_device).eval()

        _all_unique_qs = sorted(
            {
                r["question"]
                for _rows in list(train_kb_by_ds.values()) + list(test_queries_by_ds.values())
                for r in _rows
            }
        )
        _txt_emb_matrix = _encode_texts(_all_unique_qs, _txt_model, _txt_tok, batch_size=256)
        _q_to_idx = {q: i for i, q in enumerate(_all_unique_qs)}

        del _txt_model, _txt_tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 4) Retrieval (Image-to-Image trên unique train images + Text-to-Text trên train QA)
    rag_queries_by_ds = {}
    _rag_summary = []

    with mo.status.spinner(title="Stage 1c: Đang truy xuất Image-to-Image & Text-to-Text RAG..."):
        _img_emb_dev = _img_emb_matrix.to(_device)
        _txt_emb_dev = _txt_emb_matrix.to(_device)

        for _ds_name, _te_rows in test_queries_by_ds.items():
            if not _te_rows:
                continue
            _kb_rows = _kb_groups[_ds_name]

            # Nhóm KB theo unique image_path để Image-to-Image trả về top-K ảnh khác nhau
            _kb_img_to_rows = {}
            for _r in _kb_rows:
                _kb_img_to_rows.setdefault(_r["image_path"], []).append(_r)
            _kb_unique_imgs = list(_kb_img_to_rows.keys())
            _kb_img_embs = _img_emb_dev[[_img_path_to_idx[p] for p in _kb_unique_imgs]]

            # Index Text-to-Text trên toàn bộ QA trong KB
            _kb_txt_embs = _txt_emb_dev[[_q_to_idx[r["question"]] for r in _kb_rows]]

            _te_img_embs = _img_emb_dev[[_img_path_to_idx[r["image_path"]] for r in _te_rows]]
            _te_txt_embs = _txt_emb_dev[[_q_to_idx[r["question"]] for r in _te_rows]]

            _img_sims = torch.matmul(_te_img_embs, _kb_img_embs.T)
            _txt_sims = torch.matmul(_te_txt_embs, _kb_txt_embs.T)

            _top_img_scores, _top_img_idx = torch.topk(_img_sims, k=min(_k_img, len(_kb_unique_imgs)), dim=-1)
            _top_txt_scores, _top_txt_idx = torch.topk(_txt_sims, k=min(_k_txt, len(_kb_rows)), dim=-1)

            _top_img_scores = _top_img_scores.cpu().tolist()
            _top_img_idx = _top_img_idx.cpu().tolist()
            _top_txt_scores = _top_txt_scores.cpu().tolist()
            _top_txt_idx = _top_txt_idx.cpu().tolist()

            _enriched_rows = []
            for _i, _te in enumerate(_te_rows):
                _te_q_emb = _te_txt_embs[_i]
                _img_cases = []
                for _j_idx, _sc in zip(_top_img_idx[_i], _top_img_scores[_i]):
                    _ret_img_path = _kb_unique_imgs[_j_idx]
                    _cand_qas = _kb_img_to_rows[_ret_img_path]
                    # Nếu ảnh train có nhiều câu hỏi, chọn câu hỏi gần nhất với query test
                    if len(_cand_qas) > 1:
                        _cand_embs = _txt_emb_dev[[_q_to_idx[c["question"]] for c in _cand_qas]]
                        _best_c = int(torch.argmax(torch.matmul(_cand_embs, _te_q_emb)).item())
                        _chosen_qa = _cand_qas[_best_c]
                    else:
                        _chosen_qa = _cand_qas[0]
                    _img_cases.append(
                        {
                            "image_path": _ret_img_path,
                            "question": _chosen_qa["question"],
                            "answer": _chosen_qa["answer_raw"],
                            "dataset": _chosen_qa["dataset"],
                            "sim_score": round(float(_sc), 4),
                        }
                    )

                _txt_cases = []
                for _t_idx, _sc in zip(_top_txt_idx[_i], _top_txt_scores[_i]):
                    _ret_qa = _kb_rows[_t_idx]
                    _txt_cases.append(
                        {
                            "image_path": _ret_qa["image_path"],
                            "question": _ret_qa["question"],
                            "answer": _ret_qa["answer_raw"],
                            "dataset": _ret_qa["dataset"],
                            "sim_score": round(float(_sc), 4),
                        }
                    )

                _enriched_rows.append(
                    {
                        **_te,
                        "img_rag_cases": _img_cases,
                        "txt_rag_cases": _txt_cases,
                    }
                )

            rag_queries_by_ds[_ds_name] = _enriched_rows
            _avg_img_s = sum(r["img_rag_cases"][0]["sim_score"] for r in _enriched_rows) / len(_enriched_rows)
            _avg_txt_s = sum(r["txt_rag_cases"][0]["sim_score"] for r in _enriched_rows) / len(_enriched_rows)
            _rag_summary.append(
                {
                    "dataset": _ds_name,
                    "test_queries": len(_enriched_rows),
                    "kb_qa_pairs": len(_kb_rows),
                    "kb_unique_images": len(_kb_unique_imgs),
                    "avg_top1_img_sim": round(_avg_img_s, 4),
                    "avg_top1_txt_sim": round(_avg_txt_s, 4),
                }
            )

        del _img_emb_dev, _txt_emb_dev
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _rag_sum_df = pd.DataFrame(_rag_summary)
    mo.vstack(
        [
            mo.md(
                f"### Stage 1 Hoàn tất: RAG Retrieval (`top_k_img={_k_img}`, `top_k_txt={_k_txt}`)\n"
                f"- Image Encoder: `{_vis_id}` | Text Encoder: `{_txt_id}`"
            ),
            mo.ui.table(_rag_sum_df),
        ]
    )
    return (rag_queries_by_ds,)


@app.cell
def _(
    Image,
    MultiModalAgent,
    REPO_DIR,
    extract_answer,
    gc,
    json,
    mo,
    pd,
    rag_queries_by_ds,
    save_every,
    text_encoder_id,
    time,
    torch,
    vision_encoder_id,
    vlm_batch_size,
    vlm_model_id,
):
    mo.stop(not rag_queries_by_ds, mo.md("Chưa có dữ liệu RAG để suy luận."))

    _vlm_ckpt = vlm_model_id.value.strip() or "Qwen/Qwen3-VL-4B-Instruct"
    _batch_size = max(1, int(vlm_batch_size.value))
    _step = max(1, int(save_every.value))
    _total_items = sum(len(v) for v in rag_queries_by_ds.values())

    with mo.status.spinner(title=f"Stage 2: Đang tải {_vlm_ckpt}..."):
        _vlm = MultiModalAgent(ckpt=_vlm_ckpt)
        _vlm.agent.eval()
        if hasattr(_vlm.processor, "tokenizer"):
            _vlm.processor.tokenizer.padding_side = "left"
            if _vlm.processor.tokenizer.pad_token_id is None:
                _vlm.processor.tokenizer.pad_token_id = _vlm.processor.tokenizer.eos_token_id
        if hasattr(_vlm.processor, "image_processor") and hasattr(
            _vlm.processor.image_processor, "max_pixels"
        ):
            _vlm.processor.image_processor.max_pixels = 512 * 512

    _system_prompt = (
        "You are a professional medical VQA expert. "
        "You are given retrieved similar medical VQA cases (both image-to-image and text-to-text) "
        "as reference, followed by a target medical image and query. "
        "Use the retrieved cases to guide terminology and format, but base your final answer strictly on the target image."
    )

    def _build_user_content(sample, max_ret_side=448, max_target_side=768):
        _opened = []
        _content = [
            {
                "type": "text",
                "text": "## Retrieved Image-to-Image Reference Cases (Similar Medical Images)\n",
            }
        ]
        for _k, _ex in enumerate(sample["img_rag_cases"], start=1):
            _ret_im = Image.open(_ex["image_path"]).convert("RGB")
            if max(_ret_im.size) > max_ret_side:
                _ret_im.thumbnail((max_ret_side, max_ret_side), Image.Resampling.LANCZOS)
            _opened.append(_ret_im)
            _content.append(
                {
                    "type": "text",
                    "text": f"[Image Case {_k} | similarity={_ex['sim_score']:.3f}]\nReference Image {_k}:",
                }
            )
            _content.append({"type": "image", "image": _ret_im})
            _content.append(
                {
                    "type": "text",
                    "text": f"\nReference Query: {_ex['question']}\nReference Answer: {_ex['answer']}\n\n",
                }
            )

        _content.append(
            {
                "type": "text",
                "text": "## Retrieved Text-to-Text Reference Cases (Similar Medical Questions)\n",
            }
        )
        for _j, _tx in enumerate(sample["txt_rag_cases"], start=1):
            _content.append(
                {
                    "type": "text",
                    "text": (
                        f"[Text Case {_j} | similarity={_tx['sim_score']:.3f}]\n"
                        f"Reference Query: {_tx['question']}\n"
                        f"Reference Answer: {_tx['answer']}\n\n"
                    ),
                }
            )

        _target_im = Image.open(sample["image_path"]).convert("RGB")
        if max(_target_im.size) > max_target_side:
            _target_im.thumbnail((max_target_side, max_target_side), Image.Resampling.LANCZOS)
        _opened.append(_target_im)

        _ans_hint = "YES or NO" if sample["answer_type"] == "YES/NO" else "concise medical answer"
        _content.append({"type": "text", "text": "## Target Medical Image & Query\nTarget Image:"})
        _content.append({"type": "image", "image": _target_im})
        _content.append(
            {
                "type": "text",
                "text": (
                    f"\nTarget Query: {sample['question']}\n"
                    f"Answer Type: {sample['answer_type']} ({_ans_hint})\n\n"
                    f"Analyze the target image carefully and respond strictly in this format:\n"
                    f"<reason>[Brief visual reasoning grounded on Target Image]</reason>"
                    f"<answer>[Final {_ans_hint}]</answer>"
                ),
            }
        )
        return _content, _opened

    def _try_run_once(batch_items, max_ret_side=448, max_target_side=768):
        _device = next(_vlm.agent.parameters()).device
        _all_opened = []
        _inputs = None
        _generated_ids = None
        _trimmed = None
        try:
            _messages_batch = []
            for _item in batch_items:
                _u_content, _opened = _build_user_content(
                    _item, max_ret_side=max_ret_side, max_target_side=max_target_side
                )
                _all_opened.extend(_opened)
                _messages_batch.append(
                    [
                        {"role": "system", "content": [{"type": "text", "text": _system_prompt}]},
                        {"role": "user", "content": _u_content},
                    ]
                )
            _inputs = _vlm.processor.apply_chat_template(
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
                _generated_ids = _vlm.agent.generate(**_inputs, max_new_tokens=256)
            _trimmed = [
                _out[len(_inp) :]
                for _inp, _out in zip(_inputs["input_ids"], _generated_ids)
            ]
            return _vlm.processor.batch_decode(
                _trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
        except torch.cuda.OutOfMemoryError:
            return None
        finally:
            del _inputs, _generated_ids, _trimmed
            for _im in _all_opened:
                _im.close()

    def _run_batch(batch_items):
        _pending = [(batch_items, 448, 768)]
        _outputs = []
        while _pending:
            _items, _ret_side, _tgt_side = _pending.pop(0)
            _res = _try_run_once(_items, max_ret_side=_ret_side, max_target_side=_tgt_side)
            if _res is not None:
                _outputs.extend(_res)
                continue
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if len(_items) > 1:
                _mid = len(_items) // 2
                _pending.insert(0, (_items[_mid:], _ret_side, _tgt_side))
                _pending.insert(0, (_items[:_mid], _ret_side, _tgt_side))
            elif _tgt_side > 512:
                _pending.insert(0, (_items, 336, 512))
            else:
                raise torch.cuda.OutOfMemoryError(
                    "CUDA OOM even at batch_size=1 with reduced image resolution"
                )
        return _outputs

    _out_dir = REPO_DIR / "log"
    _out_dir.mkdir(parents=True, exist_ok=True)
    parquet_map = {}
    all_result_rows = []
    summary_rows = []
    preview_dfs = {}

    with mo.status.progress_bar(
        total=_total_items,
        title=f"Stage 2: Qwen3-VL-4B-Instruct RAG Inference (batch_size={_batch_size})",
        subtitle="Bắt đầu...",
        completion_title="Hoàn tất suy luận RAG",
        show_eta=True,
        show_rate=True,
    ) as _bar:
        for _ds_name, _samples in rag_queries_by_ds.items():
            if not _samples:
                continue
            _slug = _ds_name.lower().replace("-", "_")
            _pq_path = _out_dir / f"rag_qwen3_vl_4b_{_slug}_test.parquet"
            _rows = []
            _last_saved = 0

            for _start in range(0, len(_samples), _batch_size):
                _chunk = _samples[_start : _start + _batch_size]
                _t0 = time.time()
                _responses = _run_batch(_chunk)
                _per_sec = round((time.time() - _t0) / max(1, len(_chunk)), 3)

                for _s, _raw in zip(_chunk, _responses):
                    _pred = extract_answer(_raw, _s["answer_type"])
                    _gt = _s["answer_upper"]
                    _em = int(_pred == _gt)
                    _rows.append(
                        {
                            "dataset": _ds_name,
                            "index": _s["index"],
                            "split": _s["split"],
                            "answer_type": _s["answer_type"],
                            "image_path": _s["image_path"],
                            "question": _s["question"],
                            "ground_truth": _gt,
                            "ground_truth_raw": _s["answer_raw"],
                            "predicted_answer": _pred,
                            "raw_response": _raw,
                            "exact_match": _em,
                            "img_rag_cases_json": json.dumps(_s["img_rag_cases"], ensure_ascii=False),
                            "txt_rag_cases_json": json.dumps(_s["txt_rag_cases"], ensure_ascii=False),
                            "vision_encoder": vision_encoder_id.value,
                            "text_encoder": text_encoder_id.value,
                            "vlm_model": _vlm_ckpt,
                            "latency_sec": _per_sec,
                        }
                    )

                _bar.update(
                    increment=len(_chunk),
                    subtitle=f"{_ds_name}: {min(_start + len(_chunk), len(_samples))}/{len(_samples)}",
                )
                if len(_rows) - _last_saved >= _step:
                    pd.DataFrame(_rows).to_parquet(_pq_path, index=False, engine="pyarrow")
                    _last_saved = len(_rows)

            _df_ds = pd.DataFrame(_rows)
            _df_ds.to_parquet(_pq_path, index=False, engine="pyarrow")
            parquet_map[_ds_name] = _pq_path
            all_result_rows.extend(_rows)
            preview_dfs[_ds_name] = _df_ds[
                ["index", "answer_type", "question", "ground_truth", "predicted_answer", "exact_match"]
            ].head(20)

            _closed_df = _df_ds[_df_ds["answer_type"] == "YES/NO"]
            _open_df = _df_ds[_df_ds["answer_type"] != "YES/NO"]
            summary_rows.append(
                {
                    "dataset": _ds_name,
                    "total_test": len(_df_ds),
                    "overall_em_pct": f"{_df_ds['exact_match'].mean() * 100:.2f}%",
                    "closed_yesno_em_pct": (
                        f"{_closed_df['exact_match'].mean() * 100:.2f}% (n={len(_closed_df)})"
                        if len(_closed_df) > 0
                        else "N/A"
                    ),
                    "open_ended_em_pct": (
                        f"{_open_df['exact_match'].mean() * 100:.2f}% (n={len(_open_df)})"
                        if len(_open_df) > 0
                        else "N/A"
                    ),
                    "avg_latency_sec": round(float(_df_ds["latency_sec"].mean()), 3),
                    "parquet_file": _pq_path.name,
                }
            )

    if all_result_rows:
        _all_pq_path = _out_dir / "rag_qwen3_vl_4b_all_test.parquet"
        pd.DataFrame(all_result_rows).to_parquet(_all_pq_path, index=False, engine="pyarrow")
        parquet_map["ALL (Combined)"] = _all_pq_path

    del _vlm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    summary_df = pd.DataFrame(summary_rows)
    mo.vstack(
        [
            mo.md("### Stage 2 Hoàn tất: Kết quả Qwen3-VL-4B-Instruct + Multimodal RAG"),
            mo.ui.table(summary_df),
        ]
    )
    return parquet_map, preview_dfs, summary_df


@app.cell
def _(mo, parquet_map):
    mo.stop(not parquet_map, mo.md("Chưa có file Parquet nào để tải xuống."))
    _buttons = [
        mo.download(
            data=_path.read_bytes(),
            filename=_path.name,
            mimetype="application/octet-stream",
            label=f"⬇️ Tải Parquet: {_label} ({_path.name})",
        )
        for _label, _path in parquet_map.items()
        if _path.exists()
    ]
    mo.vstack(
        [
            mo.md("### Tải câu trả lời (Parquet)"),
            mo.hstack(_buttons, wrap=True),
        ]
    )
    return


@app.cell
def _(mo, preview_dfs):
    mo.stop(not preview_dfs, mo.md("Chưa có dữ liệu xem trước."))
    _tabs = {ds: mo.ui.table(df) for ds, df in preview_dfs.items()}
    mo.vstack(
        [
            mo.md("### Xem trước 20 câu trả lời đầu tiên mỗi tập"),
            mo.ui.tabs(_tabs),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
