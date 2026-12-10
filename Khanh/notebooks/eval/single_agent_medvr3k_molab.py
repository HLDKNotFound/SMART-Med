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
    import zipfile
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import pandas as pd
    import torch
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download, snapshot_download
    from PIL import Image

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

    ALL_DATASETS = ["Slake", "VQA-RAD", "PathQA", "PMC-VQA"]

    return (
        ALL_DATASETS,
        Image,
        MultiModalAgent,
        Path,
        REPO_DIR,
        extract_answer,
        gc,
        hf_hub_download,
        json,
        load_dataset,
        mo,
        np,
        os,
        pd,
        re,
        snapshot_download,
        time,
        torch,
        zipfile,
    )


@app.cell
def _(ALL_DATASETS, mo, torch):
    _gpu_info = (
        f"CUDA: {torch.cuda.get_device_name(0)}"
        if torch.cuda.is_available()
        else "CPU (khuyến nghị bật GPU trên Molab để chạy Qwen3-VL)"
    )

    datasets_selected = mo.ui.multiselect(
        options=ALL_DATASETS,
        value=ALL_DATASETS,
        label="Chọn tập Test Benchmarks",
    )
    model_variant = mo.ui.dropdown(
        options=["4B-Instruct", "2B-Instruct", "8B-Instruct"],
        value="4B-Instruct",
        label="Backbone Qwen3-VL",
    )
    lora_path_input = mo.ui.text(
        value="",
        placeholder="Để trống nếu chạy zero-shot, hoặc nhập đường dẫn LoRA",
        label="LoRA Adapter Path (tuỳ chọn)",
    )
    answer_mode = mo.ui.dropdown(
        options=["MC", "Free-form", "ALL"],
        value="MC",
        label="Chế độ câu hỏi (MC = Yes/No & A/B/C/D chuẩn paper)",
    )
    sample_limit = mo.ui.number(
        start=0,
        stop=50000,
        value=0,
        step=1,
        label="Số mẫu mỗi repeat (--size, 0 = toàn bộ)",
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
        stop=512,
        value=64,
        step=1,
        label="Batch Size",
    )
    save_every = mo.ui.number(
        start=1,
        stop=500,
        value=128,
        step=1,
        label="Checkpoint Parquet mỗi N mẫu",
    )

    mo.vstack(
        [
            mo.md(
                f"### SMART-Med — Single-Agent Inference trên 4 Tập Test Benchmark (Auto-Run)\n"
                f"**Thiết bị:** `{_gpu_info}`"
            ),
            datasets_selected,
            mo.hstack(
                [model_variant, answer_mode, sample_limit, repeat_count, batch_size_input, save_every],
                justify="start",
                wrap=True,
            ),
            lora_path_input,
        ]
    )
    return (
        answer_mode,
        batch_size_input,
        datasets_selected,
        lora_path_input,
        model_variant,
        repeat_count,
        sample_limit,
        save_every,
    )


@app.cell
def _(
    REPO_DIR,
    answer_mode,
    datasets_selected,
    hf_hub_download,
    json,
    load_dataset,
    mo,
    pd,
    sample_limit,
    zipfile,
):
    mo.stop(not datasets_selected.value, mo.md("⚠️ Vui lòng chọn ít nhất 1 bộ dữ liệu."))

    _data_root = REPO_DIR / "dataset"
    _data_root.mkdir(parents=True, exist_ok=True)
    _limit = int(sample_limit.value)
    _ans_mode = answer_mode.value

    def _save_pil_image(img_obj, out_path):
        if not out_path.exists():
            out_path.parent.mkdir(parents=True, exist_ok=True)
            img_obj.convert("RGB").save(out_path, format="JPEG")
        return str(out_path)

    def _load_hf_pil_test(dataset_name: str, hf_repo: str):
        _ds = load_dataset(hf_repo, split="test")
        _img_dir = _data_root / dataset_name / "test_images"
        _rows = []
        for _idx, _item in enumerate(_ds):
            _ans = str(_item.get("answer", "")).strip()
            _ans_upper = _ans.upper()
            _is_yn = _ans_upper in ("YES", "NO")
            if _ans_mode == "MC" and not _is_yn:
                continue
            if _ans_mode == "Free-form" and _is_yn:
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
                    "answer_type": "YES/NO" if _is_yn else "Free-form",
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

    def _load_pmc_vqa_test():
        if _ans_mode == "Free-form":
            return []
        _pmc_dir = _data_root / "PMC-VQA"
        _pmc_dir.mkdir(parents=True, exist_ok=True)
        _csv_path = hf_hub_download(
            repo_id="RadGenome/PMC-VQA",
            filename="test_clean.csv",
            repo_type="dataset",
            local_dir=str(_pmc_dir),
        )
        _img_root = _pmc_dir / "images"
        if not _img_root.exists() or not any(_img_root.rglob("*.jpg")):
            for _zip_name in ("images.zip", "images_2.zip"):
                try:
                    _zp = hf_hub_download(
                        repo_id="RadGenome/PMC-VQA",
                        filename=_zip_name,
                        repo_type="dataset",
                        local_dir=str(_pmc_dir),
                    )
                    with zipfile.ZipFile(_zp, "r") as _zf:
                        _zf.extractall(_pmc_dir)
                except Exception:
                    pass

        _img_lookup = {p.name: str(p) for p in _pmc_dir.rglob("*.jpg")}
        _df = pd.read_csv(_csv_path)
        _rows = []
        for _idx, _r in _df.iterrows():
            _fig = str(_r.get("Figure_path", "")).strip()
            _img_path = _img_lookup.get(_fig)
            if not _img_path:
                continue
            _q_raw = str(_r.get("Question", "")).strip()
            _choices = "\n".join(
                str(_r.get(c, "")).strip()
                for c in ("Choice A", "Choice B", "Choice C", "Choice D")
                if pd.notna(_r.get(c))
            )
            _q = f"{_q_raw}\n{_choices}".strip()
            _label = str(_r.get("Answer_label", "")).strip().upper()
            _ans_text = str(_r.get("Answer", "")).strip()
            _rows.append(
                {
                    "index": int(_idx),
                    "dataset": "PMC-VQA",
                    "hf_source": "RadGenome/PMC-VQA (test_clean.csv)",
                    "split": "test",
                    "answer_type": "A/B/C/D",
                    "image_path": _img_path,
                    "question": _q,
                    "ground_truth_label": _label,
                    "ground_truth_raw": f"{_label}: {_ans_text}",
                    "extra_metadata_json": json.dumps(
                        {"figure_path": _fig, "answer_text": _ans_text},
                        ensure_ascii=False,
                    ),
                }
            )
            if _limit > 0 and len(_rows) >= _limit:
                break
        return _rows

    _loaders = {
        "Slake": lambda: _load_hf_pil_test("Slake", "mdwiratathya/SLAKE-vqa-english"),
        "VQA-RAD": lambda: _load_hf_pil_test("VQA-RAD", "flaviagiammarino/vqa-rad"),
        "PathQA": lambda: _load_hf_pil_test("PathQA", "flaviagiammarino/path-vqa"),
        "PMC-VQA": _load_pmc_vqa_test,
    }

    dataset_samples = {}
    _summary_lines = []
    for _ds_name in datasets_selected.value:
        _loaded = _loaders[_ds_name]()
        dataset_samples[_ds_name] = _loaded
        _summary_lines.append(f"- **{_ds_name}**: {len(_loaded)} mẫu test")

    mo.md("### Đã chuẩn bị dữ liệu Test\n" + "\n".join(_summary_lines))
    return (dataset_samples,)


@app.cell
def _(
    MultiModalAgent,
    REPO_DIR,
    lora_path_input,
    mo,
    model_variant,
    snapshot_download,
):
    loaded_model_name = f"Qwen/Qwen3-VL-{model_variant.value}"
    loaded_lora_path = lora_path_input.value.strip() or None
    _model_dir = REPO_DIR / "models" / f"Qwen3-VL-{model_variant.value}"

    if not (_model_dir / "config.json").exists():
        with mo.status.spinner(
            title=f"Đang tải {loaded_model_name} từ Hugging Face Hub...",
            subtitle="Tải về local cache để tránh nghẽn băng thông ModelScope",
        ):
            snapshot_download(
                repo_id=loaded_model_name,
                local_dir=str(_model_dir),
            )

    with mo.status.spinner(title=f"Đang nạp {loaded_model_name} vào GPU/RAM..."):
        agent = MultiModalAgent(str(_model_dir), lora=loaded_lora_path)

    mo.md(
        f"✅ Đã nạp model **{loaded_model_name}**"
        + (f" + LoRA `{loaded_lora_path}`" if loaded_lora_path else " (zero-shot)")
    )
    return agent, loaded_lora_path, loaded_model_name


@app.cell
def _(
    Image,
    REPO_DIR,
    agent,
    answer_mode,
    batch_size_input,
    dataset_samples,
    extract_answer,
    gc,
    loaded_lora_path,
    loaded_model_name,
    mo,
    model_variant,
    np,
    pd,
    re,
    repeat_count,
    save_every,
    time,
    torch,
):
    _repeats = max(1, int(repeat_count.value))
    _total_items = sum(len(v) for v in dataset_samples.values()) * _repeats
    mo.stop(_total_items == 0, mo.md("⚠️ Không có mẫu test hợp lệ nào để inference."))

    _out_dir = REPO_DIR / "log"
    _out_dir.mkdir(parents=True, exist_ok=True)
    _step = max(1, int(save_every.value))
    _batch_size = max(1, int(batch_size_input.value))

    agent.agent.eval()
    if hasattr(agent.processor, "tokenizer"):
        agent.processor.tokenizer.padding_side = "left"
        if agent.processor.tokenizer.pad_token_id is None:
            agent.processor.tokenizer.pad_token_id = agent.processor.tokenizer.eos_token_id
    if hasattr(agent.processor, "image_processor") and hasattr(
        agent.processor.image_processor, "max_pixels"
    ):
        _cur_max = getattr(agent.processor.image_processor, "max_pixels", None)
        if not _cur_max or _cur_max > 1024 * 1024:
            agent.processor.image_processor.max_pixels = 1024 * 1024

    def _extract_think(text: str) -> str:
        if not text:
            return ""
        _m = re.search(r"<think>(.*?)(?:</think>|<answer>|$)", text, re.DOTALL | re.IGNORECASE)
        if _m:
            return _m.group(1).strip()
        _m_reason = re.search(r"<reason>(.*?)</reason>", text, re.DOTALL | re.IGNORECASE)
        if _m_reason:
            return _m_reason.group(1).strip()
        return ""

    def _try_run_once(batch_items, prompts, max_image_side=None):
        _device = next(agent.agent.parameters()).device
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
                            "content": [{"type": "text", "text": agent.system_prompt}],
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

            _inputs = agent.processor.apply_chat_template(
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
                _generated_ids = agent.agent.generate(**_inputs, max_new_tokens=512)
            _trimmed = [
                _out[len(_inp) :]
                for _inp, _out in zip(_inputs["input_ids"], _generated_ids)
            ]
            return agent.processor.batch_decode(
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

    output_parquet_map = {}
    summary_rows = []
    preview_dfs = {}

    with mo.status.progress_bar(
        total=_total_items,
        title=f"Đang chạy Single-Agent Inference (batch_size={_batch_size})",
        subtitle="Bắt đầu...",
        completion_title="Hoàn tất Single-Agent Inference",
        show_eta=True,
        show_rate=True,
    ) as _bar:
        for _ds_name, _samples in dataset_samples.items():
            if not _samples:
                continue
            _slug = _ds_name.lower().replace("-", "_")
            _parquet_path = (
                _out_dir / f"single_agent_{model_variant.value.lower()}_{_slug}_test.parquet"
            )
            _rows = []
            _repeat_accs = []
            _t0 = time.time()
            _last_saved = 0

            for _r in range(_repeats):
                _r_mc_acc = []
                for _start in range(0, len(_samples), _batch_size):
                    _chunk = _samples[_start : _start + _batch_size]
                    _prompts = [
                        _s["question"]
                        + "Answer in the format: <think>Your reason<answer>Your answer</answer>."
                        for _s in _chunk
                    ]
                    _batch_t0 = time.time()
                    _responses = _run_batch(_chunk, _prompts)
                    _batch_elapsed = time.time() - _batch_t0
                    _per_sample_sec = round(_batch_elapsed / max(1, len(_chunk)), 3)

                    for _offset, (_s, _prompt, _response) in enumerate(
                        zip(_chunk, _prompts, _responses), start=1
                    ):
                        _i = _start + _offset
                        _think = _extract_think(_response)
                        _pred = extract_answer(_response, _s["answer_type"])
                        _gt_label = _s["ground_truth_label"]
                        _is_mc = _s["answer_type"] in ("YES/NO", "A/B/C/D")
                        _correct = int(_pred == _gt_label) if (_is_mc and _gt_label) else None
                        if _correct is not None:
                            _r_mc_acc.append(_correct)

                        _rows.append(
                            {
                                "repeat": _r,
                                "sample_id": _i,
                                "index": _s["index"],
                                "dataset": _s["dataset"],
                                "hf_source": _s["hf_source"],
                                "split": _s["split"],
                                "answer_type": _s["answer_type"],
                                "image_path": _s["image_path"],
                                "model_name": loaded_model_name,
                                "lora_path": loaded_lora_path or "",
                                "question": _s["question"],
                                "prompt_sent": _prompt,
                                "ground_truth_label": _gt_label,
                                "ground_truth_raw": _s["ground_truth_raw"],
                                "llm_prediction": _pred,
                                "llm_think": _think,
                                "llm_raw_output": _response,
                                "correct": _correct,
                                "inference_time_sec": _per_sample_sec,
                                "extra_metadata_json": _s["extra_metadata_json"],
                            }
                        )

                    if len(_rows) - _last_saved >= _step:
                        pd.DataFrame(_rows).to_parquet(_parquet_path, index=False, engine="pyarrow")
                        _last_saved = len(_rows)

                    _mc_vals = [r["correct"] for r in _rows if r["correct"] is not None]
                    _running_acc_str = (
                        f"mc_acc={(sum(_mc_vals) / len(_mc_vals)) * 100.0:.1f}%"
                        if _mc_vals
                        else "free-form"
                    )
                    _bar.update(
                        increment=len(_chunk),
                        subtitle=(
                            f"{_ds_name} r{_r + 1}/{_repeats} "
                            f"[{_start + len(_chunk)}/{len(_samples)}] | "
                            f"{_running_acc_str} | {_per_sample_sec:.2f}s/mẫu"
                        ),
                    )

                if _r_mc_acc:
                    _repeat_accs.append(sum(_r_mc_acc) / len(_r_mc_acc))

            _df = pd.DataFrame(_rows)
            _df.to_parquet(_parquet_path, index=False, engine="pyarrow")
            _elapsed = round(time.time() - _t0, 1)
            _acc_mean = float(np.mean(_repeat_accs)) if _repeat_accs else None
            _acc_std = float(np.std(_repeat_accs)) if _repeat_accs else None
            _mc_count = int(_df["correct"].notna().sum()) if len(_df) else 0

            output_parquet_map[_ds_name] = _parquet_path
            preview_dfs[_ds_name] = _df.head(20)
            summary_rows.append(
                {
                    "dataset": _ds_name,
                    "answer_mode": answer_mode.value,
                    "samples_per_repeat": len(_samples),
                    "repeats": _repeats,
                    "mc_evaluated_rows": _mc_count,
                    "accuracy_mean": round(_acc_mean, 4) if _acc_mean is not None else None,
                    "accuracy_std": round(_acc_std, 4) if _acc_std is not None else None,
                    "accuracy_pct": (
                        f"{_acc_mean * 100:.2f}% ± {_acc_std * 100:.2f}%"
                        if _acc_mean is not None
                        else "N/A (Free-form)"
                    ),
                    "time_sec": _elapsed,
                    "parquet_file": str(_parquet_path),
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    mo.vstack(
        [
            mo.md("### Tổng hợp kết quả trên các tập Test"),
            mo.ui.table(summary_df),
        ]
    )
    return output_parquet_map, preview_dfs, summary_df


@app.cell
def _(mo, output_parquet_map):
    mo.stop(not output_parquet_map, mo.md("Chưa có file Parquet nào để tải xuống."))
    _buttons = [
        mo.download(
            data=_path.read_bytes(),
            filename=_path.name,
            mimetype="application/octet-stream",
            label=f"⬇️ Tải Parquet {_ds} ({_path.name})",
        )
        for _ds, _path in output_parquet_map.items()
        if _path.exists()
    ]
    mo.vstack(
        [
            mo.md("### Tải xuống 4 file Parquet độc lập"),
            mo.hstack(_buttons, wrap=True),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
