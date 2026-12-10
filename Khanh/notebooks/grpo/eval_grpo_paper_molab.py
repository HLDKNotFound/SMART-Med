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
#     "python-dotenv",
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
    from dotenv import dotenv_values
    from huggingface_hub import hf_hub_download, snapshot_download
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
        Path.cwd().parent.parent,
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

    from dataset import create_question, load_data
    from my_utils import MultiAgentAggregation, MultiModalAgent, extract_answer, extract_new_answer

    _env_candidates = [
        Path.cwd() / ".env",
        Path.cwd().parent / ".env",
        REPO_DIR / ".env",
        REPO_DIR.parent / ".env",
        Path("/marimo/.env"),
        Path("/workspace/.env"),
        Path("/content/.env"),
    ]
    _env_file = next((p for p in _env_candidates if p.exists()), None)
    _parsed_env = dotenv_values(_env_file) if _env_file else {}

    ENV_DEFAULTS = {
        "ENV_PATH": str(_env_file) if _env_file else "",
        "HF_TOKEN": str(_parsed_env.get("HF_TOKEN") or os.environ.get("HF_TOKEN") or ""),
        "HF_UN": str(_parsed_env.get("HF_UN") or os.environ.get("HF_UN") or ""),
    }

    BASE_MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
    JUDGE_BASE_MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
    MAX_SPECIALISTS = 3  # Paper Appendix A: maximum number of specialists = 3

    # Paper Benchmarks (display name -> local folder name in src/dataset.py)
    BENCHMARKS = [
        ("Slake", "Slake"),
        ("PathVQA", "PathQA"),
        ("VQA-RAD", "VQA-RAD"),
        ("PMC-VQA", "PMC-VQA"),
    ]

    # Exact baseline & target numbers from SMART-Med Paper (Tables 1, 2, 4)
    PAPER_REF = {
        ("Slake", "MC"): {
            "single_4b": (76.1, 1.4),
            "smart_med_pre_grpo": (76.7, 1.0),
            "moa_star": (85.6, 1.8),
            "mdagent_star": (86.7, 0.9),
            "smart_med_car": (85.5, 1.0),
            "smart_med_star": (87.0, 0.5),
        },
        ("PathVQA", "MC"): {
            "single_4b": (64.6, 2.1),
            "smart_med_pre_grpo": (68.6, 1.3),
            "moa_star": (70.0, 1.4),
            "mdagent_star": (75.3, 1.7),
            "smart_med_car": (75.0, 0.9),
            "smart_med_star": (77.0, 1.1),
        },
        ("VQA-RAD", "MC"): {
            "single_4b": (70.8, 1.8),
            "smart_med_pre_grpo": (72.5, 0.5),
            "moa_star": (75.5, 1.1),
            "mdagent_star": (71.9, 2.1),
            "smart_med_car": (73.1, 1.2),
            "smart_med_star": (74.0, 1.6),
        },
        ("PMC-VQA", "MC"): {
            "single_4b": (35.3, 2.8),
            "smart_med_pre_grpo": (48.5, 2.1),
            "moa_star": (65.3, 0.6),
            "mdagent_star": (67.7, 1.9),
            "smart_med_car": (69.5, 1.1),
            "smart_med_star": (72.5, 1.0),
        },
        ("Slake", "FF"): {
            "single_4b": (75.4, 0.8),
            "smart_med_pre_grpo": (78.2, 1.3),
            "moa_star": (79.0, 0.9),
            "mdagent_star": (80.9, 0.8),
            "smart_med_car": (82.2, 1.8),
            "smart_med_star": (84.3, 2.5),
        },
        ("PathVQA", "FF"): {
            "single_4b": (44.3, 2.5),
            "smart_med_pre_grpo": (48.7, 0.2),
            "moa_star": (56.0, 0.4),
            "mdagent_star": (50.5, 2.2),
            "smart_med_car": (56.8, 1.2),
            "smart_med_star": (58.5, 3.5),
        },
        ("VQA-RAD", "FF"): {
            "single_4b": (62.6, 4.2),
            "smart_med_pre_grpo": (64.1, 3.2),
            "moa_star": (61.3, 0.7),
            "mdagent_star": (53.9, 5.0),
            "smart_med_car": (68.7, 2.6),
            "smart_med_star": (69.4, 3.7),
        },
    }

    # Paper Table 6: Routing & efficiency summary for SMART-Med*
    PAPER_TABLE6_ROUTING = {
        "MC_single_agent_pct": 85.5,
        "FF_single_agent_pct": 78.5,
        "avg_calls": 1.2,
    }

    # Paper Table 7 & Table 8: Pre-GRPO vs Post-GRPO calibration / certainty confusion
    PAPER_TABLE8_PRE_GRPO = {
        "Acc.@100%": 66.0,
        "Correct + CERTAIN": 63.4,
        "Correct + UNCERTAIN": 2.5,
        "Incorrect + CERTAIN (False-Certainty)": 28.8,
        "Incorrect + UNCERTAIN": 5.3,
    }
    PAPER_TABLE8_POST_GRPO = {
        "Acc.@100%": 71.5,
        "Correct + CERTAIN": 71.5,
        "Correct + UNCERTAIN": 4.1,
        "Incorrect + CERTAIN (False-Certainty)": 8.6,
        "Incorrect + UNCERTAIN": 15.7,
    }

    # Paper Table 3: Reasoning Quality (1..5 scale)
    PAPER_TABLE3_QUALITY = {
        "SMART-Med (Pre-GRPO)": {"LC": 3.24, "FC": 2.96, "IA": 3.14, "Avg": 3.11},
        "SMART-Med* (Post-GRPO)": {"LC": 3.55, "FC": 3.38, "IA": 3.57, "Avg": 3.50},
    }

    SYSTEM_PROMPT = (
        "You are a professional and experienced medical expert. "
        "Please analyze the given image to answer the question."
    )

    def smart_med_template(question: str, answer_type: str) -> str:
        """Prompt template from src/smart_agent.py for uncertainty-aware initial assessment."""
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

    def find_latest_grpo_checkpoint(repo_dir: Path) -> Path | None:
        """Locate the latest GRPO LoRA checkpoint produced by grpo_paper_molab.py."""
        for root in (repo_dir / "output" / "grpo_paper", repo_dir / "output" / "grpo"):
            if not root.exists():
                continue
            ckpts = []
            for p in root.rglob("checkpoint-*"):
                if p.is_dir() and (p / "adapter_config.json").exists():
                    m = re.search(r"checkpoint-(\d+)$", p.name)
                    step = int(m.group(1)) if m else 0
                    ckpts.append((p.stat().st_mtime, step, p))
            if ckpts:
                ckpts.sort(key=lambda x: (x[0], x[1]))
                return ckpts[-1][2]
        return None

    def _normalize_hf_repo_spec(spec: str) -> str:
        clean = spec.strip()
        m_url = re.match(r"^https?://huggingface\.co/([^/\s]+/[^/\s?#]+)", clean)
        if m_url:
            return m_url.group(1).rstrip("/")
        return clean

    def resolve_lora_spec(spec: str, cache_root: Path, token: str) -> str | None:
        """Resolve local LoRA directory or download a HuggingFace LoRA adapter repo locally."""
        clean = spec.strip()
        if not clean:
            return None
        for candidate in (Path(clean), REPO_DIR / clean, REPO_DIR.parent / clean):
            if candidate.exists():
                resolved = candidate.resolve()
                if (resolved / "adapter_config.json").exists():
                    return str(resolved)
                nested = []
                for p in resolved.rglob("checkpoint-*"):
                    if p.is_dir() and (p / "adapter_config.json").exists():
                        m = re.search(r"checkpoint-(\d+)$", p.name)
                        nested.append((p.stat().st_mtime, int(m.group(1)) if m else 0, p))
                if nested:
                    nested.sort(key=lambda x: (x[0], x[1]))
                    return str(nested[-1][2])
                return str(resolved)

        repo_id = _normalize_hf_repo_spec(clean)
        target_dir = cache_root / repo_id.replace("/", "__")
        target_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=repo_id,
            repo_type="model",
            local_dir=str(target_dir),
            token=token or None,
        )
        return str(target_dir)

    _LEADING_LETTER = re.compile(r"^([A-D])(?:\s*[:.)\],]|$)")

    def normalize_mc_answer(pred: str, answer_type: str) -> str:
        """Normalize multiple-choice predictions to match YES/NO or A/B/C/D ground-truth labels."""
        s = str(pred or "").strip().strip("*_`\"' \t\r\n").upper()
        if not s:
            return ""
        if answer_type == "YES/NO":
            if s in {"Y", "YES"} or s.startswith("YES"):
                return "YES"
            if s in {"N", "NO"} or s.startswith("NO"):
                return "NO"
            return s
        if answer_type == "A/B/C/D":
            m = _LEADING_LETTER.match(s)
            if m:
                return m.group(1)
        return s

    return (
        AutoModelForCausalLM,
        AutoTokenizer,
        BASE_MODEL_ID,
        BENCHMARKS,
        ENV_DEFAULTS,
        Image,
        JUDGE_BASE_MODEL_ID,
        MAX_SPECIALISTS,
        MultiAgentAggregation,
        MultiModalAgent,
        PAPER_REF,
        PAPER_TABLE3_QUALITY,
        PAPER_TABLE6_ROUTING,
        PAPER_TABLE8_POST_GRPO,
        PAPER_TABLE8_PRE_GRPO,
        Path,
        REPO_DIR,
        SYSTEM_PROMPT,
        create_question,
        extract_answer,
        extract_new_answer,
        find_latest_grpo_checkpoint,
        gc,
        hf_hub_download,
        json,
        load_data,
        load_dataset,
        mo,
        normalize_mc_answer,
        os,
        pd,
        re,
        resolve_lora_spec,
        smart_med_template,
        snapshot_download,
        sys,
        time,
        torch,
        zipfile,
    )


@app.cell
def _(
    BASE_MODEL_ID,
    BENCHMARKS,
    ENV_DEFAULTS,
    REPO_DIR,
    find_latest_grpo_checkpoint,
    mo,
    torch,
):
    _gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU (No CUDA)"
    _vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
        if torch.cuda.is_available()
        else 0.0
    )

    _local_ckpt = find_latest_grpo_checkpoint(REPO_DIR)
    _un_prefix = f"{ENV_DEFAULTS['HF_UN']}/" if ENV_DEFAULTS["HF_UN"] else ""
    _default_lora = str(_local_ckpt) if _local_ckpt else f"{_un_prefix}SMART-Med-Qwen3-VL-4B-GRPO"

    hf_token_input = mo.ui.text(
        value=ENV_DEFAULTS["HF_TOKEN"],
        kind="password",
        label="HF_TOKEN (from .env, for gated/private repos)",
        placeholder="hf_...",
    )
    lora_source_input = mo.ui.text(
        value=_default_lora,
        label="GRPO LoRA Adapter (HF repo ID/URL or local checkpoint path)",
        placeholder="username/SMART-Med-Qwen3-VL-4B-GRPO or ./output/grpo_paper/.../checkpoint-xxx",
    )
    eval_mode_input = mo.ui.dropdown(
        options=[
            "SMART-Med* Selective Routing (Paper Method)",
            "Single-Agent* Direct (GRPO Backbone Only)",
        ],
        value="SMART-Med* Selective Routing (Paper Method)",
        label="Evaluation Mode",
    )
    question_scope_input = mo.ui.dropdown(
        options=[
            "Both MC & FF (Paper Table 1)",
            "MC Only (Multiple-Choice / YES-NO / A-B-C-D)",
            "FF Only (Free-Form Open-Ended)",
        ],
        value="Both MC & FF (Paper Table 1)",
        label="Question Scope",
    )
    datasets_selected = mo.ui.multiselect(
        options=[disp for disp, _ in BENCHMARKS],
        value=[disp for disp, _ in BENCHMARKS],
        label="Test Benchmarks (Paper Section 4.1)",
    )
    sample_limit = mo.ui.number(
        start=0,
        stop=20000,
        value=200,
        step=50,
        label="Samples per Dataset per Repeat (src/smart_agent.py default: 200; 0 = full test set)",
    )
    repeat_count = mo.ui.number(
        start=1,
        stop=10,
        value=5,
        step=1,
        label="Independent Repeats (Paper Table 1: 5)",
    )
    batch_size_input = mo.ui.number(
        start=1,
        stop=128,
        value=16,
        step=1,
        label="Initial Assessment Batch Size",
    )
    enable_local_judge = mo.ui.switch(
        value=True,
        label="Run Local LLM Judge for Free-Form Correctness (Paper Appendix A)",
    )
    judge_model_id = mo.ui.dropdown(
        options=[
            "Qwen/Qwen2.5-3B-Instruct",
            "Qwen/Qwen2.5-7B-Instruct",
            "Qwen/Qwen2.5-1.5B-Instruct",
        ],
        value="Qwen/Qwen2.5-3B-Instruct",
        label="Local LLM Judge Model (runs after unloading VLM)",
    )
    judge_batch_size = mo.ui.number(
        start=1,
        stop=128,
        value=32,
        step=4,
        label="LLM Judge Batch Size",
    )
    enable_reasoning_quality_eval = mo.ui.switch(
        value=False,
        label="Also Score Reasoning Quality (Table 3: LC/FC/IA via VLM Judge)",
    )
    vlm_judge_adapter_input = mo.ui.text(
        value=f"{_un_prefix}SMART-Med-Qwen3-VL-2B-Judge",
        label="VLM Judge LoRA (only used if Table 3 Reasoning Quality is enabled)",
        placeholder="username/SMART-Med-Qwen3-VL-2B-Judge",
    )
    start_eval_btn = mo.ui.run_button(label="🚀 Run GRPO Paper Test Evaluation & Compare vs SMART-Med*")

    mo.vstack(
        [
            mo.md(
                f"## SMART-Med* — GRPO Paper Test Evaluation\n"
                f"- **Backbone:** `{BASE_MODEL_ID}` | **GPU:** `{_gpu_name}` (`{_vram_gb} GB VRAM`)\n"
                f"- **Protocol (Paper Sec 4.1–4.3 & Appendix A–C):** Evaluates your GRPO-finetuned model on "
                f"**Slake, PathVQA, VQA-RAD, PMC-VQA** (`MC` Accuracy & `FF` Semantic Correctness across `5` repeats) "
                f"and compares directly against Paper **Table 1 / 2 / 4 (`SMART-Med*`)**, **Table 6 (Routing Efficiency)**, "
                f"**Table 7 & 8 (False-Certainty Reduction)**, and optionally **Table 3 (Reasoning Quality)**."
            ),
            mo.hstack([hf_token_input, lora_source_input], wrap=True),
            mo.hstack([eval_mode_input, question_scope_input, datasets_selected], wrap=True),
            mo.hstack([sample_limit, repeat_count, batch_size_input], wrap=True),
            mo.hstack([enable_local_judge, judge_model_id, judge_batch_size], wrap=True),
            mo.hstack([enable_reasoning_quality_eval, vlm_judge_adapter_input], wrap=True),
            start_eval_btn,
        ]
    )
    return (
        batch_size_input,
        datasets_selected,
        enable_local_judge,
        enable_reasoning_quality_eval,
        eval_mode_input,
        hf_token_input,
        judge_batch_size,
        judge_model_id,
        lora_source_input,
        question_scope_input,
        repeat_count,
        sample_limit,
        start_eval_btn,
        vlm_judge_adapter_input,
    )


@app.cell
def _(
    BENCHMARKS,
    REPO_DIR,
    create_question,
    datasets_selected,
    hf_hub_download,
    hf_token_input,
    load_data,
    load_dataset,
    mo,
    os,
    pd,
    question_scope_input,
    sample_limit,
    start_eval_btn,
    zipfile,
):
    _is_script = mo.app_meta().mode == "script"
    mo.stop(
        not _is_script and not start_eval_btn.value,
        mo.md("⏳ Configure the GRPO LoRA adapter and test settings above, then click **🚀 Run GRPO Paper Test Evaluation & Compare vs SMART-Med***."),
    )
    mo.stop(not datasets_selected.value, mo.md("⚠️ Please select at least one benchmark dataset."))

    if hf_token_input.value.strip():
        os.environ["HF_TOKEN"] = hf_token_input.value.strip()
        os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token_input.value.strip()

    _data_root = REPO_DIR / "dataset"
    _data_root.mkdir(parents=True, exist_ok=True)
    _limit = int(sample_limit.value)
    _scope = question_scope_input.value
    _want_mc = "Both" in _scope or "MC Only" in _scope
    _want_ff = "Both" in _scope or "FF Only" in _scope

    _local_name_map = dict(BENCHMARKS)

    def _save_pil(img_obj, out_path) -> str:
        if not out_path.exists():
            out_path.parent.mkdir(parents=True, exist_ok=True)
            img_obj.convert("RGB").save(out_path, format="JPEG")
        return str(out_path)

    def _try_load_local(display_name: str, answer_mode: str) -> list[dict] | None:
        _ds_key = _local_name_map[display_name]
        _test_jsonl = _data_root / _ds_key / "test.jsonl"
        if not _test_jsonl.exists():
            return None
        _raw_rows = load_data(_ds_key, "test")
        _rows = []
        for _idx, _item in enumerate(_raw_rows):
            _q, _img_path, _label, _atype = create_question(_item, _ds_key, "test", answer_mode)
            if _q is None or not _img_path or not os.path.exists(_img_path):
                continue
            _rows.append(
                {
                    "index": _idx,
                    "dataset": display_name,
                    "task": "MC" if answer_mode == "MC" else "FF",
                    "answer_type": _atype,
                    "source": f"local ({_ds_key}/test.jsonl)",
                    "image_path": _img_path,
                    "question": _q,
                    "ground_truth_label": str(_label).strip().upper(),
                    "ground_truth_raw": str(_label).strip(),
                }
            )
            if _limit > 0 and len(_rows) >= _limit:
                break
        return _rows if _rows else None

    def _load_hf_pil(display_name: str, hf_repo: str, answer_mode: str) -> list[dict]:
        _ds_key = _local_name_map[display_name]
        _ds = load_dataset(hf_repo, split="test", token=hf_token_input.value.strip() or None)
        _img_dir = _data_root / _ds_key / "test_images"
        _rows = []
        for _idx, _item in enumerate(_ds):
            _ans = str(_item.get("answer", "")).strip()
            _ans_upper = _ans.upper()
            _is_yn = _ans_upper in ("YES", "NO")
            if answer_mode == "MC" and not _is_yn:
                continue
            if answer_mode != "MC" and (not _ans or _is_yn):
                continue
            _q = str(_item.get("question", "")).strip()
            _img_obj = _item.get("image")
            if not _q or _img_obj is None:
                continue
            _img_path = _save_pil(_img_obj, _img_dir / f"test_{_idx:05d}.jpg")
            _rows.append(
                {
                    "index": _idx,
                    "dataset": display_name,
                    "task": "MC" if answer_mode == "MC" else "FF",
                    "answer_type": "YES/NO" if _is_yn else "Free-form",
                    "source": f"hf ({hf_repo})",
                    "image_path": _img_path,
                    "question": _q,
                    "ground_truth_label": _ans_upper,
                    "ground_truth_raw": _ans,
                }
            )
            if _limit > 0 and len(_rows) >= _limit:
                break
        return _rows

    def _load_hf_pmc_vqa() -> list[dict]:
        _pmc_dir = _data_root / "PMC-VQA"
        _pmc_dir.mkdir(parents=True, exist_ok=True)
        _token = hf_token_input.value.strip() or None
        _csv_path = hf_hub_download(
            repo_id="RadGenome/PMC-VQA",
            filename="test_clean.csv",
            repo_type="dataset",
            local_dir=str(_pmc_dir),
            token=_token,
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
                        token=_token,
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
                    "task": "MC",
                    "answer_type": "A/B/C/D",
                    "source": "hf (RadGenome/PMC-VQA)",
                    "image_path": _img_path,
                    "question": _q,
                    "ground_truth_label": _label,
                    "ground_truth_raw": f"{_label}: {_ans_text}",
                }
            )
            if _limit > 0 and len(_rows) >= _limit:
                break
        return _rows

    _hf_map = {
        "Slake": "mdwiratathya/SLAKE-vqa-english",
        "VQA-RAD": "flaviagiammarino/vqa-rad",
        "PathVQA": "flaviagiammarino/path-vqa",
    }

    eval_tasks = {}
    _info_rows = []
    for _disp in datasets_selected.value:
        if _want_mc:
            _mc_rows = _try_load_local(_disp, "MC")
            if _mc_rows is None:
                _mc_rows = _load_hf_pmc_vqa() if _disp == "PMC-VQA" else _load_hf_pil(_disp, _hf_map[_disp], "MC")
            eval_tasks[(_disp, "MC")] = _mc_rows
            _info_rows.append(
                {
                    "Dataset": _disp,
                    "Task": "MC",
                    "Samples": len(_mc_rows),
                    "Source": _mc_rows[0]["source"] if _mc_rows else "N/A",
                }
            )
        if _want_ff and _disp != "PMC-VQA":
            _ff_rows = _try_load_local(_disp, "Free-form")
            if _ff_rows is None:
                _ff_rows = _load_hf_pil(_disp, _hf_map[_disp], "Free-form")
            eval_tasks[(_disp, "FF")] = _ff_rows
            _info_rows.append(
                {
                    "Dataset": _disp,
                    "Task": "FF",
                    "Samples": len(_ff_rows),
                    "Source": _ff_rows[0]["source"] if _ff_rows else "N/A",
                }
            )

    mo.vstack(
        [
            mo.md("### Prepared Test Evaluation Tasks"),
            mo.ui.table(pd.DataFrame(_info_rows)),
        ]
    )
    return (eval_tasks,)


@app.cell
def _(
    BASE_MODEL_ID,
    Image,
    MAX_SPECIALISTS,
    MultiAgentAggregation,
    MultiModalAgent,
    REPO_DIR,
    SYSTEM_PROMPT,
    batch_size_input,
    eval_mode_input,
    eval_tasks,
    extract_answer,
    extract_new_answer,
    gc,
    hf_token_input,
    lora_source_input,
    mo,
    normalize_mc_answer,
    pd,
    re,
    repeat_count,
    resolve_lora_spec,
    smart_med_template,
    snapshot_download,
    time,
    torch,
):
    _repeats = max(1, int(repeat_count.value))
    _total_items = sum(len(v) for v in eval_tasks.values()) * _repeats
    mo.stop(_total_items == 0, mo.md("⚠️ No valid test samples found to evaluate."))

    _token = hf_token_input.value.strip()
    _model_dir = REPO_DIR / "models" / "Qwen3-VL-4B-Instruct"
    if not (_model_dir / "config.json").exists():
        with mo.status.spinner(title=f"Downloading base model {BASE_MODEL_ID}..."):
            snapshot_download(
                repo_id=BASE_MODEL_ID,
                local_dir=str(_model_dir),
                token=_token or None,
            )

    _lora_cache = REPO_DIR / "models" / "lora_cache"
    _lora_path = resolve_lora_spec(lora_source_input.value, _lora_cache, _token)
    _use_routing = "Selective Routing" in eval_mode_input.value

    with mo.status.spinner(
        title=f"Loading {BASE_MODEL_ID}" + (f" + GRPO LoRA ({_lora_path})" if _lora_path else " (zero-shot)")
    ):
        _agent = MultiModalAgent(str(_model_dir), lora=_lora_path)

    _agent.agent.eval()
    if hasattr(_agent.processor, "tokenizer"):
        _agent.processor.tokenizer.padding_side = "left"
        if _agent.processor.tokenizer.pad_token_id is None:
            _agent.processor.tokenizer.pad_token_id = _agent.processor.tokenizer.eos_token_id
    if hasattr(_agent.processor, "image_processor") and hasattr(
        _agent.processor.image_processor, "max_pixels"
    ):
        _cur_max = getattr(_agent.processor.image_processor, "max_pixels", None)
        if not _cur_max or _cur_max > 1024 * 1024:
            _agent.processor.image_processor.max_pixels = 1024 * 1024

    def _try_batch_initial(batch_items, prompts, max_image_side=None):
        _device = next(_agent.agent.parameters()).device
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
                        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": _img},
                                {"type": "text", "text": _prompt},
                            ],
                        },
                    ]
                )
            _inputs = _agent.processor.apply_chat_template(
                _messages_batch,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                padding=True,
            )
            _inputs = {k: v.to(_device) if hasattr(v, "to") else v for k, v in _inputs.items()}
            with torch.inference_mode():
                _generated_ids = _agent.agent.generate(**_inputs, max_new_tokens=512)
            _trimmed = [
                _out[len(_inp) :] for _inp, _out in zip(_inputs["input_ids"], _generated_ids)
            ]
            return _agent.processor.batch_decode(
                _trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
        except torch.cuda.OutOfMemoryError:
            return None
        finally:
            del _inputs, _generated_ids, _trimmed
            for _im in _pil_images:
                _im.close()

    def _run_batch_initial(batch_items, prompts):
        _pending = [(batch_items, prompts, None)]
        _outputs = []
        while _pending:
            _items, _prms, _max_side = _pending.pop(0)
            _res = _try_batch_initial(_items, _prms, max_image_side=_max_side)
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

    _out_dir = REPO_DIR / "outputs" / "predictions" / "grpo_eval"
    _out_dir.mkdir(parents=True, exist_ok=True)
    _batch_size = max(1, int(batch_size_input.value))
    _tag = "grpo_paper" if _lora_path else "zeroshot"

    raw_parquet_map = {}

    with mo.status.progress_bar(
        total=_total_items,
        title=f"Stage 1/2: Evaluating {_tag} ({eval_mode_input.value})",
        subtitle="Starting...",
        completion_title="Inference Complete",
        show_eta=True,
        show_rate=True,
    ) as _bar:
        for (_ds_name, _task), _samples in eval_tasks.items():
            if not _samples:
                continue
            _slug = f"{_tag}_{_ds_name.lower().replace('-', '_')}_{_task.lower()}"
            _pq_path = _out_dir / f"{_slug}.parquet"
            _rows = []

            for _r in range(_repeats):
                for _start in range(0, len(_samples), _batch_size):
                    _chunk = _samples[_start : _start + _batch_size]
                    _prompts = [smart_med_template(_s["question"], _s["answer_type"]) for _s in _chunk]
                    _t0 = time.time()
                    _init_resps = _run_batch_initial(_chunk, _prompts)
                    _batch_dt = time.time() - _t0

                    for _s, _init_resp in zip(_chunk, _init_resps):
                        _q_t0 = time.time()
                        _init_ans, _cert = extract_new_answer(_init_resp, _s["answer_type"])
                        _cert_norm = str(_cert).strip().upper()
                        if _cert_norm not in ("CERTAIN", "UNCERTAIN"):
                            _cert_norm = "UNCERTAIN"

                        _final_ans = _init_ans
                        _final_resp = _init_resp
                        _routed = 0
                        _calls = 1
                        _specialists = []

                        if _use_routing and _cert_norm == "UNCERTAIN":
                            _routed = 1
                            _router_resp = _agent.chat(_s["question"], _s["image_path"], role="router")
                            _calls += 1
                            _parsed_specs = [
                                sp.strip()
                                for sp in re.findall(r"<specialist>(.*?)</specialist>", _router_resp, re.DOTALL)
                                if sp.strip()
                            ][:MAX_SPECIALISTS]
                            if not _parsed_specs:
                                _parsed_specs = ["Medical Imaging Expert"]
                            _specialists = _parsed_specs
                            _role_descs = ["Analyze the given medical image"] * len(_parsed_specs)
                            _, _mod_resp, _ = MultiAgentAggregation(
                                _agent,
                                _s["question"],
                                _s["image_path"],
                                _parsed_specs,
                                _s["answer_type"],
                                role_descriptions=_role_descs,
                                initial_assessment=_init_resp,
                            )
                            _calls += len(_parsed_specs) + 1
                            _final_resp = _mod_resp
                            _final_ans = extract_answer(_mod_resp, _s["answer_type"])

                        _sample_time = round(
                            (_batch_dt / max(1, len(_chunk))) + (time.time() - _q_t0),
                            3,
                        )
                        _gt = _s["ground_truth_label"]
                        if _task == "MC":
                            _init_norm = normalize_mc_answer(_init_ans, _s["answer_type"])
                            _final_norm = normalize_mc_answer(_final_ans, _s["answer_type"])
                            _init_correct = int(_init_norm == _gt)
                            _final_correct = int(_final_norm == _gt)
                        else:
                            _init_norm = str(_init_ans).strip().upper()
                            _final_norm = str(_final_ans).strip().upper()
                            _init_correct = int(_init_norm == _gt)
                            _final_correct = int(_final_norm == _gt)

                        _rows.append(
                            {
                                "repeat": _r,
                                "index": _s["index"],
                                "dataset": _ds_name,
                                "task": _task,
                                "answer_type": _s["answer_type"],
                                "image_path": _s["image_path"],
                                "lora_path": _lora_path or "zero-shot",
                                "eval_mode": eval_mode_input.value,
                                "question": _s["question"],
                                "ground_truth_label": _gt,
                                "ground_truth_raw": _s["ground_truth_raw"],
                                "initial_answer": _init_norm,
                                "certainty": _cert_norm,
                                "routed_to_collaboration": _routed,
                                "recruited_specialists": ", ".join(_specialists),
                                "model_calls": _calls,
                                "final_answer": _final_norm,
                                "initial_correct": _init_correct,
                                "exact_match": _final_correct,
                                "latency_sec": _sample_time,
                                "initial_response": _init_resp,
                                "final_response": _final_resp,
                            }
                        )

                    pd.DataFrame(_rows).to_parquet(_pq_path, index=False, engine="pyarrow")
                    _bar.update(
                        increment=len(_chunk),
                        subtitle=f"{_ds_name} [{_task}] r{_r + 1}/{_repeats} ({_start + len(_chunk)}/{len(_samples)})",
                    )

            pd.DataFrame(_rows).to_parquet(_pq_path, index=False, engine="pyarrow")
            raw_parquet_map[(_ds_name, _task)] = _pq_path

    # Free VLM GPU memory before loading local judge models
    del _agent
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    mo.md(
        "✅ **Stage 1 Inference Completed & GPU Freed**\n"
        + "\n".join(f"- `{ds}` (`{task}`): `{path}`" for (ds, task), path in raw_parquet_map.items())
    )
    return (raw_parquet_map,)


@app.cell
def _(
    AutoModelForCausalLM,
    AutoTokenizer,
    JUDGE_BASE_MODEL_ID,
    PAPER_REF,
    PAPER_TABLE3_QUALITY,
    PAPER_TABLE6_ROUTING,
    PAPER_TABLE8_POST_GRPO,
    PAPER_TABLE8_PRE_GRPO,
    REPO_DIR,
    enable_local_judge,
    enable_reasoning_quality_eval,
    gc,
    hf_token_input,
    json,
    judge_batch_size,
    judge_model_id,
    mo,
    pd,
    re,
    raw_parquet_map,
    resolve_lora_spec,
    snapshot_download,
    sys,
    torch,
    vlm_judge_adapter_input,
):
    mo.stop(not raw_parquet_map, mo.md("No evaluation Parquet files available yet."))

    def _norm_text(s: str) -> str:
        return re.sub(r"[^a-z0-9\s]", " ", str(s).lower()).strip()

    def _parse_judge_json(text: str) -> tuple[bool, float, str]:
        _txt = text.strip()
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

    _token = hf_token_input.value.strip()
    _ff_items = [(k, p) for k, p in raw_parquet_map.items() if k[1] == "FF"]
    evaluated_parquet_map = dict(raw_parquet_map)

    if enable_local_judge.value and _ff_items:
        _j_id = judge_model_id.value
        _j_dir = REPO_DIR / "models" / _j_id.split("/")[-1]
        if not (_j_dir / "config.json").exists():
            with mo.status.spinner(title=f"Downloading local LLM Judge {_j_id}..."):
                snapshot_download(
                    repo_id=_j_id,
                    local_dir=str(_j_dir),
                    token=_token or None,
                )

        with mo.status.spinner(title=f"Loading local LLM Judge {_j_id}..."):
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
        _total_ff = sum(len(pd.read_parquet(p)) for _, p in _ff_items)

        with mo.status.progress_bar(
            total=_total_ff,
            title=f"Stage 2/2: Local LLM Judge for Free-Form Correctness ({_j_id.split('/')[-1]})",
            subtitle="Scoring semantic correctness...",
            completion_title="LLM Judge Complete",
            show_eta=True,
        ) as _jbar:
            for (_ds_name, _task), _pq_path in _ff_items:
                _df = pd.read_parquet(_pq_path)
                _preds = _df["final_answer"].fillna("").astype(str).tolist()
                _gts = _df["ground_truth_raw"].fillna("").astype(str).tolist()
                _qs = _df["question"].fillna("").astype(str).tolist()

                _verdicts = [False] * len(_df)
                _scores = [0.0] * len(_df)
                _reasons = [""] * len(_df)
                _need_idx = []

                for _i, (_p, _g) in enumerate(zip(_preds, _gts)):
                    _np, _ng = _norm_text(_p), _norm_text(_g)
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

                _fast = len(_df) - len(_need_idx)
                if _fast > 0:
                    _jbar.update(increment=_fast, subtitle=f"{_ds_name}: fast-path {_fast}")

                for _s in range(0, len(_need_idx), _j_bs):
                    _batch_ids = _need_idx[_s : _s + _j_bs]
                    _msgs_batch = [
                        [
                            {"role": "system", "content": "You are a precise medical VQA evaluator."},
                            {
                                "role": "user",
                                "content": (
                                    "Determine whether the Predicted Answer is semantically equivalent / medically correct "
                                    "compared to the Ground Truth Answer for the given medical question.\n"
                                    "Allow minor wording differences or synonyms if the core clinical answer matches.\n"
                                    'Output ONLY valid JSON: {"match": true/false, "score": 1.0 or 0.0, "reason": "brief reason"}.\n\n'
                                    f"Question: {_qs[_idx]}\n"
                                    f"Ground Truth Answer: {_gts[_idx]}\n"
                                    f"Predicted Answer: {_preds[_idx]}"
                                ),
                            },
                        ]
                        for _idx in _batch_ids
                    ]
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
                    _gen_ids = [o[len(inp) :] for inp, o in zip(_enc["input_ids"], _out_ids)]
                    for _idx, _dec in zip(_batch_ids, _j_tok.batch_decode(_gen_ids, skip_special_tokens=True)):
                        _m, _sc, _rs = _parse_judge_json(_dec)
                        _verdicts[_idx] = _m
                        _scores[_idx] = _sc
                        _reasons[_idx] = _rs

                    _jbar.update(
                        increment=len(_batch_ids),
                        subtitle=f"{_ds_name}: judged {min(_s + _j_bs, len(_need_idx))}/{len(_need_idx)}",
                    )

                _df["judge_model"] = _j_id
                _df["judge_correct"] = [int(v) for v in _verdicts]
                _df["judge_score"] = _scores
                _df["judge_reason"] = _reasons
                _judged_path = _pq_path.with_name(_pq_path.stem + "_judged.parquet")
                _df.to_parquet(_judged_path, index=False, engine="pyarrow")
                evaluated_parquet_map[(_ds_name, _task)] = _judged_path

        del _j_model, _j_tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    comparison_rows = []
    _all_dfs = []
    for (_ds_name, _task), _pq_path in evaluated_parquet_map.items():
        _df = pd.read_parquet(_pq_path)
        _all_dfs.append(_df)

        _score_col = "judge_correct" if (_task == "FF" and "judge_correct" in _df.columns) else "exact_match"
        _rep_scores = _df.groupby("repeat")[_score_col].mean() * 100.0
        _mean = float(_rep_scores.mean())
        _std = float(_rep_scores.std(ddof=0))
        _ref = PAPER_REF.get((_ds_name, _task), {})

        def _fmt(pair):
            return f"{pair[0]:.1f} ± {pair[1]:.1f}" if pair else "N/A"

        _pre_grpo = _ref.get("smart_med_pre_grpo")
        _post_grpo = _ref.get("smart_med_star")

        comparison_rows.append(
            {
                "Dataset": _ds_name,
                "Task": _task,
                "Samples/Repeat": int(len(_df) / max(1, _df["repeat"].nunique())),
                "Repeats": int(_df["repeat"].nunique()),
                "Metric": "Accuracy" if _task == "MC" else ("Semantic Correctness" if _score_col == "judge_correct" else "Exact Match"),
                "GRPO Eval (%)": f"{_mean:.2f} ± {_std:.2f}",
                "Paper SMART-Med* (Target %)": _fmt(_post_grpo),
                "Delta vs SMART-Med* (pts)": f"{_mean - _post_grpo[0]:+.2f}" if _post_grpo else "N/A",
                "Paper SMART-Med (Pre-GRPO %)": _fmt(_pre_grpo),
                "Gain vs Pre-GRPO (pts)": f"{_mean - _pre_grpo[0]:+.2f}" if _pre_grpo else "N/A",
                "Paper CAR-Only (%)": _fmt(_ref.get("smart_med_car")),
                "Paper MOA* / MDAgent* (%)": f"{_fmt(_ref.get('moa_star'))} / {_fmt(_ref.get('mdagent_star'))}",
                "Single-Agent Rate (%)": f"{(_df['certainty'] == 'CERTAIN').mean() * 100:.1f}%",
                "Collab Rate (%)": f"{_df['routed_to_collaboration'].mean() * 100:.1f}%",
                "Avg Calls": round(float(_df["model_calls"].mean()), 2),
                "Avg Time (s)": round(float(_df["latency_sec"].mean()), 2),
            }
        )

    comparison_df = pd.DataFrame(comparison_rows)

    _combined = pd.concat(_all_dfs, ignore_index=True) if _all_dfs else pd.DataFrame()
    _confusion_rows = []
    _routing_rows = []
    if len(_combined):
        _is_corr = (
            _combined["judge_correct"]
            if "judge_correct" in _combined.columns
            else _combined["exact_match"]
        ).fillna(_combined["exact_match"]).astype(int)
        _is_cert = _combined["certainty"].astype(str).str.upper() == "CERTAIN"

        _cc = float(((_is_corr == 1) & _is_cert).mean() * 100.0)
        _cu = float(((_is_corr == 1) & (~_is_cert)).mean() * 100.0)
        _ic = float(((_is_corr == 0) & _is_cert).mean() * 100.0)
        _iu = float(((_is_corr == 0) & (~_is_cert)).mean() * 100.0)
        _acc100 = float(_is_corr.mean() * 100.0)

        _confusion_rows = [
            {
                "Metric (Paper Table 7 & 8)": "Acc.@100% (Overall)",
                "GRPO Eval (%)": f"{_acc100:.1f}%",
                "Paper Before GRPO (%)": f"{PAPER_TABLE8_PRE_GRPO['Acc.@100%']:.1f}%",
                "Paper After GRPO (%)": f"{PAPER_TABLE8_POST_GRPO['Acc.@100%']:.1f}%",
            },
            {
                "Metric (Paper Table 7 & 8)": "Correct + CERTAIN",
                "GRPO Eval (%)": f"{_cc:.1f}%",
                "Paper Before GRPO (%)": f"{PAPER_TABLE8_PRE_GRPO['Correct + CERTAIN']:.1f}%",
                "Paper After GRPO (%)": f"{PAPER_TABLE8_POST_GRPO['Correct + CERTAIN']:.1f}%",
            },
            {
                "Metric (Paper Table 7 & 8)": "Correct + UNCERTAIN",
                "GRPO Eval (%)": f"{_cu:.1f}%",
                "Paper Before GRPO (%)": f"{PAPER_TABLE8_PRE_GRPO['Correct + UNCERTAIN']:.1f}%",
                "Paper After GRPO (%)": f"{PAPER_TABLE8_POST_GRPO['Correct + UNCERTAIN']:.1f}%",
            },
            {
                "Metric (Paper Table 7 & 8)": "Incorrect + CERTAIN (False-Certainty)",
                "GRPO Eval (%)": f"{_ic:.1f}%",
                "Paper Before GRPO (%)": f"{PAPER_TABLE8_PRE_GRPO['Incorrect + CERTAIN (False-Certainty)']:.1f}%",
                "Paper After GRPO (%)": f"{PAPER_TABLE8_POST_GRPO['Incorrect + CERTAIN (False-Certainty)']:.1f}%",
            },
            {
                "Metric (Paper Table 7 & 8)": "Incorrect + UNCERTAIN",
                "GRPO Eval (%)": f"{_iu:.1f}%",
                "Paper Before GRPO (%)": f"{PAPER_TABLE8_PRE_GRPO['Incorrect + UNCERTAIN']:.1f}%",
                "Paper After GRPO (%)": f"{PAPER_TABLE8_POST_GRPO['Incorrect + UNCERTAIN']:.1f}%",
            },
        ]

        _mc_df = _combined[_combined["task"] == "MC"]
        _ff_df = _combined[_combined["task"] == "FF"]
        _routing_rows = [
            {
                "Routing Metric (Paper Table 6)": "MC Single-Agent Rate (% CERTAIN)",
                "GRPO Eval": f"{(_mc_df['certainty'] == 'CERTAIN').mean() * 100:.1f}%" if len(_mc_df) else "N/A",
                "Paper SMART-Med*": f"{PAPER_TABLE6_ROUTING['MC_single_agent_pct']:.1f}%",
            },
            {
                "Routing Metric (Paper Table 6)": "FF Single-Agent Rate (% CERTAIN)",
                "GRPO Eval": f"{(_ff_df['certainty'] == 'CERTAIN').mean() * 100:.1f}%" if len(_ff_df) else "N/A",
                "Paper SMART-Med*": f"{PAPER_TABLE6_ROUTING['FF_single_agent_pct']:.1f}%",
            },
            {
                "Routing Metric (Paper Table 6)": "Average Model Calls / Query",
                "GRPO Eval": f"{_combined['model_calls'].mean():.2f}",
                "Paper SMART-Med*": f"{PAPER_TABLE6_ROUTING['avg_calls']:.1f}",
            },
        ]

    confusion_df = pd.DataFrame(_confusion_rows)
    routing_df = pd.DataFrame(_routing_rows)

    # Optional Table 3 Reasoning Quality Evaluation (LC / FC / IA via VLMJudgeScorer)
    _quality_rows = []
    if enable_reasoning_quality_eval.value and len(_combined):
        _src_dir = str(REPO_DIR / "src")
        if _src_dir not in sys.path:
            sys.path.insert(0, _src_dir)
        from vlm_reward import VLMJudgeScorer

        _vlm_cache = REPO_DIR / "models" / "lora_cache"
        _vlm_judge_lora = resolve_lora_spec(vlm_judge_adapter_input.value, _vlm_cache, _token)
        _local_2b = REPO_DIR / "artifacts" / "Qwen3-VL-2B-Instruct"
        if not (_local_2b / "config.json").exists():
            with mo.status.spinner(title=f"Downloading {JUDGE_BASE_MODEL_ID} for Table 3 quality check..."):
                snapshot_download(
                    repo_id=JUDGE_BASE_MODEL_ID,
                    local_dir=str(_local_2b),
                    token=_token or None,
                )

        _sample_q = _combined[_combined["repeat"] == 0].head(100)
        with mo.status.spinner(title=f"Scoring Reasoning Quality (LC/FC/IA) on {len(_sample_q)} samples..."):
            _scorer = VLMJudgeScorer(
                lora=_vlm_judge_lora,
                base=str(_local_2b),
                verbose=False,
            )
            _lcs, _fcs, _ias = [], [], []
            for _, _row in _sample_q.iterrows():
                _res = _scorer.score(_row["question"], _row["initial_response"], _row["image_path"])
                if _res["scorable"] and _res["dims"]:
                    _lcs.append(_res["dims"][0])
                    _fcs.append(_res["dims"][1])
                    _ias.append(_res["dims"][2])
            del _scorer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if _lcs:
            _lc_m = sum(_lcs) / len(_lcs)
            _fc_m = sum(_fcs) / len(_fcs)
            _ia_m = sum(_ias) / len(_ias)
            _avg_m = (_lc_m + _fc_m + _ia_m) / 3.0
            _quality_rows = [
                {
                    "Method (Paper Table 3)": "GRPO Eval (VLM Judge)",
                    "LC": round(_lc_m, 2),
                    "FC": round(_fc_m, 2),
                    "IA": round(_ia_m, 2),
                    "Avg": round(_avg_m, 2),
                },
                {
                    "Method (Paper Table 3)": "Paper SMART-Med (Pre-GRPO)",
                    **PAPER_TABLE3_QUALITY["SMART-Med (Pre-GRPO)"],
                },
                {
                    "Method (Paper Table 3)": "Paper SMART-Med* (Post-GRPO)",
                    **PAPER_TABLE3_QUALITY["SMART-Med* (Post-GRPO)"],
                },
            ]

    quality_df = pd.DataFrame(_quality_rows)
    _summary_csv = REPO_DIR / "outputs" / "predictions" / "grpo_eval" / "grpo_eval_vs_paper_summary.csv"
    comparison_df.to_csv(_summary_csv, index=False)

    _views = [
        mo.md("### Benchmark Results vs. Paper SMART-Med* & Baselines (Tables 1, 2, 4)"),
        mo.ui.table(comparison_df),
        mo.md("### Routing & Efficiency vs. Paper Table 6"),
        mo.ui.table(routing_df),
        mo.md("### Certainty–Correctness Calibration vs. Paper Tables 7 & 8"),
        mo.ui.table(confusion_df),
    ]
    if len(quality_df):
        _views.extend(
            [
                mo.md("### Reasoning Quality Comparison vs. Paper Table 3"),
                mo.ui.table(quality_df),
            ]
        )

    mo.vstack(_views)
    return comparison_df, confusion_df, evaluated_parquet_map, quality_df, routing_df


@app.cell
def _(REPO_DIR, comparison_df, evaluated_parquet_map, mo):
    mo.stop(not evaluated_parquet_map, mo.md("No evaluation files available for download."))

    _summary_csv = REPO_DIR / "outputs" / "predictions" / "grpo_eval" / "grpo_eval_vs_paper_summary.csv"
    _buttons = []
    if _summary_csv.exists():
        _buttons.append(
            mo.download(
                data=_summary_csv.read_bytes(),
                filename=_summary_csv.name,
                mimetype="text/csv",
                label=f"⬇️ Download Summary CSV ({_summary_csv.name})",
            )
        )
    for (_ds, _task), _path in evaluated_parquet_map.items():
        if _path.exists():
            _buttons.append(
                mo.download(
                    data=_path.read_bytes(),
                    filename=_path.name,
                    mimetype="application/octet-stream",
                    label=f"⬇️ Download {_ds} [{_task}] Parquet",
                )
            )

    mo.vstack(
        [
            mo.md(f"### Export GRPO Evaluation Artifacts (`{len(comparison_df)}` benchmark tasks)"),
            mo.hstack(_buttons, wrap=True),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
