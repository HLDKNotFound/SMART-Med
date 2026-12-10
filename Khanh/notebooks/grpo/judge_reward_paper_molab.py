# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "torch>=2.6.0",
#     "transformers>=4.57.0",
#     "modelscope>=1.37.1",
#     "peft>=0.14.0",
#     "accelerate",
#     "ms-swift>=3.5.0",
#     "qwen-vl-utils==0.0.14",
#     "decord==0.6.0",
#     "pillow>=10.4.0",
#     "huggingface_hub",
#     "datasets",
#     "python-dotenv",
#     "pyyaml",
#     "numpy>=1.26.0",
#     "pandas",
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
    os.environ.setdefault("IMAGE_MAX_TOKEN_NUM", "1024")
    os.environ.setdefault("VIDEO_MAX_TOKEN_NUM", "128")
    os.environ.setdefault("FPS_MAX_FRAMES", "16")

    import gc
    import json
    import re
    import subprocess
    import sys
    import time
    from pathlib import Path

    import marimo as mo
    import pandas as pd
    import torch
    from dotenv import dotenv_values
    from huggingface_hub import HfApi, snapshot_download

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

    PAPER_JUDGE_CONFIG = {
        "base_model": "Qwen/Qwen3-VL-2B-Instruct",
        "dataset": "judge.jsonl",
        "tuner_type": "lora",
        "target_modules": "all-linear",
        "lora_rank": 16,
        "lora_alpha": 32,
        "torch_dtype": "bfloat16",
        "num_train_epochs": 10,  # Paper Appendix A: 10 epochs (scripts/sft_judge.sh: 5)
        "learning_rate": "1e-4",
        "warmup_ratio": 0.05,
        "max_length": 4096,
        "attn_impl": "sdpa",
        "padding_free": False,
        "packing": False,
        "freeze_vit": True,
        "freeze_aligner": True,
        "gradient_checkpointing": True,
        "vit_gradient_checkpointing": False,
        "split_dataset_ratio": 0.1,
        "eval_steps": 20,
        "save_steps": 20,
        "save_total_limit": 5,
        "logging_steps": 10,
        "dataset_num_proc": 4,
        "dataloader_num_workers": 4,
        "per_device_train_batch_size": 16,
        "per_device_eval_batch_size": 16,
        "gradient_accumulation_steps": 3,
        "effective_batch_size": 48,
    }

    def find_latest_checkpoint(output_dir: Path) -> Path | None:
        """Locate the most recent checkpoint-* directory inside an ms-swift output folder."""
        if not output_dir.exists():
            return None
        ckpts = []
        for p in output_dir.rglob("checkpoint-*"):
            if p.is_dir():
                m = re.search(r"checkpoint-(\d+)$", p.name)
                step = int(m.group(1)) if m else 0
                ckpts.append((p.stat().st_mtime, step, p))
        if not ckpts:
            return None
        ckpts.sort(key=lambda x: (x[0], x[1]))
        return ckpts[-1][2]

    def run_swift_command(
        cmd: list[str],
        cwd: Path,
        extra_env: dict[str, str] | None = None,
        log_file: Path | None = None,
    ) -> str:
        """Run an ms-swift CLI command with live log streaming and optional log file capture."""
        env = os.environ.copy()
        if extra_env:
            env.update(extra_env)
        lines = []
        if log_file:
            log_file.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        log_fh = open(log_file, "w", encoding="utf-8") if log_file else None
        try:
            for line in proc.stdout:
                lines.append(line)
                if log_fh:
                    log_fh.write(line)
                    log_fh.flush()
                if len(lines) % 10 == 0 or "loss" in line.lower() or "error" in line.lower():
                    _tail = "".join(lines[-30:])
                    mo.output.replace(mo.md(f"```text\n{_tail}\n```"))
        finally:
            if log_fh:
                log_fh.close()
        ret = proc.wait()
        if ret != 0:
            _tail = "".join(lines[-50:])
            raise RuntimeError(f"Command failed (exit={ret}): {' '.join(cmd)}\n\n{_tail}")
        return "".join(lines)

    def _resolve_hf_model_id(raw_value: str | None, fallback_id: str | None = None) -> str | None:
        """Convert local HF/ModelScope cache paths into a canonical HuggingFace model ID."""
        _valid_id = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
        _clean_fallback = fallback_id.strip() if fallback_id and _valid_id.match(fallback_id.strip()) else None
        if not raw_value:
            return _clean_fallback
        val = str(raw_value).strip()
        m_hf = re.search(r"models--([^/\\]+)", val)
        if m_hf:
            return m_hf.group(1).replace("--", "/", 1)
        m_ms = re.search(r"(?:modelscope/hub(?:/models)?|hub/models)/([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)", val)
        if m_ms:
            return m_ms.group(1)
        if _valid_id.match(val) and not val.startswith("."):
            return val
        return _clean_fallback

    def _sanitize_hf_checkpoint_metadata(local_dir: Path, base_model_id: str | None = None) -> None:
        """Replace local cache paths in README.md YAML and adapter_config.json with valid HF model IDs."""
        import yaml

        fallback_id = base_model_id
        if not fallback_id:
            for cfg_name, key in (("smart_med_training_config.json", "base_model"), ("args.json", "model")):
                cfg_path = local_dir / cfg_name
                if cfg_path.exists():
                    try:
                        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
                        cand = _resolve_hf_model_id(cfg_data.get(key))
                        if cand:
                            fallback_id = cand
                            break
                    except Exception:
                        pass

        raw_replacements: list[tuple[str, str]] = []
        adapter_cfg_path = local_dir / "adapter_config.json"
        if adapter_cfg_path.exists():
            try:
                adapter_cfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
                raw_base = adapter_cfg.get("base_model_name_or_path")
                resolved = _resolve_hf_model_id(raw_base, fallback_id)
                if resolved and raw_base != resolved:
                    if isinstance(raw_base, str) and raw_base.strip():
                        raw_replacements.append((raw_base.strip(), resolved))
                    adapter_cfg["base_model_name_or_path"] = resolved
                    adapter_cfg_path.write_text(
                        json.dumps(adapter_cfg, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
            except Exception:
                pass

        readme_path = local_dir / "README.md"
        if readme_path.exists():
            text = readme_path.read_text(encoding="utf-8")
            m = re.match(r"^\ufeff?---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n(.*))?$", text, re.DOTALL)
            if m:
                frontmatter_str, body = m.group(1), m.group(2) or ""
                meta = yaml.safe_load(frontmatter_str)
                if isinstance(meta, dict) and "base_model" in meta:
                    bm = meta["base_model"]
                    if isinstance(bm, list):
                        new_bm = []
                        for item in bm:
                            s = str(item).strip()
                            res = _resolve_hf_model_id(s, fallback_id)
                            if s and res and s != res:
                                raw_replacements.append((s, res))
                            if res and res not in new_bm:
                                new_bm.append(res)
                        if new_bm:
                            meta["base_model"] = new_bm
                        else:
                            meta.pop("base_model", None)
                    elif isinstance(bm, str):
                        s = bm.strip()
                        res = _resolve_hf_model_id(s, fallback_id)
                        if s and res and s != res:
                            raw_replacements.append((s, res))
                        if res:
                            meta["base_model"] = res
                        else:
                            meta.pop("base_model", None)
                    for raw_p, res_id in raw_replacements:
                        body = body.replace(raw_p, res_id)
                    dumped = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True).strip()
                    readme_path.write_text(f"---\n{dumped}\n---\n{body}", encoding="utf-8")

    def push_folder_to_hf(
        local_dir: Path,
        repo_id: str,
        token: str,
        private: bool,
        commit_msg: str,
        base_model_id: str | None = None,
    ) -> str:
        """Create HuggingFace model repo and upload trained LoRA checkpoint."""
        _sanitize_hf_checkpoint_metadata(Path(local_dir), base_model_id=base_model_id)
        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
        api.upload_folder(
            folder_path=str(local_dir),
            repo_id=repo_id,
            repo_type="model",
            commit_message=commit_msg,
        )
        return f"https://huggingface.co/{repo_id}"

    return (
        ENV_DEFAULTS,
        PAPER_JUDGE_CONFIG,
        Path,
        REPO_DIR,
        find_latest_checkpoint,
        gc,
        json,
        mo,
        os,
        pd,
        push_folder_to_hf,
        run_swift_command,
        snapshot_download,
        sys,
        time,
        torch,
    )


@app.cell
def _(ENV_DEFAULTS, PAPER_JUDGE_CONFIG, mo, torch):
    _gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU (No CUDA)"
    _vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
        if torch.cuda.is_available()
        else 0.0
    )
    _env_status = (
        f"Loaded `.env` from `{ENV_DEFAULTS['ENV_PATH']}` (`HF_UN={ENV_DEFAULTS['HF_UN']}`)"
        if ENV_DEFAULTS["ENV_PATH"]
        else "No `.env` found — please enter `HF_TOKEN` and `HF_UN` below"
    )

    hf_token_input = mo.ui.text(
        value=ENV_DEFAULTS["HF_TOKEN"],
        kind="password",
        label="HF_TOKEN (from .env)",
        placeholder="hf_...",
    )
    hf_un_input = mo.ui.text(
        value=ENV_DEFAULTS["HF_UN"],
        label="HF_UN (HuggingFace Username)",
        placeholder="username",
    )
    hf_judge_repo = mo.ui.text(
        value="SMART-Med-Qwen3-VL-2B-Judge",
        label="HuggingFace Judge Reward Repository Name",
    )
    hf_private = mo.ui.switch(value=False, label="Private Repo (Off = Public)")
    push_to_hf = mo.ui.switch(value=True, label="Auto-Push Public Repo to HuggingFace")
    use_hf_source = mo.ui.switch(value=True, label="Download Base Model from HuggingFace (--use_hf true)")
    run_sanity_eval = mo.ui.switch(value=True, label="Run VLMJudgeScorer Sanity Check After Training")

    judge_epochs_input = mo.ui.number(
        start=1,
        stop=30,
        value=PAPER_JUDGE_CONFIG["num_train_epochs"],
        step=1,
        label="Epochs (Paper Appendix A: 10; sft_judge.sh: 5)",
    )
    judge_bs_input = mo.ui.number(
        start=1,
        stop=64,
        value=PAPER_JUDGE_CONFIG["per_device_train_batch_size"],
        step=1,
        label="Per-Device Batch Size (RTX PRO 6000 96GB: 16)",
    )
    judge_grad_accum_input = mo.ui.number(
        start=1,
        stop=64,
        value=PAPER_JUDGE_CONFIG["gradient_accumulation_steps"],
        step=1,
        label="Gradient Accumulation (Eff BS = 48)",
    )

    start_judge_btn = mo.ui.run_button(
        label="🚀 Start Reward Judge Finetuning (Qwen3-VL-2B) & Push Public HF"
    )

    _hp_rows = [
        {"Parameter": "Base Model", "Value": PAPER_JUDGE_CONFIG["base_model"], "Source": "Paper Appendix A & sft_judge.sh"},
        {"Parameter": "Dataset", "Value": "JayceonHo/MedVR-3K (`judge.jsonl`)", "Source": "Paper Sec 3.2 & Appendix A"},
        {"Parameter": "Tuner / Target", "Value": "LoRA (`all-linear`), freeze ViT & Aligner", "Source": "Paper Appendix A + sft_judge.sh"},
        {"Parameter": "LoRA Rank / Alpha", "Value": f"r={PAPER_JUDGE_CONFIG['lora_rank']}, alpha={PAPER_JUDGE_CONFIG['lora_alpha']}", "Source": "scripts/sft_judge.sh"},
        {"Parameter": "Precision / Attn", "Value": f"{PAPER_JUDGE_CONFIG['torch_dtype']} / {PAPER_JUDGE_CONFIG['attn_impl']}", "Source": "scripts/sft_judge.sh"},
        {"Parameter": "Epochs / LR", "Value": f"{PAPER_JUDGE_CONFIG['num_train_epochs']} epochs / lr={PAPER_JUDGE_CONFIG['learning_rate']}", "Source": "Paper Appendix A + sft_judge.sh"},
        {"Parameter": "Val Split / Max Len", "Value": f"split={PAPER_JUDGE_CONFIG['split_dataset_ratio']} / max_len={PAPER_JUDGE_CONFIG['max_length']}", "Source": "scripts/sft_judge.sh"},
        {"Parameter": "Batch Size (96GB)", "Value": "bs=16, grad_accum=3 (Effective BS=48)", "Source": "RTX PRO 6000 96GB"},
    ]

    mo.vstack(
        [
            mo.md(
                f"## SMART-Med — Reward Model Finetuning (`Qwen3-VL-2B-Instruct`)\n"
                f"- **GPU:** `{_gpu_name}` (`{_vram_gb} GB VRAM`)\n"
                f"- **Env:** {_env_status}\n"
                f"- **Role in GRPO:** Trains the frozen `MedVLMReward` judge to score reasoning traces across "
                f"**Logic Consistency**, **Factual Correctness**, and **Image Alignment** (`1..5` logits)."
            ),
            mo.ui.table(_hp_rows),
            mo.md("### HuggingFace Hub Configuration (Public Repo)"),
            mo.hstack([hf_token_input, hf_un_input, hf_judge_repo], wrap=True),
            mo.hstack([push_to_hf, hf_private, use_hf_source, run_sanity_eval], wrap=True),
            mo.md("### Training Schedule & Batch Size"),
            mo.hstack([judge_epochs_input, judge_bs_input, judge_grad_accum_input], wrap=True),
            start_judge_btn,
        ]
    )
    return (
        hf_judge_repo,
        hf_private,
        hf_token_input,
        hf_un_input,
        judge_bs_input,
        judge_epochs_input,
        judge_grad_accum_input,
        push_to_hf,
        run_sanity_eval,
        start_judge_btn,
        use_hf_source,
    )


@app.cell
def _(
    Path,
    REPO_DIR,
    hf_token_input,
    json,
    mo,
    os,
    snapshot_download,
    start_judge_btn,
):
    _is_script = mo.app_meta().mode == "script"
    mo.stop(
        not _is_script and not start_judge_btn.value,
        mo.md("⏳ Review the hyperparameter table above, then click **🚀 Start Reward Judge Finetuning (Qwen3-VL-2B) & Push Public HF**."),
    )

    if hf_token_input.value.strip():
        os.environ["HF_TOKEN"] = hf_token_input.value.strip()
        os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token_input.value.strip()

    DATASET_DIR = REPO_DIR / "dataset" / "MedVR-3K"
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    _judge_file = DATASET_DIR / "judge.jsonl"
    _imgs_dir = DATASET_DIR / "imgs"

    def _count_missing_judge_images(ds_dir: Path) -> tuple[int, int, int]:
        if not (ds_dir / "judge.jsonl").exists():
            return 0, 0, -1
        _rows = 0
        _total_refs = 0
        _missing_refs = 0
        with open(ds_dir / "judge.jsonl", "r", encoding="utf-8") as _f:
            for _line in _f:
                if not _line.strip():
                    continue
                _rows += 1
                _obj = json.loads(_line)
                for _im in _obj.get("images", []):
                    _total_refs += 1
                    if not (ds_dir / _im).exists():
                        _missing_refs += 1
        return _rows, _total_refs, _missing_refs

    _need_download = not _judge_file.exists() or not _imgs_dir.exists()
    if not _need_download:
        _, _, _missing_cnt = _count_missing_judge_images(DATASET_DIR)
        _need_download = _missing_cnt != 0

    if _need_download:
        mo.output.replace(
            mo.md("📥 Downloading `judge.jsonl`, `judge_example.jsonl`, and `imgs/` from `JayceonHo/MedVR-3K`...")
        )
        snapshot_download(
            repo_id="JayceonHo/MedVR-3K",
            repo_type="dataset",
            local_dir=str(DATASET_DIR),
            allow_patterns=["judge.jsonl", "judge_example.jsonl", "imgs/*"],
            token=hf_token_input.value.strip() or None,
        )

    _judge_count, _total_img_refs, _missing_img_refs = _count_missing_judge_images(DATASET_DIR)
    if _missing_img_refs != 0:
        raise FileNotFoundError(
            f"Missing {_missing_img_refs}/{_total_img_refs} image(s) referenced in judge.jsonl under {DATASET_DIR}"
        )
    _local_img_files = sum(1 for _p in _imgs_dir.iterdir() if _p.is_file()) if _imgs_dir.exists() else 0

    mo.md(
        f"✅ **Judge dataset ready at `{_judge_file}`**\n"
        f"- Total `judge.jsonl` samples: `{_judge_count}`\n"
        f"- Images in `imgs/`: `{_local_img_files}` files on disk (`{_total_img_refs}` references, missing: `{_missing_img_refs}`)\n"
        f"- Sanity example file `judge_example.jsonl`: `{(DATASET_DIR / 'judge_example.jsonl').exists()}`"
    )
    return (DATASET_DIR,)


@app.cell
def _(
    DATASET_DIR,
    PAPER_JUDGE_CONFIG,
    REPO_DIR,
    find_latest_checkpoint,
    json,
    judge_bs_input,
    judge_epochs_input,
    judge_grad_accum_input,
    mo,
    run_swift_command,
    time,
    use_hf_source,
):
    _out_root = REPO_DIR / "output" / "judge_paper"
    _t0 = time.time()
    _bs = int(judge_bs_input.value)
    _ga = int(judge_grad_accum_input.value)
    _eval_bs = max(PAPER_JUDGE_CONFIG["per_device_eval_batch_size"], _bs)
    _epochs = int(judge_epochs_input.value)

    _cmd = [
        "swift",
        "sft",
        "--model",
        PAPER_JUDGE_CONFIG["base_model"],
        "--dataset",
        f"./{PAPER_JUDGE_CONFIG['dataset']}",
        "--load_from_cache_file",
        "true",
        "--output_dir",
        str(_out_root),
        "--split_dataset_ratio",
        str(PAPER_JUDGE_CONFIG["split_dataset_ratio"]),
        "--tuner_type",
        PAPER_JUDGE_CONFIG["tuner_type"],
        "--torch_dtype",
        PAPER_JUDGE_CONFIG["torch_dtype"],
        "--num_train_epochs",
        str(_epochs),
        "--per_device_train_batch_size",
        str(_bs),
        "--per_device_eval_batch_size",
        str(_eval_bs),
        "--attn_impl",
        PAPER_JUDGE_CONFIG["attn_impl"],
        "--padding_free",
        str(PAPER_JUDGE_CONFIG["padding_free"]).lower(),
        "--learning_rate",
        PAPER_JUDGE_CONFIG["learning_rate"],
        "--lora_rank",
        str(PAPER_JUDGE_CONFIG["lora_rank"]),
        "--lora_alpha",
        str(PAPER_JUDGE_CONFIG["lora_alpha"]),
        "--target_modules",
        PAPER_JUDGE_CONFIG["target_modules"],
        "--freeze_vit",
        str(PAPER_JUDGE_CONFIG["freeze_vit"]).lower(),
        "--freeze_aligner",
        str(PAPER_JUDGE_CONFIG["freeze_aligner"]).lower(),
        "--packing",
        str(PAPER_JUDGE_CONFIG["packing"]).lower(),
        "--gradient_checkpointing",
        str(PAPER_JUDGE_CONFIG["gradient_checkpointing"]).lower(),
        "--vit_gradient_checkpointing",
        str(PAPER_JUDGE_CONFIG["vit_gradient_checkpointing"]).lower(),
        "--gradient_accumulation_steps",
        str(_ga),
        "--eval_steps",
        str(PAPER_JUDGE_CONFIG["eval_steps"]),
        "--save_steps",
        str(PAPER_JUDGE_CONFIG["save_steps"]),
        "--save_total_limit",
        str(PAPER_JUDGE_CONFIG["save_total_limit"]),
        "--logging_steps",
        str(PAPER_JUDGE_CONFIG["logging_steps"]),
        "--max_length",
        str(PAPER_JUDGE_CONFIG["max_length"]),
        "--warmup_ratio",
        str(PAPER_JUDGE_CONFIG["warmup_ratio"]),
        "--dataset_num_proc",
        str(PAPER_JUDGE_CONFIG["dataset_num_proc"]),
        "--dataloader_num_workers",
        str(PAPER_JUDGE_CONFIG["dataloader_num_workers"]),
    ]
    if use_hf_source.value:
        _cmd.extend(["--use_hf", "true"])

    mo.output.replace(
        mo.md(
            f"🚀 Training **Reward Judge VLM** (`{PAPER_JUDGE_CONFIG['base_model']}`, "
            f"`epochs={_epochs}`, `bs={_bs}`, `grad_accum={_ga}`, `eff_bs={_bs * _ga}`, `lr={PAPER_JUDGE_CONFIG['learning_rate']}`)..."
        )
    )
    run_swift_command(
        _cmd,
        cwd=DATASET_DIR,
        extra_env={"NPROC_PER_NODE": "1"},
        log_file=REPO_DIR / "output" / "logs" / "judge_reward_paper.log",
    )
    judge_elapsed_sec = round(time.time() - _t0, 1)
    judge_checkpoint_dir = find_latest_checkpoint(_out_root)
    if not judge_checkpoint_dir:
        raise RuntimeError(f"Judge SFT completed but no checkpoint-* directory was found in {_out_root}")

    _meta = {
        **PAPER_JUDGE_CONFIG,
        "stage": "judge_reward_paper",
        "num_train_epochs": _epochs,
        "per_device_train_batch_size": _bs,
        "per_device_eval_batch_size": _eval_bs,
        "gradient_accumulation_steps": _ga,
        "effective_batch_size": _bs * _ga,
        "elapsed_sec": judge_elapsed_sec,
    }
    (judge_checkpoint_dir / "smart_med_training_config.json").write_text(
        json.dumps(_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    mo.md(
        f"✅ **Reward Judge VLM training completed (`{judge_elapsed_sec}s`)**\n"
        f"- **Checkpoint:** `{judge_checkpoint_dir}`"
    )
    return judge_checkpoint_dir, judge_elapsed_sec


@app.cell
def _(
    DATASET_DIR,
    PAPER_JUDGE_CONFIG,
    REPO_DIR,
    gc,
    hf_token_input,
    json,
    judge_checkpoint_dir,
    mo,
    pd,
    run_sanity_eval,
    snapshot_download,
    sys,
    torch,
    use_hf_source,
):
    sanity_rows = []
    if run_sanity_eval.value:
        _src_dir = str(REPO_DIR / "src")
        if _src_dir not in sys.path:
            sys.path.insert(0, _src_dir)
        from vlm_reward import VLMJudgeScorer

        _base_ref = PAPER_JUDGE_CONFIG["base_model"]
        if use_hf_source.value:
            _local_2b = REPO_DIR / "artifacts" / "Qwen3-VL-2B-Instruct"
            if not (_local_2b / "config.json").exists():
                mo.output.replace(
                    mo.md(f"📥 Downloading `{PAPER_JUDGE_CONFIG['base_model']}` from HF for sanity check...")
                )
                snapshot_download(
                    repo_id=PAPER_JUDGE_CONFIG["base_model"],
                    local_dir=str(_local_2b),
                    token=hf_token_input.value.strip() or None,
                )
            _base_ref = str(_local_2b)

        _ex_file = DATASET_DIR / "judge_example.jsonl"
        _samples = []
        if _ex_file.exists():
            with open(_ex_file, "r", encoding="utf-8") as _f:
                for _line in _f:
                    if _line.strip():
                        _samples.append(json.loads(_line))
        else:
            with open(DATASET_DIR / "judge.jsonl", "r", encoding="utf-8") as _f:
                for _i, _line in enumerate(_f):
                    if _i >= 5:
                        break
                    _obj = json.loads(_line)
                    _user_txt = _obj["messages"][1]["content"]
                    _samples.append(
                        {
                            "id": f"judge_{_i}",
                            "question": _user_txt[:300],
                            "response": _obj["messages"][2]["content"],
                            "image": _obj["images"][0] if _obj.get("images") else None,
                        }
                    )

        mo.output.replace(mo.md("🔎 Running `VLMJudgeScorer` sanity check (1..5 logits)..."))
        _scorer = VLMJudgeScorer(
            lora=str(judge_checkpoint_dir),
            base=_base_ref,
            image_root=str(DATASET_DIR),
            verbose=False,
        )
        for _idx, _row in enumerate(_samples[:5]):
            _res = _scorer.score(_row.get("question", ""), _row.get("response", ""), _row.get("image"))
            _dims = _res["dims"] or [None, None, None]
            sanity_rows.append(
                {
                    "id": _row.get("id", _idx),
                    "scorable": _res["scorable"],
                    "logic_consistency": round(_dims[0], 3) if _dims[0] is not None else None,
                    "factual_correctness": round(_dims[1], 3) if _dims[1] is not None else None,
                    "image_alignment": round(_dims[2], 3) if _dims[2] is not None else None,
                    "combined_reward": round(_res["reward"], 4) if _res["reward"] is not None else None,
                }
            )
        del _scorer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    sanity_df = pd.DataFrame(sanity_rows)
    _view = (
        mo.vstack([mo.md("### Sanity Check: `VLMJudgeScorer` (`MedVLMReward`)"), mo.ui.table(sanity_df)])
        if sanity_rows
        else mo.md("ℹ️ Skipped judge sanity check.")
    )
    _view
    return (sanity_df,)


@app.cell
def _(
    PAPER_JUDGE_CONFIG,
    hf_judge_repo,
    hf_private,
    hf_token_input,
    hf_un_input,
    judge_checkpoint_dir,
    judge_elapsed_sec,
    mo,
    push_folder_to_hf,
    push_to_hf,
):
    judge_hf_url = ""
    _token = hf_token_input.value.strip()
    _un = hf_un_input.value.strip()
    _repo = hf_judge_repo.value.strip()

    if push_to_hf.value:
        if not _token or not _un:
            raise RuntimeError("Missing `HF_TOKEN` or `HF_UN` (from `.env` or form) to push to HuggingFace.")
        _repo_id = _repo if "/" in _repo else f"{_un}/{_repo}"
        mo.output.replace(
            mo.md(f"☁️ Uploading Reward Judge LoRA to `{_repo_id}` (public={not hf_private.value})...")
        )
        judge_hf_url = push_folder_to_hf(
            judge_checkpoint_dir,
            _repo_id,
            _token,
            bool(hf_private.value),
            "Upload SMART-Med Reward Judge VLM (Qwen3-VL-2B-Instruct, 10 epochs) LoRA checkpoint",
            base_model_id=PAPER_JUDGE_CONFIG["base_model"],
        )

    mo.md(
        f"## Summary: Reward Judge VLM Finetuning\n"
        f"- **Base Model:** `{PAPER_JUDGE_CONFIG['base_model']}`\n"
        f"- **Local Checkpoint:** `{judge_checkpoint_dir}`\n"
        f"- **Elapsed Time:** `{judge_elapsed_sec}s`\n"
        f"- **Visibility:** `{'Private' if hf_private.value else 'Public'}`\n"
        f"- **HuggingFace URL:** {judge_hf_url or 'Not pushed'}\n\n"
        f"Use this repository as the `Judge Adapter` in `grpo_paper_molab.py`."
    )
    return (judge_hf_url,)


if __name__ == "__main__":
    app.run()
