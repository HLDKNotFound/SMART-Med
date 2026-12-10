# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "torch>=2.6.0",
#     "transformers>=4.57.0",
#     "modelscope>=1.37.1",
#     "peft>=0.14.0",
#     "accelerate",
#     "ms-swift==4.6.2",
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

    import json
    import random
    import re
    import subprocess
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

    REPO_DIR = Path(__file__).resolve().parent

    _env_candidates = [
        *[parent / ".env" for parent in (REPO_DIR, *REPO_DIR.parents)],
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
        "HF_UN": str(_parsed_env.get("HF_UN") or os.environ.get("HF_UN") or "HLDKNotFound"),
    }

    PAPER_SFT_CONFIG = {
        "base_model": "Qwen/Qwen3-VL-4B-Instruct",
        "tuner_type": "lora",
        "target_modules": "all-linear",
        "lora_rank": 16,
        "lora_alpha": 32,
        "torch_dtype": "bfloat16",
        "total_epochs": 5,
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
        "eval_save_dataset_fraction": 0.2,
        "save_total_limit": 5,
        "logging_steps": 25,
        "dataset_num_proc": 4,
        "dataloader_num_workers": 4,
        "per_device_train_batch_size": 2,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 24,
        "seed": 42,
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
        proc = None
        log_fh = open(log_file, "w", encoding="utf-8") if log_file else None
        try:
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
            if proc is not None:
                proc.wait()
        ret = proc.returncode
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
                    except Exception as exc:
                        print(f"Warning: failed to read {cfg_name} while resolving base model id: {exc}")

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
            except Exception as exc:
                print(f"Warning: failed to sanitize adapter_config.json in {local_dir}: {exc}")

        readme_path = local_dir / "README.md"
        if readme_path.exists():
            text = readme_path.read_text(encoding="utf-8")
            m = re.match(r"^\ufeff?---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n(.*))?$", text, re.DOTALL)
            if m:
                frontmatter_str, body = m.group(1), m.group(2) or ""
                meta = yaml.safe_load(frontmatter_str)
                if isinstance(meta, dict):
                    bm = meta.get("base_model")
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

                    # HF "base_model:<kind>:<path>" tags carry raw local cache paths; rewrite to HF IDs.
                    tags = meta.get("tags")
                    if isinstance(tags, list):
                        new_tags = []
                        for tag in tags:
                            s = str(tag).strip()
                            tag_m = re.match(r"^(base_model:[a-z0-9]+:)(.+)$", s)
                            if tag_m:
                                res = _resolve_hf_model_id(tag_m.group(2), fallback_id)
                                if res:
                                    s = f"{tag_m.group(1)}{res}"
                            if s and s not in new_tags:
                                new_tags.append(s)
                        meta["tags"] = new_tags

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
        def _redact(value):
            if isinstance(value, dict):
                return {k: None if k.lower() in {"hf_token", "hub_token", "api_key", "password", "access_token"} else _redact(v)
                        for k, v in value.items()}
            if isinstance(value, list):
                return [_redact(v) for v in value]
            return value
        _args_path = Path(local_dir) / "args.json"
        if _args_path.exists():
            _args_path.write_text(json.dumps(_redact(json.loads(_args_path.read_text())), indent=2))
        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
        api.upload_folder(
            folder_path=str(local_dir),
            ignore_patterns=["optimizer.pt", "rng_state*.pth", "training_args.bin", "scheduler.pt"],
            delete_patterns=["optimizer.pt", "rng_state*.pth", "training_args.bin", "scheduler.pt"],
            repo_id=repo_id,
            repo_type="model",
            commit_message=commit_msg,
        )
        return f"https://huggingface.co/{repo_id}"

    return (
        random,
        ENV_DEFAULTS,
        PAPER_SFT_CONFIG,
        Path,
        REPO_DIR,
        find_latest_checkpoint,
        json,
        mo,
        os,
        pd,
        push_folder_to_hf,
        run_swift_command,
        snapshot_download,
        time,
        torch,
    )


@app.cell
def _(ENV_DEFAULTS, PAPER_SFT_CONFIG, mo, torch):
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
    hf_sft_repo = mo.ui.text(
        value="HLDKNotFound/SMART-Med-Qwen3-VL-4B-MedVR-Curriculum",
        label="HuggingFace SFT Repository Name",
    )
    hf_private = mo.ui.switch(value=False, label="Private Repo (Off = Public)")
    push_to_hf = mo.ui.switch(value=True, label="Auto-Push Trained Checkpoint to HuggingFace")
    use_hf_source = mo.ui.switch(value=True, label="Download Base Model from HuggingFace (--use_hf true)")

    sft_bs_input = mo.ui.number(
        start=1,
        stop=64,
        value=PAPER_SFT_CONFIG["per_device_train_batch_size"],
        step=1,
        label="Per-Device Batch Size (default: 2)",
    )
    sft_grad_accum_input = mo.ui.number(
        start=1,
        stop=64,
        value=PAPER_SFT_CONFIG["gradient_accumulation_steps"],
        step=1,
        label="Gradient Accumulation (default: 24)",
    )
    sft_epochs_input = mo.ui.number(
        start=1,
        stop=20,
        value=PAPER_SFT_CONFIG["total_epochs"],
        step=1,
        label="Total Epochs (paper: 5)",
    )

    sft_dataset_input = mo.ui.dropdown(options=["sft.jsonl", "sft_answer.jsonl"], value="sft.jsonl", label="MedVR-3K training targets")
    start_sft_btn = mo.ui.run_button(label="🚀 Start MedVR-3K Curriculum SFT")

    _hp_rows = [
        {"Parameter": "Base Model", "Value": PAPER_SFT_CONFIG["base_model"], "Source": "Paper Appendix A"},
        {"Parameter": "Framework", "Value": "ms-swift (`swift sft`)", "Source": "Paper Appendix A"},
        {"Parameter": "Tuner / Target", "Value": "LoRA (`all-linear`), freeze ViT & Aligner", "Source": "Paper Appendix A + sft.sh"},
        {"Parameter": "LoRA Rank / Alpha", "Value": f"r={PAPER_SFT_CONFIG['lora_rank']}, alpha={PAPER_SFT_CONFIG['lora_alpha']}", "Source": "scripts/sft.sh"},
        {"Parameter": "Precision / Attn", "Value": f"{PAPER_SFT_CONFIG['torch_dtype']} / {PAPER_SFT_CONFIG['attn_impl']}", "Source": "scripts/sft.sh"},
        {"Parameter": "Total Epochs / LR", "Value": f"{PAPER_SFT_CONFIG['total_epochs']} epochs / lr={PAPER_SFT_CONFIG['learning_rate']}", "Source": "Paper Appendix A"},
        {"Parameter": "Training Schedule", "Value": "Each epoch ordered by difficulty; seeded shuffle within each level; fixed 5% validation", "Source": "Explicit curriculum approximation"},
        {"Parameter": "Warmup / Max Length", "Value": f"warmup={PAPER_SFT_CONFIG['warmup_ratio']} / max_len={PAPER_SFT_CONFIG['max_length']}", "Source": "scripts/sft.sh"},
        {"Parameter": "Batch Size", "Value": "train=2, eval=1, grad accumulation=24; effective batch=48 on one GPU", "Source": "Memory-conscious default"},
    ]

    mo.vstack(
        [
            mo.md(
                f"## SMART-Med — MedVR-3K Curriculum SFT\n"
                f"- **GPU:** `{_gpu_name}` (`{_vram_gb} GB VRAM`)\n"
                f"- **Env:** {_env_status}"
            ),
            mo.ui.table(_hp_rows),
            mo.md("### HuggingFace Hub Configuration (Public Repo)"),
            mo.hstack([hf_token_input, hf_un_input, hf_sft_repo], wrap=True),
            mo.hstack([push_to_hf, hf_private, use_hf_source], wrap=True),
            mo.md("### Dataset, Batch Size & Training Schedule"),
            sft_dataset_input,
            mo.hstack([sft_bs_input, sft_grad_accum_input, sft_epochs_input], wrap=True),
            start_sft_btn,
        ]
    )
    return (
        hf_private,
        hf_sft_repo,
        hf_token_input,
        hf_un_input,
        push_to_hf,
        sft_bs_input,
        sft_dataset_input,
        sft_epochs_input,
        sft_grad_accum_input,
        start_sft_btn,
        use_hf_source,
    )


@app.cell
def _(
    random,
    PAPER_SFT_CONFIG,
    REPO_DIR,
    hf_token_input,
    json,
    mo,
    os,
    sft_dataset_input,
    snapshot_download,
    start_sft_btn,
):
    _is_script = mo.app_meta().mode == "script"
    mo.stop(not _is_script and not start_sft_btn.value, mo.md("Review the settings, then start training."))
    if hf_token_input.value.strip():
        os.environ["HF_TOKEN"] = hf_token_input.value.strip()
        os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token_input.value.strip()

    DATASET_DIR = REPO_DIR / "dataset" / "MedVR-3K"
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    _dataset_repo = "JayceonHo/MedVR-3K"
    _revision = os.environ.get("SMART_MED_MEDVR_REVISION", "main")
    snapshot_download(
        repo_id=_dataset_repo, repo_type="dataset", revision=_revision,
        local_dir=str(DATASET_DIR), allow_patterns=["sft.jsonl", "sft_answer.jsonl", "imgs/*"],
        token=hf_token_input.value.strip() or None,
    )
    _source = DATASET_DIR / sft_dataset_input.value
    _rows = [json.loads(line) for line in _source.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(_rows) < 20:
        raise ValueError("MedVR-3K must contain at least 20 rows for a 5% validation split")
    _counts = {}
    for _row in _rows:
        _quality = _row.get("quality_eval") or {}
        _difficulty = _quality.get("difficulty")
        if _difficulty is None:
            _difficulty = (_quality.get("scores_raw") or {}).get("difficulty")
        if isinstance(_difficulty, bool) or not isinstance(_difficulty, int) or not 0 <= _difficulty <= 5:
            raise ValueError(f"Missing or invalid difficulty: {_difficulty!r}")
        _counts[str(_difficulty)] = _counts.get(str(_difficulty), 0) + 1
        if not _row.get("messages") or not _row.get("images"):
            raise ValueError("Each example must contain messages and images")
        for _image in _row["images"]:
            _path = (DATASET_DIR / _image).resolve()
            if not _path.is_relative_to(DATASET_DIR.resolve()) or not _path.is_file():
                raise FileNotFoundError(f"Missing or invalid image: {_image}")
    _indices = list(range(len(_rows)))
    random.Random(PAPER_SFT_CONFIG["seed"]).shuffle(_indices)
    _val_count = max(1, int(len(_rows) * 0.05))
    _val_ids = set(_indices[:_val_count])
    _validation = [_row for _i, _row in enumerate(_rows) if _i in _val_ids]
    _train = [_row for _i, _row in enumerate(_rows) if _i not in _val_ids]
    random.Random(PAPER_SFT_CONFIG["seed"]).shuffle(_train)
    _train.sort(key=lambda row: (row.get("quality_eval") or {}).get("difficulty", (row.get("quality_eval") or {}).get("scores_raw", {}).get("difficulty")))
    for _name, _split in (("curriculum_train.jsonl", _train), ("curriculum_validation.jsonl", _validation)):
        (DATASET_DIR / _name).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in _split), encoding="utf-8")
    curriculum_plan = {
        "dataset_repo": _dataset_repo, "revision": _revision, "source": sft_dataset_input.value,
        "train_count": len(_train), "val_count": len(_validation), "difficulty_counts": _counts,
        "validation_fraction_requested": 0.05, "seed": PAPER_SFT_CONFIG["seed"],
        "schedule": "ascending difficulty within each epoch; seeded shuffle within each difficulty group",
    }
    mo.md(f"MedVR-3K `{sft_dataset_input.value}`: {len(_train)} train, {len(_validation)} validation; difficulty counts: `{_counts}`.")
    return DATASET_DIR, curriculum_plan


@app.cell
def _(
    Path,
    DATASET_DIR,
    PAPER_SFT_CONFIG,
    REPO_DIR,
    curriculum_plan,
    find_latest_checkpoint,
    json,
    mo,
    run_swift_command,
    sft_bs_input,
    sft_epochs_input,
    sft_grad_accum_input,
    time,
    use_hf_source,
):
    _ep = int(sft_epochs_input.value)
    _bs = int(sft_bs_input.value)
    _ga = int(sft_grad_accum_input.value)
    _eval_bs = PAPER_SFT_CONFIG["per_device_eval_batch_size"]

    # Round up 20% of one training-set pass to a whole optimizer step.
    # Each optimizer step processes approximately _bs * _ga samples on one GPU.
    _total_steps = max(1, -(-(_ep * curriculum_plan["train_count"]) // (_bs * _ga)))
    _eval_steps = max(1, int(-(-(curriculum_plan["train_count"] * PAPER_SFT_CONFIG["eval_save_dataset_fraction"]) // (_bs * _ga))))

    _t_all = time.time()
    _out_dir = REPO_DIR / "output" / "sft_paper"
    _train_file = "./curriculum_train.jsonl"
    _val_file = "./curriculum_validation.jsonl"

    _cmd = [
        "swift",
        "sft",
        "--model",
        PAPER_SFT_CONFIG["base_model"],
        "--dataset",
        _train_file,
        "--val_dataset",
        _val_file,
        "--load_from_cache_file",
        "true",
        "--output_dir",
        str(_out_dir),
        "--tuner_type",
        PAPER_SFT_CONFIG["tuner_type"],
        "--torch_dtype",
        PAPER_SFT_CONFIG["torch_dtype"],
        "--num_train_epochs",
        str(_ep),
        "--per_device_train_batch_size",
        str(_bs),
        "--per_device_eval_batch_size",
        str(_eval_bs),
        "--attn_impl",
        PAPER_SFT_CONFIG["attn_impl"],
        "--padding_free",
        str(PAPER_SFT_CONFIG["padding_free"]).lower(),
        "--learning_rate",
        PAPER_SFT_CONFIG["learning_rate"],
        "--lora_rank",
        str(PAPER_SFT_CONFIG["lora_rank"]),
        "--lora_alpha",
        str(PAPER_SFT_CONFIG["lora_alpha"]),
        "--target_modules",
        PAPER_SFT_CONFIG["target_modules"],
        "--freeze_vit",
        str(PAPER_SFT_CONFIG["freeze_vit"]).lower(),
        "--freeze_aligner",
        str(PAPER_SFT_CONFIG["freeze_aligner"]).lower(),
        "--packing",
        str(PAPER_SFT_CONFIG["packing"]).lower(),
        "--gradient_checkpointing",
        str(PAPER_SFT_CONFIG["gradient_checkpointing"]).lower(),
        "--vit_gradient_checkpointing",
        str(PAPER_SFT_CONFIG["vit_gradient_checkpointing"]).lower(),
        "--gradient_accumulation_steps",
        str(_ga),
        "--eval_steps",
        str(_eval_steps),
        "--save_steps",
        str(_eval_steps),
        "--save_total_limit",
        str(PAPER_SFT_CONFIG["save_total_limit"]),
        "--logging_steps",
        str(PAPER_SFT_CONFIG["logging_steps"]),
        "--max_length",
        str(PAPER_SFT_CONFIG["max_length"]),
        "--warmup_ratio",
        str(PAPER_SFT_CONFIG["warmup_ratio"]),
        "--dataset_num_proc",
        str(PAPER_SFT_CONFIG["dataset_num_proc"]),
        "--dataloader_num_workers",
        str(PAPER_SFT_CONFIG["dataloader_num_workers"]),
        "--dataset_shuffle",
        "false",
        "--train_dataloader_shuffle",
        "false",
        "--eval_strategy", "steps",
        "--save_strategy", "steps",
        "--load_best_model_at_end", "true",
        "--metric_for_best_model", "loss",
        "--greater_is_better", "false",
        "--seed",
        str(PAPER_SFT_CONFIG["seed"]),
    ]

    if use_hf_source.value:
        _cmd.extend(["--use_hf", "true"])

    mo.output.replace(
        mo.md(
            f"🚀 Running **MedVR-3K Curriculum SFT** (`{curriculum_plan['train_count']}` train samples + "
            f"`{curriculum_plan['val_count']}` validation samples, `{_ep}` epochs, "
            f"`{_total_steps}` steps, `bs={_bs}`, `grad_accum={_ga}`, `eff_bs={_bs * _ga}`, "
            f"`lr={PAPER_SFT_CONFIG['learning_rate']}`, validation & save every `{_eval_steps}` steps)..."
        )
    )
    run_swift_command(
        _cmd,
        cwd=DATASET_DIR,
        extra_env={"NPROC_PER_NODE": "1"},
        log_file=REPO_DIR / "output" / "logs" / "sft_paper.log",
    )
    _last_checkpoint = find_latest_checkpoint(_out_dir)
    if _last_checkpoint is None or _last_checkpoint.stat().st_mtime < _t_all:
        raise RuntimeError("This training run did not write a new checkpoint")
    _state = json.loads((_last_checkpoint / "trainer_state.json").read_text())
    _best_ref = _state.get("best_model_checkpoint")
    sft_checkpoint_dir = Path(_best_ref) if _best_ref else _last_checkpoint
    if not (sft_checkpoint_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Selected checkpoint does not exist: {sft_checkpoint_dir}")
    if not sft_checkpoint_dir:
        raise RuntimeError(f"SFT finished but no checkpoint-* directory was found in {_out_dir}")
    sft_elapsed_sec = round(time.time() - _t_all, 1)

    _meta = {
        **PAPER_SFT_CONFIG,
        "stage": "sft_medvr_curriculum",
        "curriculum": curriculum_plan,
        "dataset_repo": curriculum_plan["dataset_repo"],
        "selection_metric": "validation loss; paired answer accuracy must be evaluated separately",
        "total_epochs": _ep,
        "per_device_train_batch_size": _bs,
        "per_device_eval_batch_size": _eval_bs,
        "gradient_accumulation_steps": _ga,
        "effective_batch_size": _bs * _ga,
        "total_steps": _total_steps,
        "eval_steps": _eval_steps,
        "save_steps": _eval_steps,
        "train_file": _train_file,
        "val_file": _val_file,
        "train_count": curriculum_plan["train_count"],
        "val_count": curriculum_plan["val_count"],
        "elapsed_sec": sft_elapsed_sec,
    }
    (sft_checkpoint_dir / "smart_med_training_config.json").write_text(
        json.dumps(_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (sft_checkpoint_dir / "pipeline_status.json").write_text(json.dumps({
        "training_status": "completed", "evaluation_status": "pending_paired_evaluation",
        "protocol": "medvr-difficulty-curriculum-v1", "dataset_repo": curriculum_plan["dataset_repo"],
        "selected_checkpoint": sft_checkpoint_dir.name,
    }, indent=2))

    mo.vstack(
        [
            mo.md(f"✅ **MedVR-3K curriculum SFT training completed (`{sft_elapsed_sec}s`)** — Selected Checkpoint: `{sft_checkpoint_dir}`"),
            mo.md(
                f"Train: `{curriculum_plan['train_count']}` samples (difficulty-ordered, shuffled within levels) | "
                f"Val: `{curriculum_plan['val_count']}` samples (random 5% split)"
            ),
        ]
    )
    return sft_checkpoint_dir, sft_elapsed_sec


@app.cell
def _(
    PAPER_SFT_CONFIG,
    hf_private,
    hf_sft_repo,
    hf_token_input,
    hf_un_input,
    mo,
    push_folder_to_hf,
    push_to_hf,
    sft_checkpoint_dir,
    sft_elapsed_sec,
):
    sft_hf_url = ""
    _token = hf_token_input.value.strip()
    _un = hf_un_input.value.strip()
    _repo = hf_sft_repo.value.strip()

    if push_to_hf.value:
        if not _token or not _un:
            raise RuntimeError("Missing `HF_TOKEN` or `HF_UN` (from `.env` or input form) to push to HuggingFace.")
        _repo_id = _repo if "/" in _repo else f"{_un}/{_repo}"
        mo.output.replace(mo.md(f"☁️ Uploading SFT LoRA adapter to `{_repo_id}` (public={not hf_private.value})..."))
        sft_hf_url = push_folder_to_hf(
            sft_checkpoint_dir,
            _repo_id,
            _token,
            bool(hf_private.value),
            "Upload SMART-Med MedVR-3K difficulty curriculum SFT LoRA checkpoint",
            base_model_id=PAPER_SFT_CONFIG["base_model"],
        )

    mo.md(
        f"## Summary: MedVR-3K Curriculum SFT\n"
        f"- **Base Model:** `{PAPER_SFT_CONFIG['base_model']}`\n"
        f"- **Local Checkpoint:** `{sft_checkpoint_dir}`\n"
        f"- **Elapsed Time:** `{sft_elapsed_sec}s`\n"
        f"- **Visibility:** `{'Private' if hf_private.value else 'Public'}`\n"
        f"- **HuggingFace URL:** {sft_hf_url or 'Not pushed'}"
    )
    return (sft_hf_url,)


if __name__ == "__main__":
    app.run()
