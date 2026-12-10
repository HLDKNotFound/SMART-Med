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
#     "trl>=0.15,<1.0",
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

    PAPER_GRPO_CONFIG = {
        "base_model": "Qwen/Qwen3-VL-4B-Instruct",
        "judge_base_model": "Qwen/Qwen3-VL-2B-Instruct",
        "dataset": "grpo.jsonl",
        "tuner_type": "lora",
        "lora_rank": 16,
        "lora_alpha": 32,
        "torch_dtype": "bfloat16",
        "attn_impl": "sdpa",
        "num_train_epochs": 1,  # Paper Appendix A: 1 epoch
        "learning_rate": "1e-6",  # Paper Appendix A: 1e-6
        "num_generations": 6,  # Paper Appendix A: G=6
        "per_device_train_batch_size": 6,  # Must be divisible by num_generations on 1 GPU
        "per_device_eval_batch_size": 6,
        "gradient_accumulation_steps": 3,  # Paper Appendix A: ga=3
        "max_completion_length": 768,
        "temperature": 1.0,
        "beta": "0.001",
        "num_iterations": 1,
        "warmup_ratio": 0.05,
        "split_dataset_ratio": 0.1,
        "eval_steps": 20,
        "save_steps": 20,
        "save_total_limit": 5,
        "logging_steps": 10,
        "dataloader_num_workers": 4,
        "reward_funcs": ["medical_vqa_acc", "medical_vqa_format", "medical_vqa_judge"],
        "reward_weights": "1 2 1",
        "judge_batch_size": 6,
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

    def _unwrap_adapter_dir(root: Path) -> Path:
        if (root / "adapter_config.json").exists():
            return root
        nested = find_latest_checkpoint(root)
        if nested and (nested / "adapter_config.json").exists():
            return nested
        raise FileNotFoundError(f"Could not find adapter_config.json inside {root}")

    def _normalize_hf_repo_spec(spec: str, hf_un: str) -> str:
        clean = spec.strip()
        m_url = re.match(r"^https?://huggingface\.co/([^/\s]+/[^/\s?#]+)", clean)
        if m_url:
            return m_url.group(1).rstrip("/")
        if "/" in clean:
            return clean
        return f"{hf_un}/{clean}" if hf_un else clean

    def resolve_adapter_from_hf_or_local(spec: str, hf_un: str, cache_dir: Path, token: str) -> Path:
        """Resolve a local LoRA directory or download a HuggingFace LoRA repo locally."""
        clean = spec.strip()
        if not clean:
            raise ValueError("Adapter source cannot be empty.")
        for candidate in (Path(clean), REPO_DIR / clean, REPO_DIR.parent / clean):
            if candidate.exists():
                return _unwrap_adapter_dir(candidate.resolve())

        repo_id = _normalize_hf_repo_spec(clean, hf_un)
        cache_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=repo_id,
            repo_type="model",
            local_dir=str(cache_dir),
            token=token or None,
        )
        return _unwrap_adapter_dir(cache_dir)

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
                if len(lines) % 10 == 0 or "loss" in line.lower() or "reward" in line.lower() or "error" in line.lower():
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
        PAPER_GRPO_CONFIG,
        Path,
        REPO_DIR,
        find_latest_checkpoint,
        json,
        mo,
        os,
        pd,
        push_folder_to_hf,
        resolve_adapter_from_hf_or_local,
        run_swift_command,
        snapshot_download,
        time,
        torch,
    )


@app.cell
def _(ENV_DEFAULTS, PAPER_GRPO_CONFIG, mo, torch):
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
    _un_prefix = f"{ENV_DEFAULTS['HF_UN']}/" if ENV_DEFAULTS["HF_UN"] else ""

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
    sft_adapter_source = mo.ui.text(
        value=f"{_un_prefix}SMART-Med-Qwen3-VL-4B-SFT",
        label="SFT LoRA Repo on HuggingFace (or local path)",
        placeholder="username/SMART-Med-Qwen3-VL-4B-SFT",
    )
    judge_adapter_source = mo.ui.text(
        value=f"{_un_prefix}SMART-Med-Qwen3-VL-2B-Judge",
        label="Reward Judge LoRA Repo on HuggingFace (or local path)",
        placeholder="username/SMART-Med-Qwen3-VL-2B-Judge",
    )
    hf_grpo_repo = mo.ui.text(
        value="SMART-Med-Qwen3-VL-4B-GRPO",
        label="Target HuggingFace GRPO Repository Name",
    )
    hf_private = mo.ui.switch(value=False, label="Private Repo (Off = Public)")
    push_to_hf = mo.ui.switch(value=True, label="Auto-Push Public Repo to HuggingFace")
    use_hf_source = mo.ui.switch(value=True, label="Download Base Models from HuggingFace (--use_hf true)")

    grpo_bs_input = mo.ui.number(
        start=6,
        stop=48,
        value=PAPER_GRPO_CONFIG["per_device_train_batch_size"],
        step=6,
        label="Per-Device BS (must be divisible by num_generations=6)",
    )
    grpo_grad_accum_input = mo.ui.number(
        start=1,
        stop=32,
        value=PAPER_GRPO_CONFIG["gradient_accumulation_steps"],
        step=1,
        label="Gradient Accumulation (Paper Appendix A: 3)",
    )
    judge_bs_input = mo.ui.number(
        start=1,
        stop=24,
        value=PAPER_GRPO_CONFIG["judge_batch_size"],
        step=1,
        label="JUDGE_BATCH_SIZE (96GB: 6)",
    )

    start_grpo_btn = mo.ui.run_button(
        label="🚀 Download HF Weights & Start GRPO (SMART-Med Paper)"
    )

    _hp_rows = [
        {"Parameter": "Policy Base Model", "Value": PAPER_GRPO_CONFIG["base_model"], "Source": "Paper Appendix A"},
        {"Parameter": "Initial Policy Adapter", "Value": "SFT LoRA downloaded from HuggingFace", "Source": "Paper Sec 3.2 & Appendix A"},
        {"Parameter": "Frozen Reward Judge", "Value": f"{PAPER_GRPO_CONFIG['judge_base_model']} + Judge LoRA (HF)", "Source": "Paper Appendix A"},
        {"Parameter": "Dataset", "Value": "JayceonHo/MedVR-3K (`grpo.jsonl`, 494 high-diff samples)", "Source": "Paper Appendix A"},
        {"Parameter": "LoRA Rank / Alpha", "Value": f"r={PAPER_GRPO_CONFIG['lora_rank']}, alpha={PAPER_GRPO_CONFIG['lora_alpha']} (bf16)", "Source": "Paper Appendix A + grpo.sh"},
        {"Parameter": "Epochs / LR", "Value": f"{PAPER_GRPO_CONFIG['num_train_epochs']} epoch / lr={PAPER_GRPO_CONFIG['learning_rate']}", "Source": "Paper Appendix A"},
        {"Parameter": "Generations (G) / Grad Accum", "Value": f"G={PAPER_GRPO_CONFIG['num_generations']} / grad_accum={PAPER_GRPO_CONFIG['gradient_accumulation_steps']}", "Source": "Paper Appendix A"},
        {"Parameter": "KL Beta / Temp / Max Comp", "Value": f"beta={PAPER_GRPO_CONFIG['beta']} / temp={PAPER_GRPO_CONFIG['temperature']} / max_comp={PAPER_GRPO_CONFIG['max_completion_length']}", "Source": "scripts/grpo.sh"},
        {"Parameter": "Reward Funcs & Weights", "Value": f"{', '.join(PAPER_GRPO_CONFIG['reward_funcs'])} ({PAPER_GRPO_CONFIG['reward_weights']})", "Source": "Paper Eq. 4-7 + grpo.sh"},
    ]

    mo.vstack(
        [
            mo.md(
                f"## SMART-Med — GRPO Reinforcement Learning (Paper Standards)\n"
                f"- **GPU:** `{_gpu_name}` (`{_vram_gb} GB VRAM` — hosts 4B Policy + frozen 2B Judge simultaneously)\n"
                f"- **Env:** {_env_status}\n"
                f"- **Pipeline:** Downloads your SFT LoRA and Reward Judge LoRA weights from HuggingFace, "
                f"then runs **GRPO** on the 494 high-difficulty samples in `grpo.jsonl` using Paper Appendix A hyperparameters."
            ),
            mo.ui.table(_hp_rows),
            mo.md("### HuggingFace Weights & Output Repository"),
            mo.hstack([hf_token_input, hf_un_input, hf_grpo_repo], wrap=True),
            mo.hstack([sft_adapter_source, judge_adapter_source], wrap=True),
            mo.hstack([push_to_hf, hf_private, use_hf_source], wrap=True),
            mo.md("### Single-GPU Batch Configuration (RTX PRO 6000 96GB)"),
            mo.hstack([grpo_bs_input, grpo_grad_accum_input, judge_bs_input], wrap=True),
            start_grpo_btn,
        ]
    )
    return (
        grpo_bs_input,
        grpo_grad_accum_input,
        hf_grpo_repo,
        hf_private,
        hf_token_input,
        hf_un_input,
        judge_adapter_source,
        judge_bs_input,
        push_to_hf,
        sft_adapter_source,
        start_grpo_btn,
        use_hf_source,
    )


@app.cell
def _(
    PAPER_GRPO_CONFIG,
    Path,
    REPO_DIR,
    hf_token_input,
    hf_un_input,
    json,
    judge_adapter_source,
    mo,
    os,
    resolve_adapter_from_hf_or_local,
    sft_adapter_source,
    snapshot_download,
    start_grpo_btn,
    use_hf_source,
):
    _is_script = mo.app_meta().mode == "script"
    mo.stop(
        not _is_script and not start_grpo_btn.value,
        mo.md("⏳ Verify the HuggingFace SFT/Judge repo names above, then click **🚀 Download HF Weights & Start GRPO (SMART-Med Paper)**."),
    )

    _token = hf_token_input.value.strip()
    _un = hf_un_input.value.strip()
    if _token:
        os.environ["HF_TOKEN"] = _token
        os.environ["HUGGING_FACE_HUB_TOKEN"] = _token

    DATASET_DIR = REPO_DIR / "dataset" / "MedVR-3K"
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    _grpo_file = DATASET_DIR / "grpo.jsonl"
    _imgs_dir = DATASET_DIR / "imgs"

    def _count_missing_grpo_images(ds_dir: Path) -> tuple[int, int, int]:
        if not (ds_dir / "grpo.jsonl").exists():
            return 0, 0, -1
        _rows = 0
        _total_refs = 0
        _missing_refs = 0
        with open(ds_dir / "grpo.jsonl", "r", encoding="utf-8") as _f:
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

    _need_download = not _grpo_file.exists() or not _imgs_dir.exists()
    if not _need_download:
        _, _, _missing_cnt = _count_missing_grpo_images(DATASET_DIR)
        _need_download = _missing_cnt != 0

    if _need_download:
        mo.output.replace(mo.md("📥 Downloading `grpo.jsonl` and `imgs/` from `JayceonHo/MedVR-3K`..."))
        snapshot_download(
            repo_id="JayceonHo/MedVR-3K",
            repo_type="dataset",
            local_dir=str(DATASET_DIR),
            allow_patterns=["grpo.jsonl", "imgs/*"],
            token=_token or None,
        )

    _grpo_count, _total_img_refs, _missing_img_refs = _count_missing_grpo_images(DATASET_DIR)
    if _missing_img_refs != 0:
        raise FileNotFoundError(
            f"Missing {_missing_img_refs}/{_total_img_refs} image(s) referenced in grpo.jsonl under {DATASET_DIR}"
        )

    mo.output.replace(mo.md("📥 Downloading SFT LoRA & Reward Judge LoRA weights from HuggingFace..."))
    resolved_sft_dir = resolve_adapter_from_hf_or_local(
        sft_adapter_source.value,
        _un,
        REPO_DIR / "artifacts" / "hf_sft_lora",
        _token,
    )
    resolved_judge_dir = resolve_adapter_from_hf_or_local(
        judge_adapter_source.value,
        _un,
        REPO_DIR / "artifacts" / "hf_judge_lora",
        _token,
    )

    judge_base_model_ref = PAPER_GRPO_CONFIG["judge_base_model"]
    if use_hf_source.value:
        _local_2b = REPO_DIR / "artifacts" / "Qwen3-VL-2B-Instruct"
        if not (_local_2b / "config.json").exists():
            mo.output.replace(
                mo.md(f"📥 Downloading `{PAPER_GRPO_CONFIG['judge_base_model']}` from HuggingFace for MedVLMReward...")
            )
            snapshot_download(
                repo_id=PAPER_GRPO_CONFIG["judge_base_model"],
                local_dir=str(_local_2b),
                token=_token or None,
            )
        judge_base_model_ref = str(_local_2b)

    mo.md(
        f"✅ **GRPO Dataset & HuggingFace Adapters Ready**\n"
        f"- **Dataset `grpo.jsonl` (high-difficulty):** `{_grpo_count}` samples (`{_total_img_refs}` image refs, missing: `{_missing_img_refs}`)\n"
        f"- **SFT LoRA Adapter:** `{resolved_sft_dir}`\n"
        f"- **Judge VLM Base:** `{judge_base_model_ref}`\n"
        f"- **Judge VLM LoRA:** `{resolved_judge_dir}`"
    )
    return DATASET_DIR, judge_base_model_ref, resolved_judge_dir, resolved_sft_dir


@app.cell
def _(
    DATASET_DIR,
    PAPER_GRPO_CONFIG,
    REPO_DIR,
    find_latest_checkpoint,
    grpo_bs_input,
    grpo_grad_accum_input,
    json,
    judge_base_model_ref,
    judge_bs_input,
    mo,
    resolved_judge_dir,
    resolved_sft_dir,
    run_swift_command,
    time,
    use_hf_source,
):
    grpo_output_root = REPO_DIR / "output" / "grpo_paper"
    _num_gen = PAPER_GRPO_CONFIG["num_generations"]
    _bs = int(grpo_bs_input.value)
    _ga = int(grpo_grad_accum_input.value)
    if _bs % _num_gen != 0:
        raise ValueError(
            f"On a single GPU (NPROC_PER_NODE=1), Per-Device BS ({_bs}) must be divisible by num_generations ({_num_gen})."
        )

    _weights = PAPER_GRPO_CONFIG["reward_weights"].split()
    _t0 = time.time()
    _cmd = [
        "swift",
        "rlhf",
        "--rlhf_type",
        "grpo",
        "--model",
        PAPER_GRPO_CONFIG["base_model"],
        "--adapters",
        str(resolved_sft_dir),
        "--external_plugins",
        str(REPO_DIR / "scripts" / "plugin" / "medical_vqa_rewards.py"),
        "--reward_funcs",
        *PAPER_GRPO_CONFIG["reward_funcs"],
        "--reward_weights",
        *_weights,
        "--use_vllm",
        "false",
        "--tuner_type",
        PAPER_GRPO_CONFIG["tuner_type"],
        "--lora_rank",
        str(PAPER_GRPO_CONFIG["lora_rank"]),
        "--lora_alpha",
        str(PAPER_GRPO_CONFIG["lora_alpha"]),
        "--torch_dtype",
        PAPER_GRPO_CONFIG["torch_dtype"],
        "--attn_impl",
        PAPER_GRPO_CONFIG["attn_impl"],
        "--dataset",
        str(DATASET_DIR / PAPER_GRPO_CONFIG["dataset"]),
        "--load_from_cache_file",
        "true",
        "--split_dataset_ratio",
        str(PAPER_GRPO_CONFIG["split_dataset_ratio"]),
        "--max_completion_length",
        str(PAPER_GRPO_CONFIG["max_completion_length"]),
        "--num_train_epochs",
        str(PAPER_GRPO_CONFIG["num_train_epochs"]),
        "--per_device_train_batch_size",
        str(_bs),
        "--per_device_eval_batch_size",
        str(_bs),
        "--learning_rate",
        PAPER_GRPO_CONFIG["learning_rate"],
        "--gradient_accumulation_steps",
        str(_ga),
        "--save_strategy",
        "steps",
        "--eval_strategy",
        "steps",
        "--eval_steps",
        str(PAPER_GRPO_CONFIG["eval_steps"]),
        "--save_steps",
        str(PAPER_GRPO_CONFIG["save_steps"]),
        "--save_total_limit",
        str(PAPER_GRPO_CONFIG["save_total_limit"]),
        "--logging_steps",
        str(PAPER_GRPO_CONFIG["logging_steps"]),
        "--output_dir",
        str(grpo_output_root),
        "--warmup_ratio",
        str(PAPER_GRPO_CONFIG["warmup_ratio"]),
        "--dataloader_num_workers",
        str(PAPER_GRPO_CONFIG["dataloader_num_workers"]),
        "--num_generations",
        str(_num_gen),
        "--temperature",
        str(PAPER_GRPO_CONFIG["temperature"]),
        "--system",
        str(REPO_DIR / "scripts" / "prompt.txt"),
        "--log_completions",
        "true",
        "--report_to",
        "none",
        "--num_iterations",
        str(PAPER_GRPO_CONFIG["num_iterations"]),
        "--async_generate",
        "false",
        "--beta",
        PAPER_GRPO_CONFIG["beta"],
    ]
    if use_hf_source.value:
        _cmd.extend(["--use_hf", "true"])

    _grpo_env = {
        "NPROC_PER_NODE": "1",
        "VLM_JUDGE_BASE_MODEL": judge_base_model_ref,
        "VLM_JUDGE_LORA": str(resolved_judge_dir),
        "JUDGE_BATCH_SIZE": str(int(judge_bs_input.value)),
    }

    mo.output.replace(
        mo.md(
            f"🚀 Running **GRPO** (`epochs={PAPER_GRPO_CONFIG['num_train_epochs']}`, "
            f"`lr={PAPER_GRPO_CONFIG['learning_rate']}`, `G={_num_gen}`, `bs={_bs}`, `ga={_ga}`, "
            f"`judge={resolved_judge_dir.name}`)..."
        )
    )
    run_swift_command(
        _cmd,
        cwd=DATASET_DIR,
        extra_env=_grpo_env,
        log_file=REPO_DIR / "output" / "logs" / "grpo_paper.log",
    )
    grpo_elapsed_sec = round(time.time() - _t0, 1)
    grpo_checkpoint_dir = find_latest_checkpoint(grpo_output_root)
    if not grpo_checkpoint_dir:
        raise RuntimeError(f"GRPO completed but no checkpoint-* directory was found in {grpo_output_root}")

    _meta = {
        **PAPER_GRPO_CONFIG,
        "stage": "grpo_paper",
        "sft_adapter": str(resolved_sft_dir),
        "judge_base_model_resolved": judge_base_model_ref,
        "judge_adapter": str(resolved_judge_dir),
        "per_device_train_batch_size": _bs,
        "per_device_eval_batch_size": _bs,
        "gradient_accumulation_steps": _ga,
        "judge_batch_size": int(judge_bs_input.value),
        "elapsed_sec": grpo_elapsed_sec,
    }
    (grpo_checkpoint_dir / "smart_med_training_config.json").write_text(
        json.dumps(_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    mo.md(
        f"✅ **GRPO completed (`{grpo_elapsed_sec}s`)**\n"
        f"- **Checkpoint:** `{grpo_checkpoint_dir}`"
    )
    return grpo_checkpoint_dir, grpo_elapsed_sec


@app.cell
def _(
    PAPER_GRPO_CONFIG,
    grpo_checkpoint_dir,
    grpo_elapsed_sec,
    hf_grpo_repo,
    hf_private,
    hf_token_input,
    hf_un_input,
    mo,
    push_folder_to_hf,
    push_to_hf,
):
    grpo_hf_url = ""
    _token = hf_token_input.value.strip()
    _un = hf_un_input.value.strip()
    _repo = hf_grpo_repo.value.strip()

    if push_to_hf.value:
        if not _token or not _un:
            raise RuntimeError("Missing `HF_TOKEN` or `HF_UN` (from `.env` or form) to push to HuggingFace.")
        _repo_id = _repo if "/" in _repo else f"{_un}/{_repo}"
        mo.output.replace(
            mo.md(f"☁️ Uploading GRPO LoRA to `{_repo_id}` (public={not hf_private.value})...")
        )
        grpo_hf_url = push_folder_to_hf(
            grpo_checkpoint_dir,
            _repo_id,
            _token,
            bool(hf_private.value),
            "Upload SMART-Med GRPO (Qwen3-VL-4B-Instruct, Paper Hyperparameters) LoRA checkpoint",
            base_model_id=PAPER_GRPO_CONFIG["base_model"],
        )

    mo.md(
        f"## Summary: GRPO Reinforcement Learning\n"
        f"- **Base Model:** `{PAPER_GRPO_CONFIG['base_model']}`\n"
        f"- **Local Checkpoint:** `{grpo_checkpoint_dir}`\n"
        f"- **Elapsed Time:** `{grpo_elapsed_sec}s`\n"
        f"- **Visibility:** `{'Private' if hf_private.value else 'Public'}`\n"
        f"- **HuggingFace URL:** {grpo_hf_url or 'Not pushed'}\n\n"
        f"You can evaluate this GRPO checkpoint directly using `notebooks/sft/eval_sft_paper_molab.py` or:\n"
        f"```bash\npython src/smart_agent.py --dataset Slake --size 200 --repeat 5 --lora {grpo_checkpoint_dir}\n```"
    )
    return (grpo_hf_url,)


if __name__ == "__main__":
    app.run()
