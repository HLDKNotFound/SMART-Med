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

    import json
    import random
    import re
    import subprocess
    import time
    from collections import Counter, defaultdict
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

    PAPER_SFT_CONFIG = {
        "base_model": "Qwen/Qwen3-VL-4B-Instruct",
        "tuner_type": "lora",
        "target_modules": "all-linear",
        "lora_rank": 16,
        "lora_alpha": 32,
        "torch_dtype": "bfloat16",
        "total_epochs": 5,
        "phase1_epochs": 2,
        "phase2_epochs": 3,
        "easy_max_difficulty": 2,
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
        "val_ratio": 0.05,
        "eval_steps": 20,
        "save_steps": 20,
        "save_total_limit": 5,
        "logging_steps": 25,
        "dataset_num_proc": 4,
        "dataloader_num_workers": 4,
        "per_device_train_batch_size": 16,
        "per_device_eval_batch_size": 16,
        "gradient_accumulation_steps": 3,
        "effective_batch_size": 48,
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

    def _extract_difficulty(row: dict) -> int:
        qe = row.get("quality_eval") or {}
        d = qe.get("difficulty")
        if d is None:
            d = (qe.get("scores_raw") or {}).get("difficulty")
        try:
            return int(d) if d is not None else 2
        except (TypeError, ValueError):
            return 2

    def _extract_overall_score(row: dict) -> float:
        qe = row.get("quality_eval") or {}
        try:
            return float(qe.get("overall_score", 0.0))
        except (TypeError, ValueError):
            return 0.0

    def _write_jsonl(path: Path, rows: list[dict]) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return path

    def prepare_paper_curriculum(
        dataset_dir: Path,
        val_ratio: float = 0.05,
        easy_max_diff: int = 2,
        seed: int = 42,
    ) -> dict:
        """
        Prepare stratified val split + ascending difficulty curriculum datasets.

        Stratifying val_dataset upfront prevents ms-swift's sequential tail slicing
        from removing high-difficulty (4-5) samples when dataset_shuffle=false.
        """
        with open(dataset_dir / "sft.jsonl", "r", encoding="utf-8") as f:
            all_rows = [json.loads(line) for line in f if line.strip()]

        by_diff: dict[int, list[dict]] = defaultdict(list)
        for row in all_rows:
            by_diff[_extract_difficulty(row)].append(row)

        rng = random.Random(seed)
        train_rows: list[dict] = []
        val_rows: list[dict] = []
        for diff, group in sorted(by_diff.items()):
            shuffled = list(group)
            rng.shuffle(shuffled)
            n_val = int(round(len(shuffled) * val_ratio)) if len(shuffled) >= 10 else 0
            val_rows.extend(shuffled[:n_val])
            train_rows.extend(shuffled[n_val:])

        # Order strictly from lower difficulty to higher difficulty; higher quality first within each tier.
        train_rows.sort(key=lambda r: (_extract_difficulty(r), -_extract_overall_score(r)))
        val_rows.sort(key=lambda r: (_extract_difficulty(r), -_extract_overall_score(r)))

        phase1_rows = [r for r in train_rows if _extract_difficulty(r) <= easy_max_diff]
        phase2_rows = train_rows

        cache_dir = dataset_dir / "_paper_sft_cache"
        val_file = _write_jsonl(cache_dir / "sft_val_stratified.jsonl", val_rows)
        p1_file = _write_jsonl(cache_dir / "sft_phase1_easy.jsonl", phase1_rows)
        p2_file = _write_jsonl(cache_dir / "sft_phase2_full_sorted.jsonl", phase2_rows)

        return {
            "total_count": len(all_rows),
            "train_count": len(train_rows),
            "val_count": len(val_rows),
            "train_dist": dict(sorted(Counter(_extract_difficulty(r) for r in train_rows).items())),
            "val_dist": dict(sorted(Counter(_extract_difficulty(r) for r in val_rows).items())),
            "val_path": val_file,
            "phases": [
                {
                    "name": f"Phase 1: Lower Difficulty (diff <= {easy_max_diff})",
                    "path": p1_file,
                    "count": len(phase1_rows),
                    "dist": dict(sorted(Counter(_extract_difficulty(r) for r in phase1_rows).items())),
                },
                {
                    "name": "Phase 2: Full Curriculum Progressive (diff 0 -> 5)",
                    "path": p2_file,
                    "count": len(phase2_rows),
                    "dist": dict(sorted(Counter(_extract_difficulty(r) for r in phase2_rows).items())),
                },
            ],
        }

    return (
        ENV_DEFAULTS,
        PAPER_SFT_CONFIG,
        Path,
        REPO_DIR,
        find_latest_checkpoint,
        json,
        mo,
        os,
        pd,
        prepare_paper_curriculum,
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
        value="SMART-Med-Qwen3-VL-4B-SFT",
        label="HuggingFace SFT Repository Name",
    )
    hf_private = mo.ui.switch(value=False, label="Private Repo (Off = Public)")
    push_to_hf = mo.ui.switch(value=True, label="Auto-Push Public Repo to HuggingFace")
    use_hf_source = mo.ui.switch(value=True, label="Download Base Model from HuggingFace (--use_hf true)")

    sft_bs_input = mo.ui.number(
        start=1,
        stop=64,
        value=PAPER_SFT_CONFIG["per_device_train_batch_size"],
        step=1,
        label="Per-Device Batch Size (RTX PRO 6000 96GB: 16)",
    )
    sft_grad_accum_input = mo.ui.number(
        start=1,
        stop=64,
        value=PAPER_SFT_CONFIG["gradient_accumulation_steps"],
        step=1,
        label="Gradient Accumulation (Eff BS = 48)",
    )
    phase1_epochs_input = mo.ui.number(
        start=1,
        stop=4,
        value=PAPER_SFT_CONFIG["phase1_epochs"],
        step=1,
        label="Phase 1 Epochs (Easy diff <= 2; Phase 2 = 5 - Phase 1)",
    )

    start_sft_btn = mo.ui.run_button(label="🚀 Start SFT Finetuning (SMART-Med Paper) & Push Public HF")

    _hp_rows = [
        {"Parameter": "Base Model", "Value": PAPER_SFT_CONFIG["base_model"], "Source": "Paper Appendix A"},
        {"Parameter": "Framework", "Value": "ms-swift (`swift sft`)", "Source": "Paper Appendix A"},
        {"Parameter": "Tuner / Target", "Value": "LoRA (`all-linear`), freeze ViT & Aligner", "Source": "Paper Appendix A + sft.sh"},
        {"Parameter": "LoRA Rank / Alpha", "Value": f"r={PAPER_SFT_CONFIG['lora_rank']}, alpha={PAPER_SFT_CONFIG['lora_alpha']}", "Source": "scripts/sft.sh"},
        {"Parameter": "Precision / Attn", "Value": f"{PAPER_SFT_CONFIG['torch_dtype']} / {PAPER_SFT_CONFIG['attn_impl']}", "Source": "scripts/sft.sh"},
        {"Parameter": "Total Epochs / LR", "Value": f"{PAPER_SFT_CONFIG['total_epochs']} epochs / lr={PAPER_SFT_CONFIG['learning_rate']}", "Source": "Paper Appendix A"},
        {"Parameter": "Curriculum Learning", "Value": "Phase 1 (diff <= 2) -> Phase 2 (Full 0->5, no shuffle)", "Source": "Paper Sec 3.2 & Appendix A"},
        {"Parameter": "Warmup / Max Length", "Value": f"warmup={PAPER_SFT_CONFIG['warmup_ratio']} / max_len={PAPER_SFT_CONFIG['max_length']}", "Source": "scripts/sft.sh"},
        {"Parameter": "Batch Size (96GB)", "Value": "bs=16, grad_accum=3 (Effective BS=48)", "Source": "RTX PRO 6000 96GB"},
    ]

    mo.vstack(
        [
            mo.md(
                f"## SMART-Med — SFT Finetuning (Paper & `scripts/sft.sh` Standards)\n"
                f"- **GPU:** `{_gpu_name}` (`{_vram_gb} GB VRAM`)\n"
                f"- **Env:** {_env_status}"
            ),
            mo.ui.table(_hp_rows),
            mo.md("### HuggingFace Hub Configuration (Public Repo)"),
            mo.hstack([hf_token_input, hf_un_input, hf_sft_repo], wrap=True),
            mo.hstack([push_to_hf, hf_private, use_hf_source], wrap=True),
            mo.md("### Batch Size & Curriculum Schedule (Total = 5 Epochs)"),
            mo.hstack([sft_bs_input, sft_grad_accum_input, phase1_epochs_input], wrap=True),
            start_sft_btn,
        ]
    )
    return (
        hf_private,
        hf_sft_repo,
        hf_token_input,
        hf_un_input,
        phase1_epochs_input,
        push_to_hf,
        sft_bs_input,
        sft_grad_accum_input,
        start_sft_btn,
        use_hf_source,
    )


@app.cell
def _(
    PAPER_SFT_CONFIG,
    Path,
    REPO_DIR,
    hf_token_input,
    json,
    mo,
    os,
    pd,
    prepare_paper_curriculum,
    snapshot_download,
    start_sft_btn,
):
    _is_script = mo.app_meta().mode == "script"
    mo.stop(
        not _is_script and not start_sft_btn.value,
        mo.md("⏳ Review the hyperparameter table above, then click **🚀 Start SFT Finetuning (SMART-Med Paper) & Push Public HF**."),
    )

    if hf_token_input.value.strip():
        os.environ["HF_TOKEN"] = hf_token_input.value.strip()
        os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token_input.value.strip()

    DATASET_DIR = REPO_DIR / "dataset" / "MedVR-3K"
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    _sft_file = DATASET_DIR / "sft.jsonl"
    _imgs_dir = DATASET_DIR / "imgs"

    def _count_missing_sft_images(ds_dir: Path) -> tuple[int, int]:
        if not (ds_dir / "sft.jsonl").exists():
            return 0, -1
        _total_refs = 0
        _missing_refs = 0
        with open(ds_dir / "sft.jsonl", "r", encoding="utf-8") as _f:
            for _line in _f:
                if not _line.strip():
                    continue
                _row = json.loads(_line)
                for _im in _row.get("images", []):
                    _total_refs += 1
                    if not (ds_dir / _im).exists():
                        _missing_refs += 1
        return _total_refs, _missing_refs

    _need_download = not _sft_file.exists() or not _imgs_dir.exists()
    if not _need_download:
        _, _missing_cnt = _count_missing_sft_images(DATASET_DIR)
        _need_download = _missing_cnt != 0

    if _need_download:
        mo.output.replace(
            mo.md("📥 Downloading `sft.jsonl` and `imgs/` (1,382 images) from `JayceonHo/MedVR-3K`...")
        )
        snapshot_download(
            repo_id="JayceonHo/MedVR-3K",
            repo_type="dataset",
            local_dir=str(DATASET_DIR),
            allow_patterns=["sft.jsonl", "imgs/*"],
            token=hf_token_input.value.strip() or None,
        )

    _total_img_refs, _missing_img_refs = _count_missing_sft_images(DATASET_DIR)
    if _missing_img_refs != 0:
        raise FileNotFoundError(
            f"Missing {_missing_img_refs}/{_total_img_refs} image(s) referenced in sft.jsonl under {DATASET_DIR}"
        )
    _local_img_files = sum(1 for _p in _imgs_dir.iterdir() if _p.is_file()) if _imgs_dir.exists() else 0

    curriculum_plan = prepare_paper_curriculum(
        dataset_dir=DATASET_DIR,
        val_ratio=PAPER_SFT_CONFIG["val_ratio"],
        easy_max_diff=PAPER_SFT_CONFIG["easy_max_difficulty"],
        seed=PAPER_SFT_CONFIG["seed"],
    )

    _phase_df = pd.DataFrame(
        [
            {
                "Stage": p["name"],
                "Samples": p["count"],
                "Difficulty Dist": str(p["dist"]),
                "File": str(p["path"].relative_to(DATASET_DIR)),
            }
            for p in curriculum_plan["phases"]
        ]
    )

    mo.vstack(
        [
            mo.md(
                f"✅ **Prepared `MedVR-3K` Curriculum SFT (Stratified Val = `{curriculum_plan['val_count']}` samples)**\n"
                f"- Total `sft.jsonl`: `{curriculum_plan['total_count']}` | Train: `{curriculum_plan['train_count']}` (`{curriculum_plan['train_dist']}`) | Val: `{curriculum_plan['val_count']}` (`{curriculum_plan['val_dist']}`)\n"
                f"- Images in `imgs/`: `{_local_img_files}` files on disk (`{_total_img_refs}` references, missing: `{_missing_img_refs}`)"
            ),
            mo.ui.table(_phase_df),
        ]
    )
    return DATASET_DIR, curriculum_plan


@app.cell
def _(
    DATASET_DIR,
    PAPER_SFT_CONFIG,
    REPO_DIR,
    curriculum_plan,
    find_latest_checkpoint,
    json,
    mo,
    pd,
    phase1_epochs_input,
    run_swift_command,
    sft_bs_input,
    sft_grad_accum_input,
    time,
    use_hf_source,
):
    _total_epochs = PAPER_SFT_CONFIG["total_epochs"]
    _p1_epochs = min(int(phase1_epochs_input.value), _total_epochs - 1)
    _p2_epochs = _total_epochs - _p1_epochs
    _phase_epochs = [_p1_epochs, _p2_epochs]

    _bs = int(sft_bs_input.value)
    _ga = int(sft_grad_accum_input.value)
    _eval_bs = max(PAPER_SFT_CONFIG["per_device_eval_batch_size"], _bs)
    _rel_val = f"./{curriculum_plan['val_path'].relative_to(DATASET_DIR)}"

    _prev_ckpt = None
    _phase_logs = []
    _t_all = time.time()

    for _idx, (_phase, _ep) in enumerate(zip(curriculum_plan["phases"], _phase_epochs), start=1):
        _t0 = time.time()
        _out_dir = REPO_DIR / "output" / "sft_paper" / f"phase_{_idx}"
        _rel_ds = f"./{_phase['path'].relative_to(DATASET_DIR)}"

        _cmd = [
            "swift",
            "sft",
            "--model",
            PAPER_SFT_CONFIG["base_model"],
            "--dataset",
            _rel_ds,
            "--val_dataset",
            _rel_val,
            "--split_dataset_ratio",
            "0.0",
            "--load_from_cache_file",
            "false",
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
            str(PAPER_SFT_CONFIG["eval_steps"]),
            "--save_steps",
            str(PAPER_SFT_CONFIG["save_steps"]),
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
            "--seed",
            str(PAPER_SFT_CONFIG["seed"]),
        ]

        if _prev_ckpt is not None:
            _cmd.extend(
                [
                    "--resume_from_checkpoint",
                    str(_prev_ckpt),
                    "--resume_only_model",
                    "true",
                    "--ignore_data_skip",
                    "true",
                ]
            )
        if use_hf_source.value:
            _cmd.extend(["--use_hf", "true"])

        mo.output.replace(
            mo.md(
                f"🚀 Running **{_phase['name']}** (`{_phase['count']}` samples, `{_ep}` epochs, "
                f"`bs={_bs}`, `grad_accum={_ga}`, `eff_bs={_bs * _ga}`, `lr={PAPER_SFT_CONFIG['learning_rate']}`)..."
            )
        )
        run_swift_command(
            _cmd,
            cwd=DATASET_DIR,
            extra_env={"NPROC_PER_NODE": "1"},
            log_file=REPO_DIR / "output" / "logs" / f"sft_paper_phase_{_idx}.log",
        )
        _ckpt = find_latest_checkpoint(_out_dir)
        if not _ckpt:
            raise RuntimeError(f"SFT Phase {_idx} finished but no checkpoint-* directory was found in {_out_dir}")
        _prev_ckpt = _ckpt
        _phase_logs.append(
            {
                "Phase": _phase["name"],
                "Epochs": _ep,
                "Samples": _phase["count"],
                "Time (s)": round(time.time() - _t0, 1),
                "Checkpoint": str(_ckpt),
            }
        )

    assert _prev_ckpt is not None
    sft_checkpoint_dir = _prev_ckpt
    sft_elapsed_sec = round(time.time() - _t_all, 1)

    _meta = {
        **PAPER_SFT_CONFIG,
        "stage": "sft_paper",
        "phase_epochs": _phase_epochs,
        "per_device_train_batch_size": _bs,
        "per_device_eval_batch_size": _eval_bs,
        "gradient_accumulation_steps": _ga,
        "effective_batch_size": _bs * _ga,
        "phases": _phase_logs,
        "elapsed_sec": sft_elapsed_sec,
    }
    (sft_checkpoint_dir / "smart_med_training_config.json").write_text(
        json.dumps(_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    mo.vstack(
        [
            mo.md(f"✅ **SFT Paper Curriculum completed (`{sft_elapsed_sec}s`)** — Final Checkpoint: `{sft_checkpoint_dir}`"),
            mo.ui.table(pd.DataFrame(_phase_logs)),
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
            "Upload SMART-Med SFT (Qwen3-VL-4B-Instruct, Paper Hyperparameters) LoRA checkpoint",
            base_model_id=PAPER_SFT_CONFIG["base_model"],
        )

    mo.md(
        f"## Summary: SFT Finetuning (SMART-Med Paper)\n"
        f"- **Base Model:** `{PAPER_SFT_CONFIG['base_model']}`\n"
        f"- **Local Checkpoint:** `{sft_checkpoint_dir}`\n"
        f"- **Elapsed Time:** `{sft_elapsed_sec}s`\n"
        f"- **Visibility:** `{'Private' if hf_private.value else 'Public'}`\n"
        f"- **HuggingFace URL:** {sft_hf_url or 'Not pushed'}"
    )
    return (sft_hf_url,)


if __name__ == "__main__":
    app.run()
