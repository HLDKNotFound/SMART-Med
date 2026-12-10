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
        REPO_DIR / ".env",
        REPO_DIR.parent / ".env",
        Path.cwd() / ".env",
        Path.cwd().parent / ".env",
    ]
    _env_file = next((p for p in _env_candidates if p.exists()), None)
    _parsed_env = dotenv_values(_env_file) if _env_file else {}

    ENV_DEFAULTS = {
        "ENV_PATH": str(_env_file) if _env_file else "",
        "HF_TOKEN": str(_parsed_env.get("HF_TOKEN") or os.environ.get("HF_TOKEN") or ""),
        "HF_UN": str(_parsed_env.get("HF_UN") or os.environ.get("HF_UN") or ""),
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

    def run_swift_command(cmd: list[str], cwd: Path, extra_env: dict[str, str] | None = None, log_file: Path | None = None):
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
        """Create repo if needed and upload trained adapter/checkpoint folder to HuggingFace Hub."""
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
        HfApi,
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
        sys,
        time,
        torch,
    )


@app.cell
def _(ENV_DEFAULTS, mo, torch):
    _gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU (No CUDA)"
    _vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
        if torch.cuda.is_available()
        else 0.0
    )
    _env_status = (
        f"Đã nạp `.env` từ `{ENV_DEFAULTS['ENV_PATH']}` (`HF_UN={ENV_DEFAULTS['HF_UN']}`)"
        if ENV_DEFAULTS["ENV_PATH"]
        else "Không tìm thấy `.env` — vui lòng nhập `HF_TOKEN` và `HF_UN` bên dưới"
    )

    preset_mode = mo.ui.dropdown(
        options=[
            "Paper Appendix A (Recommended - 1x 96GB)",
            "Official Repo scripts/grpo.sh (1x 96GB)",
        ],
        value="Paper Appendix A (Recommended - 1x 96GB)",
        label="Preset Hyperparameters",
    )

    hf_token_input = mo.ui.text(
        value=ENV_DEFAULTS["HF_TOKEN"],
        kind="password",
        label="HF_TOKEN (từ .env)",
        placeholder="hf_...",
    )
    hf_un_input = mo.ui.text(
        value=ENV_DEFAULTS["HF_UN"],
        label="HF_UN (HuggingFace Username)",
        placeholder="username",
    )
    hf_sft_repo = mo.ui.text(
        value="SMART-Med-Qwen3-VL-4B-SFT",
        label="Tên repo SFT trên HF",
    )
    hf_grpo_repo = mo.ui.text(
        value="SMART-Med-Qwen3-VL-4B-GRPO",
        label="Tên repo GRPO trên HF",
    )
    hf_judge_repo = mo.ui.text(
        value="SMART-Med-Qwen3-VL-2B-Judge",
        label="Tên repo Judge (2B) trên HF",
    )
    hf_private = mo.ui.switch(value=True, label="Private HF Repos")
    use_hf_source = mo.ui.switch(value=True, label="Tải base model từ HuggingFace (--use_hf true)")

    run_sft = mo.ui.switch(value=True, label="1. Chạy SFT (Qwen3-VL-4B)")
    run_judge = mo.ui.switch(value=True, label="2. Chạy Judge SFT (Qwen3-VL-2B, dùng cho GRPO)")
    run_grpo = mo.ui.switch(value=True, label="3. Chạy GRPO (Qwen3-VL-4B)")
    push_to_hf = mo.ui.switch(value=True, label="Tự động Push SFT & GRPO lên HuggingFace")

    sft_dataset_choice = mo.ui.dropdown(
        options=["sft.jsonl", "sft_answer.jsonl"],
        value="sft.jsonl",
        label="SFT Dataset (MedVR-3K)",
    )
    existing_sft_adapter = mo.ui.text(
        value="",
        label="SFT Adapter Path (chỉ điền nếu tắt bước SFT)",
        placeholder="Để trống để tự lấy từ bước SFT",
    )
    existing_judge_adapter = mo.ui.text(
        value="",
        label="Judge Adapter Path (chỉ điền nếu tắt bước Judge SFT)",
        placeholder="Để trống để tự lấy từ bước Judge SFT",
    )

    lora_rank_input = mo.ui.number(start=4, stop=128, value=16, step=4, label="LoRA Rank (Paper: 16)")
    lora_alpha_input = mo.ui.number(start=8, stop=256, value=32, step=8, label="LoRA Alpha (Paper: 32)")
    sft_epochs_input = mo.ui.number(start=1, stop=20, value=5, step=1, label="SFT Epochs (Paper: 5)")
    sft_lr_input = mo.ui.text(value="1e-4", label="SFT Learning Rate (Paper: 1e-4)")
    sft_bs_input = mo.ui.number(start=1, stop=32, value=4, step=1, label="SFT Per-Device Batch Size (96GB: 4)")
    sft_grad_accum_input = mo.ui.number(start=1, stop=64, value=12, step=1, label="SFT Grad Accum (Eff BS=48)")

    judge_epochs_input = mo.ui.number(start=1, stop=20, value=10, step=1, label="Judge Epochs (Paper: 10, repo: 5)")

    start_train_btn = mo.ui.run_button(label="🚀 Bắt đầu Training SFT + GRPO & Lưu lên HuggingFace")

    mo.vstack(
        [
            mo.md(
                f"## SMART-Med — Training SFT & GRPO (Molab RTX PRO 6000 Blackwell 96GB)\n"
                f"- **GPU:** `{_gpu_name}` (`{_vram_gb} GB VRAM`)\n"
                f"- **Env:** {_env_status}"
            ),
            preset_mode,
            mo.md("### Cấu hình HuggingFace (.env)"),
            mo.hstack([hf_token_input, hf_un_input, hf_private, use_hf_source], wrap=True),
            mo.hstack([hf_sft_repo, hf_grpo_repo, hf_judge_repo], wrap=True),
            mo.md("### Các giai đoạn Pipeline"),
            mo.hstack([run_sft, run_judge, run_grpo, push_to_hf], wrap=True),
            mo.hstack([sft_dataset_choice, existing_sft_adapter, existing_judge_adapter], wrap=True),
            mo.md("### Hyperparameters (LoRA & SFT)"),
            mo.hstack(
                [
                    lora_rank_input,
                    lora_alpha_input,
                    sft_epochs_input,
                    sft_lr_input,
                    sft_bs_input,
                    sft_grad_accum_input,
                    judge_epochs_input,
                ],
                wrap=True,
            ),
            start_train_btn,
        ]
    )
    return (
        existing_judge_adapter,
        existing_sft_adapter,
        hf_grpo_repo,
        hf_judge_repo,
        hf_private,
        hf_sft_repo,
        hf_token_input,
        hf_un_input,
        judge_epochs_input,
        lora_alpha_input,
        lora_rank_input,
        preset_mode,
        push_to_hf,
        run_grpo,
        run_judge,
        run_sft,
        sft_bs_input,
        sft_dataset_choice,
        sft_epochs_input,
        sft_grad_accum_input,
        sft_lr_input,
        start_train_btn,
        use_hf_source,
    )


@app.cell
def _(mo, preset_mode):
    _is_paper = "Paper" in preset_mode.value
    grpo_epochs_input = mo.ui.number(
        start=1,
        stop=10,
        value=1 if _is_paper else 3,
        step=1,
        label="GRPO Epochs (Paper: 1, grpo.sh: 3)",
    )
    grpo_lr_input = mo.ui.text(
        value="1e-6" if _is_paper else "3e-6",
        label="GRPO Learning Rate (Paper: 1e-6, grpo.sh: 3e-6)",
    )
    grpo_num_gen_input = mo.ui.number(
        start=2,
        stop=16,
        value=6 if _is_paper else 8,
        step=1,
        label="GRPO num_generations (Paper: 6, grpo.sh: 8)",
    )
    grpo_bs_input = mo.ui.number(
        start=2,
        stop=32,
        value=6 if _is_paper else 8,
        step=1,
        label="GRPO Per-Device BS (chia hết cho num_generations)",
    )
    grpo_grad_accum_input = mo.ui.number(
        start=1,
        stop=32,
        value=3 if _is_paper else 2,
        step=1,
        label="GRPO Grad Accum (Paper: 3, grpo.sh: 2)",
    )
    grpo_max_comp_input = mo.ui.number(
        start=256,
        stop=2048,
        value=768,
        step=64,
        label="GRPO max_completion_length (768)",
    )
    grpo_temp_input = mo.ui.number(
        start=0.1,
        stop=2.0,
        value=1.0,
        step=0.1,
        label="GRPO temperature (1.0)",
    )
    grpo_beta_input = mo.ui.text(
        value="0.001",
        label="GRPO KL beta (0.001)",
    )
    grpo_reward_weights_input = mo.ui.text(
        value="1 2 1",
        label="Reward Weights (acc format judge)",
    )

    mo.vstack(
        [
            mo.md("### Hyperparameters (GRPO)"),
            mo.hstack(
                [
                    grpo_epochs_input,
                    grpo_lr_input,
                    grpo_num_gen_input,
                    grpo_bs_input,
                    grpo_grad_accum_input,
                    grpo_max_comp_input,
                    grpo_temp_input,
                    grpo_beta_input,
                    grpo_reward_weights_input,
                ],
                wrap=True,
            ),
        ]
    )
    return (
        grpo_beta_input,
        grpo_bs_input,
        grpo_epochs_input,
        grpo_grad_accum_input,
        grpo_lr_input,
        grpo_max_comp_input,
        grpo_num_gen_input,
        grpo_reward_weights_input,
        grpo_temp_input,
    )


@app.cell
def _(
    REPO_DIR,
    hf_token_input,
    mo,
    os,
    snapshot_download,
    start_train_btn,
):
    mo.stop(
        not start_train_btn.value,
        mo.md("⏳ Cấu hình các tham số ở trên rồi nhấn **🚀 Bắt đầu Training SFT + GRPO & Lưu lên HuggingFace**."),
    )

    if hf_token_input.value.strip():
        os.environ["HF_TOKEN"] = hf_token_input.value.strip()
        os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token_input.value.strip()

    DATASET_DIR = REPO_DIR / "dataset" / "MedVR-3K"
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    _required = ["sft.jsonl", "judge.jsonl", "grpo.jsonl", "imgs"]
    _missing = [f for f in _required if not (DATASET_DIR / f).exists()]
    if _missing:
        mo.output.replace(mo.md(f"📥 Đang tải `JayceonHo/MedVR-3K` (thiếu: `{_missing}`)..."))
        snapshot_download(
            repo_id="JayceonHo/MedVR-3K",
            repo_type="dataset",
            local_dir=str(DATASET_DIR),
            token=hf_token_input.value.strip() or None,
        )

    _counts = {}
    for _name in ("sft.jsonl", "sft_answer.jsonl", "judge.jsonl", "grpo.jsonl"):
        _p = DATASET_DIR / _name
        if _p.exists():
            with open(_p, "r", encoding="utf-8") as _f:
                _counts[_name] = sum(1 for _ in _f)
        else:
            _counts[_name] = 0

    mo.md(
        f"✅ **Dataset `MedVR-3K` sẵn sàng tại `{DATASET_DIR}`**\n"
        f"- `sft.jsonl`: `{_counts['sft.jsonl']}` mẫu | `sft_answer.jsonl`: `{_counts['sft_answer.jsonl']}` mẫu\n"
        f"- `judge.jsonl`: `{_counts['judge.jsonl']}` mẫu | `grpo.jsonl`: `{_counts['grpo.jsonl']}` mẫu"
    )
    return (DATASET_DIR,)


@app.cell
def _(
    DATASET_DIR,
    REPO_DIR,
    existing_sft_adapter,
    find_latest_checkpoint,
    hf_private,
    hf_sft_repo,
    hf_token_input,
    hf_un_input,
    json,
    lora_alpha_input,
    lora_rank_input,
    mo,
    push_folder_to_hf,
    push_to_hf,
    run_sft,
    run_swift_command,
    sft_bs_input,
    sft_dataset_choice,
    sft_epochs_input,
    sft_grad_accum_input,
    sft_lr_input,
    time,
    use_hf_source,
):
    sft_output_root = REPO_DIR / "output" / "sft"
    sft_checkpoint_dir = None
    sft_hf_url = ""
    sft_elapsed_sec = 0.0

    if run_sft.value:
        _t0 = time.time()
        _cmd = [
            "swift",
            "sft",
            "--model",
            "Qwen/Qwen3-VL-4B-Instruct",
            "--dataset",
            f"./{sft_dataset_choice.value}",
            "--load_from_cache_file",
            "true",
            "--output_dir",
            str(sft_output_root),
            "--split_dataset_ratio",
            "0.05",
            "--tuner_type",
            "lora",
            "--torch_dtype",
            "bfloat16",
            "--num_train_epochs",
            str(int(sft_epochs_input.value)),
            "--per_device_train_batch_size",
            str(int(sft_bs_input.value)),
            "--per_device_eval_batch_size",
            str(max(4, int(sft_bs_input.value))),
            "--attn_impl",
            "sdpa",
            "--padding_free",
            "false",
            "--learning_rate",
            sft_lr_input.value.strip(),
            "--lora_rank",
            str(int(lora_rank_input.value)),
            "--lora_alpha",
            str(int(lora_alpha_input.value)),
            "--target_modules",
            "all-linear",
            "--freeze_vit",
            "true",
            "--freeze_aligner",
            "true",
            "--packing",
            "false",
            "--gradient_checkpointing",
            "true",
            "--vit_gradient_checkpointing",
            "false",
            "--gradient_accumulation_steps",
            str(int(sft_grad_accum_input.value)),
            "--eval_steps",
            "20",
            "--save_steps",
            "20",
            "--save_total_limit",
            "3",
            "--logging_steps",
            "10",
            "--max_length",
            "4096",
            "--warmup_ratio",
            "0.05",
            "--dataset_num_proc",
            "4",
            "--dataloader_num_workers",
            "4",
        ]
        if use_hf_source.value:
            _cmd.extend(["--use_hf", "true"])

        mo.output.replace(mo.md("🚀 **Stage 1/3:** Đang chạy SFT (`Qwen/Qwen3-VL-4B-Instruct`)..."))
        run_swift_command(
            _cmd,
            cwd=DATASET_DIR,
            extra_env={"NPROC_PER_NODE": "1"},
            log_file=REPO_DIR / "output" / "logs" / "sft.log",
        )
        sft_elapsed_sec = round(time.time() - _t0, 1)
        sft_checkpoint_dir = find_latest_checkpoint(sft_output_root)
        if not sft_checkpoint_dir:
            raise RuntimeError(f"SFT hoàn tất nhưng không tìm thấy checkpoint-* trong {sft_output_root}")

        if push_to_hf.value and hf_token_input.value.strip() and hf_un_input.value.strip():
            _meta = {
                "stage": "sft",
                "base_model": "Qwen/Qwen3-VL-4B-Instruct",
                "dataset": f"JayceonHo/MedVR-3K ({sft_dataset_choice.value})",
                "epochs": int(sft_epochs_input.value),
                "learning_rate": sft_lr_input.value.strip(),
                "lora_rank": int(lora_rank_input.value),
                "lora_alpha": int(lora_alpha_input.value),
                "per_device_train_batch_size": int(sft_bs_input.value),
                "gradient_accumulation_steps": int(sft_grad_accum_input.value),
            }
            (sft_checkpoint_dir / "smart_med_training_config.json").write_text(
                json.dumps(_meta, indent=2), encoding="utf-8"
            )
            _repo_id = f"{hf_un_input.value.strip()}/{hf_sft_repo.value.strip()}"
            sft_hf_url = push_folder_to_hf(
                sft_checkpoint_dir,
                _repo_id,
                hf_token_input.value.strip(),
                bool(hf_private.value),
                "Upload SMART-Med SFT LoRA checkpoint",
                base_model_id="Qwen/Qwen3-VL-4B-Instruct",
            )
    elif existing_sft_adapter.value.strip():
        _p = REPO_DIR.parent / existing_sft_adapter.value.strip()
        sft_checkpoint_dir = _p if _p.exists() else REPO_DIR / existing_sft_adapter.value.strip()
        if not sft_checkpoint_dir.exists():
            from pathlib import Path as _Path

            sft_checkpoint_dir = _Path(existing_sft_adapter.value.strip())

    mo.md(
        f"### Stage 1: SFT\n"
        f"- **Checkpoint:** `{sft_checkpoint_dir}`\n"
        f"- **Thời gian:** `{sft_elapsed_sec}s`\n"
        f"- **HuggingFace:** {sft_hf_url or 'Chưa push / Bỏ qua'}"
    )
    return sft_checkpoint_dir, sft_elapsed_sec, sft_hf_url


@app.cell
def _(
    DATASET_DIR,
    Path,
    REPO_DIR,
    existing_judge_adapter,
    find_latest_checkpoint,
    hf_judge_repo,
    hf_private,
    hf_token_input,
    hf_un_input,
    judge_epochs_input,
    lora_alpha_input,
    lora_rank_input,
    mo,
    push_folder_to_hf,
    push_to_hf,
    run_judge,
    run_swift_command,
    time,
    use_hf_source,
):
    judge_output_root = REPO_DIR / "output" / "judge"
    judge_checkpoint_dir = None
    judge_hf_url = ""
    judge_elapsed_sec = 0.0

    if run_judge.value:
        _t0 = time.time()
        _cmd = [
            "swift",
            "sft",
            "--model",
            "Qwen/Qwen3-VL-2B-Instruct",
            "--dataset",
            "./judge.jsonl",
            "--load_from_cache_file",
            "true",
            "--output_dir",
            str(judge_output_root),
            "--split_dataset_ratio",
            "0.1",
            "--tuner_type",
            "lora",
            "--torch_dtype",
            "bfloat16",
            "--num_train_epochs",
            str(int(judge_epochs_input.value)),
            "--per_device_train_batch_size",
            "4",
            "--per_device_eval_batch_size",
            "6",
            "--attn_impl",
            "sdpa",
            "--padding_free",
            "false",
            "--learning_rate",
            "1e-4",
            "--lora_rank",
            str(int(lora_rank_input.value)),
            "--lora_alpha",
            str(int(lora_alpha_input.value)),
            "--target_modules",
            "all-linear",
            "--freeze_vit",
            "true",
            "--freeze_aligner",
            "true",
            "--packing",
            "false",
            "--gradient_checkpointing",
            "true",
            "--vit_gradient_checkpointing",
            "false",
            "--gradient_accumulation_steps",
            "6",
            "--eval_steps",
            "20",
            "--save_steps",
            "20",
            "--save_total_limit",
            "3",
            "--logging_steps",
            "10",
            "--max_length",
            "4096",
            "--warmup_ratio",
            "0.05",
            "--dataset_num_proc",
            "4",
            "--dataloader_num_workers",
            "4",
        ]
        if use_hf_source.value:
            _cmd.extend(["--use_hf", "true"])

        mo.output.replace(mo.md("🚀 **Stage 2/3:** Đang chạy Judge SFT (`Qwen/Qwen3-VL-2B-Instruct`)..."))
        run_swift_command(
            _cmd,
            cwd=DATASET_DIR,
            extra_env={"NPROC_PER_NODE": "1"},
            log_file=REPO_DIR / "output" / "logs" / "sft_judge.log",
        )
        judge_elapsed_sec = round(time.time() - _t0, 1)
        judge_checkpoint_dir = find_latest_checkpoint(judge_output_root)

        if (
            judge_checkpoint_dir
            and push_to_hf.value
            and hf_token_input.value.strip()
            and hf_un_input.value.strip()
        ):
            _repo_id = f"{hf_un_input.value.strip()}/{hf_judge_repo.value.strip()}"
            judge_hf_url = push_folder_to_hf(
                judge_checkpoint_dir,
                _repo_id,
                hf_token_input.value.strip(),
                bool(hf_private.value),
                "Upload SMART-Med VLM Judge (Qwen3-VL-2B) LoRA checkpoint",
                base_model_id="Qwen/Qwen3-VL-2B-Instruct",
            )
    elif existing_judge_adapter.value.strip():
        judge_checkpoint_dir = Path(existing_judge_adapter.value.strip())

    mo.md(
        f"### Stage 2: VLM Judge SFT\n"
        f"- **Checkpoint:** `{judge_checkpoint_dir}`\n"
        f"- **Thời gian:** `{judge_elapsed_sec}s`\n"
        f"- **HuggingFace:** {judge_hf_url or 'Chưa push / Bỏ qua'}"
    )
    return judge_checkpoint_dir, judge_elapsed_sec, judge_hf_url


@app.cell
def _(
    DATASET_DIR,
    REPO_DIR,
    find_latest_checkpoint,
    grpo_beta_input,
    grpo_bs_input,
    grpo_epochs_input,
    grpo_grad_accum_input,
    grpo_lr_input,
    grpo_max_comp_input,
    grpo_num_gen_input,
    grpo_reward_weights_input,
    grpo_temp_input,
    hf_grpo_repo,
    hf_private,
    hf_token_input,
    hf_un_input,
    json,
    judge_checkpoint_dir,
    lora_alpha_input,
    lora_rank_input,
    mo,
    push_folder_to_hf,
    push_to_hf,
    run_grpo,
    run_swift_command,
    sft_checkpoint_dir,
    time,
    use_hf_source,
):
    grpo_output_root = REPO_DIR / "output" / "grpo"
    grpo_checkpoint_dir = None
    grpo_hf_url = ""
    grpo_elapsed_sec = 0.0

    if run_grpo.value:
        if not sft_checkpoint_dir:
            raise RuntimeError("Cần có SFT checkpoint trước khi chạy GRPO (bật Stage 1 hoặc điền SFT Adapter Path).")

        _num_gen = int(grpo_num_gen_input.value)
        _bs = int(grpo_bs_input.value)
        if _bs % _num_gen != 0:
            raise ValueError(
                f"Trên 1 GPU (NPROC_PER_NODE=1), grpo_bs_input ({_bs}) phải chia hết cho num_generations ({_num_gen})."
            )

        _weights = grpo_reward_weights_input.value.strip().split()
        _t0 = time.time()
        _cmd = [
            "swift",
            "rlhf",
            "--rlhf_type",
            "grpo",
            "--model",
            "Qwen/Qwen3-VL-4B-Instruct",
            "--adapters",
            str(sft_checkpoint_dir),
            "--external_plugins",
            str(REPO_DIR / "scripts" / "plugin" / "medical_vqa_rewards.py"),
            "--reward_funcs",
            "medical_vqa_acc",
            "medical_vqa_format",
            "medical_vqa_judge",
            "--reward_weights",
            *_weights,
            "--use_vllm",
            "false",
            "--tuner_type",
            "lora",
            "--lora_rank",
            str(int(lora_rank_input.value)),
            "--lora_alpha",
            str(int(lora_alpha_input.value)),
            "--torch_dtype",
            "bfloat16",
            "--dataset",
            str(DATASET_DIR / "grpo.jsonl"),
            "--load_from_cache_file",
            "true",
            "--split_dataset_ratio",
            "0.1",
            "--max_completion_length",
            str(int(grpo_max_comp_input.value)),
            "--num_train_epochs",
            str(int(grpo_epochs_input.value)),
            "--per_device_train_batch_size",
            str(_bs),
            "--per_device_eval_batch_size",
            str(_bs),
            "--learning_rate",
            grpo_lr_input.value.strip(),
            "--gradient_accumulation_steps",
            str(int(grpo_grad_accum_input.value)),
            "--save_strategy",
            "steps",
            "--eval_strategy",
            "steps",
            "--eval_steps",
            "20",
            "--save_steps",
            "20",
            "--save_total_limit",
            "3",
            "--logging_steps",
            "10",
            "--output_dir",
            str(grpo_output_root),
            "--warmup_ratio",
            "0.05",
            "--dataloader_num_workers",
            "4",
            "--num_generations",
            str(_num_gen),
            "--temperature",
            str(float(grpo_temp_input.value)),
            "--system",
            str(REPO_DIR / "scripts" / "prompt.txt"),
            "--log_completions",
            "true",
            "--report_to",
            "none",
            "--num_iterations",
            "1",
            "--async_generate",
            "false",
            "--beta",
            grpo_beta_input.value.strip(),
        ]
        if use_hf_source.value:
            _cmd.extend(["--use_hf", "true"])

        _grpo_env = {
            "NPROC_PER_NODE": "1",
            "VLM_JUDGE_BASE_MODEL": "Qwen/Qwen3-VL-2B-Instruct",
            "VLM_JUDGE_LORA": str(judge_checkpoint_dir) if judge_checkpoint_dir else "",
        }
        mo.output.replace(mo.md("🚀 **Stage 3/3:** Đang chạy GRPO (`Qwen/Qwen3-VL-4B-Instruct` + `MedVLMReward`)..."))
        run_swift_command(
            _cmd,
            cwd=DATASET_DIR,
            extra_env=_grpo_env,
            log_file=REPO_DIR / "output" / "logs" / "grpo.log",
        )
        grpo_elapsed_sec = round(time.time() - _t0, 1)
        grpo_checkpoint_dir = find_latest_checkpoint(grpo_output_root)
        if not grpo_checkpoint_dir:
            raise RuntimeError(f"GRPO hoàn tất nhưng không tìm thấy checkpoint-* trong {grpo_output_root}")

        if push_to_hf.value and hf_token_input.value.strip() and hf_un_input.value.strip():
            _meta = {
                "stage": "grpo",
                "base_model": "Qwen/Qwen3-VL-4B-Instruct",
                "sft_adapter": str(sft_checkpoint_dir),
                "judge_adapter": str(judge_checkpoint_dir) if judge_checkpoint_dir else "",
                "dataset": "JayceonHo/MedVR-3K (grpo.jsonl)",
                "epochs": int(grpo_epochs_input.value),
                "learning_rate": grpo_lr_input.value.strip(),
                "num_generations": _num_gen,
                "per_device_train_batch_size": _bs,
                "gradient_accumulation_steps": int(grpo_grad_accum_input.value),
                "max_completion_length": int(grpo_max_comp_input.value),
                "temperature": float(grpo_temp_input.value),
                "beta": grpo_beta_input.value.strip(),
                "reward_weights": grpo_reward_weights_input.value.strip(),
            }
            (grpo_checkpoint_dir / "smart_med_training_config.json").write_text(
                json.dumps(_meta, indent=2), encoding="utf-8"
            )
            _repo_id = f"{hf_un_input.value.strip()}/{hf_grpo_repo.value.strip()}"
            grpo_hf_url = push_folder_to_hf(
                grpo_checkpoint_dir,
                _repo_id,
                hf_token_input.value.strip(),
                bool(hf_private.value),
                "Upload SMART-Med GRPO LoRA checkpoint",
                base_model_id="Qwen/Qwen3-VL-4B-Instruct",
            )

    mo.md(
        f"### Stage 3: GRPO\n"
        f"- **Checkpoint:** `{grpo_checkpoint_dir}`\n"
        f"- **Thời gian:** `{grpo_elapsed_sec}s`\n"
        f"- **HuggingFace:** {grpo_hf_url or 'Chưa push / Bỏ qua'}"
    )
    return grpo_checkpoint_dir, grpo_elapsed_sec, grpo_hf_url


@app.cell
def _(
    grpo_checkpoint_dir,
    grpo_elapsed_sec,
    grpo_hf_url,
    judge_checkpoint_dir,
    judge_elapsed_sec,
    judge_hf_url,
    mo,
    pd,
    sft_checkpoint_dir,
    sft_elapsed_sec,
    sft_hf_url,
):
    summary_table = pd.DataFrame(
        [
            {
                "Stage": "1. SFT (4B)",
                "Checkpoint": str(sft_checkpoint_dir or "-"),
                "Time (s)": sft_elapsed_sec,
                "HuggingFace URL": sft_hf_url or "-",
            },
            {
                "Stage": "2. Judge SFT (2B)",
                "Checkpoint": str(judge_checkpoint_dir or "-"),
                "Time (s)": judge_elapsed_sec,
                "HuggingFace URL": judge_hf_url or "-",
            },
            {
                "Stage": "3. GRPO (4B)",
                "Checkpoint": str(grpo_checkpoint_dir or "-"),
                "Time (s)": grpo_elapsed_sec,
                "HuggingFace URL": grpo_hf_url or "-",
            },
        ]
    )
    mo.vstack([mo.md("## Tổng kết Training & HuggingFace"), mo.ui.table(summary_table)])
    return (summary_table,)


if __name__ == "__main__":
    app.run()
