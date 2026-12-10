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
        return root

    def resolve_adapter_source(spec: str, hf_un: str, cache_dir: Path, token: str) -> Path:
        """Resolve a local adapter checkpoint path or download a HuggingFace LoRA repo locally."""
        clean = spec.strip()
        if not clean:
            raise ValueError("Adapter source không được để trống.")
        for candidate in (Path(clean), REPO_DIR / clean, REPO_DIR.parent / clean):
            if candidate.exists():
                return _unwrap_adapter_dir(candidate.resolve())

        repo_id = clean if "/" in clean else (f"{hf_un}/{clean}" if hf_un else clean)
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
        """Create HuggingFace model repo (public by default) and upload trained LoRA checkpoint."""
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
        Path,
        REPO_DIR,
        find_latest_checkpoint,
        json,
        mo,
        os,
        pd,
        push_folder_to_hf,
        resolve_adapter_source,
        run_swift_command,
        snapshot_download,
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
    _un_prefix = f"{ENV_DEFAULTS['HF_UN']}/" if ENV_DEFAULTS["HF_UN"] else ""

    preset_mode = mo.ui.dropdown(
        options=[
            "Paper Appendix A (1 epoch, lr=1e-6, G=6, ga=3) - Recommended",
            "Official Repo scripts/grpo.sh (3 epochs, lr=3e-6, G=8, ga=2)",
        ],
        value="Paper Appendix A (1 epoch, lr=1e-6, G=6, ga=3) - Recommended",
        label="Preset Hyperparameters GRPO",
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
    sft_adapter_source = mo.ui.text(
        value=f"{_un_prefix}SMART-Med-Qwen3-VL-4B-SFT",
        label="SFT Adapter (HF repo hoặc local path từ Bước 2)",
    )
    judge_adapter_source = mo.ui.text(
        value=f"{_un_prefix}SMART-Med-Qwen3-VL-2B-Judge",
        label="Judge Adapter (HF repo hoặc local path từ Bước 1)",
    )
    hf_grpo_repo = mo.ui.text(
        value="SMART-Med-Qwen3-VL-4B-GRPO",
        label="Tên repo GRPO trên HF",
    )
    hf_private = mo.ui.switch(value=False, label="Private HF Repo (Tắt = Public)")
    use_hf_source = mo.ui.switch(value=True, label="Tải base model từ HuggingFace (--use_hf true)")
    push_to_hf = mo.ui.switch(value=True, label="Tự động Push Public lên HuggingFace")

    start_grpo_btn = mo.ui.run_button(label="🚀 3/3 Finetune GRPO (Qwen3-VL-4B + Judge VLM) & Push Public HF")

    mo.vstack(
        [
            mo.md(
                f"## SMART-Med — Bước 3/3: GRPO Reinforcement Learning (`Qwen3-VL-4B-Instruct`)\n"
                f"- **GPU:** `{_gpu_name}` (`{_vram_gb} GB VRAM` — chạy đồng thời Policy 4B + Frozen Judge 2B trên 1x RTX PRO 6000 Blackwell 96GB)\n"
                f"- **Env:** {_env_status}\n"
                f"- **Paper Pipeline (Appendix A & Sec. 3.2):** Khởi tạo từ SFT LoRA (Bước 2), tối ưu trên **494 mẫu độ khó cao** (`grpo.jsonl`) "
                f"với 3 reward: `medical_vqa_acc` (CAR), `medical_vqa_format`, và `medical_vqa_judge` (Judgment VLM Bước 1 đóng băng)."
            ),
            preset_mode,
            mo.md("### Cấu hình HuggingFace (.env — Public Repo) & Adapter đầu vào"),
            mo.hstack([hf_token_input, hf_un_input, hf_grpo_repo], wrap=True),
            mo.hstack([sft_adapter_source, judge_adapter_source], wrap=True),
            mo.hstack([hf_private, use_hf_source, push_to_hf], wrap=True),
            start_grpo_btn,
        ]
    )
    return (
        hf_grpo_repo,
        hf_private,
        hf_token_input,
        hf_un_input,
        judge_adapter_source,
        preset_mode,
        push_to_hf,
        sft_adapter_source,
        start_grpo_btn,
        use_hf_source,
    )


@app.cell
def _(mo, preset_mode):
    _is_paper = "Paper" in preset_mode.value
    lora_rank_input = mo.ui.number(start=4, stop=128, value=16, step=4, label="LoRA Rank (Paper: 16)")
    lora_alpha_input = mo.ui.number(start=8, stop=256, value=32, step=8, label="LoRA Alpha (Paper: 32)")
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
        label="num_generations (Paper: 6, grpo.sh: 8)",
    )
    grpo_bs_input = mo.ui.number(
        start=2,
        stop=32,
        value=6 if _is_paper else 8,
        step=1,
        label="Per-Device BS (chia hết cho num_generations)",
    )
    grpo_grad_accum_input = mo.ui.number(
        start=1,
        stop=32,
        value=3 if _is_paper else 2,
        step=1,
        label="Grad Accum (Paper: 3, grpo.sh: 2)",
    )
    grpo_max_comp_input = mo.ui.number(
        start=256,
        stop=2048,
        value=768,
        step=64,
        label="max_completion_length (768)",
    )
    grpo_temp_input = mo.ui.number(
        start=0.1,
        stop=2.0,
        value=1.0,
        step=0.1,
        label="temperature (1.0)",
    )
    grpo_beta_input = mo.ui.text(value="0.001", label="KL beta (0.001)")
    grpo_reward_weights_input = mo.ui.text(value="1 2 1", label="Reward Weights (acc format judge)")
    judge_batch_size_input = mo.ui.number(
        start=1,
        stop=16,
        value=6 if _is_paper else 8,
        step=1,
        label="JUDGE_BATCH_SIZE (96GB: 6-8)",
    )

    mo.vstack(
        [
            mo.md("### Hyperparameters (GRPO & Judge Inference)"),
            mo.hstack(
                [
                    lora_rank_input,
                    lora_alpha_input,
                    grpo_epochs_input,
                    grpo_lr_input,
                    grpo_num_gen_input,
                    grpo_bs_input,
                    grpo_grad_accum_input,
                    grpo_max_comp_input,
                    grpo_temp_input,
                    grpo_beta_input,
                    grpo_reward_weights_input,
                    judge_batch_size_input,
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
        judge_batch_size_input,
        lora_alpha_input,
        lora_rank_input,
    )


@app.cell
def _(
    REPO_DIR,
    hf_token_input,
    hf_un_input,
    judge_adapter_source,
    mo,
    os,
    resolve_adapter_source,
    sft_adapter_source,
    snapshot_download,
    start_grpo_btn,
    use_hf_source,
):
    mo.stop(
        not start_grpo_btn.value,
        mo.md("⏳ Nhập SFT Adapter + Judge Adapter ở trên rồi nhấn **🚀 3/3 Finetune GRPO (Qwen3-VL-4B + Judge VLM) & Push Public HF**."),
    )

    _token = hf_token_input.value.strip()
    _un = hf_un_input.value.strip()
    if _token:
        os.environ["HF_TOKEN"] = _token
        os.environ["HUGGING_FACE_HUB_TOKEN"] = _token

    DATASET_DIR = REPO_DIR / "dataset" / "MedVR-3K"
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    _required = ["grpo.jsonl", "imgs"]
    _missing = [f for f in _required if not (DATASET_DIR / f).exists()]
    if _missing:
        mo.output.replace(mo.md(f"📥 Đang tải `JayceonHo/MedVR-3K` (thiếu: `{_missing}`)..."))
        snapshot_download(
            repo_id="JayceonHo/MedVR-3K",
            repo_type="dataset",
            local_dir=str(DATASET_DIR),
            token=_token or None,
        )

    with open(DATASET_DIR / "grpo.jsonl", "r", encoding="utf-8") as _f:
        _grpo_count = sum(1 for _ in _f)

    mo.output.replace(mo.md("📥 Đang chuẩn bị SFT Adapter & Judge VLM Adapter..."))
    resolved_sft_dir = resolve_adapter_source(
        sft_adapter_source.value,
        _un,
        REPO_DIR / "artifacts" / "sft_lora",
        _token,
    )
    resolved_judge_dir = resolve_adapter_source(
        judge_adapter_source.value,
        _un,
        REPO_DIR / "artifacts" / "judge_lora",
        _token,
    )

    judge_base_model_ref = "Qwen/Qwen3-VL-2B-Instruct"
    if use_hf_source.value:
        _local_2b = REPO_DIR / "artifacts" / "Qwen3-VL-2B-Instruct"
        if not (_local_2b / "config.json").exists():
            mo.output.replace(mo.md("📥 Đang tải base `Qwen/Qwen3-VL-2B-Instruct` từ HuggingFace cho MedVLMReward..."))
            snapshot_download(
                repo_id="Qwen/Qwen3-VL-2B-Instruct",
                local_dir=str(_local_2b),
                token=_token or None,
            )
        judge_base_model_ref = str(_local_2b)

    mo.md(
        f"✅ **Sẵn sàng chạy GRPO**\n"
        f"- **Dataset `grpo.jsonl` (high-difficulty):** `{_grpo_count}` mẫu\n"
        f"- **SFT Adapter:** `{resolved_sft_dir}`\n"
        f"- **Judge VLM Base:** `{judge_base_model_ref}`\n"
        f"- **Judge VLM LoRA:** `{resolved_judge_dir}`"
    )
    return DATASET_DIR, judge_base_model_ref, resolved_judge_dir, resolved_sft_dir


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
    json,
    judge_base_model_ref,
    judge_batch_size_input,
    lora_alpha_input,
    lora_rank_input,
    mo,
    resolved_judge_dir,
    resolved_sft_dir,
    run_swift_command,
    time,
    use_hf_source,
):
    grpo_output_root = REPO_DIR / "output" / "grpo"
    _num_gen = int(grpo_num_gen_input.value)
    _bs = int(grpo_bs_input.value)
    if _bs % _num_gen != 0:
        raise ValueError(
            f"Trên 1 GPU (NPROC_PER_NODE=1), Per-Device BS ({_bs}) phải chia hết cho num_generations ({_num_gen})."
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
        str(resolved_sft_dir),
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
        "VLM_JUDGE_BASE_MODEL": judge_base_model_ref,
        "VLM_JUDGE_LORA": str(resolved_judge_dir),
        "JUDGE_BATCH_SIZE": str(int(judge_batch_size_input.value)),
    }
    mo.output.replace(
        mo.md(
            f"🚀 Đang chạy **GRPO** (`epochs={int(grpo_epochs_input.value)}`, `lr={grpo_lr_input.value.strip()}`, "
            f"`G={_num_gen}`, `ga={int(grpo_grad_accum_input.value)}`, Judge VLM=`{resolved_judge_dir.name}`)..."
        )
    )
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

    _meta = {
        "stage": "grpo",
        "base_model": "Qwen/Qwen3-VL-4B-Instruct",
        "sft_adapter": str(resolved_sft_dir),
        "judge_base_model": judge_base_model_ref,
        "judge_adapter": str(resolved_judge_dir),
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
        "judge_batch_size": int(judge_batch_size_input.value),
    }
    (grpo_checkpoint_dir / "smart_med_training_config.json").write_text(
        json.dumps(_meta, indent=2), encoding="utf-8"
    )

    mo.md(
        f"✅ **GRPO hoàn tất (`{grpo_elapsed_sec}s`)**\n"
        f"- **Checkpoint:** `{grpo_checkpoint_dir}`"
    )
    return grpo_checkpoint_dir, grpo_elapsed_sec


@app.cell
def _(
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
            raise RuntimeError("Thiếu `HF_TOKEN` hoặc `HF_UN` (từ `.env` hoặc form) để push lên HuggingFace.")
        _repo_id = _repo if "/" in _repo else f"{_un}/{_repo}"
        mo.output.replace(mo.md(f"☁️ Đang upload GRPO LoRA lên `{_repo_id}` (public={not hf_private.value})..."))
        grpo_hf_url = push_folder_to_hf(
            grpo_checkpoint_dir,
            _repo_id,
            _token,
            bool(hf_private.value),
            "Upload SMART-Med GRPO (Qwen3-VL-4B) LoRA checkpoint",
            base_model_id="Qwen/Qwen3-VL-4B-Instruct",
        )

    mo.md(
        f"## Tổng kết Bước 3/3: GRPO\n"
        f"- **Local Checkpoint:** `{grpo_checkpoint_dir}`\n"
        f"- **Thời gian train:** `{grpo_elapsed_sec}s`\n"
        f"- **Visibility:** `{'Private' if hf_private.value else 'Public'}`\n"
        f"- **HuggingFace URL:** {grpo_hf_url or 'Chưa push'}\n\n"
        f"👉 Dùng checkpoint này cho suy luận SMART-Med:\n"
        f"```bash\npython src/smart_agent.py --dataset Slake --size 200 --repeat 5 --lora {grpo_checkpoint_dir}\n```"
    )
    return (grpo_hf_url,)


if __name__ == "__main__":
    app.run()
