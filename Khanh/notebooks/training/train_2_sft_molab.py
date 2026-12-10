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
    from collections import Counter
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

    def _extract_difficulty(row: dict) -> int:
        qe = row.get("quality_eval") or {}
        d = qe.get("difficulty")
        if d is None:
            d = (qe.get("scores_raw") or {}).get("difficulty")
        try:
            return int(d) if d is not None else 2
        except (TypeError, ValueError):
            return 2

    def _load_sorted_jsonl(path: Path) -> tuple[list[dict], dict[int, int]]:
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        rows.sort(key=_extract_difficulty)
        dist = dict(sorted(Counter(_extract_difficulty(r) for r in rows).items()))
        return rows, dist

    def _write_jsonl(path: Path, rows: list[dict]) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return path

    def prepare_curriculum_files(dataset_dir: Path, strategy: str, easy_max_diff: int) -> dict:
        """Prepare difficulty-ordered curriculum datasets inside dataset_dir/_curriculum_cache."""
        cache_dir = dataset_dir / "_curriculum_cache"
        sft_rows, sft_dist = _load_sorted_jsonl(dataset_dir / "sft.jsonl")
        ans_path = dataset_dir / "sft_answer.jsonl"
        ans_rows, ans_dist = _load_sorted_jsonl(ans_path) if ans_path.exists() else ([], {})

        if "Easy->Full" in strategy:
            p1_rows = [r for r in sft_rows if _extract_difficulty(r) <= easy_max_diff]
            p2_rows = sft_rows
            p1_file = _write_jsonl(cache_dir / "sft_phase1_easy.jsonl", p1_rows)
            p2_file = _write_jsonl(cache_dir / "sft_phase2_full_sorted.jsonl", p2_rows)
            phases = [
                {"name": f"Phase 1 (Easy diff<={easy_max_diff})", "path": p1_file, "count": len(p1_rows), "shuffle": False},
                {"name": "Phase 2 (Full Curriculum sorted 0->5)", "path": p2_file, "count": len(p2_rows), "shuffle": False},
            ]
        elif "Easy->Hard" in strategy:
            p1_rows = [r for r in sft_rows if _extract_difficulty(r) <= easy_max_diff]
            p2_rows = [r for r in sft_rows if _extract_difficulty(r) > easy_max_diff]
            if not p2_rows:
                p2_rows = sft_rows
            p1_file = _write_jsonl(cache_dir / "sft_phase1_easy.jsonl", p1_rows)
            p2_file = _write_jsonl(cache_dir / "sft_phase2_hard.jsonl", p2_rows)
            phases = [
                {"name": f"Phase 1 (Easy diff<={easy_max_diff})", "path": p1_file, "count": len(p1_rows), "shuffle": False},
                {"name": f"Phase 2 (Hard diff>{easy_max_diff})", "path": p2_file, "count": len(p2_rows), "shuffle": False},
            ]
        elif "Answer->Reasoning" in strategy:
            if not ans_rows:
                raise FileNotFoundError(f"Không tìm thấy {ans_path} cho chế độ Answer->Reasoning.")
            p1_file = _write_jsonl(cache_dir / "sft_phase1_answer_sorted.jsonl", ans_rows)
            p2_file = _write_jsonl(cache_dir / "sft_phase2_reason_sorted.jsonl", sft_rows)
            phases = [
                {"name": "Phase 1 (Answer-Only Curriculum)", "path": p1_file, "count": len(ans_rows), "shuffle": False},
                {"name": "Phase 2 (Full Reasoning Curriculum)", "path": p2_file, "count": len(sft_rows), "shuffle": False},
            ]
        elif "Single-Phase" in strategy:
            p1_file = _write_jsonl(cache_dir / "sft_sorted_ascending.jsonl", sft_rows)
            phases = [
                {"name": "Single Phase (Sorted diff 0->5)", "path": p1_file, "count": len(sft_rows), "shuffle": False},
            ]
        else:
            phases = [
                {"name": "Standard sft.sh (Shuffled)", "path": dataset_dir / "sft.jsonl", "count": len(sft_rows), "shuffle": True},
            ]

        return {
            "sft_count": len(sft_rows),
            "sft_dist": sft_dist,
            "ans_count": len(ans_rows),
            "ans_dist": ans_dist,
            "phases": phases,
        }

    return (
        ENV_DEFAULTS,
        Path,
        REPO_DIR,
        find_latest_checkpoint,
        json,
        mo,
        os,
        pd,
        prepare_curriculum_files,
        push_folder_to_hf,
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

    curriculum_strategy = mo.ui.dropdown(
        options=[
            "Paper Curriculum: Easy->Full (sft.jsonl sorted, 2 phases) - Recommended",
            "Paper Curriculum: Easy->Hard Only (diff<=2 then diff>2, 2 phases)",
            "Repo Curriculum: Answer->Reasoning (sft_answer.jsonl -> sft.jsonl, 2 phases)",
            "Single-Phase Difficulty-Sorted (sft.jsonl sorted 0->5, no shuffle)",
            "Standard scripts/sft.sh (sft.jsonl shuffled, 1 phase)",
        ],
        value="Paper Curriculum: Easy->Full (sft.jsonl sorted, 2 phases) - Recommended",
        label="Chiến lược Curriculum Learning (Paper Appendix A)",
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
    hf_private = mo.ui.switch(value=False, label="Private HF Repo (Tắt = Public)")
    use_hf_source = mo.ui.switch(value=True, label="Tải base model từ HuggingFace (--use_hf true)")
    push_to_hf = mo.ui.switch(value=True, label="Tự động Push Public lên HuggingFace")

    lora_rank_input = mo.ui.number(start=4, stop=128, value=16, step=4, label="LoRA Rank (Paper: 16)")
    lora_alpha_input = mo.ui.number(start=8, stop=256, value=32, step=8, label="LoRA Alpha (Paper: 32)")
    sft_total_epochs = mo.ui.number(start=1, stop=20, value=5, step=1, label="Tổng SFT Epochs (Paper: 5)")
    sft_phase1_epochs = mo.ui.number(
        start=1,
        stop=10,
        value=3,
        step=1,
        label="Phase 1 Epochs (nếu 2 phases; Phase 2 = Tổng - Phase 1)",
    )
    easy_max_diff_input = mo.ui.number(
        start=1,
        stop=4,
        value=2,
        step=1,
        label="Ngưỡng Difficulty Phase 1 (<= N)",
    )
    sft_lr_input = mo.ui.text(value="1e-4", label="Learning Rate (Paper: 1e-4)")
    sft_bs_input = mo.ui.number(start=1, stop=32, value=4, step=1, label="Per-Device Batch Size (96GB: 4)")
    sft_grad_accum_input = mo.ui.number(start=1, stop=64, value=12, step=1, label="Grad Accum (Eff BS = 48)")

    start_sft_btn = mo.ui.run_button(label="🚀 2/3 Finetune SFT (Qwen3-VL-4B) & Push Public HF")

    mo.vstack(
        [
            mo.md(
                f"## SMART-Med — Bước 2/3: SFT với Curriculum Learning (`Qwen3-VL-4B-Instruct`)\n"
                f"- **GPU:** `{_gpu_name}` (`{_vram_gb} GB VRAM` — tối ưu cho 1x RTX PRO 6000 Blackwell 96GB)\n"
                f"- **Env:** {_env_status}\n"
                f"- **Paper Pipeline (Appendix A):** LoRA `all-linear` (`r=16, alpha=32`), `lr=1e-4`, tổng **5 epochs**, "
                f"huấn luyện theo **Curriculum Learning** từ mẫu độ khó thấp (`difficulty` 0→2) đến mẫu khó hơn (`difficulty` 3→5)."
            ),
            curriculum_strategy,
            mo.md("### Cấu hình HuggingFace (.env — Public Repo)"),
            mo.hstack([hf_token_input, hf_un_input, hf_sft_repo], wrap=True),
            mo.hstack([hf_private, use_hf_source, push_to_hf], wrap=True),
            mo.md("### Hyperparameters (LoRA & SFT Curriculum)"),
            mo.hstack(
                [
                    lora_rank_input,
                    lora_alpha_input,
                    sft_total_epochs,
                    sft_phase1_epochs,
                    easy_max_diff_input,
                    sft_lr_input,
                    sft_bs_input,
                    sft_grad_accum_input,
                ],
                wrap=True,
            ),
            start_sft_btn,
        ]
    )
    return (
        curriculum_strategy,
        easy_max_diff_input,
        hf_private,
        hf_sft_repo,
        hf_token_input,
        hf_un_input,
        lora_alpha_input,
        lora_rank_input,
        push_to_hf,
        sft_bs_input,
        sft_grad_accum_input,
        sft_lr_input,
        sft_phase1_epochs,
        sft_total_epochs,
        start_sft_btn,
        use_hf_source,
    )


@app.cell
def _(
    REPO_DIR,
    curriculum_strategy,
    easy_max_diff_input,
    hf_token_input,
    mo,
    os,
    pd,
    prepare_curriculum_files,
    snapshot_download,
    start_sft_btn,
):
    mo.stop(
        not start_sft_btn.value,
        mo.md("⏳ Cấu hình Curriculum Learning ở trên rồi nhấn **🚀 2/3 Finetune SFT (Qwen3-VL-4B) & Push Public HF**."),
    )

    if hf_token_input.value.strip():
        os.environ["HF_TOKEN"] = hf_token_input.value.strip()
        os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token_input.value.strip()

    DATASET_DIR = REPO_DIR / "dataset" / "MedVR-3K"
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    _required = ["sft.jsonl", "sft_answer.jsonl", "imgs"]
    _missing = [f for f in _required if not (DATASET_DIR / f).exists()]
    if _missing:
        mo.output.replace(mo.md(f"📥 Đang tải `JayceonHo/MedVR-3K` (thiếu: `{_missing}`)..."))
        snapshot_download(
            repo_id="JayceonHo/MedVR-3K",
            repo_type="dataset",
            local_dir=str(DATASET_DIR),
            token=hf_token_input.value.strip() or None,
        )

    curriculum_plan = prepare_curriculum_files(
        DATASET_DIR,
        curriculum_strategy.value,
        int(easy_max_diff_input.value),
    )
    _phase_df = pd.DataFrame(
        [
            {
                "Phase": p["name"],
                "Samples": p["count"],
                "Shuffle": p["shuffle"],
                "File": str(p["path"].relative_to(DATASET_DIR)),
            }
            for p in curriculum_plan["phases"]
        ]
    )

    mo.vstack(
        [
            mo.md(
                f"✅ **Đã chuẩn bị Curriculum SFT từ `MedVR-3K`**\n"
                f"- `sft.jsonl`: `{curriculum_plan['sft_count']}` mẫu — phân bố `difficulty`: `{curriculum_plan['sft_dist']}`\n"
                f"- `sft_answer.jsonl`: `{curriculum_plan['ans_count']}` mẫu — phân bố `difficulty`: `{curriculum_plan['ans_dist']}`"
            ),
            mo.ui.table(_phase_df),
        ]
    )
    return DATASET_DIR, curriculum_plan


@app.cell
def _(
    DATASET_DIR,
    REPO_DIR,
    curriculum_plan,
    curriculum_strategy,
    find_latest_checkpoint,
    json,
    lora_alpha_input,
    lora_rank_input,
    mo,
    pd,
    run_swift_command,
    sft_bs_input,
    sft_grad_accum_input,
    sft_lr_input,
    sft_phase1_epochs,
    sft_total_epochs,
    time,
    use_hf_source,
):
    _phases = curriculum_plan["phases"]
    _total_ep = int(sft_total_epochs.value)
    if len(_phases) == 2:
        _p1_ep = min(int(sft_phase1_epochs.value), max(1, _total_ep - 1))
        _p2_ep = max(1, _total_ep - _p1_ep)
        _phase_epochs = [_p1_ep, _p2_ep]
    else:
        _phase_epochs = [_total_ep]

    _bs = int(sft_bs_input.value)
    _ga = int(sft_grad_accum_input.value)
    _prev_ckpt = None
    _phase_logs = []
    _t_all = time.time()

    for _idx, (_phase, _ep) in enumerate(zip(_phases, _phase_epochs), start=1):
        _t0 = time.time()
        _out_dir = REPO_DIR / "output" / "sft" / f"phase_{_idx}"
        _rel_ds = f"./{_phase['path'].relative_to(DATASET_DIR)}"
        _cmd = [
            "swift",
            "sft",
            "--model",
            "Qwen/Qwen3-VL-4B-Instruct",
            "--dataset",
            _rel_ds,
            "--load_from_cache_file",
            "false",
            "--output_dir",
            str(_out_dir),
            "--split_dataset_ratio",
            "0.05",
            "--tuner_type",
            "lora",
            "--torch_dtype",
            "bfloat16",
            "--num_train_epochs",
            str(_ep),
            "--per_device_train_batch_size",
            str(_bs),
            "--per_device_eval_batch_size",
            str(max(4, _bs)),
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
            str(_ga),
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
        if not _phase["shuffle"]:
            _cmd.extend(["--dataset_shuffle", "false", "--train_dataloader_shuffle", "false"])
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
                f"🚀 Đang chạy SFT **{_phase['name']}** (`{_phase['count']}` mẫu, `{_ep}` epochs, `eff_bs={_bs * _ga}`)..."
            )
        )
        run_swift_command(
            _cmd,
            cwd=DATASET_DIR,
            extra_env={"NPROC_PER_NODE": "1"},
            log_file=REPO_DIR / "output" / "logs" / f"sft_phase_{_idx}.log",
        )
        _ckpt = find_latest_checkpoint(_out_dir)
        if not _ckpt:
            raise RuntimeError(f"SFT Phase {_idx} hoàn tất nhưng không tìm thấy checkpoint-* trong {_out_dir}")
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
        "stage": "sft",
        "base_model": "Qwen/Qwen3-VL-4B-Instruct",
        "curriculum_strategy": curriculum_strategy.value,
        "phases": _phase_logs,
        "total_epochs": sum(_phase_epochs),
        "learning_rate": sft_lr_input.value.strip(),
        "lora_rank": int(lora_rank_input.value),
        "lora_alpha": int(lora_alpha_input.value),
        "per_device_train_batch_size": _bs,
        "gradient_accumulation_steps": _ga,
        "effective_batch_size": _bs * _ga,
    }
    (sft_checkpoint_dir / "smart_med_training_config.json").write_text(
        json.dumps(_meta, indent=2), encoding="utf-8"
    )

    mo.vstack(
        [
            mo.md(f"✅ **SFT Curriculum hoàn tất (`{sft_elapsed_sec}s`)** — Final Checkpoint: `{sft_checkpoint_dir}`"),
            mo.ui.table(pd.DataFrame(_phase_logs)),
        ]
    )
    return sft_checkpoint_dir, sft_elapsed_sec


@app.cell
def _(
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
            raise RuntimeError("Thiếu `HF_TOKEN` hoặc `HF_UN` (từ `.env` hoặc form) để push lên HuggingFace.")
        _repo_id = _repo if "/" in _repo else f"{_un}/{_repo}"
        mo.output.replace(mo.md(f"☁️ Đang upload SFT LoRA lên `{_repo_id}` (public={not hf_private.value})..."))
        sft_hf_url = push_folder_to_hf(
            sft_checkpoint_dir,
            _repo_id,
            _token,
            bool(hf_private.value),
            "Upload SMART-Med SFT (Qwen3-VL-4B) Curriculum LoRA checkpoint",
            base_model_id="Qwen/Qwen3-VL-4B-Instruct",
        )

    mo.md(
        f"## Tổng kết Bước 2/3: SFT Curriculum\n"
        f"- **Local Checkpoint:** `{sft_checkpoint_dir}`\n"
        f"- **Thời gian train:** `{sft_elapsed_sec}s`\n"
        f"- **Visibility:** `{'Private' if hf_private.value else 'Public'}`\n"
        f"- **HuggingFace URL:** {sft_hf_url or 'Chưa push'}\n\n"
        f"👉 Dùng repo này cho tham số `SFT Adapter` trong `train_3_grpo_molab.py`."
    )
    return (sft_hf_url,)


if __name__ == "__main__":
    app.run()
