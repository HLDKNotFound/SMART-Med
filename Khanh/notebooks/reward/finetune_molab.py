# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.20.4",
#     "torch>=2.6.0",
#     "transformers>=4.57.0,<5",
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
#     "numpy>=1.26.0",
# ]
# ///

import marimo

__generated_with = "0.20.4"
app = marimo.App(width="medium")


@app.cell
def _():
    import os

    os.environ["USE_TRITON_FP8"] = "0"
    # Molab includes TensorFlow/Keras; this pipeline uses PyTorch exclusively.
    # Transformers reads these switches on its first import in each process.
    os.environ["USE_TORCH"] = "1"
    os.environ["USE_TF"] = "0"
    os.environ["USE_FLAX"] = "0"
    os.environ["FORCE_TF_AVAILABLE"] = "0"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("IMAGE_MAX_TOKEN_NUM", "1024")
    os.environ.setdefault("VIDEO_MAX_TOKEN_NUM", "128")
    os.environ.setdefault("FPS_MAX_FRAMES", "16")
    # Thousands of small Xet reads can exhaust the shared Molab API quota.
    # Set this before importing HF (including indirect imports via transformers).
    os.environ["HF_HUB_DISABLE_XET"] = "1"

    import hashlib
    import json
    import math
    import random
    import re
    import shutil
    import subprocess
    import sys
    import time
    import uuid
    from collections import Counter, deque
    from email.utils import parsedate_to_datetime
    from importlib.metadata import version
    from pathlib import Path

    import marimo as mo
    import torch
    from dotenv import dotenv_values
    from huggingface_hub import HfApi, constants as hf_constants, hf_hub_download, snapshot_download
    from PIL import Image

    # Molab can retain an earlier HF import when this setup cell is rerun.
    hf_constants.HF_HUB_DISABLE_XET = True

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    _notebook_dir = Path(__file__).resolve().parent
    _roots = [_notebook_dir, *_notebook_dir.parents, Path.cwd(), Path("/workspace"), Path("/marimo"), Path("/content")]
    PROJECT_DIR = next(
        (p for p in _roots if (p / "src" / "vlm_reward.py").is_file()),
        _notebook_dir,
    )
    _env_candidates = [p / ".env" for p in [_notebook_dir, *_notebook_dir.parents, Path.cwd(), PROJECT_DIR]]
    _env_file = next((p for p in _env_candidates if p.is_file()), None)
    _dotenv = dotenv_values(_env_file) if _env_file else {}

    # Only the 2B judge, response-quality data, 10 epochs, and frozen use in
    # GRPO are explicit judge requirements in paper Appendix A (PDF page 14).
    # LoRA/LR/validation settings below come from scripts/sft_judge.sh.
    REWARD_CONFIG = {
        "base_model": "Qwen/Qwen3-VL-2B-Instruct",
        "dataset_repo": "JayceonHo/MedVR-3K",
        "dataset_file": "judge.jsonl",
        "epochs": 10,
        "learning_rate": "1e-4",
        "lora_rank": 16,
        "lora_alpha": 32,
        "target_modules": "all-linear",
        "freeze_vit": True,
        "freeze_aligner": True,
        "warmup_ratio": 0.05,
        "max_length": 4096,
        "validation_fraction": 0.1,
        "eval_steps": 20,
        "save_steps": 20,
        "save_total_limit": 5,
        "seed": 42,
    }
    DEFAULT_SETTINGS = {
        "hf_token": str(os.environ.get("HF_TOKEN") or _dotenv.get("HF_TOKEN") or ""),
        "hf_username": str(os.environ.get("HF_UN") or _dotenv.get("HF_UN") or ""),
        "hf_repo": "SMART-Med-Qwen3-VL-2B-Reward",
        "push_to_hf": False,
        "private_repo": True,
        "epochs": REWARD_CONFIG["epochs"],
        "batch_size": 2,
        "gradient_accumulation": 24,
        "torch_dtype": "bfloat16",
        "dataset_revision": os.environ.get("SMART_MED_MEDVR_REVISION", "main"),
        "model_revision": os.environ.get("SMART_MED_JUDGE_REVISION", "main"),
        "work_dir": os.environ.get("SMART_MED_REWARD_WORK_DIR", str(PROJECT_DIR)),
    }

    def write_json(path, value):
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def file_sha256(path):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def hub_retry_delay(error, attempt):
        """Retry rate limits/server errors, including errors wrapped by HF."""
        current = error
        visited = set()
        while current is not None and id(current) not in visited:
            visited.add(id(current))
            response = getattr(current, "response", None)
            status = getattr(response, "status_code", None)
            if status == 429 or status in (500, 502, 503, 504):
                headers = {key.lower(): value for key, value in response.headers.items()}
                retry_after = headers.get("retry-after", "")
                try:
                    return max(1.0, float(retry_after) + 1)
                except (TypeError, ValueError):
                    try:
                        return max(1.0, parsedate_to_datetime(retry_after).timestamp() - time.time() + 1)
                    except (TypeError, ValueError, OverflowError):
                        pass
                reset = re.search(r"(?:^|[;,])\s*t\s*=\s*(\d+)", headers.get("ratelimit", ""), re.I)
                if reset:
                    return float(reset.group(1)) + 1
                # The reported quota uses five-minute windows. A short blind
                # retry immediately exhausts the quota again.
                return 310.0 if status == 429 else min(60.0, 5.0 * 2**attempt)
            current = current.__cause__ or current.__context__
        return None

    def hub_call(operation, *, label, attempts=6, **kwargs):
        for attempt in range(attempts):
            try:
                return operation(**kwargs)
            except Exception as error:
                delay = hub_retry_delay(error, attempt)
                if delay is None or attempt == attempts - 1:
                    raise
                deadline = time.monotonic() + delay
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    message = f"{label}: Hugging Face is rate-limited or temporarily unavailable. Retrying in {math.ceil(remaining)}s ({attempt + 1}/{attempts - 1}). Keep the dataset/cache directory."
                    print(message, flush=True)
                    mo.output.replace(mo.md(message))
                    time.sleep(min(10.0, remaining))

    def download_judge_dataset(dataset_dir, repo_id, revision, token):
        """Download only referenced images, reusing HF's commit-aware cache."""
        source = Path(hub_call(
            hf_hub_download, label="Download judge.jsonl", repo_id=repo_id,
            repo_type="dataset", filename="judge.jsonl", revision=revision,
            local_dir=str(dataset_dir), token=token,
        ))
        root = dataset_dir.resolve()
        required = set()
        for line in source.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            for ref in json.loads(line).get("images", []):
                if not isinstance(ref, str) or Path(ref).is_absolute():
                    raise ValueError("Expected a relative dataset image path")
                path = (root / ref).resolve()
                if not path.is_relative_to(root):
                    raise ValueError("Image path escapes the dataset directory")
                required.add(path.relative_to(root).as_posix())
        for index, filename in enumerate(sorted(required), 1):
            # An existing file alone does not prove it belongs to this revision.
            # HF checks its local commit metadata and skips completed downloads
            # at the same SHA, including files left by an interrupted snapshot.
            hub_call(
                hf_hub_download, label=f"Download image {index}/{len(required)}",
                repo_id=repo_id, repo_type="dataset", filename=filename,
                revision=revision, local_dir=str(dataset_dir), token=token,
            )
            if index == 1 or index % 25 == 0 or index == len(required):
                mo.output.replace(mo.md(f"Judge images ready: **{index}/{len(required)}** (cached files reused)."))
        return len(required)

    def prepare_judge_data(dataset_dir, prepared_dir, config):
        """Validate actual judge targets/images; preserve the supplied supervision."""
        source = dataset_dir / config["dataset_file"]
        rows = []
        images_checked = set()
        labels = Counter()
        score_pattern = re.compile(r"<answer>([1-5])\|([1-5])\|([1-5])</answer>")
        root = dataset_dir.resolve()
        for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            messages = row.get("messages", [])
            if [m.get("role") for m in messages] != ["system", "user", "assistant"]:
                raise ValueError(f"Line {line_number}: expected system/user/assistant messages")
            if any(not isinstance(m.get("content"), str) or not m["content"].strip() for m in messages):
                raise ValueError(f"Line {line_number}: empty or invalid message content")
            target = messages[-1]["content"].strip()
            if score_pattern.fullmatch(target) is None:
                raise ValueError(f"Line {line_number}: expected <answer>1..5|1..5|1..5</answer>")
            image_refs = row.get("images", [])
            if not isinstance(image_refs, list) or not image_refs:
                raise ValueError(f"Line {line_number}: images must be a nonempty list")
            if messages[1]["content"].count("<image>") != len(image_refs):
                raise ValueError(f"Line {line_number}: image placeholders and image paths differ")
            for image_ref in image_refs:
                if not isinstance(image_ref, str) or Path(image_ref).is_absolute():
                    raise ValueError(f"Line {line_number}: expected relative image path")
                path = (root / image_ref).resolve()
                if not path.is_relative_to(root) or not path.is_file():
                    raise FileNotFoundError(f"Line {line_number}: invalid/missing image {image_ref}")
                if path not in images_checked:
                    with Image.open(path) as image:
                        image.verify()
                    images_checked.add(path)
            # The assistant scores alone are the supervised response. Do not
            # turn the medical candidate response in the user prompt into labels.
            rows.append({"messages": messages, "images": image_refs})
            labels[target] += 1
        if len(rows) < 10:
            raise ValueError("At least 10 valid judge examples are required")
        indices = list(range(len(rows)))
        random.Random(config["seed"]).shuffle(indices)
        val_count = max(1, int(len(rows) * config["validation_fraction"]))
        validation_ids = set(indices[:val_count])
        train = [row for i, row in enumerate(rows) if i not in validation_ids]
        validation = [row for i, row in enumerate(rows) if i in validation_ids]
        prepared_dir.mkdir(parents=True, exist_ok=False)
        split_hashes = {}
        # Absolute, runtime-resolved image paths keep generated split files
        # usable regardless of the CLI's working directory.
        for name, split in (("train.jsonl", train), ("validation.jsonl", validation)):
            portable_rows = [
                {**row, "images": [str((root / ref).resolve()) for ref in row["images"]]}
                for row in split
            ]
            path = prepared_dir / name
            path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in portable_rows), encoding="utf-8")
            # Hash relative source records so identity is independent of machine paths.
            split_hashes[name] = hashlib.sha256(
                json.dumps(split, ensure_ascii=False, sort_keys=True).encode("utf-8")
            ).hexdigest()
        train_images = {str((root / ref).resolve()) for row in train for ref in row["images"]}
        val_images = {str((root / ref).resolve()) for row in validation for ref in row["images"]}
        return {
            "source_sha256": file_sha256(source),
            "total_count": len(rows),
            "train_count": len(train),
            "validation_count": len(validation),
            "unique_images": len(images_checked),
            "label_counts": dict(labels),
            "split_sha256": split_hashes,
            "split_method": "seeded random row split; not image-disjoint",
            "shared_images_between_splits": len(train_images & val_images),
            "seed": config["seed"],
            "validation_fraction": config["validation_fraction"],
        }

    def build_train_command(model_path, prepared_dir, output_dir, config, settings):
        options = {
            "model": str(model_path),
            "use_hf": "true",
            "dataset": str(prepared_dir / "train.jsonl"),
            "val_dataset": str(prepared_dir / "validation.jsonl"),
            "split_dataset_ratio": 0,
            "output_dir": str(output_dir),
            "add_version": "false",
            "tuner_type": "lora",
            "torch_dtype": settings["torch_dtype"],
            "num_train_epochs": settings["epochs"],
            "per_device_train_batch_size": settings["batch_size"],
            "per_device_eval_batch_size": 1,
            "gradient_accumulation_steps": settings["gradient_accumulation"],
            "learning_rate": config["learning_rate"],
            "lora_rank": config["lora_rank"],
            "lora_alpha": config["lora_alpha"],
            "target_modules": config["target_modules"],
            "freeze_vit": "true",
            "freeze_aligner": "true",
            "attn_impl": "sdpa",
            "padding_free": "false",
            "packing": "false",
            "gradient_checkpointing": "true",
            "vit_gradient_checkpointing": "false",
            "max_length": config["max_length"],
            "truncation_strategy": "delete",
            "strict": "true",
            "loss_scale": "default",
            "warmup_ratio": config["warmup_ratio"],
            "eval_strategy": "steps",
            "save_strategy": "steps",
            "eval_steps": config["eval_steps"],
            "save_steps": config["save_steps"],
            "save_total_limit": config["save_total_limit"],
            "logging_steps": 10,
            # The final checkpoint represents all requested epochs. Validation
            # loss is logged, without silently selecting an earlier epoch.
            "load_best_model_at_end": "false",
            "dataset_shuffle": "true",
            "train_dataloader_shuffle": "true",
            "load_from_cache_file": "true",
            "dataset_num_proc": 4,
            "dataloader_num_workers": 4,
            "seed": config["seed"],
            "data_seed": config["seed"],
            "report_to": "none",
        }
        # Use this notebook's environment directly. The swift launcher invokes
        # torchrun whenever NPROC_PER_NODE is set, even when its value is "1".
        return [sys.executable, "-m", "swift.cli.sft", *[part for key, value in options.items() for part in (f"--{key}", str(value))]]

    def build_training_env(parent_env, token=""):
        """One local GPU process, independent of inherited launcher variables."""
        distributed_keys = {
            "NPROC_PER_NODE", "NNODES", "NODE_RANK", "RANK", "LOCAL_RANK",
            "WORLD_SIZE", "LOCAL_WORLD_SIZE", "GROUP_RANK", "ROLE_RANK",
            "ROLE_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
        }
        env = {
            key: value for key, value in parent_env.items()
            if key not in distributed_keys and not key.startswith("TORCHELASTIC_")
        }
        env.update({
            "CUDA_VISIBLE_DEVICES": parent_env.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0],
            "USE_HF": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_DISABLE_XET": "1", "PYTHONUNBUFFERED": "1",
            # Override any inherited backend settings, even after Transformers
            # was imported by an older notebook cell in the parent process.
            "USE_TORCH": "1", "USE_TF": "0", "USE_FLAX": "0",
            "FORCE_TF_AVAILABLE": "0",
        })
        if token:
            env.update({"HF_TOKEN": token, "HUGGING_FACE_HUB_TOKEN": token})
        return env

    def training_log_excerpt(log_path):
        """Keep the original traceback even when a launcher floods the log tail."""
        first_traceback = []
        errors = deque(maxlen=12)
        tail = deque(maxlen=45)
        capturing = False
        with log_path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                tail.append(line)
                if "Traceback (most recent call last):" in line:
                    capturing = True
                if capturing and len(first_traceback) < 180:
                    first_traceback.append(line)
                if re.search(r"\b\w*(?:Error|Exception):|CUDA out of memory|SIGKILL|Segmentation fault", line):
                    errors.append(line)
        sections = []
        if first_traceback:
            sections.append("First traceback:\n" + "".join(first_traceback))
        if errors:
            sections.append("Error messages:\n" + "".join(errors))
        sections.append("Final log output:\n" + "".join(tail))
        return "\n\n".join(sections)

    def run_training(command, cwd, env, log_path, token=""):
        """Stream bounded logs and terminate the child if the cell is interrupted."""
        tail = deque(maxlen=40)
        last_update = 0.0
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                command, cwd=str(cwd), env=env, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, bufsize=1,
            )
            try:
                for line in process.stdout:
                    safe_line = line.replace(token, "[REDACTED]") if token else line
                    tail.append(safe_line)
                    log.write(safe_line)
                    log.flush()
                    if time.monotonic() - last_update > 2:
                        mo.output.replace(mo.md("```text\n" + "".join(tail) + "\n```"))
                        last_update = time.monotonic()
                code = process.wait()
            except BaseException:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise
            finally:
                process.stdout.close()
        if code:
            details = training_log_excerpt(log_path)
            log_path.with_name("failure_excerpt.txt").write_text(details, encoding="utf-8")
            mo.output.replace(mo.md("```text\n" + details + "\n```"))
            raise RuntimeError(f"Reward SFT failed (exit {code}); see {log_path}\n" + details)

    def select_final_checkpoint(output_dir, expected_epochs):
        checkpoints = sorted(
            output_dir.glob("checkpoint-*"),
            key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
        )
        if not checkpoints:
            raise RuntimeError(f"No checkpoint was produced in this run: {output_dir}")
        checkpoint = checkpoints[-1]
        if not (checkpoint / "adapter_config.json").is_file() or not (
            (checkpoint / "adapter_model.safetensors").is_file() or (checkpoint / "adapter_model.bin").is_file()
        ):
            raise RuntimeError(f"Incomplete LoRA checkpoint: {checkpoint}")
        state = json.loads((checkpoint / "trainer_state.json").read_text(encoding="utf-8"))
        if float(state.get("epoch") or 0) < expected_epochs - 0.01:
            raise RuntimeError(f"Training stopped at epoch {state.get('epoch')}; expected {expected_epochs}")
        return checkpoint, state

    def export_adapter(checkpoint, export_dir, base_model, model_sha):
        """Export inference files only; never publish optimizer state or args tokens."""
        export_dir.mkdir(parents=True, exist_ok=False)
        allowed = {
            "adapter_config.json", "adapter_model.safetensors", "adapter_model.bin",
            "smart_med_training_config.json", "dataset_manifest.json", "training_metrics.json",
        }
        processor_names = {
            "preprocessor_config.json", "processor_config.json", "chat_template.json",
            "chat_template.jinja", "tokenizer.json", "tokenizer_config.json",
            "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt",
            "video_preprocessor_config.json",
        }
        for path in checkpoint.iterdir():
            if path.is_file() and path.name in allowed | processor_names:
                shutil.copy2(path, export_dir / path.name)
        adapter_path = export_dir / "adapter_config.json"
        adapter = json.loads(adapter_path.read_text(encoding="utf-8"))
        adapter["base_model_name_or_path"] = base_model
        adapter["revision"] = model_sha
        write_json(adapter_path, adapter)
        (export_dir / "README.md").write_text(
            "---\nbase_model: " + base_model + "\nlibrary_name: peft\n"
            "tags:\n- smart-med\n- reward-model\n- qwen3_vl\n---\n\n"
            "# SMART-Med reasoning-quality judge\n\n"
            "LoRA SFT of Qwen3-VL-2B-Instruct on MedVR-3K response-quality annotations. "
            "See smart_med_training_config.json for actual epochs, revisions and settings.\n\n"
            "Input: medical image, question, candidate response. "
            "Output: `<answer>logic|factual|image</answer>`, each score in 1..5.\n\n"
            "Use as a frozen judge in GRPO with the existing medical_vqa_rewards.py plugin. "
            "The plugin normalizes expected digit scores and weights them 0.3/0.5/0.2. "
            "Training loss alone does not establish reward quality or reproduce downstream GRPO results.\n",
            encoding="utf-8",
        )

    return (
        DEFAULT_SETTINGS, HfApi, Image, PROJECT_DIR, Path, REWARD_CONFIG,
        build_train_command, build_training_env, download_judge_dataset, export_adapter, hub_call, json, math, mo, os,
        prepare_judge_data, run_training, select_final_checkpoint, shutil,
        snapshot_download, sys, time, torch, training_log_excerpt, uuid, version, write_json,
    )


@app.cell
def _(DEFAULT_SETTINGS, REWARD_CONFIG, mo, torch):
    _gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU — select a Molab GPU runtime"
    settings_form = mo.ui.dictionary({
        "hf_token": mo.ui.text(value=DEFAULT_SETTINGS["hf_token"], kind="password", label="HF_TOKEN"),
        "hf_username": mo.ui.text(value=DEFAULT_SETTINGS["hf_username"], label="HF username"),
        "hf_repo": mo.ui.text(value=DEFAULT_SETTINGS["hf_repo"], label="Upload repository (name or owner/name)"),
        "push_to_hf": mo.ui.switch(value=DEFAULT_SETTINGS["push_to_hf"], label="Upload adapter after training"),
        "private_repo": mo.ui.switch(value=DEFAULT_SETTINGS["private_repo"], label="Private Hugging Face repository"),
        "epochs": mo.ui.number(start=1, stop=30, value=DEFAULT_SETTINGS["epochs"], label="Epochs (paper: 10)"),
        "batch_size": mo.ui.number(start=1, stop=32, value=DEFAULT_SETTINGS["batch_size"], label="Per-device train batch (one GPU)"),
        "gradient_accumulation": mo.ui.number(start=1, stop=128, value=DEFAULT_SETTINGS["gradient_accumulation"], label="Gradient accumulation"),
        "torch_dtype": mo.ui.dropdown(options=["bfloat16", "float16"], value=DEFAULT_SETTINGS["torch_dtype"], label="Precision (select float16 for T4)"),
        "dataset_revision": mo.ui.text(value=DEFAULT_SETTINGS["dataset_revision"], label="MedVR-3K revision / commit"),
        "model_revision": mo.ui.text(value=DEFAULT_SETTINGS["model_revision"], label="Base model revision / commit"),
        "work_dir": mo.ui.text(value=DEFAULT_SETTINGS["work_dir"], label="Working directory for dataset and outputs"),
    }).form(submit_button_label="Start reward model fine-tuning", show_clear_button=False)
    mo.vstack([
        mo.md(
            "## SMART-Med — Reward model fine-tuning on Molab\n"
            f"**GPU:** {_gpu}\n\n"
            "SFT a local VLM judge to predict three quality scores; then freeze it for GRPO. "
            "The supplied `judge.jsonl` already contains the labels; no external judge API is needed."
        ),
        mo.ui.table([
            {"Setting": "Model / epochs", "Value": f"{REWARD_CONFIG['base_model']} / 10", "Source": "Paper Appendix A, PDF p.14"},
            {"Setting": "Supervision", "Value": "image + question + candidate response → <answer>L|F|I</answer>", "Source": "judge.jsonl / sft_judge.sh"},
            {"Setting": "LoRA / LR", "Value": "r=16, alpha=32, all-linear; LR=1e-4", "Source": "sft_judge.sh"},
            {"Setting": "Frozen modules", "Value": "vision encoder and aligner", "Source": "sft_judge.sh"},
            {"Setting": "Validation", "Value": "seeded row split 10%; final checkpoint after all epochs", "Source": "Script split ratio; explicit checkpoint selection"},
            {"Setting": "Molab batch", "Value": "2 × accumulation 24 = 48, one GPU; eval batch 1", "Source": "Molab adaptation; paper used 8 H100 GPUs"},
        ]),
        mo.md("Submit the form to download and train. Upload is optional. On memory errors, try batch 1 / accumulation 48."),
        settings_form,
    ])
    return (settings_form,)


@app.cell
def _(DEFAULT_SETTINGS, Path, mo, training_log_excerpt):
    _previous_logs = list((Path(DEFAULT_SETTINGS["work_dir"]) / "output" / "reward").glob("*/training.log"))
    _latest_log = max(_previous_logs, key=lambda path: path.stat().st_mtime) if _previous_logs else None
    mo.accordion({
        "Previous training log (diagnostics without restarting training)": mo.md(
            f"Log: `{_latest_log}`\n\n```text\n{training_log_excerpt(_latest_log)}\n```"
            if _latest_log else "No previous training log in the default working directory."
        )
    })
    return


@app.cell
def _(
    DEFAULT_SETTINGS, HfApi, Path, REWARD_CONFIG, build_training_env,
    download_judge_dataset, hub_call, mo, os, prepare_judge_data, run_training,
    settings_form, shutil, snapshot_download, sys, time, torch, uuid, version, write_json,
):
    mo.stop(
        mo.app_meta().mode != "script" and settings_form.value is None,
        mo.md("Review the settings, then submit the form to start."),
    )
    run_settings = dict(DEFAULT_SETTINGS if mo.app_meta().mode == "script" else settings_form.value)
    if not torch.cuda.is_available():
        raise RuntimeError("This notebook requires a CUDA GPU runtime on Molab")
    if run_settings["torch_dtype"] == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU does not support bfloat16; select float16 (e.g. on a T4)")
    if version("ms-swift") != "4.6.2":
        raise RuntimeError("This notebook expects ms-swift==4.6.2 from its dependency header")

    def _prepare_run(settings):
        token = settings["hf_token"].strip() or None
        api = HfApi(token=token)
        if settings["push_to_hf"]:
            if token is None:
                raise ValueError("Provide HF_TOKEN with write access or turn upload off")
            identity = hub_call(api.whoami, label="Check HF account")
            destination = settings["hf_repo"].strip()
            owner = settings["hf_username"].strip() or identity["name"]
            if not destination:
                raise ValueError("Upload repository cannot be empty")
            settings = {**settings, "resolved_upload_repo": destination if "/" in destination else f"{owner}/{destination}"}
        work_dir = Path(settings["work_dir"]).expanduser().resolve()
        dataset_dir = work_dir / "dataset" / "MedVR-3K"
        run_dir = work_dir / "output" / "reward" / (time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8])
        run_dir.mkdir(parents=True, exist_ok=False)
        # Import in a fresh child process so backend switches apply even when
        # the running Molab kernel has cached Transformers from an earlier run.
        mo.output.replace(mo.md("Checking PyTorch training imports before downloading data/model..."))
        run_training(
            [sys.executable, "-c", (
                "from transformers import Trainer, Qwen3VLForConditionalGeneration; "
                "from transformers.utils import is_tf_available; "
                "assert not is_tf_available(), 'TensorFlow must be disabled for reward SFT'; "
                "from swift.pipelines import sft_main; "
                "print('PyTorch reward training imports OK')"
            )],
            cwd=run_dir, env=build_training_env(os.environ, token or ""),
            log_path=run_dir / "preflight.log", token=token or "",
        )
        # Resolve mutable branches once and use exactly those commits for downloads.
        dataset_sha = hub_call(api.dataset_info, label="Resolve dataset revision", repo_id=REWARD_CONFIG["dataset_repo"], revision=settings["dataset_revision"].strip() or "main").sha
        model_sha = hub_call(api.model_info, label="Resolve model revision", repo_id=REWARD_CONFIG["base_model"], revision=settings["model_revision"].strip() or "main").sha
        download_judge_dataset(dataset_dir, REWARD_CONFIG["dataset_repo"], dataset_sha, token)
        prepared_dir = run_dir / "prepared"
        manifest = {
            **prepare_judge_data(dataset_dir, prepared_dir, REWARD_CONFIG),
            "dataset_repo": REWARD_CONFIG["dataset_repo"],
            "requested_revision": settings["dataset_revision"], "resolved_revision": dataset_sha,
            "download_strategy": "sequential referenced images, HTTP without Xet; commit-aware HF cache and rate-limit retry",
        }
        write_json(run_dir / "dataset_manifest.json", manifest)
        model_path = Path(hub_call(
            snapshot_download, label="Download base model",
            repo_id=REWARD_CONFIG["base_model"], revision=model_sha, token=token, max_workers=1,
            ignore_patterns=["*.bin", "*.pt", "*.pth", "*.onnx", "*.gguf", "original/*"],
        ))
        return settings, run_dir, prepared_dir, model_path, model_sha, manifest

    run_settings, run_dir, prepared_dir, model_path, model_sha, dataset_manifest = _prepare_run(run_settings)
    mo.md(
        f"Ready: **{dataset_manifest['train_count']} train / {dataset_manifest['validation_count']} validation**. "
        f"Dataset commit: `{dataset_manifest['resolved_revision']}`. "
        f"Images shared across splits: `{dataset_manifest['shared_images_between_splits']}`. "
        f"Run directory: `{run_dir}`."
    )
    return dataset_manifest, model_path, model_sha, prepared_dir, run_dir, run_settings


@app.cell
def _(
    REWARD_CONFIG, build_train_command, build_training_env, dataset_manifest, export_adapter, json,
    math, mo, model_path, model_sha, os, prepared_dir, run_dir, run_settings,
    run_training, select_final_checkpoint, sys, time, torch, version, write_json,
):
    def _train_reward():
        output_dir = run_dir / "checkpoints"
        command = build_train_command(model_path, prepared_dir, output_dir, REWARD_CONFIG, run_settings)
        token = run_settings["hf_token"].strip()
        child_env = build_training_env(os.environ, token)
        effective_batch = int(run_settings["batch_size"]) * int(run_settings["gradient_accumulation"])
        metadata = {
            **REWARD_CONFIG,
            "epochs": int(run_settings["epochs"]),
            "stage": "reward_judge_sft",
            "objective": "assistant-token cross entropy on three quality scores",
            "paper": "SMART-Med Appendix A, PDF page 14",
            "requested_model_revision": run_settings["model_revision"],
            "resolved_model_revision": model_sha,
            "resolved_dataset_revision": dataset_manifest["resolved_revision"],
            "per_device_train_batch_size": int(run_settings["batch_size"]),
            "per_device_eval_batch_size": 1,
            "gradient_accumulation_steps": int(run_settings["gradient_accumulation"]),
            "effective_batch_size": effective_batch, "world_size": 1,
            "launcher": "notebook Python: -m swift.cli.sft (single process; no torchrun)",
            "transformers_backend": {"USE_TORCH": "1", "USE_TF": "0", "USE_FLAX": "0", "FORCE_TF_AVAILABLE": "0"},
            "torch_dtype": run_settings["torch_dtype"],
            "checkpoint_selection": "final checkpoint after requested epochs",
            "steps_per_epoch_estimate": math.ceil(math.ceil(dataset_manifest["train_count"] / int(run_settings["batch_size"])) / int(run_settings["gradient_accumulation"])),
            "truncation_strategy": "delete (ms-swift may omit examples exceeding max_length; inspect logs)",
            "packages": {name: version(name) for name in ["marimo", "ms-swift", "torch", "transformers", "peft", "accelerate", "modelscope", "datasets", "huggingface_hub", "qwen-vl-utils"]},
            "python": sys.version, "gpu": torch.cuda.get_device_name(0),
            "command": command,
            "reproduction_notes": [
                "Paper specifies the 2B judge trained on response-quality pairs for 10 epochs, frozen during GRPO.",
                "LoRA/LR/max length/frozen vision modules come from sft_judge.sh, which defaults to 5 epochs.",
                "One-GPU batch/accumulation adapts the script's nominal batch 2 x 6 x 4 = 48 for Molab.",
                "Validation uses a seeded random row split with the official script's 10% ratio; it is not image-disjoint.",
                "This notebook trains the reward judge only; no claim of downstream GRPO accuracy reproduction.",
            ],
        }
        write_json(run_dir / "smart_med_training_config.json", metadata)
        write_json(run_dir / "status.json", {"training": "running"})
        started = time.monotonic()
        try:
            run_training(command, prepared_dir, child_env, run_dir / "training.log", token=token)
            checkpoint, trainer_state = select_final_checkpoint(output_dir, int(run_settings["epochs"]))
        except BaseException as exc:
            write_json(run_dir / "status.json", {"training": "failed_or_interrupted", "error_type": type(exc).__name__})
            raise
        elapsed = round(time.monotonic() - started, 1)
        metadata = {**metadata, "elapsed_seconds": elapsed, "completed_epoch": trainer_state.get("epoch"), "global_step": trainer_state.get("global_step")}
        metrics = {"epoch": trainer_state.get("epoch"), "global_step": trainer_state.get("global_step"), "log_history": trainer_state.get("log_history", [])}
        write_json(checkpoint / "smart_med_training_config.json", metadata)
        write_json(checkpoint / "dataset_manifest.json", dataset_manifest)
        write_json(checkpoint / "training_metrics.json", metrics)
        write_json(run_dir / "smart_med_training_config.json", metadata)
        export_dir = run_dir / "adapter"
        export_adapter(checkpoint, export_dir, REWARD_CONFIG["base_model"], model_sha)
        write_json(run_dir / "status.json", {
            "training": "completed", "quality_evaluation": "not_run",
            "checkpoint": str(checkpoint), "adapter": str(export_dir),
        })
        return checkpoint, export_dir, elapsed

    reward_checkpoint, reward_adapter, reward_elapsed = _train_reward()
    mo.md(
        f"Training completed in `{reward_elapsed}` seconds. Final checkpoint: `{reward_checkpoint}`. "
        f"Portable LoRA adapter: `{reward_adapter}`. Training metrics are saved; reward-quality evaluation remains separate."
    )
    return reward_adapter, reward_checkpoint, reward_elapsed


@app.cell
def _(HfApi, REWARD_CONFIG, mo, reward_adapter, reward_checkpoint, reward_elapsed, run_settings):
    reward_hf_url = ""
    if run_settings["push_to_hf"]:
        _repo = run_settings["resolved_upload_repo"]
        _api = HfApi(token=run_settings["hf_token"].strip())
        _api.create_repo(repo_id=_repo, repo_type="model", private=bool(run_settings["private_repo"]), exist_ok=True)
        _api.upload_folder(
            folder_path=str(reward_adapter), repo_id=_repo, repo_type="model",
            commit_message="Upload SMART-Med reward judge LoRA and reproduction manifest",
        )
        reward_hf_url = f"https://huggingface.co/{_repo}"
    mo.md(
        "## Reward judge ready\n"
        f"- Base model: `{REWARD_CONFIG['base_model']}`\n"
        f"- Epochs: `{run_settings['epochs']}`; elapsed: `{reward_elapsed}` seconds\n"
        f"- Resume checkpoint: `{reward_checkpoint}`\n"
        f"- Inference adapter: `{reward_adapter}`\n"
        f"- Hugging Face: {reward_hf_url or 'Upload disabled'}\n\n"
        "For the existing GRPO reward plugin, use the local adapter directory:\n"
        f"```bash\nexport VLM_JUDGE_BASE_MODEL={REWARD_CONFIG['base_model']}\n"
        f"export VLM_JUDGE_LORA='{reward_adapter}'\n```\n"
        "The plugin loads the adapter, calls `eval()`, and freezes the judge parameters."
    )
    return (reward_hf_url,)


if __name__ == "__main__":
    app.run()
