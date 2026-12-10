"""Run training, paired inference and judging; each stage publishes to the existing HF repos."""

from pathlib import Path
import json
import os
import subprocess
import sys


def main():
    import torch

    root = Path(__file__).resolve().parents[1]
    if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).total_memory < 24 * 1024**3:
        raise RuntimeError("This bf16 pipeline requires a GPU with at least 24 GB VRAM; use the Molab 96 GB runtime.")
    for notebook in ("sft_paper_molab.py", "eval_sft_paper_molab.py", "rejudge_sft_hf_qwen3_14b_molab.py"):
        print(f"Starting {notebook}", flush=True)
        subprocess.run([sys.executable, str(root / "notebooks" / "sft" / notebook)], cwd=root, check=True)
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    status = json.dumps({
        "training_status": "completed", "evaluation_status": "completed",
        "protocol": "mixed-answer-v1", "evaluation_repository": "HLDKNotFound/smart-med-sft-eval-v2",
        "evaluation_revision": api.repo_info("HLDKNotFound/smart-med-sft-eval-v2", repo_type="dataset").sha,
    }, indent=2).encode()
    api.upload_file(path_or_fileobj=status, path_in_repo="pipeline_status.json",
                    repo_id="HLDKNotFound/SMART-Med-Qwen3-VL-4B-SFT-v2", repo_type="model",
                    commit_message="Record completed mixed SFT and measured paired evaluation")
    print("Finished: selected SFT weights and measured paired results uploaded to the configured existing repositories.", flush=True)


if __name__ == "__main__":
    main()
