"""CPU-only audit of existing HF predictions; does not generate replacement predictions."""

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sft_reports import evaluation_reports


def audit(repo, output_dir, token=None):
    import pandas as pd
    from huggingface_hub import HfApi, hf_hub_download

    revision = HfApi(token=token).repo_info(repo, repo_type="dataset").sha
    frames = []
    for dataset, slug in (("Slake", "slake"), ("PathVQA", "pathvqa"), ("VQA-RAD", "vqa_rad"), ("PMC-VQA", "pmc_vqa")):
        for task in (("MC",) if dataset == "PMC-VQA" else ("MC", "FF")):
            filename = f"sft_paper_{slug}_{task.lower()}" + ("_judged_qwen3_14b.parquet" if task == "FF" else ".parquet")
            frame = pd.read_parquet(hf_hub_download(repo, filename, repo_type="dataset", revision=revision, token=token))
            frame["cohort"] = "legacy_sft_routed"
            frame["answer_parse_valid"] = frame["initial_response"].str.contains(r"(?is)<answer>.*?</answer>", regex=True)
            frames.append(frame)
    reports = evaluation_reports(frames)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in reports.items():
        frame.to_csv(output_dir / f"legacy_{name}.csv", index=False)
    (output_dir / "status.json").write_text(json.dumps({
        "source_repository": repo, "source_revision": revision, "status": "audit_of_existing_predictions",
        "measured_base_comparison_available": False,
        "new_training_or_inference_performed": False,
        "note": "Initial FF semantic scores were not saved in the legacy artifacts. New Molab pipeline judges both initial and final answers.",
    }, indent=2))
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.repo, args.output_dir, os.environ.get("HF_TOKEN"))
    print(result["summary"].to_string(index=False))
