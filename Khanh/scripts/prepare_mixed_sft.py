"""Build concise MC + FF SFT from benchmark TRAIN splits, grouped by image.

No generated reasoning or certainty labels are invented. Test images are used
only as an exclusion list; their questions and labels never become targets.
"""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import html
import json
from pathlib import Path
import random
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sft_protocol import SYSTEM_PROMPT, answer_prompt


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


@lru_cache(maxsize=None)
def image_hash(path):
    from PIL import Image, ImageOps

    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        return hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()


def source_rows(data_root, split):
    for dataset in ("Slake", "VQA-RAD", "PathQA"):
        path = data_root / dataset / f"{split}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"Required benchmark split is missing: {path}")
        for index, row in enumerate(read_jsonl(path)):
            if dataset == "Slake":
                if row.get("base_type", "vqa") != "vqa" or row.get("q_lang", "en") != "en":
                    continue
                question, answer = row["question"], row["answer"]
                image = data_root / dataset / "raw_data" / "imgs" / row["img_name"]
            elif dataset == "VQA-RAD":
                question, answer = row["question"], row["answer"]
                image = data_root / dataset / "images" / row["image_name"]
            else:
                question, answer = row["sent"], next(iter(row["label"]))
                image = data_root / dataset / "raw_data" / "images" / split / (row["img_id"] + ".jpg")
            if not image.is_file():
                raise FileNotFoundError(image)
            question, answer = str(question).strip(), str(answer).strip()
            if not question or not answer:
                continue
            task = "MC" if answer.casefold() in {"yes", "no"} else "FF"
            yield dict(dataset=dataset, source_split=split, source_index=index,
                       question=question, answer=answer.upper() if task == "MC" else answer,
                       task=task, image_path=str(image.resolve()), image_sha256=image_hash(str(image.resolve())))


def build_dataset(data_root, output_dir, seed=42, max_per_stratum=1200, val_ratio=0.1):
    data_root, output_dir = Path(data_root), Path(output_dir)
    test_hashes = {row["image_sha256"] for row in source_rows(data_root, "test")}
    excluded, duplicates = Counter(), Counter()
    strata, seen = defaultdict(list), set()
    for row in source_rows(data_root, "train"):
        key = (row["image_sha256"], row["question"].casefold(), row["answer"].casefold())
        if row["image_sha256"] in test_hashes:
            excluded[row["dataset"]] += 1
            continue
        if key in seen:
            duplicates[row["dataset"]] += 1
            continue
        seen.add(key)
        strata[(row["dataset"], row["task"])].append(row)

    # Assign a whole image once globally, including images shared across sources.
    groups = defaultdict(list)
    for values in strata.values():
        for row in values:
            groups[row["image_sha256"]].append(row)
    grouped_strata = defaultdict(list)
    for digest, rows in groups.items():
        signature = tuple(sorted({(r["dataset"], r["task"]) for r in rows}))
        grouped_strata[signature].append(digest)
    rng, val_hashes = random.Random(seed), set()
    for signature, hashes in sorted(grouped_strata.items()):
        rng.shuffle(hashes)
        count = max(1, round(len(hashes) * val_ratio)) if len(hashes) > 1 else 0
        val_hashes.update(hashes[:count])

    splits = {"train": [], "validation": []}
    for stratum, values in sorted(strata.items()):
        for split in splits:
            pool = [row for row in values if (row["image_sha256"] in val_hashes) == (split == "validation")]
            rng.shuffle(pool)
            cap = round(max_per_stratum * (val_ratio if split == "validation" else 1 - val_ratio))
            splits[split].extend(pool[:cap] if max_per_stratum else pool)
    for rows in splits.values():
        rng.shuffle(rows)
    if not all(splits.values()):
        raise ValueError("An image-disjoint train and validation split could not be built")
    train_hashes = {r["image_sha256"] for r in splits["train"]}
    validation_hashes = {r["image_sha256"] for r in splits["validation"]}
    assert not train_hashes & validation_hashes
    assert not (train_hashes | validation_hashes) & test_hashes
    output_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        records = []
        for row in rows:
            name = f"imgs/{row['image_sha256']}.jpg"
            destination = output_dir / name
            destination.parent.mkdir(exist_ok=True)
            if not destination.exists():
                shutil.copyfile(row["image_path"], destination)
            records.append({k: v for k, v in row.items() if k != "image_path"} | {
                "images": ["./" + name],
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": "<image>\n" + answer_prompt(row["question"], "YES/NO" if row["task"] == "MC" else "Free-form")},
                    {"role": "assistant", "content": "<answer>" + html.escape(row["answer"], quote=False) + "</answer>"},
                ],
            })
        (output_dir / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    manifest = {
        "protocol": "mixed-answer-v1", "seed": seed, "val_ratio": val_ratio,
        "max_per_source_task": max_per_stratum,
        "counts": {s: dict(Counter(r["dataset"] + "/" + r["task"] for r in rows)) for s, rows in splits.items()},
        "total": {s: len(rows) for s, rows in splits.items()},
        "unique_images": {s: len({r["image_sha256"] for r in rows}) for s, rows in splits.items()},
        "excluded_test_image_rows": dict(excluded), "removed_duplicate_rows": dict(duplicates),
        "train_validation_image_overlap": 0, "benchmark_test_image_overlap": 0,
        "image_hash": "SHA256 of EXIF-normalized RGB dimensions and pixels; resized/re-encoded near-duplicates require a separate audit",
        "sources": ["Slake/train.jsonl", "VQA-RAD/train.jsonl", "PathQA/train.jsonl"],
        "omitted_sources": {"PMC-VQA": "No local source train split with verifiable provenance. Curated MedVR rows are not assumed to be train-only."},
        "certainty": "Not supervised: reference answers do not establish calibrated model certainty.",
        "files": {s: hashlib.sha256((output_dir / f"{s}.jsonl").read_bytes()).hexdigest() for s in splits},
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (output_dir / "README.md").write_text(
        "---\npretty_name: SMART-Med Mixed Answer SFT\nlanguage:\n- en\nconfigs:\n- config_name: default\n  data_files:\n  - split: train\n    path: train.jsonl\n  - split: validation\n    path: validation.jsonl\n---\n\n"
        "# SMART-Med Mixed Answer SFT\n\nConcise YES/NO and free-form answer targets from the local benchmark training splits. "
        "Images are grouped across train/validation; exact decoded-pixel matches to benchmark test images are excluded. "
        "No test answers, generated reasoning, or invented certainty labels are used as training targets. "
        "Original benchmark terms and attribution apply: "
        "[SLAKE](https://www.med-vqa.com/slake/), [VQA-RAD](https://osf.io/89kps/), "
        "[PathVQA](https://github.com/UCSD-AI4H/PathVQA).\n\n"
        "PMC-VQA is omitted pending verified source train data. See manifest.json for counts and limitations.\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[1] / "dataset")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-per-stratum", type=int, default=1200)
    args = parser.parse_args()
    print(json.dumps(build_dataset(args.data_root, args.output_dir, args.seed, args.max_per_stratum), indent=2))
