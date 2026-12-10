"""Post-process SMART-Med extracted features from Hugging Face Hub.

Performs:
1. Downloading raw extracted feature files from Hugging Face Dataset Hub.
2. Zero-leakage morphological, prefix-collision, spelling, word-order, and
   medical-root synonym canonicalization (fitted strictly on train).
3. Filtering out rare classes with fewer than `--min-freq` occurrences in train
   (default: 6, i.e. dropping classes with <= 5 train samples).
4. Rebuilding per-dataset and combined JSONL, Parquet, image-level
   classification Parquet, feature_stats.csv, label_vocab.json,
   train_alias_map.json, and README.md.
5. Optionally uploading and overwriting the target Hugging Face Dataset repo.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download

PREFIXES = (
    "organ_",
    "pathology_",
    "location_",
    "modality_",
    "attribute_",
    "scanning_plane_",
    "plane_",
    "color_",
    "quantity_",
    "staining_",
    "stain_",
    "size_",
    "shape_",
    "texture_",
    "density_",
)

SPELLING_REPLACEMENTS = {
    "tumour": "tumor",
    "haemorrhage": "hemorrhage",
    "oedema": "edema",
    "oesophagus": "esophagus",
    "anaemia": "anemia",
    "leukaemia": "leukemia",
    "diarrhoea": "diarrhea",
    "ischaemia": "ischemia",
    "foetus": "fetus",
    "paediatric": "pediatric",
    "x_ray": "xray",
}

MED_ROOT_SYNONYMS = {
    "renal": "kidney",
    "hepatic": "liver",
    "pulmonary": "lung",
    "cardiac": "heart",
    "cerebral": "brain",
    "gastric": "stomach",
    "splenic": "spleen",
    "osseous": "bone",
    "bony": "bone",
    "pancreatic": "pancreas",
    "infarction": "infarct",
    "neoplasm": "tumor",
    "neoplasia": "tumor",
    "malignancy": "cancer",
    "radiograph": "xray",
    "roentgen": "xray",
    "enlargement": "enlarged",
    "hypertrophy": "enlarged",
    "gi": "gastrointestinal",
    "cv": "cardiovascular",
}

PROTECTED_SUFFIXES = (
    "ss",
    "us",
    "is",
    "as",
    "os",
    "osis",
    "itis",
    "oma",
    "emia",
    "plasia",
    "trophy",
)

CAT_PRIORITY = {"pathology": 0, "anatomy": 1, "modality": 2, "attribute": 3}


def strip_prefix(name: str) -> str:
    """Strip known category prefixes from a feature name."""
    for prefix in PREFIXES:
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def simple_stem(word: str) -> str:
    """Reduce simple English plural nouns while protecting medical suffixes."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("es") and not word.endswith(("ses", "xes", "zes", "ches", "shes")):
        return word[:-1] if word[:-1].endswith("e") else word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(PROTECTED_SUFFIXES):
        return word[:-1]
    return word


def canonical_signature(name: str) -> tuple[str, ...]:
    """Build a normalized token-bag signature for synonym/variant grouping."""
    root = strip_prefix(name).lower().strip()
    for src, dst in SPELLING_REPLACEMENTS.items():
        root = root.replace(src, dst)
    tokens = [simple_stem(tok) for tok in re.split(r"[_\-\s]+", root) if tok]
    tokens = [MED_ROOT_SYNONYMS.get(tok, tok) for tok in tokens]
    return tuple(sorted(tokens))


def to_list(val) -> list:
    """Convert parquet array/list values to a plain Python list."""
    if val is None:
        return []
    if hasattr(val, "tolist"):
        return val.tolist()
    return list(val)


def download_hf_inputs(repo_id: str, token: str, raw_dir: Path) -> None:
    """Download required dataset files from Hugging Face Hub."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    files = [
        "train_alias_map.json",
        "train/all.parquet",
        "test/all.parquet",
    ]
    for fname in files:
        hf_hub_download(
            repo_id=repo_id,
            filename=fname,
            repo_type="dataset",
            token=token or None,
            local_dir=str(raw_dir),
        )


def build_train_canonical_map(
    train_df: pd.DataFrame,
    min_train_freq: int,
) -> tuple[dict[str, str], dict[str, dict], dict[str, str]]:
    """Fit synonym grouping and frequency filtering strictly on train records."""
    raw_counts: Counter[str] = Counter()
    raw_cat_counts: dict[str, Counter[str]] = defaultdict(Counter)

    for _, row in train_df.iterrows():
        cats = json.loads(row["feature_categories_json"])
        for f in to_list(row["features_yes"]) + to_list(row["features_no"]):
            raw_counts[f] += 1
            if f in cats:
                raw_cat_counts[f][cats[f]] += 1

    # Group raw train features by normalized signature
    sig_groups: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for feat in raw_counts:
        sig = canonical_signature(feat)
        if sig:
            sig_groups[sig].append(feat)

    # Choose the canonical winner for each signature group using train counts only
    sig_to_winner: dict[tuple[str, ...], str] = {}
    feature_merge_map: dict[str, str] = {}
    merged_counts: Counter[str] = Counter()
    merged_cat_counts: dict[str, Counter[str]] = defaultdict(Counter)

    for sig, members in sig_groups.items():
        winner = sorted(
            members,
            key=lambda m: (-raw_counts[m], len(m), m),
        )[0]
        sig_to_winner[sig] = winner
        for m in members:
            feature_merge_map[m] = winner
            merged_counts[winner] += raw_counts[m]
            merged_cat_counts[winner].update(raw_cat_counts[m])

    # Keep only classes meeting min_train_freq
    kept_features = sorted(
        [f for f, cnt in merged_counts.items() if cnt >= min_train_freq],
        key=lambda f: (-merged_counts[f], f),
    )

    label_vocab: dict[str, dict] = {}
    for cid, feat in enumerate(kept_features):
        top_cat = (
            merged_cat_counts[feat].most_common(1)[0][0]
            if merged_cat_counts[feat]
            else "unknown"
        )
        label_vocab[feat] = {
            "class_id": cid,
            "category": top_cat,
            "train_count": int(merged_counts[feat]),
        }

    # Map every signature whose winner survived into kept_features
    active_sig_map = {
        sig: winner for sig, winner in sig_to_winner.items() if winner in label_vocab
    }
    return feature_merge_map, label_vocab, active_sig_map


def transform_records(
    df: pd.DataFrame,
    split: str,
    feature_merge_map: dict[str, str],
    active_sig_map: dict[tuple[str, ...], str],
    label_vocab: dict[str, dict],
) -> list[dict]:
    """Apply canonicalization and vocab filtering to train or test records."""
    records: list[dict] = []

    def _resolve(feat: str) -> str | None:
        if feat in feature_merge_map:
            cand = feature_merge_map[feat]
            return cand if cand in label_vocab else None
        sig = canonical_signature(feat)
        return active_sig_map.get(sig)

    for _, row in df.iterrows():
        raw_yes = to_list(row["features_yes"])
        raw_no = to_list(row["features_no"])
        raw_unseen = to_list(row["unseen_labels"])
        raw_cats = json.loads(row["feature_categories_json"])

        pos_set: set[str] = set()
        neg_set: set[str] = set()
        dropped_or_unseen: set[str] = set()
        cats_out: dict[str, str] = {}

        for f in raw_yes:
            mapped = _resolve(f)
            if mapped is not None:
                pos_set.add(mapped)
                cats_out[mapped] = label_vocab[mapped]["category"]
            else:
                dropped_or_unseen.add(f)

        for f in raw_no:
            mapped = _resolve(f)
            if mapped is not None:
                neg_set.add(mapped)
                cats_out[mapped] = label_vocab[mapped]["category"]
            else:
                dropped_or_unseen.add(f)

        # Rescue test unseen labels if they match a canonicalized train signature
        for uf in raw_unseen:
            mapped = _resolve(uf)
            if mapped is not None:
                # Original unseen_labels didn't distinguish yes/no, preserve in pos_set
                # only if it wasn't already resolved from raw_yes/raw_no
                if mapped not in pos_set and mapped not in neg_set:
                    pos_set.add(mapped)
                    cats_out[mapped] = label_vocab[mapped]["category"]
            else:
                dropped_or_unseen.add(uf)

        neg_set -= pos_set
        f_yes = sorted(pos_set)
        f_no = sorted(neg_set)
        unseen_out = sorted(dropped_or_unseen) if split == "test" else []
        has_unseen = len(unseen_out) > 0

        labels_out = {f: 1 for f in f_yes}
        for f in f_no:
            labels_out[f] = -1

        pos_ids = [label_vocab[f]["class_id"] for f in f_yes]
        neg_ids = [label_vocab[f]["class_id"] for f in f_no]

        if f_yes:
            primary = sorted(
                f_yes,
                key=lambda f: (
                    CAT_PRIORITY.get(cats_out.get(f, "attribute"), 3),
                    label_vocab[f]["class_id"],
                ),
            )[0]
            primary_id = label_vocab[primary]["class_id"]
        elif has_unseen:
            primary, primary_id = "unseen_label", -1
        else:
            primary, primary_id = "", -1

        records.append(
            {
                "sample_id": str(row["sample_id"]),
                "dataset": str(row["dataset"]),
                "split": str(row["split"]),
                "image_path": str(row["image_path"]),
                "question": str(row["question"]),
                "raw_answer": str(row["raw_answer"]),
                "q_type": str(row["q_type"]),
                "features_yes": f_yes,
                "features_no": f_no,
                "feature_labels": labels_out,
                "feature_categories": cats_out,
                "is_negated_question": bool(row["is_negated_question"]),
                "parse_ok": bool(row["parse_ok"]),
                "has_unseen_label": has_unseen,
                "unseen_labels": unseen_out,
                "label_ids_pos": pos_ids,
                "label_ids_neg": neg_ids,
                "primary_label": primary,
                "primary_label_id": int(primary_id),
            }
        )
    return records


def to_parquet_df(records: list[dict]) -> pd.DataFrame:
    """Convert normalized records to question-level Parquet DataFrame."""
    rows = []
    for r in records:
        rows.append(
            {
                "sample_id": r["sample_id"],
                "dataset": r["dataset"],
                "split": r["split"],
                "image_path": r["image_path"],
                "question": r["question"],
                "raw_answer": r["raw_answer"],
                "q_type": r["q_type"],
                "features_yes": r["features_yes"],
                "features_no": r["features_no"],
                "feature_labels_json": json.dumps(r["feature_labels"], ensure_ascii=False),
                "feature_categories_json": json.dumps(r["feature_categories"], ensure_ascii=False),
                "is_negated_question": r["is_negated_question"],
                "parse_ok": r["parse_ok"],
                "has_unseen_label": r["has_unseen_label"],
                "unseen_labels": r["unseen_labels"],
                "label_ids_pos": r["label_ids_pos"],
                "label_ids_neg": r["label_ids_neg"],
                "primary_label": r["primary_label"],
                "primary_label_id": r["primary_label_id"],
            }
        )
    return pd.DataFrame(rows)


def build_image_level_cls(
    records: list[dict],
    ds_name: str,
    split: str,
    label_vocab: dict[str, dict],
) -> pd.DataFrame:
    """Build image-level classification DataFrame matching HF schema."""
    img_groups = defaultdict(
        lambda: {"pos": set(), "neg": set(), "unseen": set(), "cats": {}, "sample_ids": []}
    )
    for r in records:
        g = img_groups[r["image_path"]]
        g["sample_ids"].append(r["sample_id"])
        g["pos"].update(r["features_yes"])
        g["neg"].update(r["features_no"])
        g["unseen"].update(r["unseen_labels"])
        g["cats"].update(r["feature_categories"])

    cls_rows = []
    for img_path, g in img_groups.items():
        f_yes = sorted(g["pos"])
        f_no = sorted(g["neg"] - g["pos"])
        unseen = sorted(g["unseen"])
        has_unseen = len(unseen) > 0
        labels = {f: 1 for f in f_yes}
        for f in f_no:
            labels[f] = -1
        pos_ids = [label_vocab[f]["class_id"] for f in f_yes if f in label_vocab]
        neg_ids = [label_vocab[f]["class_id"] for f in f_no if f in label_vocab]
        if f_yes:
            primary = sorted(
                f_yes,
                key=lambda f: (
                    CAT_PRIORITY.get(g["cats"].get(f, "attribute"), 3),
                    label_vocab[f]["class_id"],
                ),
            )[0]
            primary_id = label_vocab[primary]["class_id"]
        elif has_unseen:
            primary, primary_id = "unseen_label", -1
        else:
            primary, primary_id = "", -1

        cls_rows.append(
            {
                "dataset": ds_name,
                "split": split,
                "image_path": img_path,
                "num_questions": len(g["sample_ids"]),
                "sample_ids": g["sample_ids"],
                "features_yes": f_yes,
                "features_no": f_no,
                "has_unseen_label": has_unseen,
                "unseen_labels": unseen,
                "feature_labels_json": json.dumps(labels, ensure_ascii=False),
                "feature_categories_json": json.dumps(g["cats"], ensure_ascii=False),
                "label_ids_pos": pos_ids,
                "label_ids_neg": neg_ids,
                "primary_label": primary,
                "primary_label_id": primary_id,
            }
        )
    return pd.DataFrame(cls_rows)


def export_dataset(
    out_root: Path,
    records_by_split: dict[str, list[dict]],
    label_vocab: dict[str, dict],
    updated_alias_map: dict[str, str],
    min_train_freq: int,
) -> pd.DataFrame:
    """Write all JSONL, Parquet, CSV, JSON, and README files to out_root."""
    out_root.mkdir(parents=True, exist_ok=True)
    with open(out_root / "label_vocab.json", "w", encoding="utf-8") as f:
        json.dump(label_vocab, f, ensure_ascii=False, indent=2)
    with open(out_root / "train_alias_map.json", "w", encoding="utf-8") as f:
        json.dump(updated_alias_map, f, ensure_ascii=False, indent=2)

    stats_map = defaultdict(
        lambda: {"yes_count": 0, "no_count": 0, "categories": Counter(), "datasets": Counter()}
    )
    split_counts: dict[str, dict[str, int]] = defaultdict(dict)

    for sp, recs in records_by_split.items():
        sp_dir = out_root / sp
        sp_dir.mkdir(parents=True, exist_ok=True)
        by_ds: dict[str, list[dict]] = defaultdict(list)
        for r in recs:
            by_ds[r["dataset"]].append(r)

        all_cls_dfs = []
        sp_stats = defaultdict(lambda: {"yes_count": 0, "no_count": 0, "unseen_count": 0, "categories": Counter()})

        for ds_name, ds_recs in sorted(by_ds.items()):
            split_counts[sp][ds_name] = len(ds_recs)
            with open(sp_dir / f"{ds_name}.jsonl", "w", encoding="utf-8") as wf:
                for r in ds_recs:
                    wf.write(json.dumps(r, ensure_ascii=False) + "\n")
            to_parquet_df(ds_recs).to_parquet(sp_dir / f"{ds_name}.parquet", index=False)
            cls_df = build_image_level_cls(ds_recs, ds_name, sp, label_vocab)
            cls_df.to_parquet(sp_dir / f"{ds_name}_classification.parquet", index=False)
            all_cls_dfs.append(cls_df)

        to_parquet_df(recs).to_parquet(sp_dir / "all.parquet", index=False)
        if all_cls_dfs:
            pd.concat(all_cls_dfs, ignore_index=True).to_parquet(
                sp_dir / "all_classification.parquet", index=False
            )

        for r in recs:
            cats = r["feature_categories"]
            ds_name = r["dataset"]
            for feat in r["features_yes"]:
                stats_map[feat]["yes_count"] += 1
                stats_map[feat]["datasets"][ds_name] += 1
                sp_stats[feat]["yes_count"] += 1
                if feat in cats:
                    stats_map[feat]["categories"][cats[feat]] += 1
                    sp_stats[feat]["categories"][cats[feat]] += 1
            for feat in r["features_no"]:
                stats_map[feat]["no_count"] += 1
                stats_map[feat]["datasets"][ds_name] += 1
                sp_stats[feat]["no_count"] += 1
                if feat in cats:
                    stats_map[feat]["categories"][cats[feat]] += 1
                    sp_stats[feat]["categories"][cats[feat]] += 1
            for uf in r["unseen_labels"]:
                sp_stats[uf]["unseen_count"] += 1

        sp_rows = []
        for fname, d in sp_stats.items():
            tot = d["yes_count"] + d["no_count"] + d["unseen_count"]
            is_unseen = fname not in label_vocab
            top_cat = (
                d["categories"].most_common(1)[0][0]
                if d["categories"]
                else ("unseen_label" if is_unseen else "unknown")
            )
            yn_tot = d["yes_count"] + d["no_count"]
            sp_rows.append(
                {
                    "class_id": label_vocab.get(fname, {}).get("class_id", -1),
                    "feature": fname,
                    "category": top_cat,
                    "is_unseen_in_train": is_unseen,
                    "total_samples": tot,
                    "yes_count": d["yes_count"],
                    "no_count": d["no_count"],
                    "unseen_count": d["unseen_count"],
                    "yes_ratio": round(d["yes_count"] / yn_tot, 4) if yn_tot else 0.0,
                }
            )
        pd.DataFrame(sp_rows).sort_values("total_samples", ascending=False).to_csv(
            sp_dir / "feature_stats.csv", index=False
        )

    all_rows = []
    for fname, d in stats_map.items():
        tot = d["yes_count"] + d["no_count"]
        top_cat = d["categories"].most_common(1)[0][0] if d["categories"] else "unknown"
        all_rows.append(
            {
                "class_id": label_vocab.get(fname, {}).get("class_id", -1),
                "feature": fname,
                "category": top_cat,
                "total_samples": tot,
                "yes_count": d["yes_count"],
                "no_count": d["no_count"],
                "yes_ratio": round(d["yes_count"] / tot, 4) if tot else 0.0,
                "datasets": ", ".join(f"{k}:{v}" for k, v in d["datasets"].most_common()),
            }
        )
    all_stats_df = pd.DataFrame(all_rows).sort_values("total_samples", ascending=False).reset_index(drop=True)
    all_stats_df.to_csv(out_root / "all_feature_stats.csv", index=False)

    readme_lines = [
        "---",
        "license: apache-2.0",
        "task_categories:",
        "- image-classification",
        "- visual-question-answering",
        "---",
        "# SMART-Med Extracted Medical Features (Slake, VQA-RAD, PathQA) — Post-Processed",
        "",
        f"- **Post-processing**: Zero-leakage synonym/prefix/morphological merging + train frequency filter (`min_train_freq >= {min_train_freq}`, dropping `<= {min_train_freq - 1}` sample classes).",
        f"- **Total canonical classes**: **{len(label_vocab)}**",
        "",
        "## Folder Structure",
    ]
    for sp in ("train", "test"):
        sp_desc = ", ".join(f"{ds}: {cnt}" for ds, cnt in split_counts[sp].items())
        readme_lines.append(
            f"- `{sp}/` (`Slake.*`, `VQA-RAD.*`, `PathQA.*`, `all.parquet`, `all_classification.parquet`, `feature_stats.csv`) — {sp_desc}"
        )
    (out_root / "README.md").write_text("\n".join(readme_lines), encoding="utf-8")
    return all_stats_df


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Post-process HF medical features and optionally re-upload.")
    parser.add_argument("--repo-id", default="", help="HF dataset repo ID (defaults to .env HF_REPO_ID).")
    parser.add_argument("--min-freq", type=int, default=6, help="Minimum train frequency to keep a class (default: 6).")
    parser.add_argument("--raw-dir", default=str(project_root / "outputs/cache/hf_raw_cache"), help="Local cache dir for HF download.")
    parser.add_argument("--out-dir", default=str(project_root / "outputs/features/extracted_features_postprocessed"), help="Output dir.")
    parser.add_argument("--upload", action="store_true", help="Overwrite HF repo with post-processed folder.")
    parser.add_argument("--private", action="store_true", default=True, help="Keep HF repo private if created.")
    args = parser.parse_args()

    for env_path in (project_root / ".env", project_root.parent / ".env", Path(".env")):
        if env_path.exists():
            load_dotenv(env_path, override=False)

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or ""
    hf_un = os.environ.get("HF_UN") or os.environ.get("HF_USERNAME") or "HLDKNotFound"
    repo_id = (
        args.repo_id
        or os.environ.get("HF_REPO_ID")
        or os.environ.get("HF_DATASET_REPO_ID")
        or f"{hf_un}/smart-med-extracted-features"
    )

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)

    print(f"[1/4] Downloading inputs from {repo_id} -> {raw_dir}")
    download_hf_inputs(repo_id, token, raw_dir)

    train_df = pd.read_parquet(raw_dir / "train/all.parquet")
    test_df = pd.read_parquet(raw_dir / "test/all.parquet")
    with open(raw_dir / "train_alias_map.json", encoding="utf-8") as f:
        orig_alias_map = json.load(f)

    print(f"[2/4] Fitting zero-leakage merge & min_freq>={args.min_freq} filter on train ({len(train_df)} rows)")
    feature_merge_map, label_vocab, active_sig_map = build_train_canonical_map(train_df, args.min_freq)

    # Chain original alias map -> merged canonical winner (for active classes)
    updated_alias_map: dict[str, str] = {}
    for raw_feat, prev_canon in orig_alias_map.items():
        merged = feature_merge_map.get(prev_canon, prev_canon)
        if merged in label_vocab:
            updated_alias_map[raw_feat] = merged

    train_records = transform_records(train_df, "train", feature_merge_map, active_sig_map, label_vocab)
    test_records = transform_records(test_df, "test", feature_merge_map, active_sig_map, label_vocab)

    print(f"[3/4] Exporting post-processed dataset to {out_dir}")
    all_stats_df = export_dataset(
        out_root=out_dir,
        records_by_split={"train": train_records, "test": test_records},
        label_vocab=label_vocab,
        updated_alias_map=updated_alias_map,
        min_train_freq=args.min_freq,
    )

    tr_cov = sum(1 for r in train_records if r["features_yes"] or r["features_no"]) / len(train_records) * 100
    te_cov = sum(1 for r in test_records if r["features_yes"] or r["features_no"]) / len(test_records) * 100
    print(f"      Classes: {len(feature_merge_map)} merged -> {len(label_vocab)} active (min_freq >= {args.min_freq})")
    print(f"      Total mentions: {all_stats_df['total_samples'].sum():,}")
    print(f"      Question coverage (>=1 active feature): train={tr_cov:.2f}%, test={te_cov:.2f}%")

    if args.upload:
        if not token:
            raise RuntimeError("HF_TOKEN is required for --upload")
        print(f"[4/4] Overwriting HF repo: {repo_id}")
        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, repo_type="dataset", private=args.private, exist_ok=True)
        commit_info = api.upload_folder(
            folder_path=str(out_dir),
            repo_id=repo_id,
            repo_type="dataset",
            delete_patterns="*",
            commit_message=f"Post-process: merge synonymous terms & filter min_train_freq>={args.min_freq} ({len(label_vocab)} classes)",
        )
        print("      Uploaded! Commit:", getattr(commit_info, "oid", commit_info))
    else:
        print("[4/4] Skipped upload (pass --upload to overwrite HF repo).")


if __name__ == "__main__":
    main()
