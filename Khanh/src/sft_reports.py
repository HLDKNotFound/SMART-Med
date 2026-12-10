"""Matched evaluation summaries and blinded human-review exports."""

import random


def evaluation_reports(frames, paper_reference=None):
    import pandas as pd

    summary, routing, certainty, paired, audits = [], [], [], [], []
    combined = pd.concat(frames, ignore_index=True)
    if "cohort" not in combined:
        combined["cohort"] = "legacy_sft"
    else:
        combined["cohort"] = combined["cohort"].fillna("legacy_sft")
    combined["score"] = combined.apply(
        lambda row: row.get("judge_correct", 0) if row["task"] == "FF" else row["exact_match"], axis=1
    ).astype(float)
    for (dataset, task, cohort), rows in combined.groupby(["dataset", "task", "cohort"]):
        initial_col = "initial_judge_correct" if task == "FF" else "initial_correct"
        initial = rows[initial_col].mean() * 100 if initial_col in rows and rows[initial_col].notna().all() else None
        references = (paper_reference or {}).get((dataset, task), {})
        summary.append({
            "Dataset": dataset, "Task": task, "Cohort": cohort,
            "Rows": len(rows), "Unique samples": rows["index"].nunique(),
            "Initial accuracy (%)": initial, "Final accuracy (%)": rows["score"].mean() * 100,
            "Answer parse failure (%)": (1 - rows["answer_parse_valid"].mean()) * 100 if "answer_parse_valid" in rows else None,
            "Hit token limit (%)": rows["hit_generation_limit"].mean() * 100 if "hit_generation_limit" in rows else None,
            "Invalid judge (%)": rows["judge_invalid"].fillna(False).mean() * 100 if task == "FF" and "judge_invalid" in rows else None,
            "Paper pre-GRPO reference only (%)": references.get("smart_med_pre_grpo", (None,))[0],
        })
        routed = rows[rows["routed_to_collaboration"].astype(bool)]
        has_initial = initial is not None
        routing.append({
            "Dataset": dataset, "Task": task, "Cohort": cohort,
            "Routed": len(routed), "Routing rate (%)": len(routed) / len(rows) * 100,
            "Wrong to right": int(((routed[initial_col] == 0) & (routed["score"] == 1)).sum()) if has_initial else None,
            "Right to wrong": int(((routed[initial_col] == 1) & (routed["score"] == 0)).sum()) if has_initial else None,
            "Net routing gain (points)": rows["score"].mean() * 100 - initial if has_initial else None,
        })
        for label, group in rows.groupby("certainty"):
            certainty.append({"Dataset": dataset, "Task": task, "Cohort": cohort,
                              "Certainty": label, "Count": len(group), "Final accuracy (%)": group["score"].mean() * 100})
        unique = rows.drop_duplicates("sample_id" if "sample_id" in rows else "index")
        for score, group in unique.groupby("score"):
            audit = group.sample(n=min(15, len(group)), random_state=42).copy()
            audit["human_correct"] = ""
            audit["annotation_issue"] = ""
            audit["human_reason"] = ""
            audits.append(audit)

    if "sample_id" in combined:
        for (dataset, task), rows in combined.groupby(["dataset", "task"]):
            for mode in ("direct", "routed"):
                base = rows[rows["cohort"] == "base_" + mode]
                sft = rows[rows["cohort"] == "sft_" + mode]
                if base.empty or sft.empty:
                    continue
                keys = ["sample_id", "repeat"]
                if base.duplicated(keys).any() or sft.duplicated(keys).any():
                    raise ValueError("Duplicate sample IDs within a cohort/repeat")
                matched = base.merge(sft, on=keys, suffixes=("_base", "_sft"), validate="one_to_one")
                if len(matched) != len(base) or len(matched) != len(sft):
                    raise ValueError(f"Incomplete paired coverage: {dataset}/{task}/{mode}")
                if not (matched["ground_truth_raw_base"] == matched["ground_truth_raw_sft"]).all():
                    raise ValueError("Ground truths changed between paired cohorts")
                total_pairs = len(matched)
                if task == "FF":
                    invalid = matched["judge_invalid_base"].fillna(False).astype(bool) | matched["judge_invalid_sft"].fillna(False).astype(bool)
                    matched = matched[~invalid].copy()
                if matched.empty:
                    raise ValueError("No valid judge pairs remain for comparison")
                matched["difference"] = matched["score_sft"] - matched["score_base"]
                sample_differences = matched.groupby("sample_id")["difference"].mean()
                cluster_col = "image_sha256_base" if "image_sha256_base" in matched else "sample_id"
                cluster_map = (matched.drop_duplicates("sample_id").set_index("sample_id")[cluster_col]
                               if cluster_col != "sample_id" else pd.Series(sample_differences.index, index=sample_differences.index))
                cluster_frame = pd.DataFrame({"difference": sample_differences, "cluster": cluster_map})
                clusters = [(group["difference"].sum(), len(group)) for _, group in cluster_frame.groupby("cluster")]
                rng = random.Random(42)
                boot = []
                for _ in range(2000):
                    draw = rng.choices(clusters, k=len(clusters))
                    boot.append(sum(value for value, count in draw) / sum(count for value, count in draw) * 100)
                boot.sort()
                paired.append({
                    "Dataset": dataset, "Task": task, "Mode": mode,
                    "Unique paired samples": len(sample_differences), "Image clusters": len(clusters),
                    "Paired rows": len(matched), "Judge-invalid pairs excluded": total_pairs - len(matched),
                    "Measured base (%)": matched["score_base"].mean() * 100,
                    "Measured SFT (%)": matched["score_sft"].mean() * 100,
                    "SFT minus base (points)": matched["difference"].mean() * 100,
                    "Cluster bootstrap 95% lower": boot[49], "Cluster bootstrap 95% upper": boot[1949],
                    "Base wrong, SFT right": int(((matched["score_base"] == 0) & (matched["score_sft"] == 1)).sum()),
                    "Base right, SFT wrong": int(((matched["score_base"] == 1) & (matched["score_sft"] == 0)).sum()),
                })
    audit = pd.concat(audits, ignore_index=True) if audits else pd.DataFrame()
    # Separate judge verdicts from review forms to reduce reviewer anchoring.
    blind_columns = [c for c in ["dataset", "task", "sample_id", "index", "repeat", "question", "ground_truth_raw", "final_answer", "human_correct", "annotation_issue", "human_reason"] if c in audit]
    blind = audit[blind_columns].copy()
    blind.insert(0, "audit_id", range(len(blind)))
    if len(audit):
        audit.insert(0, "audit_id", range(len(audit)))
    return {
        "summary": pd.DataFrame(summary), "routing": pd.DataFrame(routing),
        "certainty": pd.DataFrame(certainty), "paired": pd.DataFrame(paired),
        "human_review_blinded": blind, "human_review_key": audit,
    }
