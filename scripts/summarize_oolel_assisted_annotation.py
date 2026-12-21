"""Summarize human acceptance and residual editing for an Oolel campaign."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", default="f5_monoise_review_v1")
    args = parser.parse_args()
    root = PROJECT_ROOT / "data" / "annotations" / "campaigns" / args.campaign
    input_path = root / "gold_annotations.csv"
    if not input_path.is_file():
        raise SystemExit(f"No reviewed annotations found at {input_path}")
    sys.path.insert(0, str(PROJECT_ROOT))
    from src.modeling.metrics import generation_metrics, normalize_for_evaluation

    frame = pd.read_csv(input_path, keep_default_na=False)
    frame = frame.drop_duplicates("source_index", keep="last").copy()
    kept = frame.loc[
        frame["status"].eq("keep") & frame["manual_formal_wolof"].str.strip().ne("")
    ].copy()

    def relation(row) -> str:
        source = normalize_for_evaluation(row["comment"])
        suggestion = normalize_for_evaluation(row["auto_suggestion"])
        human = normalize_for_evaluation(row["manual_formal_wolof"])
        if human == suggestion:
            return "accepted_oolel_exactly"
        if human == source:
            return "kept_source_instead"
        return "edited_oolel_output"

    kept["review_relation"] = kept.apply(relation, axis=1)
    source_metrics = generation_metrics(
        kept["comment"].tolist(), kept["manual_formal_wolof"].tolist()
    )
    oolel_metrics = generation_metrics(
        kept["auto_suggestion"].tolist(), kept["manual_formal_wolof"].tolist()
    )
    relations = Counter(kept["review_relation"])
    summary = {
        "campaign": args.campaign,
        "reviewed_rows": int(len(frame)),
        "status_counts": dict(Counter(frame["status"])),
        "kept_rows_with_reference": int(len(kept)),
        "review_relation_counts": dict(relations),
        "exact_oolel_acceptance_rate_among_kept": (
            relations["accepted_oolel_exactly"] / len(kept) if len(kept) else 0.0
        ),
        "source_vs_human_reference": source_metrics,
        "oolel_vs_human_reference": oolel_metrics,
        "interpretation": (
            "Lower CER/WER and higher chrF are better. The source comparison is "
            "necessary: exact Oolel acceptance alone can reward identity copying."
        ),
    }
    summary_path = root / "oolel_human_review_summary.json"
    rows_path = root / "oolel_human_review_rows.csv"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    kept.to_csv(rows_path, index=False, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Summary: {summary_path.resolve()}")
    print(f"Reviewed rows: {rows_path.resolve()}")


if __name__ == "__main__":
    main()
