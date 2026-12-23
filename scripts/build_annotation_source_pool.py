"""Expand filtered_data.csv without renumbering historical annotation IDs.

Keep the legacy filtered rows first, unchanged; append new, text-unique clean
comments. This bypasses LLM language screening for appended rows, not cleaning.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.annotation.oolel_assistance import comment_dedup_key

BASE_COLUMNS = ["source_index", "clean_comment", "video_url"]
FLAG = "is_informally_code_switched"


def build_pool(legacy, clean):
    legacy, clean = legacy.copy(), clean.copy()
    if "source_index" not in clean:
        # Do this BEFORE filtering, sorting or deduplicating the clean corpus.
        clean.insert(0, "source_index", range(len(clean)))
    for label, frame in (("legacy", legacy), ("clean", clean)):
        missing = set(BASE_COLUMNS) - set(frame.columns)
        if missing:
            raise ValueError(f"{label}: missing {sorted(missing)}")
        ids = pd.to_numeric(frame.source_index, errors="raise")
        if ids.isna().any() or (ids < 0).any() or (ids % 1 != 0).any() or ids.duplicated().any():
            raise ValueError(f"{label}: source_index must be unique nonnegative integers")
        frame["source_index"] = ids.astype(int)
        for column in ("clean_comment", "video_url"):
            frame[column] = frame[column].fillna("").astype(str)
    if not set(legacy.source_index).issubset(set(clean.source_index)):
        raise ValueError("Legacy IDs are not contained in the original clean corpus")
    matched = clean.set_index("source_index").loc[legacy.source_index]
    if matched.video_url.tolist() != legacy.video_url.tolist():
        raise ValueError("Legacy IDs resolve to different videos; refusing a potentially renumbered corpus")
    different = [int(sid) for sid, a, b in zip(legacy.source_index, legacy.clean_comment,
                                              matched.clean_comment) if a != b]
    keys = legacy.clean_comment.map(comment_dedup_key)
    additions = clean.loc[~clean.source_index.isin(legacy.source_index), BASE_COLUMNS].copy()
    additions["_key"] = additions.clean_comment.map(comment_dedup_key)
    additions = additions.loc[additions._key.ne("") & ~additions._key.isin(set(keys))]
    additions = additions.drop_duplicates("_key", keep="first").drop(columns="_key")
    # Unknown is blank, NOT True: new rows have not passed the language classifier.
    if FLAG not in legacy:
        legacy[FLAG] = ""
    additions[FLAG] = ""
    legacy["annotation_pool_origin"] = "legacy_filtered"
    additions["annotation_pool_origin"] = "clean_corpus"
    columns = BASE_COLUMNS + [FLAG, "annotation_pool_origin"]
    result = pd.concat([legacy[columns], additions[columns]], ignore_index=True)
    assert result.source_index.is_unique
    return result, {
        "legacy_prefix_rows": len(legacy), "appended_rows": len(additions),
        "total_rows": len(result), "videos": result.video_url.nunique(),
        "legacy_duplicate_texts_retained": int(keys.duplicated().sum()),
        "legacy_text_differs_from_clean_ids": different,
        "clean_corpus_rows": len(clean),
        "new_rows_language_screened": False,
        "id_policy": "Original clean-corpus row index; never the expanded file row position.",
        "ordering": "Legacy filtered rows first in their original order, then text-unique clean rows in clean-corpus order.",
        "review_policy": "Batch selection still excludes reviewed/queued IDs and normalized text, regardless of review status.",
        "video_counts": result.video_url.value_counts().sort_index().to_dict(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", type=Path, default=ROOT / "data/youtube/clean_data.csv")
    parser.add_argument("--legacy-filtered", type=Path,
                        default=ROOT / "data/annotation_sources/filtered_classified_v1.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "data/filtered_data.csv")
    args = parser.parse_args()
    if args.output.resolve() in (args.clean.resolve(), args.legacy_filtered.resolve()):
        parser.error("The output must not overwrite the clean corpus or legacy snapshot")
    legacy = pd.read_csv(args.legacy_filtered, keep_default_na=False)
    clean = pd.read_csv(args.clean, usecols=lambda c: c in BASE_COLUMNS, keep_default_na=False)
    pool, metadata = build_pool(legacy, clean)
    payload = pool.to_csv(index=False, lineterminator="\n").encode("utf-8")
    metadata.update(csv_normalized_sha256=hashlib.sha256(payload).hexdigest(),
                    size_bytes=len(payload),
                    legacy_snapshot="data/annotation_sources/filtered_classified_v1.csv")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".csv.tmp")
    temporary.write_bytes(payload)
    temporary.replace(args.output)
    manifest = args.output.with_name("filtered_data_manifest.json")
    manifest.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in metadata.items() if k != "video_counts"}, indent=2))


if __name__ == "__main__":
    main()
