"""Launch the twenty-sentence Oolel-assisted annotation workflow."""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", default="f5_monoise_review_v1")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5002)
    return parser.parse_args()


def _canonical_kept_count() -> int:
    base_gold = PROJECT_ROOT / "data" / "annotations" / "gold_annotations.csv"
    latest: dict[int, dict] = {}
    if base_gold.is_file():
        with base_gold.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                latest[int(row["source_index"])] = row
    return sum(
        row.get("status") == "keep"
        and bool(str(row.get("manual_formal_wolof", "")).strip())
        for row in latest.values()
    )


def main() -> None:
    args = parse_args()
    if not CAMPAIGN_RE.fullmatch(args.campaign):
        raise SystemExit("Invalid campaign name")
    root = PROJECT_ROOT / "data" / "annotations" / "campaigns" / args.campaign
    suggestions = root / ("paired_suggestions.csv" if args.campaign == "f5_monoise_review_v1"
                          else "oolel_suggestions_cleaned.csv")
    candidates = root / "oolel_candidates.csv"
    if not suggestions.is_file():
        raise SystemExit(
            "Missing cleaned Oolel cache. Run: python "
            "scripts/prepare_oolel_assisted_annotation.py --refresh-cleaned-cache"
        )
    if not candidates.is_file():
        raise SystemExit(f"Missing campaign candidate file: {candidates}")

    os.environ["PFE_ANNOTATION_BATCH_CANDIDATES_PATH"] = str(candidates)
    os.environ["PFE_GOLD_ANNOTATIONS_PATH"] = str(root / "gold_annotations.csv")
    os.environ["PFE_TOKEN_CORRECTIONS_PATH"] = str(root / "token_corrections.csv")
    os.environ["PFE_SENTENCE_ANNOTATION_EVENTS_PATH"] = str(
        root / "annotation_events.csv"
    )
    os.environ["PFE_ANNOTATION_SENTENCE_SUGGESTIONS_PATH"] = str(suggestions)
    os.environ["PFE_OOLEL_TOKEN_MEMORY_PATH"] = str(
        root / "oolel_token_correction_memory.csv"
    )

    with suggestions.open(encoding="utf-8-sig", newline="") as handle:
        successful_ids = {
            int(row["source_index"])
            for row in csv.DictReader(handle)
            if row.get("status") == "success"
        }
    os.environ["PFE_ANNOTATION_TARGET_KEPT"] = str(
        _canonical_kept_count() + len(successful_ids)
    )
    sys.path.insert(0, str(PROJECT_ROOT))

    from src.annotation.flask_oolel_batch_app import app, get_service

    service = get_service()
    print(f"Campaign: {args.campaign}")
    print(f"Cleaned Oolel suggestions loaded: {len(service.annotation_service.comments)}")
    print(f"Append-only human outputs: {root.resolve()}")
    print("Review URL: " f"http://{args.host}:{args.port}")
    print("Oolel is not loaded by Flask; this interface only reads its frozen cache.")
    if not service.annotation_service.lookup_index.wolof_words:
        print("Wolof lookup unavailable: correction memory and manual entry still work.")
    if not service.annotation_service.lookup_index.french_words:
        print("French lookup unavailable: check French spellings manually.")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
