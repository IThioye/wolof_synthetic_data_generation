"""Select comments and optionally precompute Oolel-Corrector suggestions.

First 20-row pilot::

    python scripts/prepare_oolel_assisted_annotation.py --add 20 --generate

After reviewing the pilot, append another batch without overwriting it::

    python scripts/prepare_oolel_assisted_annotation.py --add 200 --generate
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def campaign_paths(name: str) -> dict[str, Path]:
    if not CAMPAIGN_RE.fullmatch(name):
        raise ValueError("Campaign names may contain letters, digits, underscores, and hyphens")
    root = PROJECT_ROOT / "data" / "annotations" / "campaigns" / name
    return {
        "root": root,
        "gold": root / "gold_annotations.csv",
        "tokens": root / "token_corrections.csv",
        "events": root / "annotation_events.csv",
        "candidates": root / "oolel_candidates.csv",
        "suggestions": root / "oolel_suggestions.csv",
        "manifest": root / "oolel_manifest.json",
    }


def configure_campaign(paths: dict[str, Path]) -> None:
    os.environ["PFE_GOLD_ANNOTATIONS_PATH"] = str(paths["gold"])
    os.environ["PFE_TOKEN_CORRECTIONS_PATH"] = str(paths["tokens"])
    os.environ["PFE_SENTENCE_ANNOTATION_EVENTS_PATH"] = str(paths["events"])
    # Do not configure PFE_ANNOTATION_SENTENCE_SUGGESTIONS_PATH here: candidate
    # selection must inspect the complete comment pool, not only cached rows.
    os.environ.pop("PFE_ANNOTATION_SENTENCE_SUGGESTIONS_PATH", None)
    os.environ.pop("PFE_ANNOTATION_BATCH_CANDIDATES_PATH", None)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", default="oolel_assisted_v1")
    parser.add_argument("--add", type=int, default=0, metavar="N")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument(
        "--refresh-cleaned-cache",
        action="store_true",
        help="Rebuild lowercase/punctuation-cleaned suggestions from baseline V1 outputs.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Require the pinned model snapshot to already exist in the Hugging Face cache.",
    )
    parser.add_argument(
        "--prompt-profile",
        choices=("baseline_v1", "conservative_v2"),
        default="baseline_v1",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.add < 0:
        raise SystemExit("--add cannot be negative")
    if not args.add and not args.generate and not args.refresh_cleaned_cache:
        raise SystemExit("Choose --add N, --generate, --refresh-cleaned-cache, or a combination")
    paths = campaign_paths(args.campaign)
    configure_campaign(paths)
    sys.path.insert(0, str(PROJECT_ROOT))

    from src.annotation.annotation_core import load_comments, load_existing_annotations
    from src.annotation.oolel_assistance import (
        OolelCorrector,
        PROMPT_PROFILES,
        append_candidate_batch,
        build_cleaned_suggestion_cache,
        generate_pending_suggestions,
        write_manifest,
    )

    paths["root"].mkdir(parents=True, exist_ok=True)
    if args.add:
        existing = load_existing_annotations()
        annotated_ids = (
            set(existing["source_index"].astype(int))
            if "source_index" in existing.columns
            else set()
        )
        selected = append_candidate_batch(
            paths["candidates"],
            load_comments(),
            annotated_ids=annotated_ids,
            limit=args.add,
        )
        print(f"Added {len(selected)} new unannotated candidates.")
        if len(selected) < args.add:
            print("The available unannotated pool was smaller than requested.")

    if args.generate:
        if not paths["candidates"].is_file():
            raise SystemExit("No candidate file. Run with --add N first.")
        print("Loading pinned Oolel-Corrector. The first run downloads about 3.1 GB of model weights.")
        print("Generation is greedy and each completed sentence is saved immediately.")
        prompt = PROMPT_PROFILES[args.prompt_profile]
        corrector = OolelCorrector(
            max_new_tokens=args.max_new_tokens,
            system_prompt=prompt,
            local_files_only=args.local_files_only,
        )
        suggestions_path = (
            paths["suggestions"]
            if args.prompt_profile == "baseline_v1"
            else paths["root"] / f"oolel_suggestions_{args.prompt_profile}.csv"
        )
        summary = generate_pending_suggestions(
            paths["candidates"],
            suggestions_path,
            corrector=corrector,
        )
        print(f"Generation summary: {summary}")
    else:
        prompt = PROMPT_PROFILES[args.prompt_profile]
        suggestions_path = (
            paths["suggestions"]
            if args.prompt_profile == "baseline_v1"
            else paths["root"] / f"oolel_suggestions_{args.prompt_profile}.csv"
        )

    if args.prompt_profile == "baseline_v1" and (
        args.generate or args.refresh_cleaned_cache
    ):
        if not paths["suggestions"].is_file():
            raise SystemExit("Baseline raw suggestions do not exist yet")
        cleaned_path = paths["root"] / "oolel_suggestions_cleaned.csv"
        build_cleaned_suggestion_cache(paths["suggestions"], cleaned_path)
        print(f"Cleaned annotation cache: {cleaned_path.resolve()}")

    manifest_path = (
        paths["manifest"]
        if args.prompt_profile == "baseline_v1"
        else paths["root"] / f"oolel_manifest_{args.prompt_profile}.json"
    )
    manifest = write_manifest(
        manifest_path,
        campaign=args.campaign,
        candidates_path=paths["candidates"],
        suggestions_path=suggestions_path,
        system_prompt=prompt,
    )
    print(f"Campaign directory: {paths['root'].resolve()}")
    print(f"Manifest: {manifest.resolve()}")
    print(
        "Next (batch workflow): python scripts/run_oolel_batch_annotation.py"
    )


if __name__ == "__main__":
    main()
