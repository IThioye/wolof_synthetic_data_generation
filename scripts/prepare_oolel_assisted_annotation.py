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
    parser.add_argument("--campaign", default="f5_monoise_review_v1")
    parser.add_argument("--export-gate", action="store_true", help="Export latest kept human sentences and labelled disagreements.")
    parser.add_argument("--add", type=int, default=0, metavar="N")
    parser.add_argument(
        "--per-video-cap", type=int, default=None, metavar="K",
        help="At most K new rows from any one video in this batch (default: no cap; "
             "balancing already gives each video an equal share).",
    )
    parser.add_argument(
        "--selection-seed", type=int, default=2026,
        help="Seed for the within-video order of candidates (default 2026).",
    )
    parser.add_argument(
        "--pool-report", action="store_true",
        help="Print eligible and already-used rows per video, then stop unless --add is also given.",
    )
    parser.add_argument(
        "--history-root", action="append", type=Path, default=[],
        help="An additional data/annotations directory to exclude from future batches (repeatable).",
    )
    parser.add_argument("--generate", action="store_true")
    parser.add_argument(
        "--refresh-cleaned-cache",
        action="store_true",
        help="Rebuild lowercase/punctuation-cleaned suggestions from baseline V1 outputs.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument(
        "--lora-adapter", type=Path, default=None, metavar="DIR",
        help="Adapter folder from scripts/train_oolel_lora_pool.py (required to --generate in an "
             "oolel_lora_* campaign).",
    )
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
    if not (args.add or args.generate or args.refresh_cleaned_cache or args.export_gate or args.pool_report):
        raise SystemExit("Choose --add N, --generate, --refresh-cleaned-cache, --pool-report, or a combination")
    paths = campaign_paths(args.campaign)
    dual = args.campaign == "f5_monoise_review_v1"
    f5 = dual or args.campaign == "oolel_f5_step192"
    if args.export_gate and not dual:
        raise SystemExit("--export-gate requires the paired campaign")
    lora = args.campaign.startswith("oolel_lora_")
    if f5 and (args.prompt_profile != "baseline_v1" or args.max_new_tokens not in (None, 512)):
        raise SystemExit("The F5 campaign uses its evaluated baseline_v1 prompt and 512-token budget.")
    if lora and (args.prompt_profile != "baseline_v1" or args.max_new_tokens not in (None, 256)):
        raise SystemExit("LoRA campaigns use the training prompt (baseline_v1) and a 256-token budget.")
    if lora and args.generate and args.lora_adapter is None:
        raise SystemExit("Pass --lora-adapter <folder from train_oolel_lora_pool.py> to generate in a LoRA campaign.")
    configure_campaign(paths)
    sys.path.insert(0, str(PROJECT_ROOT))

    from src.annotation.annotation_core import load_comments
    from src.config import ANNOTATIONS_DIR, GOLD_SPLIT_MANIFEST_PATH
    from src.annotation.f5_assistant import F5Corrector
    from src.annotation.paired_assistance import ExpandedMoNoise, pair_caches, export_reviews
    from src.annotation.oolel_assistance import (
        OolelCorrector,
        PROMPT_PROFILES,
        annotation_history_keys,
        annotation_history_video_counts,
        append_candidate_batch,
        build_cleaned_suggestion_cache,
        generate_pending_suggestions,
        load_suggestion_cache,
        pool_video_report,
        write_manifest,
    )

    if args.export_gate and not (args.add or args.generate or args.refresh_cleaned_cache):
        if not (paths["root"] / "paired_suggestions.csv").is_file() or not paths["gold"].is_file():
            raise SystemExit("Generate paired suggestions and save a reviewed batch first.")
        print("Exported kept sentences and single-word disagreements:", export_reviews(paths["root"]))
        return
    paths["root"].mkdir(parents=True, exist_ok=True)
    if args.add or args.pool_report:
        # A portable Git checkout can use the full local pool via PFE_DATA_DIR.
        # Check both roots so revisions saved in either checkout stay excluded.
        roots = {
            ANNOTATIONS_DIR, paths["root"].parent.parent, *args.history_root,
            PROJECT_ROOT / "local_archive/oolel_annotation_sync/data/annotations",
        }
        annotated_ids, excluded_keys = annotation_history_keys(roots)
        video_counts = annotation_history_video_counts(roots)
        comments = load_comments()
        if dual or lora:
            import json
            splits = json.loads(GOLD_SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))["splits"]
            heldout = set(splits["dev"]["videos"]) | set(splits["test"]["videos"])
            comments = comments.loc[~comments.video_url.isin(heldout)]
    if args.pool_report:
        report = pool_video_report(
            comments, paths["candidates"], annotated_ids=annotated_ids,
            excluded_comment_keys=excluded_keys, video_history_counts=video_counts,
        )
        print(f"{len(report)} videos still have unreviewed, text-unique comments "
              f"({sum(row['eligible'] for row in report)} rows).")
        print(f"{'already used':>12}  {'eligible':>8}  video")
        for row in report[:40]:
            print(f"{row['already_used']:>12}  {row['eligible']:>8}  {row['video_url'] or '(no video)'}")
        if len(report) > 40:
            print(f"... {len(report) - 40} more videos")
        if len(report) < 10:
            print("WARNING: fewer than 10 videos can still be sampled, so balancing cannot make "
                  "the dataset diverse. Classify or scrape more videos (see docs/oolel_batch_annotation.md).")
        if not (args.add or args.generate or args.refresh_cleaned_cache or args.export_gate):
            return
    if args.add:
        selected = append_candidate_batch(
            paths["candidates"],
            comments,
            annotated_ids=annotated_ids,
            limit=args.add,
            excluded_comment_keys=excluded_keys,
            video_history_counts=video_counts,
            per_video_cap=args.per_video_cap,
            seed=args.selection_seed,
        )
        print(f"Added {len(selected)} new unannotated, text-unique candidates.")
        if len(selected) < args.add:
            print("The available unique, unannotated pool was smaller than requested.")
        per_video: dict[str, int] = {}
        for row in selected:
            per_video[row["video_url"]] = per_video.get(row["video_url"], 0) + 1
        print(f"Batch spans {len(per_video)} videos (rows per video, cumulative incl. history):")
        for video, count in sorted(per_video.items(), key=lambda item: (-item[1], item[0])):
            print(f"  +{count:<4} (total {count + video_counts.get(video, 0):<5}) {video or '(no video)'}")

    lora_model: dict[str, str] = {}
    if args.generate:
        if not paths["candidates"].is_file():
            raise SystemExit("No candidate file. Run with --add N first.")
        print("Loading local F5 checkpoint-192." if f5 else
              f"Loading Oolel-Corrector with the pool LoRA {args.lora_adapter}." if lora else
              "Loading pinned native Oolel-Corrector.")
        print("Generation is greedy and each completed sentence is saved immediately.")
        prompt = PROMPT_PROFILES[args.prompt_profile]
        if lora:
            from src.annotation.lora_assistant import LoraCorrector
            corrector = LoraCorrector(args.lora_adapter, local_files_only=args.local_files_only)
            lora_model = {"model_id": corrector.model_id, "revision": corrector.revision}
        else:
            corrector = F5Corrector() if f5 else OolelCorrector(
                max_new_tokens=args.max_new_tokens or 256,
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
        if dual:
            del corrector
            from src.oolel_normalization import models
            models.release()
            print("Generating independent MoNoise proposals from the original comments.", flush=True)
            print(generate_pending_suggestions(paths["candidates"], paths["root"] / "monoise_suggestions.csv",
                                               corrector=ExpandedMoNoise()))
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
    if lora and not lora_model and paths["suggestions"].is_file():
        # No generation in this call: take the model identity from the cache itself.
        first = next(iter(load_suggestion_cache(paths["suggestions"]).values()), None)
        if first:
            lora_model = {"model_id": first["model_id"], "revision": first["requested_revision"]}
    manifest = write_manifest(
        manifest_path,
        campaign=args.campaign,
        candidates_path=paths["candidates"],
        suggestions_path=suggestions_path,
        system_prompt=prompt,
        **({"model_id": F5Corrector.model_id, "revision": F5Corrector.revision} if f5 else lora_model),
    )
    print(f"Campaign directory: {paths['root'].resolve()}")
    print(f"Manifest: {manifest.resolve()}")
    if dual and (args.generate or args.refresh_cleaned_cache):
        paired_path, count = pair_caches(paths["root"])
        print(f"{count} fully paired rows available: {paired_path}")
    if args.export_gate:
        print("Exported kept sentences and single-word disagreements:", export_reviews(paths["root"]))
    print(
        "Next (batch workflow): python scripts/run_oolel_batch_annotation.py"
    )


if __name__ == "__main__":
    main()
