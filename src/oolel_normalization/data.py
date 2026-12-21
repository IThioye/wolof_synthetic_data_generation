"""Integrity checks. Only the locked evaluation path requests test content."""
from hashlib import sha256
from itertools import combinations
import random

import pandas as pd
from rapidfuzz.distance import Levenshtein

from src.config import (GOLD_SPLITS_DIR, GOLD_SPLIT_MANIFEST_PATH, M4_OOLEL_RAW_PATH,
                        M4_OOLEL_RAW_METADATA_PATH, ANNOTATIONS_DIR)
from src.generation.oolel_baseline import clean_nonstandard
from src.modeling.benchmark_data import (canonical_text, load_gold_split, validate_gold_disjointness,
                                         require_no_held_out_leakage)
from .config import read

COUNTS = {"train": 142, "dev": 30, "test": 29}


def _load(split):
    path = GOLD_SPLITS_DIR / f"gold_{split}.csv"
    meta = read(GOLD_SPLIT_MANIFEST_PATH)["splits"][split]
    raw = path.read_bytes()
    # The frozen manifest predates Git LF normalization.
    lf = raw.replace(b"\r\n", b"\n")
    if meta["sha256"] not in {sha256(x).hexdigest() for x in (raw, lf.replace(b"\n", b"\r\n"))}:
        raise ValueError(f"Frozen {split} checksum mismatch")
    df = load_gold_split(path, split)
    original = pd.read_csv(path, keep_default_na=False, dtype=str)
    df["raw_source"] = original["comment"]
    df["raw_target"] = original["manual_formal_wolof"]
    if (len(df) != COUNTS[split] or len(df) != meta["rows"]
            or set(df.video_url) != set(meta["videos"]) or not df.source_id.is_unique):
        raise ValueError(f"Invalid {split} membership")
    return df, sha256(raw).hexdigest()


def near(a, b):
    return Levenshtein.normalized_similarity(canonical_text(a), canonical_text(b)) >= .90


def _strings(frame):
    return set(frame.source_text) | set(frame.target_text)


def check_splits(frames):
    validate_gold_disjointness(frames)
    checks = {}
    for a, b in combinations(frames, 2):
        x, y = frames[a], frames[b]
        audit = require_no_held_out_leakage(x, y).as_dict()
        if {i.split(":")[-1] for i in x.source_id} & {i.split(":")[-1] for i in y.source_id}:
            raise ValueError("Shared Gold IDs")
        l, r = _strings(x), _strings(y)
        ln, rn = (set(map(canonical_text, s)) for s in (l, r))
        checks[f"{a}:{b}"] = dict(audit, exact_any=len(l & r), normalized_any=len(ln & rn),
                                    near_nonexact=sum(near(i, j) for i in ln for j in rn if i != j))
    return checks


def _frames(names):
    frames, hashes = {}, {}
    for s in names:
        frames[s], hashes[s] = _load(s)
    return frames, {"sha256": hashes, "overlap": check_splits(frames)}


def development():
    return _frames(("train", "dev"))


def audit(frames, checks):
    meta = read(GOLD_SPLIT_MANIFEST_PATH)["splits"]
    for a, b in combinations(COUNTS, 2):
        if set(meta[a]["videos"]) & set(meta[b]["videos"]):
            raise ValueError("Shared manifest videos")
    report = dict(checks, verified_rows={s: len(d) for s, d in frames.items()},
                  content_audit_deferred=sorted(set(COUNTS)-set(frames)),
                  manifest_rows={s: m["rows"] for s, m in meta.items()},
                  video_counts={s: len(m["videos"]) for s, m in meta.items()},
                  near="NFC casefold collapsed whitespace; normalized Levenshtein >=0.90",
                  confirmed_training_exposure="unknown", external="snapshot unavailable")
    path = ANNOTATIONS_DIR / "token_linguistic_annotations.csv"
    if path.exists():
        tokens = pd.read_csv(path).drop_duplicates("occurrence_id", keep="last")
        train_ids = {int(i.split(":")[-1]) for i in frames["train"].source_id}
        if set(tokens.source_index) - train_ids:
            raise ValueError("Linguistic evidence outside Gold train")
        report["train_occurrences"] = len(tokens)
        report["train_evidence_sha256"] = sha256(path.read_bytes()).hexdigest()
    if M4_OOLEL_RAW_PATH.exists():
        raw = pd.read_parquet(M4_OOLEL_RAW_PATH)
        public = set(raw.wo.dropna()) | {clean_nonstandard(v)[0] for v in raw.non_standardized}
        keys = set(map(canonical_text, public))
        checksum = sha256(M4_OOLEL_RAW_PATH.read_bytes()).hexdigest()
        info = read(M4_OOLEL_RAW_METADATA_PATH) if M4_OOLEL_RAW_METADATA_PATH.exists() else {}
        report["external"] = dict(rows=len(raw), sha256=checksum,
            revision=info.get("revision") if info.get("raw_sha256") == checksum else None,
            matches={s: dict(exact=len(_strings(df) & public),
                             normalized=len(set(map(canonical_text, _strings(df))) & keys))
                     for s, df in frames.items()})
    return report


def demos(train, dev, seed, n):
    if not n:
        return []
    if n not in (5, 10) or not all(i.startswith("gold:train:") for i in train.source_id):
        raise ValueError("Only nested Gold train demonstrations are allowed")
    avoid = _strings(dev)
    pool = [r for r in train.itertuples() if not any(
        near(x, y) for x in (r.source_text, r.target_text) for y in avoid)]
    chosen = random.Random(seed).sample(pool, 10)
    return [dict(id=r.source_id, source=r.source_text, target=r.target_text) for r in chosen[:n]]
