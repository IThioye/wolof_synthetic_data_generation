"""The human-reviewed campaign pool shared by the MoNoise and Oolel LoRA evaluations."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ANNOTATIONS_DIR, GOLD_DEV_PATH, GOLD_TEST_PATH, GOLD_TRAIN_PATH
from src.modeling.benchmark_data import canonical_text, load_gold_split, require_no_held_out_leakage

CAMPAIGNS_DIR = ANNOTATIONS_DIR / "campaigns"


def _clean(value: object) -> str:
    return " ".join(("" if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)).split())


def load_pool() -> pd.DataFrame:
    """Locked Gold-train plus every ``keep`` campaign row; refuses overlap with frozen dev/test."""
    parts = [load_gold_split(GOLD_TRAIN_PATH, "train").assign(origin="gold_train")]
    for folder in sorted(p for p in CAMPAIGNS_DIR.iterdir() if p.is_dir()):
        path = folder / "gold_annotations.csv"
        if not path.is_file():
            continue
        raw = pd.read_csv(path, encoding="utf-8-sig")
        raw = raw[raw["status"].eq("keep")]
        frame = pd.DataFrame({
            "source_id": [f"{folder.name}:{i}" for i in raw["source_index"]],
            "method": folder.name,
            "source_text": raw["comment"].map(_clean),
            "target_text": raw["manual_formal_wolof"].map(_clean),
            "source_type": "gold",
            "video_url": raw["video_url"].fillna("").astype(str),
            "origin": folder.name,
        })
        parts.append(frame[frame["source_text"].ne("") & frame["target_text"].ne("")])
    pool = pd.concat(parts, ignore_index=True)
    pool["key"] = pool["source_text"].map(canonical_text)
    pool = pool.drop_duplicates("key", keep="first").drop(columns="key").reset_index(drop=True)
    if pool["video_url"].eq("").any():
        raise ValueError("Pool rows without video_url cannot be grouped")
    for path, name in ((GOLD_DEV_PATH, "dev"), (GOLD_TEST_PATH, "test")):
        require_no_held_out_leakage(pool, load_gold_split(path, name))
    return pool
