"""Shared paths and immutable research inputs."""
import hashlib
import json
from datetime import datetime, timezone

from src.config import PROJECT_ROOT, CHECKPOINTS_DIR, M7_RESULTS_DIR

ROOT = PROJECT_ROOT / "results/oolel_normalization"
CONFIG = PROJECT_ROOT / "configs/oolel_normalization"
WEIGHTS = CHECKPOINTS_DIR / "oolel_normalization"
TNT = M7_RESULTS_DIR / "tnt_edit_gold_dev_v4"


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


MODELS = {
    "small": dict(repo="soynade-research/Oolel-Small-v0.1",
                  revision="8cfcff7cd0c91222b05a617838dd4636c4629645", size=3554214752,
                  sha="ce039ae3574e5623b40fff53c759e77c032f8eade9c2bca804032744784bb6f0"),
    "corrector": dict(repo="soynade-research/Oolel-Corrector",
                      revision="7843cb00b5cc0581058384320ec74acee5a4d9dc", size=3087467144,
                      sha="82811d8abe2828e7cc4020f4a73eac4ee0efd60c7b75df3190576359fc1ee0a4"),
}
