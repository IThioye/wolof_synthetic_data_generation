import pandas as pd
import pytest

from src.annotation import annotation_core
from src.annotation.lookup_suggestions import LookupSuggestionIndex


def test_portable_batch_loads_cleaned_comments_without_the_full_pool(tmp_path, monkeypatch):
    candidates = tmp_path / "candidates.csv"
    pd.DataFrame([
        {"source_index": 12, "comment": "nanga def", "video_url": "video"},
        {"source_index": 28, "comment": "jamm rekk", "video_url": "video"},
    ]).to_csv(candidates, index=False)
    monkeypatch.setenv("PFE_ANNOTATION_BATCH_CANDIDATES_PATH", str(candidates))
    comments = annotation_core.load_comments()
    assert comments["source_index"].tolist() == [12, 28]
    assert comments["clean_comment"].tolist() == ["nanga def", "jamm rekk"]


def test_portable_lookup_preserves_protection_without_shipping_dictionaries(tmp_path):
    paths = [tmp_path / name for name in ("wo.csv", "fr.tsv", "curated.csv", "surnames.txt")]
    paths[-1].write_text("Diop\n", encoding="utf-8")
    index = LookupSuggestionIndex.from_files(*paths, allow_missing=True)
    assert not index.wolof_words and not index.french_words
    assert index.suggest("Diop").category == "protected"
    assert not index.suggest("jamm").accepted
    with pytest.raises(FileNotFoundError):
        LookupSuggestionIndex.from_files(*paths)
