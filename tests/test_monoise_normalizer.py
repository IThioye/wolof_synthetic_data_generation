import pandas as pd
import pytest

from src.modeling.monoise_normalizer import (
    FEATURE_NAMES,
    N_BASE,
    NO_EXCLUSION,
    SRC_FOLD,
    SRC_GOLD,
    SRC_MERGE,
    SRC_REWRITE,
    SRC_SPLIT,
    SRC_SYN,
    Exclusion,
    FormalResources,
    LookupList,
    MoNoiseConfig,
    MoNoiseNormalizer,
    align_tokens,
    consonant_key,
    extract_rewrites,
    fold_key,
    load_formal_resources,
    prepare_sentence,
    split_units,
    transfer_case,
)


def spans(source, target):
    return [(s.start, s.end, s.target) for s in align_tokens(source, target)]


def test_split_units_separates_edge_punctuation():
    units = split_units("Bi, la!")
    assert [(u.prefix, u.core, u.suffix) for u in units] == [("", "Bi", ","), ("", "la", "!")]
    assert [u.key for u in units] == ["bi", "la"]


def test_pure_symbol_token_is_hard_protected():
    (unit,) = split_units("😀")
    assert unit.core == "" and unit.hard_protected
    assert unit.key == "😀"
    assert split_units("123")[0].hard_protected
    assert not split_units("baax")[0].hard_protected


def test_transfer_case():
    assert transfer_case("Bax", "baax") == "Baax"
    assert transfer_case("BAX", "baax") == "BAAX"
    assert transfer_case("bax", "baax") == "baax"


def test_fold_and_consonant_keys():
    assert fold_key("Baaax") == "bax"
    assert fold_key("sàmm") == "sam"
    assert consonant_key("baax") == "bx"


def test_alignment_keeps_substitution_and_identity():
    assert spans(["mann", "rek"], ["man", "rek"]) == [(0, 1, "man"), (1, 2, "rek")]


def test_alignment_detects_split_and_merge():
    assert spans(["buneh"], ["bu", "ne"]) == [(0, 1, "bu ne")]
    assert spans(["am", "na"], ["amna"]) == [(0, 2, "amna")]


def test_alignment_attaches_inserted_target_tokens():
    result = spans(["a"], ["a", "b"])
    assert len(result) == 1 and result[0][2] == "a b"


def test_lookup_leave_one_out_exclusion():
    lookup = LookupList()
    lookup.add("bax", "baax", 3)
    lookup.add("bax", "bax", 1)
    assert lookup.get("bax")["baax"] == 3
    assert lookup.get("bax", {("bax", "baax"): 1})["baax"] == 2
    assert "bax" not in lookup.get("bax", {("bax", "bax"): 1})
    assert lookup.get("unknown") == {}


def make_resources():
    return FormalResources.build(["man bu baax", "baax la", "am na", "amna bi", "am", "na"])


def test_formal_resources_indexes():
    resources = make_resources()
    assert resources.in_vocab("baax")
    assert resources.logp("man", "bu") < 0
    assert "baax" in resources.skeleton_index["bx"]
    assert "baax" in resources.edit_neighbours("bax", 5)


def candidates_for(normalizer, text, index=0):
    units = split_units(text)
    keys = [u.key for u in units]
    return normalizer._candidates(units, keys, index)


def test_candidates_include_lookup_original_split_and_merge():
    normalizer = MoNoiseNormalizer(make_resources(), MoNoiseConfig())
    normalizer.syn_lookup.add("bax", "baax", 2)
    by_key = {c.key: c for c in candidates_for(normalizer, "bax")}
    assert ("bax", 1) in by_key
    assert SRC_SYN in by_key[("baax", 1)].sources

    split = {c.key: c for c in candidates_for(normalizer, "amna")}
    assert SRC_SPLIT in split[("am na", 1)].sources

    merge = {c.key: c for c in candidates_for(normalizer, "am na")}
    assert SRC_MERGE in merge[("amna", 2)].sources


def test_lookup_ablation_removes_lookup_candidates():
    normalizer = MoNoiseNormalizer(make_resources(), MoNoiseConfig(use_lookup=False))
    normalizer.syn_lookup.add("bax", "baax", 2)
    assert all(SRC_SYN not in c.sources for c in candidates_for(normalizer, "bax"))


def test_protected_tokens_only_offer_original():
    normalizer = MoNoiseNormalizer(make_resources(), MoNoiseConfig())
    assert [c.key for c in candidates_for(normalizer, "123")] == [("123", 1)]


def test_feature_vector_matches_declared_names():
    normalizer = MoNoiseNormalizer(make_resources(), MoNoiseConfig())
    units = split_units("man bax")
    keys = [u.key for u in units]
    candidates, matrix = normalizer._position(units, keys, 1)
    assert matrix.shape == (len(candidates), len(FEATURE_NAMES))
    assert N_BASE == len(FEATURE_NAMES) - 1


def toy_pairs():
    left = ["man", "bi", "la", "ma"]
    right = ["rek", "na", "ci", "ak"]
    rows = [(f"{a} bax {b}", f"{a} baax {b}") for a in left for b in right]
    return pd.DataFrame(
        {
            "source_id": [f"toy:{i}" for i in range(len(rows))],
            "source_text": [source for source, _ in rows],
            "target_text": [target for _, target in rows],
        }
    )


def toy_resources(pairs):
    return FormalResources.build(pairs["target_text"])


def test_prepare_sentence_labels_the_changed_span():
    sentence = prepare_sentence("man bax rek", "man baax rek")
    assert [(s.start, s.end, s.target) for s in sentence.spans] == [
        (0, 1, "man"), (1, 2, "baax"), (2, 3, "rek"),
    ]
    assert sentence.own[("bax", "baax")] == 1


def test_candidate_recall_on_toy_pairs():
    pairs = toy_pairs()
    normalizer = MoNoiseNormalizer(toy_resources(pairs), MoNoiseConfig())
    normalizer.syn_lookup = LookupList.from_sentences(
        prepare_sentence(s, t) for s, t in zip(pairs["source_text"], pairs["target_text"])
    )
    recall = normalizer.candidate_recall(pairs)
    assert recall["candidate_recall"] == 1.0
    assert recall["candidate_recall_changed"] == 1.0


def test_zero_width_characters_are_ignored_by_tokenizer():
    assert [u.key for u in split_units("\u200b té")] == ["té"]
    assert [u.key for u in split_units("may\u200bko")] == ["mayko"]


def test_symbol_only_tokens_align_as_cheap_deletions():
    sentence = prepare_sentence("rek ?", "rek")
    assert [(s.start, s.end, s.target) for s in sentence.spans] == [(0, 1, "rek"), (1, 2, "")]
    assert sentence.own[("?", "")] == 1


def test_symbol_only_token_can_be_deleted_via_lookup():
    normalizer = MoNoiseNormalizer(make_resources(), MoNoiseConfig())
    normalizer.gold_lookup.add("?", "", 3)
    keys = {c.key: c for c in candidates_for(normalizer, "rek ?", index=1)}
    assert ("", 1) in keys and SRC_GOLD in keys[("", 1)].sources


def test_extract_rewrites_adds_context_variants():
    rules = extract_rewrites("loula", "lula")
    assert ("o", "") in rules and ("ou", "u") in rules
    assert extract_rewrites("am na", "amna") == {}


def test_segmentations_split_fused_clitics():
    resources = FormalResources.build(["ni ma ko"])
    assert resources.segmentations("nimako") == ["ni ma ko"]
    assert resources.segmentations("ni") == []


def test_fold_index_recovers_diacritic_variants():
    normalizer = MoNoiseNormalizer(make_resources(), MoNoiseConfig())
    by_key = {c.key: c for c in candidates_for(normalizer, "là")}
    assert SRC_FOLD in by_key[("la", 1)].sources


def test_learned_rewrite_rules_generate_candidates_and_respect_exclusion():
    resources = FormalResources.build(["ku fi la", "man bi"])
    normalizer = MoNoiseNormalizer(resources, MoNoiseConfig())
    normalizer.syn_rules.add("ou", "u", 5)
    by_key = {c.key: c for c in candidates_for(normalizer, "koufi")}
    candidate = by_key[("ku fi", 1)]
    assert {SRC_REWRITE, SRC_SPLIT} <= candidate.sources
    assert candidate.rewrite_depth == 1 and candidate.rewrite_strength > 0

    units = split_units("koufi")
    keys = [u.key for u in units]
    excluded = normalizer._candidates(units, keys, 0, Exclusion(syn_rules={("ou", "u"): 5}))
    assert ("ku fi", 1) not in {c.key for c in excluded}

    disabled = MoNoiseNormalizer(resources, MoNoiseConfig(use_rewrites=False))
    disabled.syn_rules.add("ou", "u", 5)
    assert ("ku fi", 1) not in {c.key for c in candidates_for(disabled, "koufi")}


def test_rule_options_keep_gold_rules_when_synthetic_counts_dominate():
    normalizer = MoNoiseNormalizer(make_resources(), MoNoiseConfig(rewrite_options=2))
    for target, count in (("x", 100), ("y", 90), ("z", 80)):
        normalizer.syn_rules.add("a", target, count)
    normalizer.gold_rules.add("a", "w", 1)
    options = dict(normalizer._rule_options("a", NO_EXCLUSION))
    assert set(options) == {"x", "y", "w"} and options["w"] == 1


def test_load_formal_resources_requires_some_source(tmp_path):
    missing = tmp_path / "missing"
    with pytest.raises(FileNotFoundError):
        load_formal_resources(missing, missing, missing)
    vocabulary = tmp_path / "vocabulary.txt"
    vocabulary.write_text("baax\nman\n", encoding="utf-8")
    resources, used = load_formal_resources(missing, missing, vocabulary)
    assert resources.in_vocab("baax") and used == ["vocabulary:vocabulary.txt"]


def test_span_diagnostics_report_hit_sources_and_misses():
    pairs = toy_pairs().head(2)
    normalizer = MoNoiseNormalizer(toy_resources(toy_pairs()), MoNoiseConfig(use_lookup=False))
    spans = normalizer.span_diagnostics(pairs)
    changed = spans[spans["changed"]]
    assert len(changed) == 2 and changed["found"].all()
    assert changed["hit_sources"].str.contains("lexicon_edit").all()

    missing = pd.DataFrame({"source_text": ["xyzq"], "target_text": ["totally different"]})
    miss = normalizer.span_diagnostics(missing)
    assert not miss["found"].any() and miss["hit_sources"].eq("").all()
    assert normalizer.candidate_recall(missing)["candidate_recall"] == 0.0


def fitted_toy_normalizer(**config):
    pytest.importorskip("sklearn")
    pairs = toy_pairs()
    normalizer = MoNoiseNormalizer(
        toy_resources(pairs),
        MoNoiseConfig(
            stage1_params=dict(max_iter=60, learning_rate=0.2, max_depth=4, min_samples_leaf=5),
            **config,
        ),
    )
    return normalizer.fit(pairs, None), pairs


def test_fit_and_normalize_toy_pairs():
    normalizer, pairs = fitted_toy_normalizer()
    assert normalizer.normalize("man bax bi") == "man baax bi"
    metrics, predictions = normalizer.evaluate(pairs)
    assert len(predictions) == len(pairs)
    assert metrics["cer"] < 0.05


def test_normalize_preserves_punctuation_and_protected_tokens():
    normalizer, _ = fitted_toy_normalizer()
    assert normalizer.normalize("man bax, 123 😀") == "man baax, 123 😀"


def test_fit_without_data_is_rejected():
    normalizer = MoNoiseNormalizer(make_resources(), MoNoiseConfig())
    with pytest.raises(ValueError):
        normalizer.fit(None, None)
