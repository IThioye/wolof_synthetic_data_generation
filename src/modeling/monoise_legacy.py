"""MoNoise-style candidate-ranking normalizer used as a second benchmark evaluator.

Historical implementation imported from IThioye/wolof_synthetic_data_generation,
merge 6c7b28822adc3bf63cef37da0f74681c5e3a2abe (PR #2).
Pilot-specific evaluation and phonetic changes live in monoise_phonetic_pilot.py.

For every source token the normalizer generates candidate replacements, scores
each (token, candidate) pair with a gradient-boosted classifier, and keeps the
highest-scoring candidate (the unchanged token is always a candidate).

Fairness rules that shape this module:

* ``FormalResources`` (vocabulary, bigram LM, retrieval indexes) is built once
  from a formal corpus and shared by every condition. It must not depend on a
  synthetic method.
* Candidate generation never calls the M1 Beqi rules, which would favour M1.
  Spelling generalization comes from character-rewrite rules *learned from each
  condition's own aligned pairs*, just like the word-level lookup list.
* Lookup and rewrite counts are leave-one-out for training sentences, so a
  sentence can not "find" its own answer. ``use_lookup=False`` and
  ``use_rewrites=False`` give the two ablation conditions.
* Two-stage transfer mirrors synthetic-pretrain then Gold-finetune: stage 1 is
  fitted on synthetic rows; stage 2 is fitted on Gold-train rows with the stage-1
  logit as an extra feature. Gold-dev selects ``keep_bias``; the frozen test set
  is only touched when ``run_condition(evaluate_test=True)`` is requested.
* Case is transferred from the source token only (all lexicon forms are
  casefolded), so capitalized gold targets can cost CER.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from rapidfuzz import process as rf_process
from rapidfuzz.distance import Levenshtein

from src.modeling.benchmark_data import (
    load_locked_gold,
    load_synthetic_pairs,
    require_no_held_out_leakage,
)
from src.modeling.metrics import normalization_metrics

BOS, EOS = "<s>", "</s>"
VOWELS = frozenset("aeiouy")

SRC_ORIGINAL = "original"
SRC_SYN = "lookup_synthetic"
SRC_GOLD = "lookup_gold"
SRC_EDIT = "lexicon_edit"
SRC_SKELETON = "lexicon_skeleton"
SRC_FOLD = "lexicon_fold"
SRC_EMBEDDING = "embedding"
SRC_SPLIT = "split"
SRC_MERGE = "merge"
SRC_REWRITE = "rewrite"

BASE_FEATURE_NAMES: tuple[str, ...] = (
    "is_original", "consumed", "cand_words",
    "src_lookup_syn", "src_lookup_gold", "src_edit", "src_skeleton", "src_fold",
    "src_embedding", "src_split", "src_merge", "src_rewrite",
    "syn_log_count", "syn_prob", "syn_identity_prob", "syn_log_total",
    "gold_log_count", "gold_prob", "gold_identity_prob", "gold_log_total",
    "edit_dist", "edit_ratio", "fold_ratio", "len_ratio", "same_first", "same_last",
    "embed_cos", "rewrite_depth", "rewrite_strength",
    "cand_log_freq", "orig_log_freq", "cand_in_vocab", "orig_in_vocab",
    "lm_cand", "lm_orig", "lm_gain",
    "prot_score", "is_all_caps", "is_title", "has_repeat", "orig_len",
)
FEATURE_NAMES: tuple[str, ...] = BASE_FEATURE_NAMES + ("stage1_logit",)
N_BASE = len(BASE_FEATURE_NAMES)

EmbeddingFn = Callable[[str, int], Sequence[tuple[str, float]]]
ProtectionFn = Callable[[str], float]


# --------------------------------------------------------------------------- tokens
_EDGE = re.compile(r"^(\W*)(.*?)(\W*)$", re.DOTALL)
_HARD_PROTECTED = re.compile(r"(\d|https?://|www\.|[@#]\w)", re.IGNORECASE)


@dataclass(frozen=True)
class Unit:
    """One whitespace token split into edge punctuation and a word core."""

    prefix: str
    core: str
    suffix: str

    @property
    def raw(self) -> str:
        return self.prefix + self.core + self.suffix

    @property
    def key(self) -> str:
        return self.core.casefold() if self.core else self.prefix + self.suffix

    @property
    def hard_protected(self) -> bool:
        return not self.core or bool(_HARD_PROTECTED.search(self.core))


def split_units(text: str) -> list[Unit]:
    """Tokenize on whitespace after removing invisible format characters (zero-width space etc.)."""
    cleaned = "".join(
        ch for ch in unicodedata.normalize("NFC", str(text)) if unicodedata.category(ch) != "Cf"
    )
    units: list[Unit] = []
    for raw in cleaned.split():
        match = _EDGE.match(raw)
        units.append(Unit(match.group(1), match.group(2), match.group(3)))
    return units


def transfer_case(source_core: str, text: str) -> str:
    if not text or not source_core:
        return text
    if len(source_core) > 1 and source_core.isupper():
        return text.upper()
    if source_core[0].isupper():
        return text[0].upper() + text[1:]
    return text


def fold_key(word: str) -> str:
    stripped = "".join(
        ch for ch in unicodedata.normalize("NFD", word) if not unicodedata.combining(ch)
    )
    return re.sub(r"(.)\1+", r"\1", stripped.casefold())


def consonant_key(word: str) -> str:
    return "".join(ch for ch in fold_key(word) if ch not in VOWELS and not ch.isspace())


# ------------------------------------------------------------------------ alignment
@dataclass(frozen=True)
class AlignedSpan:
    start: int
    end: int
    target: str  # casefolded target tokens joined by a space ("" = deletion)


_SHAPES = ((1, 1), (1, 0), (0, 1), (1, 2), (2, 1), (1, 3), (3, 1))


def _is_symbol(token: str) -> bool:
    return not any(ch.isalnum() for ch in token)


def _span_cost(source: Sequence[str], target: Sequence[str]) -> float:
    if not source or not target:
        # Dropping a symbol-only token (emoji, lone punctuation) is cheap, so it is
        # aligned as a deletion rather than merged into a neighbouring word.
        return 0.2 if all(_is_symbol(token) for token in source or target) else 1.0
    words_source = [token for token in source if not _is_symbol(token)]
    words_target = [token for token in target if not _is_symbol(token)]
    left, right = "".join(words_source or source), "".join(words_target or target)
    distance = Levenshtein.distance(left, right) / max(len(left), len(right), 1)
    penalty = 0.05 * (len(source) + len(target) - 2)
    if len(source) + len(target) > 2 and (
        len(words_source) < len(source) or len(words_target) < len(target)
    ):
        penalty += 0.3
    return distance + penalty


def align_tokens(source: Sequence[str], target: Sequence[str]) -> list[AlignedSpan]:
    """Align token keys with 1:1, 1:n, n:1, insertion and deletion operations.

    Spaces are ignored when comparing joined spans, so ``am na`` <-> ``amna``
    costs only the small multi-token penalty. Extra target tokens with no source
    are appended to the preceding span (or the first span).
    """
    n, m = len(source), len(target)
    if n == 0:
        return []
    inf = float("inf")
    cost = [[inf] * (m + 1) for _ in range(n + 1)]
    back: list[list[tuple[int, int] | None]] = [[None] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            base = cost[i][j]
            if base == inf:
                continue
            for a, b in _SHAPES:
                ni, nj = i + a, j + b
                if ni > n or nj > m:
                    continue
                total = base + _span_cost(source[i:ni], target[j:nj])
                if total < cost[ni][nj]:
                    cost[ni][nj] = total
                    back[ni][nj] = (i, j)
    operations: list[tuple[int, int, int, int]] = []
    i, j = n, m
    while (i, j) != (0, 0):
        previous = back[i][j]
        assert previous is not None
        operations.append((previous[0], i, previous[1], j))
        i, j = previous
    operations.reverse()

    spans: list[list] = []
    pending: list[str] = []
    for source_start, source_end, target_start, target_end in operations:
        tokens = list(target[target_start:target_end])
        if source_end == source_start:
            if spans:
                spans[-1][2].extend(tokens)
            else:
                pending.extend(tokens)
        else:
            spans.append([source_start, source_end, pending + tokens])
            pending = []
    return [AlignedSpan(start, end, " ".join(tokens)) for start, end, tokens in spans]


def extract_rewrites(source: str, target: str, max_len: int = 4) -> Counter:
    """Character rewrite rules (informal segment -> formal segment) from one aligned word pair.

    Each changed segment is also emitted with one neighbouring character of
    context, so a deletion between ``o`` and ``u`` yields ``ou -> u``.
    """
    rules: Counter = Counter()
    if not source or not target or source == target or " " in source or " " in target:
        return rules
    matcher = SequenceMatcher(None, source, target, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        variants = {
            (i1, i2, j1, j2),
            (i1, min(i2 + 1, len(source)), j1, min(j2 + 1, len(target))),
            (max(i1 - 1, 0), i2, max(j1 - 1, 0), j2),
        }
        for a, b, c, d in variants:
            left, right = source[a:b], target[c:d]
            if left and left != right and len(left) <= max_len and len(right) <= max_len:
                rules[(left, right)] += 1
    return rules


@dataclass
class PreparedSentence:
    units: list[Unit]
    keys: list[str]
    spans: list[AlignedSpan]
    own: Counter  # (source_text, target_text) -> count, for leave-one-out lookup
    own_rules: Counter  # (source_segment, target_segment) -> count, for leave-one-out rules


def prepare_sentence(source: str, target: str) -> PreparedSentence:
    units = split_units(source)
    keys = [unit.key for unit in units]
    target_keys = [unit.key for unit in split_units(target)]
    spans = align_tokens(keys, target_keys)
    own = Counter((" ".join(keys[s.start : s.end]), s.target) for s in spans)
    own_rules: Counter = Counter()
    for span in spans:
        if span.end - span.start == 1 and " " not in span.target:
            own_rules.update(extract_rewrites(keys[span.start], span.target))
    return PreparedSentence(units, keys, spans, own, own_rules)


# ---------------------------------------------------------------------------- lookup
class LookupList:
    """Source text -> target text counts, used for both word lookups and rewrite rules."""

    def __init__(self) -> None:
        self._counts: dict[str, Counter] = defaultdict(Counter)

    def __len__(self) -> int:
        return len(self._counts)

    def add(self, source_text: str, target_text: str, count: int = 1) -> None:
        self._counts[source_text][target_text] += count

    @classmethod
    def from_counters(cls, counters: Iterable[Counter]) -> "LookupList":
        lookup = cls()
        for counter in counters:
            for (source_text, target_text), count in counter.items():
                lookup.add(source_text, target_text, count)
        return lookup

    @classmethod
    def from_sentences(cls, sentences: Iterable[PreparedSentence]) -> "LookupList":
        return cls.from_counters(sentence.own for sentence in sentences)

    def get(
        self, key: str, exclude: Mapping[tuple[str, str], int] | None = None
    ) -> Counter:
        counter = self._counts.get(key)
        if not counter:
            return Counter()
        if not exclude:
            return counter
        adjusted = Counter()
        for target, count in counter.items():
            remaining = count - exclude.get((key, target), 0)
            if remaining > 0:
                adjusted[target] = remaining
        return adjusted


def build_lookups(sentences: Sequence[PreparedSentence]) -> tuple[LookupList, LookupList]:
    """Return (word lookup, rewrite rules) learned from prepared training sentences."""
    return (
        LookupList.from_sentences(sentences),
        LookupList.from_counters(sentence.own_rules for sentence in sentences),
    )


@dataclass(frozen=True)
class Exclusion:
    """Counts belonging to the training sentence being featurized (leave-one-out)."""

    syn_lookup: Mapping | None = None
    gold_lookup: Mapping | None = None
    syn_rules: Mapping | None = None
    gold_rules: Mapping | None = None


NO_EXCLUSION = Exclusion()


# -------------------------------------------------------------------------- resources
@dataclass
class FormalResources:
    """Formal-Wolof vocabulary, bigram LM and retrieval indexes shared by all conditions."""

    word_counts: Counter
    bigrams: Counter
    left_counts: Counter
    total_tokens: int
    vocab_list: list[str]
    skeleton_index: dict[str, list[str]]
    fold_index: dict[str, list[str]] = field(default_factory=dict)
    _edit_cache: dict = field(default_factory=dict, repr=False)
    _segment_cache: dict = field(default_factory=dict, repr=False)

    @classmethod
    def build(
        cls,
        sentences: Iterable[str],
        extra_words: Iterable[str] = (),
        *,
        skeleton_bucket: int = 50,
        fold_bucket: int = 5,
    ) -> "FormalResources":
        word_counts: Counter = Counter()
        bigrams: Counter = Counter()
        left_counts: Counter = Counter()
        for sentence in sentences:
            keys = [unit.key for unit in split_units(sentence)]
            word_counts.update(key for key in keys if any(ch.isalpha() for ch in key))
            sequence = [BOS, *keys, EOS]
            for left, right in zip(sequence, sequence[1:]):
                bigrams[(left, right)] += 1
                left_counts[left] += 1
        for word in extra_words:
            key = str(word).strip().casefold()
            if key and any(ch.isalpha() for ch in key):
                word_counts[key] += 1
        vocab_list = sorted(word_counts, key=lambda word: (-word_counts[word], word))
        skeleton_index: dict[str, list[str]] = defaultdict(list)
        fold_index: dict[str, list[str]] = defaultdict(list)
        for word in vocab_list:
            skeleton = consonant_key(word)
            if len(skeleton) >= 2 and len(skeleton_index[skeleton]) < skeleton_bucket:
                skeleton_index[skeleton].append(word)
            folded = fold_key(word)
            if len(fold_index[folded]) < fold_bucket:
                fold_index[folded].append(word)
        return cls(
            word_counts=word_counts,
            bigrams=bigrams,
            left_counts=left_counts,
            total_tokens=sum(word_counts.values()),
            vocab_list=vocab_list,
            skeleton_index=dict(skeleton_index),
            fold_index=dict(fold_index),
        )

    def freq(self, word: str) -> int:
        return self.word_counts.get(word, 0)

    def in_vocab(self, word: str) -> bool:
        return word in self.word_counts

    def logp(self, previous: str, word: str) -> float:
        left = self.left_counts.get(previous, 0)
        bigram = self.bigrams.get((previous, word), 0) / left if left else 0.0
        unigram = (self.word_counts.get(word, 0) + 0.5) / (
            self.total_tokens + 0.5 * (len(self.word_counts) + 1)
        )
        return math.log(0.6 * bigram + 0.4 * unigram)

    def edit_neighbours(self, key: str, limit: int) -> list[str]:
        """Vocabulary words within a small edit distance, ranked by distance then frequency."""
        cache_key = (key, limit)
        cached = self._edit_cache.get(cache_key)
        if cached is not None:
            return cached
        result: list[str] = []
        if len(key) >= 3 and self.vocab_list:
            max_distance = 1 if len(key) <= 4 else 2
            # limit=None keeps every hit so ties are broken by frequency, not by list order.
            hits = rf_process.extract(
                key,
                self.vocab_list,
                scorer=Levenshtein.distance,
                score_cutoff=max_distance,
                limit=None,
            )
            ranked = sorted(
                (hit for hit in hits if hit[0] != key),
                key=lambda hit: (hit[1], -self.word_counts[hit[0]], hit[0]),
            )
            result = [hit[0] for hit in ranked[:limit]]
        self._edit_cache[cache_key] = result
        return result

    def segmentations(
        self, word: str, *, max_parts: int = 4, min_part: int = 2, limit: int = 3
    ) -> list[str]:
        """Split a fused token into 2..max_parts vocabulary words, best-scored first."""
        cache_key = (word, max_parts, min_part, limit)
        cached = self._segment_cache.get(cache_key)
        if cached is not None:
            return cached
        found: list[list[str]] = []

        def walk(start: int, parts: list[str]) -> None:
            if start == len(word):
                if len(parts) >= 2:
                    found.append(parts[:])
                return
            if len(parts) >= max_parts:
                return
            for end in range(start + min_part, len(word) + 1):
                piece = word[start:end]
                if piece in self.word_counts:
                    parts.append(piece)
                    walk(end, parts)
                    parts.pop()

        if 2 * min_part <= len(word) <= 30:
            walk(0, [])
        found.sort(
            key=lambda parts: (
                -(sum(math.log1p(self.freq(p)) for p in parts) - 3.0 * (len(parts) - 1)),
                parts,
            )
        )
        result = [" ".join(parts) for parts in found[:limit]]
        self._segment_cache[cache_key] = result
        return result


# ----------------------------------------------------------------------- candidates
@dataclass
class Candidate:
    text: str
    consumed: int
    sources: set = field(default_factory=set)
    embed_cos: float = 0.0
    rewrite_depth: int = 0
    rewrite_strength: float = 0.0

    @property
    def key(self) -> tuple[str, int]:
        return (self.text, self.consumed)


@dataclass
class MoNoiseConfig:
    seed: int = 2026
    use_lookup: bool = True
    use_rewrites: bool = True
    keep_bias: float = 0.0
    max_candidates: int = 40
    lookup_limit: int = 5
    edit_limit: int = 8
    skeleton_limit: int = 3
    fold_limit: int = 3
    embedding_limit: int = 5
    split_limit: int = 3
    rewrite_depth: int = 2
    rewrite_max_src: int = 4
    rewrite_options: int = 3
    rewrite_beam: int = 40
    rewrite_limit: int = 5
    rewrite_seg_variants: int = 6
    stage1_params: dict = field(
        default_factory=lambda: dict(
            max_iter=200, learning_rate=0.1, max_depth=6,
            min_samples_leaf=20, l2_regularization=1.0,
        )
    )
    stage2_params: dict = field(
        default_factory=lambda: dict(
            max_iter=100, learning_rate=0.05, max_depth=3,
            min_samples_leaf=10, l2_regularization=1.0,
        )
    )


def _make_booster(params: Mapping[str, object], seed: int):
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(random_state=seed, early_stopping=False, **params)


def _logit(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(probabilities, 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped))


def _mean(values: Sequence[float], default: float) -> float:
    return sum(values) / len(values) if values else default


class MoNoiseNormalizer:
    def __init__(
        self,
        resources: FormalResources,
        config: MoNoiseConfig | None = None,
        *,
        embedding_fn: EmbeddingFn | None = None,
        protection_fn: ProtectionFn | None = None,
    ) -> None:
        self.resources = resources
        self.config = replace(config or MoNoiseConfig())
        self.embedding_fn = embedding_fn
        self.protection_fn = protection_fn
        self.syn_lookup = LookupList()
        self.gold_lookup = LookupList()
        self.syn_rules = LookupList()
        self.gold_rules = LookupList()
        self.stage1 = None
        self.stage2 = None

    # ---- candidate generation
    def _rule_options(self, segment: str, exclude: Exclusion) -> list[tuple[str, int]]:
        synthetic = self.syn_rules.get(segment, exclude.syn_rules)
        gold = self.gold_rules.get(segment, exclude.gold_rules)
        if not synthetic and not gold:
            return []
        # Top options are taken per source so large synthetic counts can not crowd out
        # the (much smaller) Gold-train rules; the score is the combined evidence.
        options: Counter = Counter()
        for source in (synthetic, gold):
            for target, _ in source.most_common(self.config.rewrite_options):
                options[target] = synthetic.get(target, 0) + gold.get(target, 0)
        return options.most_common()

    def _rewrite_variants(self, key: str, exclude: Exclusion) -> list[tuple[str, int, float]]:
        """Apply learned character rewrite rules up to ``rewrite_depth`` times (beam-limited)."""
        cfg = self.config
        seen = {key}
        frontier = [(key, 0.0)]
        found: list[tuple[str, int, float]] = []
        for depth in range(1, cfg.rewrite_depth + 1):
            generated: list[tuple[str, float]] = []
            for text, strength in frontier:
                for length in range(1, cfg.rewrite_max_src + 1):
                    for start in range(len(text) - length + 1):
                        for target, count in self._rule_options(text[start : start + length], exclude):
                            rewritten = text[:start] + target + text[start + length :]
                            if rewritten and rewritten not in seen:
                                seen.add(rewritten)
                                generated.append((rewritten, strength + math.log1p(count)))
            generated.sort(key=lambda item: (-item[1] / depth, item[0]))
            frontier = generated[: cfg.rewrite_beam]
            found.extend((text, depth, strength / depth) for text, strength in frontier)
        return found

    def _candidates(
        self,
        units: Sequence[Unit],
        keys: Sequence[str],
        i: int,
        exclude: Exclusion = NO_EXCLUSION,
    ) -> list[Candidate]:
        cfg, res = self.config, self.resources
        key = keys[i]
        pool: dict[tuple[str, int], Candidate] = {}

        def add(
            text: str,
            consumed: int,
            source: str,
            cos: float = 0.0,
            rewrite: tuple[int, float] | None = None,
        ) -> None:
            candidate = pool.get((text, consumed))
            if candidate is None:
                if len(pool) >= cfg.max_candidates:
                    return
                candidate = pool[(text, consumed)] = Candidate(text, consumed)
            candidate.sources.add(source)
            candidate.embed_cos = max(candidate.embed_cos, cos)
            if rewrite is not None:
                candidate.sources.add(SRC_REWRITE)
                depth, strength = rewrite
                if candidate.rewrite_depth == 0 or depth < candidate.rewrite_depth:
                    candidate.rewrite_depth = depth
                candidate.rewrite_strength = max(candidate.rewrite_strength, strength)

        unit = units[i]
        add(key, 1, SRC_ORIGINAL)
        if unit.hard_protected and unit.core:
            return list(pool.values())
        has_next = i + 1 < len(keys) and not units[i + 1].hard_protected

        if cfg.use_lookup:
            for lookup, excluded, source in (
                (self.syn_lookup, exclude.syn_lookup, SRC_SYN),
                (self.gold_lookup, exclude.gold_lookup, SRC_GOLD),
            ):
                for target, _ in lookup.get(key, excluded).most_common(cfg.lookup_limit):
                    add(target, 1, source)
                if has_next:
                    phrase = f"{key} {keys[i + 1]}"
                    for target, _ in lookup.get(phrase, excluded).most_common(cfg.lookup_limit):
                        add(target, 2, source)
        if not unit.core:
            return list(pool.values())

        if has_next and res.in_vocab(key + keys[i + 1]):
            add(key + keys[i + 1], 2, SRC_MERGE)

        for split in res.segmentations(key, limit=cfg.split_limit):
            add(split, 1, SRC_SPLIT)

        if cfg.use_rewrites and (self.syn_rules or self.gold_rules):
            variants = self._rewrite_variants(key, exclude)
            in_vocab = sorted(
                (v for v in variants if res.in_vocab(v[0])), key=lambda v: (-v[2], v[1], v[0])
            )
            for text, depth, strength in in_vocab[: cfg.rewrite_limit]:
                add(text, 1, SRC_REWRITE, rewrite=(depth, strength))
            by_strength = sorted(variants, key=lambda v: (-v[2], v[1], v[0]))
            for text, depth, strength in by_strength[: cfg.rewrite_seg_variants]:
                for split in res.segmentations(text, limit=1):
                    add(split, 1, SRC_SPLIT, rewrite=(depth, strength))

        for word in res.edit_neighbours(key, cfg.edit_limit):
            add(word, 1, SRC_EDIT)

        skeleton = consonant_key(key)
        if len(skeleton) >= 2:
            bucket = [
                word
                for word in res.skeleton_index.get(skeleton, ())
                if word != key and abs(len(word) - len(key)) <= 3
            ]
            for word in bucket[: cfg.skeleton_limit]:
                add(word, 1, SRC_SKELETON)

        folded = [word for word in res.fold_index.get(fold_key(key), ()) if word != key]
        for word in folded[: cfg.fold_limit]:
            add(word, 1, SRC_FOLD)

        if self.embedding_fn is not None:
            for word, cosine in self.embedding_fn(key, cfg.embedding_limit):
                if word != key and res.in_vocab(word):
                    add(word, 1, SRC_EMBEDDING, float(cosine))
        return list(pool.values())

    # ---- features
    @staticmethod
    def _lookup_block(
        lookup: LookupList, exclude: Mapping | None, source_text: str, cand_text: str, active: bool
    ) -> list[float]:
        if not active:
            return [0.0, 0.0, 0.0, 0.0]
        counter = lookup.get(source_text, exclude)
        total = sum(counter.values())
        count = counter.get(cand_text, 0)
        identity = counter.get(source_text, 0)
        return [
            math.log1p(count),
            count / total if total else 0.0,
            identity / total if total else 0.0,
            math.log1p(total),
        ]

    def _lm(self, previous: str, words: Sequence[str], following: str) -> float:
        sequence = [previous, *words, following]
        return sum(self.resources.logp(a, b) for a, b in zip(sequence, sequence[1:]))

    def _features(
        self,
        candidate: Candidate,
        units: Sequence[Unit],
        keys: Sequence[str],
        i: int,
        exclude: Exclusion,
    ) -> list[float]:
        cfg, res = self.config, self.resources
        span_keys = list(keys[i : i + candidate.consumed])
        source_text = " ".join(span_keys)
        words = candidate.text.split()
        previous = keys[i - 1] if i > 0 else BOS
        following_index = i + candidate.consumed
        following = keys[following_index] if following_index < len(keys) else EOS
        core = units[i].core

        lm_candidate = self._lm(previous, words, following)
        lm_original = self._lm(previous, span_keys, following)
        edit = Levenshtein.distance(source_text, candidate.text)
        denominator = max(len(source_text), len(candidate.text), 1)
        fold = Levenshtein.distance(fold_key(source_text), fold_key(candidate.text))
        sources = candidate.sources
        features = [
            float(candidate.text == source_text and candidate.consumed == 1),
            float(candidate.consumed),
            float(len(words)),
            float(SRC_SYN in sources),
            float(SRC_GOLD in sources),
            float(SRC_EDIT in sources),
            float(SRC_SKELETON in sources),
            float(SRC_FOLD in sources),
            float(SRC_EMBEDDING in sources),
            float(SRC_SPLIT in sources),
            float(SRC_MERGE in sources),
            float(SRC_REWRITE in sources),
            *self._lookup_block(self.syn_lookup, exclude.syn_lookup, source_text, candidate.text, cfg.use_lookup),
            *self._lookup_block(self.gold_lookup, exclude.gold_lookup, source_text, candidate.text, cfg.use_lookup),
            float(edit),
            edit / denominator,
            fold / max(len(source_text), 1),
            len(candidate.text) / max(len(source_text), 1),
            float(bool(candidate.text) and bool(source_text) and candidate.text[0] == source_text[0]),
            float(bool(candidate.text) and bool(source_text) and candidate.text[-1] == source_text[-1]),
            candidate.embed_cos,
            float(candidate.rewrite_depth),
            candidate.rewrite_strength,
            _mean([math.log1p(res.freq(w)) for w in words], 0.0),
            _mean([math.log1p(res.freq(w)) for w in span_keys], 0.0),
            _mean([float(res.in_vocab(w)) for w in words], 1.0),
            _mean([float(res.in_vocab(w)) for w in span_keys], 1.0),
            lm_candidate,
            lm_original,
            lm_candidate - lm_original,
            float(self.protection_fn(source_text)) if self.protection_fn else 0.0,
            float(len(core) > 1 and core.isupper()),
            float(i > 0 and core[:1].isupper() and not core.isupper()),
            float(bool(re.search(r"(.)\1\1", source_text))),
            float(len(source_text)),
        ]
        if len(features) != N_BASE:
            raise AssertionError(f"Feature vector has {len(features)} entries, expected {N_BASE}")
        return features

    def _position(
        self,
        units: Sequence[Unit],
        keys: Sequence[str],
        i: int,
        exclude: Exclusion = NO_EXCLUSION,
    ) -> tuple[list[Candidate], np.ndarray]:
        candidates = self._candidates(units, keys, i, exclude)
        matrix = np.zeros((len(candidates), len(FEATURE_NAMES)), dtype=np.float32)
        for row, candidate in enumerate(candidates):
            matrix[row, :N_BASE] = self._features(candidate, units, keys, i, exclude)
        return candidates, matrix

    # ---- training
    def _build_table(
        self, sentences: Sequence[PreparedSentence], kind: str
    ) -> tuple[np.ndarray, np.ndarray]:
        blocks: list[np.ndarray] = []
        labels: list[bool] = []
        for sentence in sentences:
            if kind == "synthetic":
                exclude = Exclusion(syn_lookup=sentence.own, syn_rules=sentence.own_rules)
            else:
                exclude = Exclusion(gold_lookup=sentence.own, gold_rules=sentence.own_rules)
            for span in sentence.spans:
                candidates, matrix = self._position(sentence.units, sentence.keys, span.start, exclude)
                gold_key = (span.target, span.end - span.start)
                blocks.append(matrix)
                labels.extend(candidate.key == gold_key for candidate in candidates)
        if not blocks:
            raise ValueError("No training spans were produced")
        y = np.asarray(labels, dtype=bool)
        if y.all() or not y.any():
            raise ValueError("Ranking table has a single class; check alignment and candidates")
        return np.vstack(blocks), y

    def _stage1_logit(self, matrix: np.ndarray) -> np.ndarray:
        if self.stage1 is None:
            return np.zeros(len(matrix), dtype=np.float32)
        return _logit(self.stage1.predict_proba(matrix[:, :N_BASE])[:, 1]).astype(np.float32)

    def fit(
        self, synthetic: pd.DataFrame | None, gold_train: pd.DataFrame | None
    ) -> "MoNoiseNormalizer":
        if synthetic is None and gold_train is None:
            raise ValueError("fit requires synthetic and/or gold training pairs")
        synthetic_sentences = (
            [prepare_sentence(s, t) for s, t in zip(synthetic["source_text"], synthetic["target_text"])]
            if synthetic is not None
            else []
        )
        gold_sentences = (
            [prepare_sentence(s, t) for s, t in zip(gold_train["source_text"], gold_train["target_text"])]
            if gold_train is not None
            else []
        )
        self.syn_lookup, self.syn_rules = build_lookups(synthetic_sentences)
        self.gold_lookup, self.gold_rules = build_lookups(gold_sentences)
        self.stage1 = self.stage2 = None
        if synthetic_sentences:
            matrix, labels = self._build_table(synthetic_sentences, "synthetic")
            self.stage1 = _make_booster(self.config.stage1_params, self.config.seed)
            self.stage1.fit(matrix[:, :N_BASE], labels)
        if gold_sentences:
            matrix, labels = self._build_table(gold_sentences, "gold")
            matrix[:, -1] = self._stage1_logit(matrix)
            self.stage2 = _make_booster(self.config.stage2_params, self.config.seed)
            self.stage2.fit(matrix, labels)
        return self

    # ---- inference
    def _score(self, matrix: np.ndarray) -> np.ndarray:
        if self.stage2 is not None:
            matrix = matrix.copy()
            matrix[:, -1] = self._stage1_logit(matrix)
            return self.stage2.predict_proba(matrix)[:, 1]
        if self.stage1 is not None:
            return self.stage1.predict_proba(matrix[:, :N_BASE])[:, 1]
        raise RuntimeError("fit must be called before normalize")

    @staticmethod
    def _render(units: Sequence[Unit], i: int, candidate: Candidate) -> str:
        span = units[i : i + candidate.consumed]
        if candidate.text == " ".join(unit.key for unit in span):
            return " ".join(unit.raw for unit in span)
        if not candidate.text:
            return ""
        return span[0].prefix + transfer_case(span[0].core, candidate.text) + span[-1].suffix

    def normalize(self, text: str) -> str:
        units = split_units(text)
        keys = [unit.key for unit in units]
        pieces: list[str] = []
        i = 0
        while i < len(units):
            candidates, matrix = self._position(units, keys, i)
            scores = self._score(matrix)
            scores = scores + self.config.keep_bias * np.array(
                [float(c.text == keys[i] and c.consumed == 1) for c in candidates]
            )
            best = candidates[int(np.argmax(scores))]
            rendered = self._render(units, i, best)
            if rendered:
                pieces.append(rendered)
            i += best.consumed
        return " ".join(pieces)

    # ---- evaluation
    SPAN_COLUMNS = (
        "sentence", "source_text", "target_text", "changed", "found", "hit_sources", "n_candidates",
    )

    def span_diagnostics(self, pairs: pd.DataFrame) -> pd.DataFrame:
        """One row per gold-aligned span: was the target generated, and by which sources."""
        rows = []
        for sentence_id, (source, target) in enumerate(
            zip(pairs["source_text"], pairs["target_text"])
        ):
            sentence = prepare_sentence(source, target)
            for span in sentence.spans:
                candidates = self._candidates(sentence.units, sentence.keys, span.start)
                source_text = " ".join(sentence.keys[span.start : span.end])
                match = next(
                    (c for c in candidates if c.key == (span.target, span.end - span.start)), None
                )
                rows.append(
                    {
                        "sentence": sentence_id,
                        "source_text": source_text,
                        "target_text": span.target,
                        "changed": span.target != source_text,
                        "found": match is not None,
                        "hit_sources": "|".join(sorted(match.sources)) if match else "",
                        "n_candidates": len(candidates),
                    }
                )
        return pd.DataFrame(rows, columns=list(self.SPAN_COLUMNS))

    def candidate_recall(self, pairs: pd.DataFrame) -> dict[str, float]:
        """Share of gold-aligned spans whose target is in the candidate set (ranker upper bound)."""
        spans = self.span_diagnostics(pairs)
        changed = spans[spans["changed"].astype(bool)]
        return {
            "candidate_recall": float(spans["found"].mean()) if len(spans) else 0.0,
            "candidate_recall_changed": float(changed["found"].mean()) if len(changed) else 0.0,
            "mean_candidates": float(spans["n_candidates"].mean()) if len(spans) else 0.0,
            "aligned_spans": int(len(spans)),
        }

    def evaluate(self, pairs: pd.DataFrame) -> tuple[dict, list[str]]:
        sources = list(pairs["source_text"])
        predictions = [self.normalize(text) for text in sources]
        metrics = normalization_metrics(sources, predictions, list(pairs["target_text"]))
        metrics.update(self.candidate_recall(pairs))
        return metrics, predictions

    def tune_keep_bias(
        self, dev: pd.DataFrame, grid: Sequence[float] = (-0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.5)
    ) -> float:
        """Select the unchanged-token bonus by Gold-dev CER (ties prefer the smaller bias)."""
        best_bias, best_cer = self.config.keep_bias, float("inf")
        sources, references = list(dev["source_text"]), list(dev["target_text"])
        for bias in sorted(grid, key=abs):
            self.config.keep_bias = bias
            predictions = [self.normalize(text) for text in sources]
            cer = normalization_metrics(sources, predictions, references)["cer"]
            if cer < best_cer:
                best_bias, best_cer = bias, cer
        self.config.keep_bias = best_bias
        return best_bias


def load_formal_resources(
    parallel: Path, news: Path, vocabulary: Path
) -> tuple[FormalResources, list[str]]:
    """Build the shared ``FormalResources`` from whichever formal-Wolof sources exist locally."""
    sentences: list[str] = []
    extra_words: list[str] = []
    used: list[str] = []
    if parallel.is_file():
        sentences += pd.read_parquet(parallel)["wolof"].dropna().astype(str).tolist()
        used.append(f"parallel:{parallel.name}")
    else:
        print(f"[skip] parallel corpus not found: {parallel}")
    if news.is_file():
        frame = pd.read_parquet(news)
        if "domain" in frame.columns:
            frame = frame[frame["domain"] == "formal_news"]
        sentences += frame["text"].dropna().astype(str).tolist()
        used.append(f"news:{news.name}")
    else:
        print(f"[skip] formal news corpus not found: {news}")
    if vocabulary.is_file():
        extra_words = [w for w in vocabulary.read_text(encoding="utf-8").splitlines() if w.strip()]
        used.append(f"vocabulary:{vocabulary.name}")
    else:
        print(f"[skip] vocabulary file not found: {vocabulary}")
    if not sentences and not extra_words:
        raise FileNotFoundError(
            "No formal-Wolof source found. Run scripts/download_external_data.py --all "
            "and src/pipelines/build_vocabulary.py, or pass explicit paths."
        )
    return FormalResources.build(sentences, extra_words), used


def run_condition(
    method: str | None,
    resources: FormalResources,
    *,
    seed: int = 2026,
    synthetic_rows: int | None = 3330,
    config: MoNoiseConfig | None = None,
    embedding_fn: EmbeddingFn | None = None,
    protection_fn: ProtectionFn | None = None,
    keep_bias_grid: Sequence[float] = (-0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.5),
    evaluate_test: bool = False,
    allow_provisional: bool = False,
) -> tuple[MoNoiseNormalizer, dict]:
    """Run one benchmark condition (``method=None`` is the Gold-only control).

    Gold-test is evaluated only after selection and only when ``evaluate_test``
    is explicitly True. ``allow_provisional`` admits a dataset whose manifest is
    still provisional (for example M6 before its manual review is finalized).
    """
    gold = load_locked_gold()
    synthetic = None
    if method is not None:
        synthetic = load_synthetic_pairs(
            method, max_rows=synthetic_rows, seed=seed, allow_provisional=allow_provisional
        )
        require_no_held_out_leakage(synthetic, gold["dev"])
        require_no_held_out_leakage(synthetic, gold["test"])
    model = MoNoiseNormalizer(
        resources,
        replace(config or MoNoiseConfig(), seed=seed),
        embedding_fn=embedding_fn,
        protection_fn=protection_fn,
    )
    model.fit(synthetic, gold["train"])
    model.tune_keep_bias(gold["dev"], keep_bias_grid)
    dev_metrics, dev_predictions = model.evaluate(gold["dev"])
    result: dict = {
        "condition": method or "gold",
        "seed": seed,
        "use_lookup": model.config.use_lookup,
        "use_rewrites": model.config.use_rewrites,
        "keep_bias": model.config.keep_bias,
        "dev": dev_metrics,
        "dev_predictions": dev_predictions,
    }
    if evaluate_test:
        result["test"], result["test_predictions"] = model.evaluate(gold["test"])
    return model, result
