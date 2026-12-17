# Oolel-assisted sentence annotation

## Goal

This campaign uses the published
[`soynade-research/Oolel-Corrector`](https://huggingface.co/soynade-research/Oolel-Corrector)
as an annotation suggestion system. It does not treat model output as gold.

The workflow is:

```text
unannotated YouTube comment
        ↓
frozen Oolel suggestion cache
        ↓
manual sentence review and correction
        ↓
manual_formal_wolof
```

The Oolel model is not loaded inside Flask. This avoids repeated loading of a
2B-parameter model and ensures that the displayed suggestion cannot drift while
the campaign is running.

## Frozen configuration

```text
model:    soynade-research/Oolel-Corrector
revision: 7843cb00b5cc0581058384320ec74acee5a4d9dc
license:  AGPL-3.0
decoding: greedy (do_sample=False), max_new_tokens=256
```

The prompt follows the model card and asks Oolel to standardize Wolof spelling
while preserving French and English spans. Model weights are approximately
3.1 GB; optimizer artifacts shown in the repository are not needed for
inference.

The baseline prompt remains reproducible as `baseline_v1`. The
`conservative_v2` profile adds explicit minimal-edit constraints: preserve
entities and French/English spans, preserve source casing/punctuation, avoid a
mechanical final `e -> é`, and retain contextually valid fused forms such as
`dama`, `danga`, `dafa`, `dañu`, `dinaa`, `dinga`, and `dina`.

## Prepare the 20-row pilot

From the repository root:

```powershell
python scripts/prepare_oolel_assisted_annotation.py --add 20 --generate
```

The first execution downloads the model files from Hugging Face. Generation
shows a `tqdm` progress bar and appends each completed row immediately, so an
interruption does not discard earlier predictions. Running the command again
with `--generate` resumes missing rows rather than regenerating successful ones.

To generate a non-destructive V2 prompt ablation over the same candidates:

```powershell
python scripts/prepare_oolel_assisted_annotation.py `
  --prompt-profile conservative_v2 `
  --local-files-only `
  --generate
python scripts/compare_oolel_prompts.py
```

This creates separate prediction and manifest files; it never overwrites V1.

### Pilot outcome of the V2 prompt ablation

On the same 16 kept pilot references, the longer conservative prompt did not
improve the model. Baseline V1 obtained CER `0.1022`, WER `0.2548`, and chrF
`78.32`; V2 obtained CER `0.1077`, WER `0.2596`, and chrF `77.33`. V2 was closer
on one row, tied on thirteen, and farther on two. It retained all sixteen
lowercase-to-uppercase changes, all fourteen additions of terminal punctuation,
and the `pour -> pur` behavior. On the longest sentence it also replaced the
expected French adjective with the unrelated word `bananas`.

The experiment therefore does not justify switching the annotation campaign
to V2. It suggests that the fine-tuned behavior dominates a long system prompt;
future prompt experiments should remain isolated and must be evaluated before
use. Deterministic highlighting or human guardrails are safer than silently
post-processing the reference.

The spacing rule must also distinguish ordinary boundaries from standard fused
Wolof predicative/temporal forms. Forms such as `dama`, `danga`, `dafa`,
`dañu`, `dinaa`, `dinga`, and `dina` are not spacing errors merely because a
historical analysis can decompose them into a marker and subject element.

Local files are written under:

```text
data/annotations/campaigns/oolel_assisted_v1/
  oolel_candidates.csv
  oolel_suggestions.csv
  oolel_manifest.json
  gold_annotations.csv
  token_corrections.csv
  annotation_events.csv
```

## Review manually

```powershell
python scripts/run_oolel_assisted_annotation.py
```

Open `http://127.0.0.1:5000`.

For every row:

1. compare the informal source with the prefilled Oolel proposal;
2. correct every remaining mistake in `Reviewed formal sentence`;
3. preserve valid French/English and named entities;
4. use `Keep` only if the result is a reliable formal reference;
5. use discard/uncertain when normalization would require inventing meaning;
6. press `Save & next`.

The source, frozen suggestion, final human sentence, status, annotation time,
and aligned token corrections are retained. Saving appends history rather than
silently overwriting an earlier review.

## Evaluate the pilot before continuing

After reviewing the 20 rows:

```powershell
python scripts/summarize_oolel_assisted_annotation.py
```

The report distinguishes exact Oolel acceptance, edited Oolel output, retained
source, and rejected/uncertain rows. It calculates CER, WER, chrF, and exact
match against the human reference for both Oolel and the untouched source. The
source comparison avoids rewarding a model that merely copies its input.

## Add the remaining comments

To append, for example, another 200 previously unannotated rows:

```powershell
python scripts/prepare_oolel_assisted_annotation.py --add 200 --generate
python scripts/run_oolel_assisted_annotation.py
```

Canonical annotations, previously reviewed campaign rows, and rows already in
the candidate cache are excluded. Existing predictions and reviews are not
overwritten.

## Methodological status

This is **model-assisted annotation**, not independent gold annotation. The
human reference may inherit model anchoring errors. For a defensible larger
dataset:

- manually inspect every sentence rather than accepting by appearance;
- blind-review a random subset without Oolel;
- compare assisted and blind error/acceptance rates;
- never use unreviewed Oolel output as an evaluation reference;
- keep this campaign separate from frozen benchmark splits until a new
  dataset/split version is explicitly created.
