# Oolel batch annotation workflow

The default source is now [the expanded annotation pool](annotation_source_pool.md):
225,512 rows across 193 videos, shipped at `data/filtered_data.csv`. The old
5,498-row classified subset is preserved as the file prefix. Appended rows
require human language/usability review; no new LLM language filter is required.

This workflow accelerates the extension of the human-reviewed Wolof
normalization corpus. Oolel remains an annotation assistant: its output is
never accepted as gold without the final human sentence review.

## Data flow

For new batch reviews, the default campaign is `f5_monoise_review_v1`.
Use the F5 environment (PEFT, CUDA BF16, pinned local base and adapter)
with the dependencies and local data from the expanded MoNoise notebook.
Prepare 20 fresh comments, then launch Flask:

```powershell
python scripts/prepare_oolel_assisted_annotation.py --add 20 --generate --local-files-only
python scripts/run_oolel_batch_annotation.py
```

After an interruption use **only** `--generate --local-files-only` to finish
pending rows without queuing another batch. F5 uses its evaluated native
prompt and 512-token generation limit. Truncated, malformed or otherwise
flagged generations are logged as errors and are not offered as corrections.
Full expanded MoNoise runs on the original comment, **not** on F5 output.
On the first batch its CPU ranker is rebuilt from the benchmark recipe,
checked against all 60 archived predictions, and cached locally. Later
batches reuse that model. Both raw caches persist successful rows as they
finish; only matched successes with verified input hashes are shown. Stop
and restart Flask after generating more rows. Generation and review should
not run concurrently in different checkouts.

The F5 draft is editable. Underlined replacements have a different aligned
MoNoise suggestion; select the word to see the deduplicated options. An
unmarked word is **not** necessarily correct or an agreement: token boundaries
may not line up. Inspect the full MoNoise sentence, fix any word or spacing
in the final text, or discard the row as before. No extra per-token label is
required. The final human sentence is authoritative, regardless of earlier
candidate clicks. Raw proposals, displayed (lowercase, punctuation-cleaned)
versions, memory and human reviews stay separate from the previous campaigns.
The selection excludes prior queues/reviews and frozen Gold-dev/test videos.

After saving a batch, export the latest kept reviews:

```powershell
python scripts/prepare_oolel_assisted_annotation.py --export-gate
```

In `data/annotations/campaigns/f5_monoise_review_v1/`,
`gate_reviewed_sentences.csv` joins original input, both raw and displayed
predictions, model revisions, recorded wizard choices and final human text.
`gate_disagreements.csv` labels stable single-word disagreements between the
**raw** predictions as KEEP, F5, MONO, NONE or UNSCORABLE from the human
reference, including cases you did not click. Ambiguous model alignments and
spacing changes stay in the sentence file rather than becoming forced word
labels. Export again after revisions; the derived tables are replaced, not
appended. Do not mix these assisted references into the frozen evaluation set.

To reopen the F5-only campaign, pass `--campaign oolel_f5_step192`. To
reopen the native-model campaign pass `--campaign oolel_assisted_v1`.

The prepared portable batch and Git sync instructions below describe the
**historical native-model campaign**. On this version of the repository,
pass `--campaign oolel_assisted_v1` to reopen or extend that campaign.

```text
unannotated YouTube comments
        ↓
frozen Oolel predictions (F5 for new reviews)
        ↓
derived lowercase, punctuation-cleaned cache
        ↓
20-sentence selection of incorrect Oolel replacements
        ↓
candidate lookup from the aligned original input
        ↓
complete-sentence human review
        ↓
append-only gold annotations + separate correction memory
```

The raw `oolel_suggestions.csv` file is retained unchanged. The derived
`oolel_suggestions_cleaned.csv` cache lowercases the prediction and removes
Unicode punctuation. Internal apostrophes and hyphens are retained when they
join alphanumeric characters. This cleanup is deterministic and reproducible.

## Choosing the comments: balanced across videos

`--add N` fills each batch so that videos are represented as equally as possible,
for any batch size (20, 60, 100, 200...):

1. The pool is every classified informal comment that is not yet reviewed or queued
   in any campaign, not text-duplicate, and (for the paired campaign) not from a
   frozen Gold-dev/test video.
2. Every slot goes to the video with the **fewest rows so far**: rows already
   reviewed or queued in `gold_*.csv`, the campaigns' `oolel_candidates.csv` and the
   splits, plus rows already taken in this batch. Videos with no annotations yet fill
   first, so the cumulative dataset stays balanced from one batch to the next. This
   replaces a fixed "minimum per video": any video with fewer rows than the others is
   served first, and a video can only pull ahead once the others are exhausted.
3. Inside a video, comments are taken in a seeded pseudo-random order, not
   the first N of the video (`--selection-seed`, default 2026). The same seed and
   history always give the same batch.
4. `--per-video-cap K` limits one video to K rows per batch if you want a hard limit
   (for example `--add 100 --per-video-cap 5` guarantees at least 20 videos).

Check what the pool looks like before preparing a batch:

```powershell
python scripts/prepare_oolel_assisted_annotation.py --pool-report
python scripts/prepare_oolel_assisted_annotation.py --add 100 --generate --local-files-only
```

`--pool-report` lists, per video, how many comments are still eligible and how many
rows are already used, and warns when fewer than 10 videos remain. After `--add` the
script prints how many rows each video received in the batch. **Balancing only helps
if the pool has many videos.** The earlier campaigns drew from only 5 videos in total,
so if the report shows a handful of videos, the limit is the classified pool, not the
selection: run `src/pipelines/classify_wolof.py` (the resumable Ollama classifier, which
works through comments in a video-diverse order) on more of the scraped comments before
adding more rows.

## Start the prepared twenty-sentence batch

The interface loads up to twenty pending sentences in each batch. Launch the
interface from the repository root:

```powershell
python -m pip install -r requirements-oolel-annotation.txt
python scripts/download_external_data.py lexique4
python scripts/run_oolel_batch_annotation.py --campaign oolel_assisted_v1
```

Then open <http://127.0.0.1:5002>.

The annotation branch tracks the prepared candidate CSV, prediction caches,
annotation history, correction memory, and both Wolof lookup tables. The pinned
Lexique4 download above restores the same French wordlist used on the original
machine; it is not redistributed in the repository. You don't need the larger
YouTube comment pool or the Oolel model to review prepared rows.

### Sync review progress between computers

Clone or check out `experiment/oolel-batch-annotation-v2` on both computers.
Review from one checkout at a time. Stop Flask before pulling or switching
computers so that the app reloads the updated history and correction memory.

```powershell
# Before reviewing on a computer
git pull --ff-only
python scripts/run_oolel_batch_annotation.py --campaign oolel_assisted_v1

# After saving reviews and stopping Flask
$campaign = 'data/annotations/campaigns/oolel_assisted_v1'
git add -- "$campaign/gold_annotations.csv" "$campaign/token_corrections.csv" "$campaign/oolel_token_correction_memory.csv"
git commit -m "Save Oolel batch annotation progress"
git push
```

Only stage these review files unless you intentionally want to publish newly
prepared candidates. The local timing/event log is not part of the shared
campaign. If fast-forward pull reports a divergence, stop rather than merging
the append-only CSVs automatically: two reviews may update the same source ID.

The interface has three mandatory stages:

1. Review up to twenty cleaned **Oolel outputs** and click every incorrect Oolel
   replacement. Select a discard or uncertain status for unusable sentences.
2. For each selected replacement, inspect the aligned original input span.
   Lookup and memory candidates are generated from that input span, not from
   Oolel's potentially wrong word. Confirm a candidate or type the correction.
   Corrections may contain spaces; explicit deletion is also available.
3. Review the reconstructed complete sentence. This last text area is the
   actual human reference and is where spacing, fusion, segmentation, entity,
   and contextual corrections must be finalized.

Standard fused Wolof forms such as `dama`, `danga`, `dafa`, `dinaa`, `dinga`,
and `dina` must be judged in context. The interface does not apply a general
`da/di + pronoun` merge rule.

## Correction memory

Confirmed input-token-to-human-correction pairs are appended to:

```text
data/annotations/campaigns/oolel_assisted_v1/
  oolel_token_correction_memory.csv
```

This memory is deliberately distinct from both the raw Oolel cache and the
canonical source-comment token corrections. A unique earlier correction is
preselected the next time the same cleaned input token occurs, but remains visible in the token
wizard. If several targets have been observed for the same token, no target is
preselected; all observed alternatives and their counts are displayed.

The complete human-reviewed sentence remains authoritative. The saved memory
target is reconstructed from that final sentence rather than blindly trusting
the earlier candidate click.

### Oolel spacing errors

Oolel is aligned monotonically to the cleaned input words. A `1 → 2` split is
represented as one selectable Oolel replacement unit. For example, if the input
contains `dinama` and Oolel produces `dina ma`, the first stage displays
`dina ma` as a single button. In the correction stage it shows `dinama` as the
aligned input used to retrieve candidates. A `2 → 1` merge is likewise kept as
one replacement unit aligned to the two source words. Insertions and deletions
remain explicitly visible. Because these alignments can still be ambiguous,
the complete-sentence review remains mandatory.

## Continue after validating the pilot

Adding new comments (as opposed to reviewing already prepared ones) requires
your original local comment pool. Generating new suggestions also requires
the Oolel model and its inference dependencies.

Batch selection skips comments already reviewed or queued, even under a
different source ID or video. Every review status counts, including
`discard_uninteresting`. Comparison ignores case, outer punctuation,
invisible formatting characters and repeated whitespace, but preserves
meaningful Wolof diacritics and token boundaries. Earlier campaign files
are not rewritten.

When adding candidates from a sync checkout, point `PFE_DATA_DIR` at the
original project's `data` folder before running the preparation command.
The new candidate and review files stay in the sync checkout. If other
annotation histories are stored elsewhere, add `--history-root PATH`
for each additional `data/annotations` folder.

Add manageable batches rather than generating all remaining comments at once:

```powershell
python scripts/prepare_oolel_assisted_annotation.py --add 100 --generate --local-files-only
python scripts/run_oolel_batch_annotation.py
```

Generation is incremental and writes each successful prediction immediately.
Rerunning the preparation command resumes missing predictions. The cleaned
cache is rebuilt from the raw cache after generation; reviewed rows and earlier
predictions are not overwritten.

To rebuild only the derived cache:

```powershell
python scripts/prepare_oolel_assisted_annotation.py --refresh-cleaned-cache
```

## Manual work that remains essential

- decide whether each sentence is usable as paired normalization data;
- select every incorrect Oolel replacement, including false name/French
  corrections and spacing changes;
- verify that the input span shown in the correction stage is the right source
  for candidate lookup;
- validate the right correction in its sentence context;
- verify the complete final sentence, especially spacing and fused forms;
- periodically inspect repeated preselected corrections for context drift;
- perform a final quality audit before merging this campaign into a new frozen
  gold dataset version.

The original twenty-row assisted pilot and historical benchmark splits remain
unchanged. This workflow appends review history and does not silently rewrite
them.

## Pre-annotating with a LoRA trained on the reviewed pool

The `oolel_lora_*` campaigns use Oolel-Corrector with a LoRA adapter trained on every human-reviewed
pair (gold-only recipe of `docs/oolel_lora_finetuning.md`, no synthetic stage). They show one editable
draft, like the native Oolel campaign: no F5 and no MoNoise. Leave-one-video-out CER on unseen
videos was about 0.085, against 0.130 for the best MoNoise setup.

```powershell
python scripts/train_oolel_lora_pool.py --name pool_v1 --local-files-only
python scripts/prepare_oolel_assisted_annotation.py --campaign oolel_lora_pool_v1 --pool-report
python scripts/prepare_oolel_assisted_annotation.py --campaign oolel_lora_pool_v1 --add 60 --generate --lora-adapter checkpoints/annotation_lora/pool_v1 --local-files-only
python scripts/run_oolel_batch_annotation.py --campaign oolel_lora_pool_v1
```

The adapter manifest
pins the pool hash, base revision and adapter checksums; the checksum is stored with every cached
suggestion, so a campaign refuses suggestions from a different adapter. After annotating a batch the
pool has grown: train a new adapter under a new `--name` and open a new campaign
(`oolel_lora_pool_v2`). Rows already reviewed in any campaign are excluded automatically, and Gold
dev/test videos are never offered.

Keep the review rule unchanged: check every token yourself, keep a draft word only if it is correct.
The share of drafts you accept unchanged is a useful drift signal; expect it to be near the
leave-one-video-out exact-match rate (about 20% of sentences) and compare it between campaigns.
