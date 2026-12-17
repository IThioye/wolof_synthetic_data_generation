# Oolel batch annotation workflow

This workflow accelerates the extension of the human-reviewed Wolof
normalization corpus. Oolel remains an annotation assistant: its output is
never accepted as gold without the final human sentence review.

## Data flow

```text
unannotated YouTube comments
        ↓
frozen Oolel baseline-V1 predictions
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

## Start the prepared twenty-sentence batch

The interface loads up to twenty pending sentences in each batch. Launch the
interface from the repository root:

```powershell
python -m pip install -r requirements-oolel-annotation.txt
python scripts/download_external_data.py lexique4
python scripts/run_oolel_batch_annotation.py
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
python scripts/run_oolel_batch_annotation.py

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
