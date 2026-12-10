# Future idea: confidence thresholding and iterative decoding for the TNT edit model

## Status

Not implemented. This is an inference-only idea; it needs no retraining and must
not change the frozen `m7_seq2seq/tnt_edit_gold_dev_v4` results.

## Observation

`TntEditTransformer.generate` in `src/modeling/tnt_edit_transformer.py` makes a
single pass and takes the argmax of the operation head and the character head.
There is no confidence cutoff and no second pass.

In the frozen benchmark the Gold-only model has the same test CER as the
unchanged-input baseline (0.2203) and about zero correction recall, while the
synthetic conditions show 96-100% overcorrection. Decoding is therefore a
plausible place to trade overcorrection against recall without touching the
trained weights.

## Proposed variants (evaluate in this order)

1. **Confidence thresholding.** Apply an edit only when the softmax probability
   of the predicted non-`KEEP` operation exceeds a threshold, or add a
   configurable bonus to the `KEEP` logit before the argmax (GECToR's keep bias
   / minimum-error-probability trick). This targets overcorrection directly.
2. **Iterative passes.** Feed the output back in for up to `n_passes` (suggest
   1-3), stopping early when the sentence no longer changes. Applying the
   threshold at every pass limits compounding false edits. Possible benefit:
   interacting edits (a spacing fix that enables a spelling fix, or an `EXPAND`
   that exposes a further error).

## Risks to check

- The model is trained on single-pass (informal, formal) pairs, so its own
  output is out-of-distribution input for later passes.
- Overcorrection is already very high; extra passes can make it worse unless
  the threshold is applied.
- A model that rarely edits (Gold-only) has little to refine, so gains may
  appear only for the synthetic conditions.

## Protocol

- Implement as an optional decoding mode, leaving the default behaviour and the
  frozen checkpoints unchanged.
- Tune `n_passes` and the threshold / keep bias on **Gold-dev only**, using an
  inner split of Gold-train if the dev set is too small to tune on.
- Apply identical decoding settings to every condition (Gold, M1, M2, M3, M4,
  M6) so the generator comparison stays fair.
- Report CER, WER, chrF, exact match, correction precision/recall/F1, and
  overcorrection, plus the selected settings and the number of sentences that
  changed per pass.
- Run the frozen 29-sentence test set once, after the settings are selected and
  recorded, and write results to a new named run directory.

## Success criterion

Lower overcorrection and unchanged-or-better CER on Gold-dev across conditions.
If the generator ranking changes only because of decoding, report that as
evidence that the ranking is sensitive to the evaluator.
