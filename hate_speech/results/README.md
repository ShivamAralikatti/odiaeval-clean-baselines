# Hate-speech Stage 1 results

Fresh server rerun completed on 17 December 2026 from repository commit `6f776d9a91b9973fa2c01403e466e636e8eb5ba6`.

## Result summary

| Item | Value |
|---|---:|
| Source dataset | IndicAlign weak-labelled Odia corpus |
| Model | `ai4bharat/IndicBERTv2-MLM-only` |
| Classes | `HATE`, `NON_HATE` |
| Train / validation / test | 30,371 / 3,744 / 3,739 |
| Test accuracy | **90.32%** |
| Test macro-F1 | **90.32%** |
| HATE precision / recall / F1 | 90.45% / 89.96% / **90.21%** |

The dataset builder weak-labels the English-aligned prompt with a hate-speech teacher, transfers the high-confidence label to its Odia counterpart, deduplicates, balances the two classes, and keeps deduplication groups within one split.

This rerun produced 37,854 balanced rows, eight more than the earlier 37,846-row build because the external IndicAlign conversion and teacher revisions were not pinned in the submitted pipeline. The current run's exact counts are retained rather than replaced with the older numbers.

## Files

- `stage1.json` — machine-readable training configuration, best validation checkpoint, evaluation history, test metrics, and confusion matrix.
- `stage1_dataset_stats.json` — acquisition, filtering, weak-labelling, deduplication, balancing, and split counts.

The training-result JSON stores metric values on the `0–1` scale; this README displays them as percentages.
