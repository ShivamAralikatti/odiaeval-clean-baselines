# Sentiment Stage 1 results

Fresh server rerun completed on 17 December 2026 from repository commit `6f776d9a91b9973fa2c01403e466e636e8eb5ba6`.

## Result summary

| Item | Value |
|---|---:|
| Dataset | IndiSentiment140, filtered to Odia-script rows |
| Model | `ai4bharat/IndicBERTv2-MLM-only` |
| Train / validation / test | 1,216,925 / 152,116 / 152,116 |
| Exact duplicates removed before splitting | 66,180 |
| Training seeds | 42 and 43 |
| Ensemble accuracy | **80.83%** |
| Ensemble macro-F1 | **80.83%** |

Both models used the same seed-42 stratified split. The reported ensemble averages their softmax probabilities on the unchanged held-out test set.

## Files

- `stage1.json` — machine-readable configuration, row counts, per-seed accuracy, ensemble metrics, and confusion matrix.
- `stage1.txt` — human-readable training summary, classification report, and selected errors.

The JSON stores metric values on the `0–1` scale; this README displays them as percentages.
