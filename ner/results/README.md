# NER Stage 1 results

Fresh server rerun completed on 17 December 2026 from repository commit `6f776d9a91b9973fa2c01403e466e636e8eb5ba6`.

## Result summary

| Item | Value |
|---|---:|
| Dataset | Naamapadam Odia |
| Model | `ai4bharat/IndicBERTv2-MLM-only` |
| Train / validation / test | 196,793 / 993 / 994 |
| Test entity precision | 43.88% |
| Test entity recall | 37.62% |
| Test entity-F1 | **40.51** |

The headline score is entity-level F1 computed with SeqEval. Token accuracy is deliberately not reported as the main NER result because the large number of `O` tokens can make it misleading.

## Files

- `stage1.json` — machine-readable pinned dataset/model provenance, training settings, exact row counts, and held-out test metrics.

The JSON stores metric values on the `0–1` scale; this README displays them as percentages.
