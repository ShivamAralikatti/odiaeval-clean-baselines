# NLI Stage 1 results

Fresh server rerun completed on 17 December 2026 from repository commit `6f776d9a91b9973fa2c01403e466e636e8eb5ba6`.

## Result summary

| Item | Value |
|---|---:|
| Dataset | IndicXNLI Odia |
| Model | `ai4bharat/IndicBERTv2-MLM-only` |
| Train / validation / test | 392,702 / 2,490 / 5,010 |
| Validation accuracy / macro-F1 | 76.83% / 76.88% |
| Test accuracy | **76.99%** |
| Test macro-F1 | **77.02%** |

Premise and hypothesis are passed to the tokenizer as a sentence pair. The test split remains untouched during training and validation-based checkpoint selection.

## Files

- `stage1.json` — machine-readable settings, row counts, validation metrics, and held-out test metrics.

The JSON stores metric values on the `0–1` scale; this README displays them as percentages.
