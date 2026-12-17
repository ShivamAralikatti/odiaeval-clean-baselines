# Romanized LID Stage 1 results

Fresh server rerun completed on 17 December 2026 from repository commit `6f776d9a91b9973fa2c01403e466e636e8eb5ba6`.

## Result summary

| Item | Value |
|---|---:|
| Dataset | AI4Bharat Bhasha-Abhijnaanam |
| Models | IndicLID-FTR and IndicLID-BERT ensemble |
| Train / validation / test | 44,649 / 5,581 / 5,591 |
| Odia train / validation / test | 409 / 51 / 52 |
| Selected FastText seed / LR | 7 / 0.5 |
| Validation-selected ensemble threshold | 0.7 |
| Fine-tuned ensemble accuracy | **96.24%** |
| Fine-tuned ensemble macro-F1 | **96.25%** |
| Fine-tuned ensemble Odia F1 | **95.15%** |

FastText seed and learning rate, plus the final ensemble threshold, are selected using validation only. The 5,591-row held-out benchmark test is evaluated once after selection.

## Files

- `stage1.json` — machine-readable released-model reproduction, fine-tuned component/ensemble results, exact split counts, and selected settings.

Unlike the other result JSON files, this file stores most headline metrics directly as percentages.
