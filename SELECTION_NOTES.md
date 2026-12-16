# Selection notes and limitations

## Selection rule

The chosen implementation must be rerunnable from public, pinned inputs; use a deterministic split or an official split; select checkpoints using validation only; preserve an untouched test set; emit standard metrics; and retain enough metadata to audit the run. A larger number did not win when it came from a different language, a sanity-check subset, a changed test set, or incomplete code.

## Task decisions

### Sentiment

The selected runner reproduces the Group 1 design with exact row-count guards, de-duplication before splitting, seeds 42 and 43, and mean-softmax ensembling. Its verified held-out result is 80.84%, below Group 1's reported 82.23%, but the difference is visible rather than hidden. It also supports the common 998-row IndicSentiment and private native-Odia test-only checks.

### NER

The selected Odia-supervised run achieved 45.54 entity-F1 on the official 994-row Naamapadam test after training on 196,793 Odia rows. An Assamese 47.83 sanity-check is not selected because it answers a different question. Entity-level F1, not token accuracy, is the headline metric.

### NLI

The selected run achieved 76.61% accuracy on the 5,010-row IndicXNLI Odia test. This is slightly below some student reports around 77.2%, but the code pins the model/dataset revisions and records the exact output metadata. The input representation remains a premise-hypothesis pair; concatenating an arbitrary single text without a recoverable boundary is not equivalent.

### Romanized LID

The selected fastText reproduction uses the official training archive checksum and the released FTR recipe. It is preferred to student packages that report stronger native-task results but omit a required training script or model artifact. The 70.45% result is the valid FTR reproduction target; the published 80.4% uses a larger legacy ensemble.

### Hate speech

The selected model is binary because the pinned teacher and benchmark define `HATE` versus `NON_HATE`. The three labels in the native annotation workflow (`hateful`, `offensive`, `neither`) were introduced to preserve a more useful human distinction. For this binary model, `offensive` and `neither` both map to `NON_HATE`; do not overwrite the original three-class labels.

The 90.94 macro-F1 weak-test score measures agreement on similarly weak-labelled, machine-translated data. The independent 179-row Odia safety test is harder and gives 60.21 macro-F1. Both are reported because quoting only the larger score would overstate generalization.

## Data policy

This repository intentionally excludes raw text pools, private native annotations, generated weak labels, and model weights. Those artifacts may have licensing, privacy, or size constraints. Each runner downloads its public inputs from the pinned source and writes local artifacts to ignored directories.
