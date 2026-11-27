# R033: Layerwise output-length forecasting — attempt not adopted

[中文](R033-layerwise-length-forecast-negative-result.zh.md)

Status: research implementation and NPU shadow evaluation completed; not adopted into
production scheduling. Negative/inconclusive optimization result, not a disproof of the
paper.

## Hypothesis and scope

Use the layerwise GCN method from *When Will the Tokens End? Graph-Based Forecasting for
LLMs Output Length* (ACL SRW 2025, https://aclanthology.org/2025.acl-srw.61/) to improve
remaining-length estimates, eventually informing drain/switch decisions. This is
distinct from the existing heuristic tail estimators in R004/R019.

The prototype collects hidden states during cached HF eager generation on NPU and
predicts remaining tokens. It does not directly predict wall-clock time. Predictions are
shadow-only: they do not change generation, termination, weight publication or
scheduling. It is not integrated into the formal vLLM/RL benchmark.

## Observations

MAE is in tokens, lower is better. Underprediction rates count token-step predictions,
not independent answers.

| Version               | Overall MAE | Short-answer MAE | Long-answer MAE | Long underprediction >128 tokens |
| --------------------- | ----------: | ---------------: | --------------: | -------------------------------: |
| Initial               |      129.84 |            26.60 |          329.02 |                           80.56% |
| First augmentation    |      128.55 |            27.10 |          328.77 |                           80.19% |
| Expanded long answers |      121.83 |            71.42 |          235.05 |                           55.31% |
| Balanced sampling     |      124.31 |            23.64 |          312.52 |                           72.22% |
| Weighted loss         |      126.37 |            23.71 |          316.50 |                           69.93% |

The unchanged original test set contains only 11 answers, including one answer longer
than 512 tokens. The second shadow test set contains 24 answers and no answer longer
than 512 tokens. On that second set, initial MAE was 30.96, expanded-long MAE 111.86,
balanced-sampling MAE 33.50 and weighted-loss MAE 32.59. Long-answer augmentation helped
the long tail but harmed short-answer accuracy; balancing reduced that damage without
establishing robust generalization. Sampling was selected using validation MAE. Frozen
held-out files were verified, but repeated development comparisons, a single model
version/seed and natural-completion selection limit the evidence.

Two matched NPU inference comparisons produced identical outputs: baseline/GCN elapsed
times were 84.364/91.756 seconds and 89.911/90.209 seconds (+8.76% and +0.33%). These
measure HF eager shadow overhead, not RL speed or a scheduler benefit.

## Decision and remaining evidence

Do not enable by default. There is no cross-workload coverage experiment demonstrating
net RL benefit attributable to this predictor. Earlier shared-allocation improvements
must not be credited to it. Retain this as a negative/inconclusive attempt: accuracy
tradeoffs and runtime overhead remain unresolved; absence of scheduler evaluation is not
evidence that integration necessarily fails.

As audited, the prototype directory is untracked in the isolated research worktree; the
formal repository is at 59c99126 and has no reference to this module. This documentation
entry does not integrate the implementation. Reconsideration would require a larger
independent long-answer test set, low-overhead vLLM integration, decision-level
evaluation and repeated end-to-end comparisons including regressions. No experiment
restart is authorized by this record.

## Evidence on host 118

- Research implementation:
  `/mnt/nvme2/areal-development/length-forecast-paper/benchmark/length_forecast/`.
- Diagnostic root: `/root/areal-diagnostics/`.
- `length-forecast-paper-20261111/trained/report.json`
- `length-forecast-longtrain-20261111/comparison.json`
- `length-forecast-longtrain-expanded-20261111/comparison.json`
- `length-forecast-balanced-20261111/comparison_sampling.json`
- `length-forecast-balanced-20261111/comparison_weighted.json`
- `length-forecast-balanced-20261111/selection.json`
- `length-forecast-paired-20261111/comparison.json`

Documentation audit: 2026-11-27. No new training or benchmark was run for this record.

## Archive after repository cleanup (2026-11-27)

The prototype is preserved on host 118 under
`/root/areal-diagnostics/repo-cleanup-20261127/length-forecast-paper/untracked.tar.gz`
and Git ref `refs/archive/cleanup-20261127/length-forecast-paper`. The historical
worktree has been cleaned; the earlier implementation path describes its location at
experiment time, not an active default implementation.
