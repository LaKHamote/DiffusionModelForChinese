# Transformer depth scaling study

## Comparison design

The PR describes three independent grammar domains and three architectural variants **per domain**. Layers increase from **8 to 16 to 32**, while model width, head count, feed-forward dimension and the remaining training hyperparameters are reported as preserved **within each domain**. Thus `2×` and `4×` designate depth multipliers, not guaranteed exact parameter multipliers.

| Domain | Layer counts studied | Confirmed 1× parameter count |
| --- | --- | ---: |
| SWWC | 8, 16, 32 | 35.71M |
| SWPC | 8, 16, 32 | 34.89M |
| Joint | 8, 16, 32 | 34.82M |

## Test SVR reported by the PR

| Domain | 8 layers | 16 layers | 32 layers |
| --- | ---: | ---: | ---: |
| SWWC | 95.0% | 92.0% | 94.0% |
| SWPC | 88.4% | 89.4% | 90.2% |
| Joint | 74.7% | 74.7% | 72.0% |

**Conclusion supported by this comparison:** layer-depth scaling alone did not improve canonical structural validity consistently. Avoid concluding that parameter scaling is generally useless without experiments controlling compute, optimization convergence, training seeds and data distribution.

## Checkpoint evaluation matrix

Nine training configurations × three candidate checkpoints (`last`, `best_loss`, `best_sv`) × two splits (`valid`, `test`) = **54 evaluation reports** according to the PR. The experiment selected the reported checkpoint using **validation SVR**, then reported corresponding test scores.

## Needed before final publication

- Actual total parameters (and trainable parameters, where relevant) for **all nine** architectures.
- Explicit config paths, checkpoint selection epochs and SHA/seed for each run.
- Confirmation that training budget and non-depth hyperparameters were unchanged within each domain.
- Per-run vocabulary, dataset, and evaluation seed equivalence.
- Confidence intervals or repeated seeds if making stronger scaling conclusions.
- Depth/length-conditioned performance and operator-level diagnostics; SVR alone does not characterize compositional generalization.
