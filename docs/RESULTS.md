# Results

## Selected 1× checkpoints: test

| Metric | SWWC | SWPC | SWPC–SWWC |
| --- | ---: | ---: | ---: |
| Parameters | 35.71M | 34.89M | 34.82M |
| Test records | 300 | 379 | 293 |
| SV-supported | 98.0% | 88.4% | 76.5% |
| SVR = SV-canonical | **95.0%** | **88.4%** | **74.7%** |
| SA at t=0.2 | 61.0% | 62.3% | 53.6% |
| SA at t=0.5 | 24.0% | 24.5% | 15.4% |
| SA at t=0.8 | 8.3% | 6.6% | 2.0% |

Reported selected checkpoints:

| Domain | Checkpoint | Epoch |
| --- | --- | ---: |
| SWWC | `protocol-v22-001/last.pt` | 100 |
| SWPC | `swpc-protocol/last.pt` | 100 |
| Joint | `swpc-swwc-protocol-001/best_loss.pt` | 99 |

Candidate selection is reported as based on validation SVR, with no test metric used for selection. SV-supported counts all grammar-supported expressions; SVR restricts to the canonical subset. These refer to **known-length** generation with 50 reverse steps.

## Scaling: increasing number of Transformer layers

| Domain | 8 layers (1×) | 16 layers (2× depth) | 32 layers (4× depth) |
| --- | ---: | ---: | ---: |
| SWWC test SVR | 95.0% | 92.0% | 94.0% |
| SWPC test SVR | 88.4% | 89.4% | 90.2% |
| Joint test SVR | 74.7% | 74.7% | 72.0% |

Scaling **depth** did not yield consistent SVR gains. The numbers 1×/2×/4× describe *layer multipliers*; exact 16/32-layer parameter counts are not included in the supplied PR text. No cross-run statistical test/multi-seed confidence bounds are available here.

## Joint-domain hierarchical distributions

The paper reports (test):

| Property | Gold references | Structurally valid generations |
| --- | ---: | ---: |
| Operator depth ≥3 | 20.8% | 10.3% |
| Contains operators from both levels | 56.0% | 45.1% |

This is a **distributional** comparison (gold: all examples; generated: valid only). It is not a controlled measure of generation accuracy as a function of reference depth. No valid generated expression reached operator depth 4 in the selected joint evaluation.

## Qualitative playground diagnostics

- Partially masked sequences may recover delimiters confidently while predicting the wrong lexical content or operator.
- A joint `MSEQ` mask was completed as `LR` in a reported example; the output remained canonical while failing exact matching. In that local comparison `LR` received 76.40% vs `MSEQ` 4.21%. This is **one diagnostic example**, not a measured global confusion rate.
- `complete` operates on user-specified masks; `generate` starts from all-MASK at a known length. The PR reports 15 manual completion demonstrations, 55 additional generation samples and 11 recorded trajectories.

## What these scores establish

The experiments support learning of some grammar-level regularities and distinguish them from exact constituent recovery. They **do not** establish word-conditioned structural inference, semantic correctness, unseen-rule generalization or transfer of learned small-model weights to a pretrained LLM. Comparing across different grammars also requires attention to differing data and validator definitions.
