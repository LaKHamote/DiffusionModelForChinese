# Architecture

## Scope

The PR introduces an explicitly domain-aware framework supporting `swwc`, `swpc`, and `swpc_swwc` through `DomainKind`. **Shared training mechanics do not imply identical grammars or identical token vocabularies.** This document describes responsibilities verified in the PR description and earlier documentation; names of new source modules require checking against the checkout.

## End-to-end pipeline

```text
Raw annotated structures (domain-specific)
        ↓ external-data adapters + dataset validation
Recursive expressions / tree representation
        ↓ domain-aware grammar rules and structural serialization
Token sequence + optional per-token depth annotation
        ↓ deterministic domain vocabulary (IDs, fingerprint)
Training batches of gold token IDs
        ↓ sampled diffusion time t; independent absorbing MASK corruption
Time-conditioned Transformer / absorbing score parametrization
        ↓ Score Entropy objective on corrupted active positions
Optimizer / checkpoint (domain, config, vocabulary, RNG)
        ↓
Evaluation (paired reconstruction; known-length generation)
        ↓
Domain-aware parser + supported/canonical validators
        ↓
Metrics, diagnostics, playground inference
```

The tokenizer/encoder operates on **previously annotated trees**, not raw Chinese input. The flat representation is designed to preserve explicit hierarchy through ordered operators and delimiters; serialization and parsing are independently validated.

## Responsibility boundaries

| Layer (legacy source layout) | Responsibility | Refactor expectation |
| --- | --- | --- |
| `src/adapters/` | Input normalization and compatibility | Domain-sensitive conversions; no silent remapping of legacy operators. |
| `src/data/` | Gold records, splits, loading, validation | Domain metadata and domain-specific dataset construction. |
| `src/encoding/` | Vocabulary, IDs, sequence encoding, candidate IDs, fingerprint | Domain-specific vocabulary, consistent symbol categories. |
| `src/swwc/` | Original SWWC grammar, parsing and serialization | Must no longer be assumed to own all domains. **Confirm current SWPC/joint grammar module locations.** |
| `src/diffusion/` | Masking schedule and reverse diffusion | Shared absorbing-state process. |
| `src/models/` | Transformer and time embedding | Domain-specific output vocabulary dimensions. |
| `src/training/` | Loss, optimization, checkpointing, history | `DomainKind`, compatible checkpoint/config enforcement. |
| `src/evaluation/` | Reconstruction, validity, composition diagnostics | Domain-aware parser and supported/canonical criteria. |
| `src/inference/` | `complete` and `generate` | Domain compatibility and structural feedback. |
| `scripts/` | CLI orchestration | Keep reusable implementation inside source modules. |

## Domain consistency and checkpoints

The PR reports checks that prevent mismatching checkpoint domain and experiment configuration. Preserve exact vocabulary-to-ID order and fingerprints: identical symbol strings do not imply identical IDs across domains. Legacy SWWC checkpoint compatibility is retained in the evaluator and inferencer.

Checkpoints mentioned in the PR: `last.pt` (final), `best_loss.pt` (lowest validation loss), `best_sv.pt` (periodic validity objective). **Selection of a checkpoint for paper results is a separate step:** compare candidate checkpoints on validation **SVR**, then evaluate the selected candidate on test.

## Representation vs model behavior

- **Encoding:** grammar determines which symbols exist and how recursive trees are serialized.
- **Model training:** the neural network learns token distributions; the grammar is not enforced by the decoding process.
- **Evaluation:** a domain parser judges validity after decoding.
- **Depth:** the data pipeline records per-token structural depths. Confirm whether a specific training configuration injects them as embeddings; storing depth is not equivalent to using depth as model input.
- **Known-length generation:** the active length is supplied externally, not inferred from the Chinese word.

See [Domains](DOMAINS.md), [Evaluation](EVALUATION.md), and [Reproducibility](REPRODUCIBILITY.md).
