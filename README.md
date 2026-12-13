# Grammar-Guided Structural Diffusion — SWWC, SWPC, and Joint SWPC–SWWC

Research code for **grammar-aware structural tokenization and absorbing-state discrete diffusion** over Chinese compound-word and character structure.

## Supported domains

| Domain key | Structural level | Representation |
| --- | --- | --- |
| `swwc` | Word | Morphological and grammatical composition (SWWC-BNF). |
| `swpc` | Character | Internal graphical composition (SWPC-BNF). |
| `swpc_swwc` | Joint | SWWC expressions with SWPC character subtrees nested at constituents; also supports permitted single-domain expressions. |

The implementation described by the PR uses an explicit `DomainKind` and a common data/encoding/training/evaluation/inference pipeline, with domain-specific grammars, vocabularies and validation. The joint representation is **not merely the concatenation of two unrelated strings**. See [Domains and joint encoding](docs/DOMAINS.md).

## How the experiment works

```text
Annotated grammar tree
  -> domain-aware serialization (operators, markers, delimiters, leaves, depth)
  -> deterministic domain vocabulary / token IDs
  -> absorbing MASK corruption
  -> time-conditioned Transformer + absorbing Score Entropy
  -> reverse discrete sampling
  -> domain-specific parsing and structural evaluation
```

This model does **not** infer grammar annotations directly from raw Chinese text. Known-length free generation receives only the active output length, **not** a specific word or character. Therefore SVR measures formal validity, not lexical correctness or semantic plausibility.

## Current reported experiments

| Domain | 1× parameter count | 1× test SVR (canonical) | Test SA at t=0.5 |
| --- | ---: | ---: | ---: |
| SWWC | 35.71M | 95.0% | 24.0% |
| SWPC | 34.89M | 88.4% | 24.5% |
| SWPC–SWWC | 34.82M | 74.7% | 15.4% |

The PR also reports model-depth runs at 8, 16 and 32 Transformer layers. **These are depth multipliers, not verified exact 1×/2×/4× parameter totals.** Scaling did not consistently increase SVR. See [Results](docs/RESULTS.md) and [Scaling protocol](docs/SCALING.md).

The old **33.62M, 10-layer SWWC-only baseline** is retained as a historical experiment in [Historical SWWC baseline](docs/HISTORY_SWWC_BASELINE.md). Do not confuse its checkpoint or numbers with the newer 1× run.

## Quick start

```bash
uv sync
uv run pytest
uv run python -m scripts.train configs/protocol.toml --dry-run
uv run python -m scripts.train configs/protocol.toml --run-dir runs/EXPERIMENT
uv run python -m scripts.evaluate PATH/TO/checkpoint.pt
uv run python -m scripts.infer PATH/TO/checkpoint.pt generate --length 8
```

`configs/protocol.toml` above is the legacy SWWC entry point from the original snapshot. For SWPC and joint, use the corresponding **actual** per-domain TOML configs in the repository; their exact filenames were not included in the snapshot. Check CLI capabilities with `--help` before running. See [Commands](docs/COMMANDS.md).

## Documentation map

- [Architecture](docs/ARCHITECTURE.md): boundaries and domain-aware pipeline.
- [Domains](docs/DOMAINS.md): `DomainKind`, SWPC/SWWC/joint, `MSEQ`.
- [Data](docs/DATA.md): records, datasets, vocabularies, and splits.
- [Definitions](docs/DEFINITIONS.md): key terms and modeling assumptions.
- [Evaluation](docs/EVALUATION.md): SA, SG, SV-supported, SVR/SV-canonical.
- [Commands](docs/COMMANDS.md): training/evaluation/playground commands.
- [Results](docs/RESULTS.md): three domains and scaling outcomes.
- [Scaling](docs/SCALING.md): 8/16/32-layer comparison.
- [Reproducibility](docs/REPRODUCIBILITY.md): checkpoints, seeds, configs.
- [Limitations](docs/LIMITATIONS.md): what the reported scores do and do not establish.
- [Objective](docs/OBJECTIVE.md): research aims and coverage.
- [Experiment notes](docs/EXPERIMENT_NOTES.md): design choices and audit notes.
- [Historical SWWC baseline](docs/HISTORY_SWWC_BASELINE.md): archived original results.
- [Documentation migration notes](docs/DOC_UPDATE_NOTES.md): open verification items.
