# OIE ADRIANA
# OI DNV
# mais uma vez, oi

# SWWC-Diffusion

Discrete diffusion for learning and generating the structural composition of Chinese compounds represented with SWWC expressions.

The project uses an absorbing `MASK` diffusion process, a Transformer score model, Score Entropy training, and reverse discrete sampling.

## Current Baseline

```text
Parameters      33.62M
Vocabulary      1,513 tokens
Training data   2,400 examples
Validation        300 examples
Test              300 examples
Reverse steps      50
```

Current known-length generation result:

```text
Validation
SV-supported = 0.990
SV-canonical = 0.953

Test
SV-supported = 0.963
SV-canonical = 0.933
```

The baseline uses:

* no structural depth embedding;
* no structural regularization;
* no post-generation grammar repair.

## Quick Start

Install:

`uv sync`

Run tests:

`uv run pytest`

Check the protocol configuration:

`uv run python -m scripts.train configs/protocol.toml --dry-run`

Train:

`uv run python -m scripts.train configs/protocol.toml --run-dir runs/RUN_NAME`

Evaluate:

`uv run python -m scripts.evaluate PATH/TO/checkpoint.pt`

Inference:

`uv run python -m scripts.infer PATH/TO/checkpoint.pt generate --length 8`

See [Commands](docs/COMMANDS.md) for the complete command reference.

## Documentation

* [Definitions and Design Decisions](docs/DEFINITIONS.md) — representation, diffusion, `t`, `MASK`, model and training flow.
* [Data](docs/DATA.md) — dataset format, splits, vocabulary and structural coverage.
* [Pretraining](docs/PRETRAINING.md) — Chinese-text pretraining stage: corpus, streaming dataset, model config, training loop.
* [Evaluation](docs/EVALUATION.md) — reconstruction, generation and metric definitions.
* [Architecture](docs/ARCHITECTURE.md) — project modules and responsibility boundaries.
* [Reproducibility](docs/REPRODUCIBILITY.md) — seeds, checkpoints, resume and experiment state.
* [Limitations](docs/LIMITATIONS.md) — current experimental limitations and interpretation boundaries.
* [Results](docs/RESULTS.md) — recorded baseline experiments and observed metrics.
* [Roadmap](docs/ROADMAP.md) — planned experiments and ablations.
* [Commands](docs/COMMANDS.md) — quick command reference.

## Project Structure

```text
.
├── configs/
├── docs/
├── probes/
├── scripts/
├── src/
│   ├── adapters/
│   ├── data/
│   ├── diffusion/
│   ├── encoding/
│   ├── evaluation/
│   ├── inference/
│   ├── models/
│   ├── swwc/
│   ├── training/
│   └── tests/
├── pyproject.toml
└── uv.lock
```

## Research Status

This repository is research software under active development.

The current results primarily demonstrate that an absorbing discrete diffusion model can learn substantial SWWC structural regularity from the available corpus.

Current generation is **known-length generation**: the model receives the number of active sequence positions but no lexical or structural gold information.

For interpretation details and experimental caveats, see [Limitations](docs/LIMITATIONS.md).
# DiffusionModelForChinese
