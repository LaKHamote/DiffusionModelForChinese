# Commands

Examples use the original repository's documented Python module entry points. After the domain refactor, **check the exact `--help` output** of your commit before copying domain-specific options. In particular, domain identifiers may be inferred from TOML/checkpoint metadata rather than passed as flags.

## Environment and tests

```bash
uv sync
uv run pytest
uv run python -m scripts.train --help
uv run python -m scripts.evaluate --help
uv run python -m scripts.infer --help
```

The old docs used `uv run -m scripts.train`, which is not the standard `uv run` module syntax. Use `uv run python -m ...`.

## Training and inspection

```bash
uv run python -m scripts.train configs/protocol.toml --dry-run
uv run python -m scripts.train configs/protocol.toml --run-dir runs/EXPERIMENT
# Resume syntax shown in the original docs; verify accepted placement:
uv run python -m scripts.train configs/protocol.toml --run-dir runs/EXPERIMENT --resume runs/EXPERIMENT/last.pt
```

`configs/protocol.toml` is a **legacy SWWC example**, not a verified path to all three domain configs. The PR describes 8-, 16-, and 32-layer configs per domain; their exact paths were not part of the snapshot.

## Evaluation

```bash
uv run python -m scripts.evaluate PATH/TO/last.pt --split valid
uv run python -m scripts.evaluate PATH/TO/best_loss.pt --split test
uv run python -m scripts.evaluate PATH/TO/best_sv.pt --split valid
```

Original documented options include `--show-examples N`, `--generation-steps N`, `--batch-size N`. The PR additionally describes an automated evaluation pipeline (9 runs × 3 candidate checkpoints × 2 splits = 54 reports). The wrapper script name/flags were not supplied: add them only after inspecting the repo.

## Playground: complete

```bash
uv run python -m scripts.infer \
  saved_runs/protocol-v22-001/last.pt \
  complete 'LEX MASK MH / < 否 , 则 > MASK END' \
  --t auto --top-k 5
```

Available behavior described by PR: manually masked input, automatic or explicit time, argmax/sampling strategies, candidate probabilities, supported/canonical validation. The `saved_runs/...` name is an example from the PR; ensure the checkpoint exists locally.

## Playground: generate

```bash
uv run python -m scripts.infer \
  saved_runs/protocol-v22-001/last.pt \
  generate --length 8 --samples 5 --steps 50 --seed 42 --trace --trace-every 10
```

Length is the number of active token positions; the system does not receive a lexical target. Traces are for inspection, **not** estimates of per-length SVR from five samples. Verify whether displayed mask counts are per sample or aggregated across batch.

## Guardrails

- Load a checkpoint only with its corresponding domain and vocabulary.
- Use the same evaluation protocol and seed for scaling comparisons.
- Do not choose checkpoints by looking at test SVR.
- Record Git SHA, exact config, checkpoint, dataset/split, evaluator options, and generation seed with every report.
