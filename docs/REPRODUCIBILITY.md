# Reproducibility

## Snapshot provenance

Documentation supplied for review at Git commit **`285b91f`** (merge of PR #3). The current artifact is a proposed docs refresh only. A result is reproducible when the **exact code version, dataset, config, vocabulary mapping, checkpoint, sampler and seed** are known.

## Required metadata

| Category | Record |
| --- | --- |
| Code | Git commit, `pyproject.toml`, `uv.lock`, Python/PyTorch/CUDA versions, GPU model. |
| Data | Domain (`swwc`, `swpc`, `swpc_swwc`), dataset version, train/valid/test paths, split sizes and hashes where available. |
| Encoding | Grammar version, vocabulary size, deterministic ordering, vocabulary fingerprint, serialization/parser version. |
| Model | Full TOML, actual parameter count, layer count, width, attention heads, max length, optimizer/schedule. |
| Train | Training seed, data shuffle seed, diffusion noise seed, history, optimizer/scheduler state. |
| Evaluation | Split, evaluation seed, checkpoint selection rule, corruption `t`, reverse steps, known-length source, count/denominator. |
| Inference | Explicit input/length, reverse steps, seed, sampling strategy, trace options. |

## Checkpoint categories

- `last.pt`: final training state.
- `best_loss.pt`: lowest validation score entropy.
- `best_sv.pt`: best periodic structural validity under the run's monitored definition; **confirm whether this uses supported or canonical validity**.

For the results summarized in the PR, **select among the available candidates using validation SVR**, then report held-out test results. Do not use test performance to select a checkpoint. Retain checkpoint epochs with results.

## Domain safety

Do not load a SWWC model with an SWPC/joint config or vice versa. Validate domain key, grammar version, maximum length, vocabulary fingerprint and token-ID mapping. The PR reports domain consistency checking and compatibility support for legacy SWWC checkpoints.

## Training and generation seeds

Use fixed seeds in comparisons wherever possible. Track global, shuffle, time/noise, evaluation and generation RNG states separately when the implementation supports them. Exact bit-level GPU determinism can depend on CUDA kernels even if seeds match.

## Report organization

The PR describes nine model configurations (3 domains × 3 depth settings), three candidate checkpoints for each and two splits, producing 54 TXT evaluations. Preserve the exact TXT result files, plus the config and selected checkpoint for each model. Do not confuse qualitative playground samples with the full test evaluation.

## Minimal reproduction sketch

```bash
uv sync
uv run pytest
uv run python -m scripts.train ACTUAL_DOMAIN_CONFIG.toml --dry-run
uv run python -m scripts.evaluate PATH/TO/checkpoint.pt --split valid
uv run python -m scripts.evaluate PATH/TO/checkpoint.pt --split test
uv run python -m scripts.infer PATH/TO/checkpoint.pt generate --length 8 --steps 50 --seed 42
```

Replace placeholders with **verified** paths and flags. Run `--help` after code checkout to confirm the CLI signature. Do not report claimed deterministic resume without a restart equivalence test.
