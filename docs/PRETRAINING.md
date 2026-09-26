# Pretraining

## Goal

The current baseline (see [Definitions](DEFINITIONS.md)) learns SWWC structural composition from a small gold corpus (~3,000 words).

Pretraining extends the same absorbing-diffusion / Score Entropy method to a much larger, general Chinese text corpus first, so the model starts from a real character-level language prior instead of random initialization.

The plan has two stages:

```text
Stage 1 (pretraining)         Stage 2 (structural fine-tuning)
raw Chinese text        -->   SWWC-BNF gold corpus
12.6B characters              ~3,000 words
character-level vocab         same vocab, same weights
```

Stage 2 (loading a pretraining checkpoint's weights and continuing training on the SWWC-BNF corpus with a fresh optimizer/schedule) is not built yet. This document covers Stage 1 only.

---

## Corpus

Source: Wikipedia (zh) + CC-100 (zh), built and analyzed in a sibling project (`../chinese_data`). Full analysis, every data-quality finding, and the exact cleaning steps taken are recorded in `../chinese_data/CORPUS_ANALYSIS_REPORT.md` — this document only summarizes what's relevant to running training.

```text
19,580,663 documents
12.64 billion characters (raw)
12.39 billion characters (cleaned)
```

Two data-quality issues were found and fixed in a cleaned derived copy (original left untouched):

* control-byte contamination (`\x04`-`\x08`, 1.61% of characters, concentrated in `cc100` rows, clustering next to punctuation);
* un-stripped MediaWiki region-conversion markup (`-{...}-`, 0.36% of characters, `wikipedia` rows only).

Cleaned corpus path: `chinese_pretraining_data/cleaned/corpus.parquet` (in the sibling project's data directory).

---

## Vocabulary

Character-level, frozen at an 8,467-character cutoff (99.99% coverage of the cleaned corpus), verified as a strict superset of every character the existing gold SWWC corpus uses as a leaf morpheme.

```text
data/vocab/pretrain_char_vocab.json
8,510 tokens
```

---

## Streaming dataset - isso aqui foi pitaco total do claude

`src/data/dataset.py::load_gold_dataset` assumes a small, fully in-memory dataset reshuffled every epoch — the right shape for ~3,000 gold examples, wrong for a corpus this size.

`src/data/text_corpus.py::StreamingCharCorpus` is the pretraining equivalent: a `torch.utils.data.IterableDataset` that streams the corpus row-group by row-group (RAM bounded regardless of file size), encodes character by character via the frozen vocabulary, and packs tokens across document boundaries (one `END` id per document) into fixed-length windows — the standard "packed sequences" approach, so every window is full and `attention_mask` is always all-`True`.

```python
from src.data.text_corpus import StreamingCharCorpus, collate_windows, load_frozen_vocabulary

vocab = load_frozen_vocabulary("data/vocab/pretrain_char_vocab.json")
dataset = StreamingCharCorpus(
    "path/to/cleaned/corpus.parquet",
    vocabulary=vocab,
    window_len=512,
    shuffle_buffer_size=10_000,
)
```

---

## Training loop

`src/training/trainer.py::fit()` assumes a small in-memory dataset and epoch-based bookkeeping — wrong here, since a single pass over the corpus is already ~24M windows. `src/training/pretrain_trainer.py::run_pretrain_training()` is the streaming equivalent: step-based, not epoch-based, reuses `train_step()` unchanged.

### Run

```text
uv run python -m scripts.pretrain path/to/corpus.parquet --run-dir path/to/run/dir
```
Defaults to the recommended config (§ Model configuration: `d_model=768, n_layers=12, n_heads=12, ff_dim=3072, max_len=512`) and `--vocab data/vocab/pretrain_char_vocab.json`. Verified end-to-end (tiny dims, CPU, real CLI invocation) — a run, then `--resume RUN_DIR/latest.pt` continuing from the correct step.

Common options:

* `--max-steps N` (omit to run until stopped — the corpus vastly exceeds any planned step budget);
* `--resume CHECKPOINT` (e.g. `RUN_DIR/latest.pt`);
* `--batch-size` (default 96 — sized as a starting estimate for a 24GB L4 at the recommended config with bf16 AMP on; not yet empirically benchmarked, see § Status), `--lr`, `--weight-decay`, `--max-grad-norm`;
* `--d-model`, `--n-heads`, `--n-layers`, `--ff-dim`, `--max-len`, `--dropout` (override the recommended config to try one of the other candidates in § Model configuration);
* `--log-every`, `--checkpoint-every`, `--shuffle-buffer-size`, `--num-workers`;
* `--amp` / `--no-amp` (default on — bf16 autocast, no grad scaler needed; supported on L4/A100, disable on older GPUs like T4 that lack fast bf16 tensor cores);
* `--device auto|cpu|cuda`.

`uv run python -m scripts.pretrain --help` for the full list.

### Library usage

```python
from src.training.pretrain_trainer import PretrainTrainerConfig, run_pretrain_training

final_step = run_pretrain_training(
    model=model,
    vocabulary=vocab,
    model_config=model_config,
    corpus_path="path/to/cleaned/corpus.parquet",
    optimizer=optimizer,
    time_sampler=time_sampler,
    forward_process=forward_process,
    loss_fn=loss_fn,
    config=PretrainTrainerConfig(batch_size=64, checkpoint_every=1000, log_every=100),
    checkpoint_dir="runs/pretrain/checkpoints",
    max_steps=None,  # None = run until stopped
    resume_from="runs/pretrain/checkpoints/latest.pt",  # omit for a fresh run
)
```
---

## Status

```text
done       corpus analysis, cleaning, frozen vocabulary
done       streaming dataset (StreamingCharCorpus)
done       training loop + checkpointing + resume
done       scripts/pretrain.py CLI entrypoint
done       bf16 AMP (autocast, no grad scaler needed) via --amp/--no-amp
pending    memory benchmark on the real 24GB GPU (L4) — confirm --batch-size 96 fits, tune up/down
not built  Stage 2 entrypoint (init model from a pretraining checkpoint, train on the SWWC-BNF corpus)
open       Traditional/Simplified Chinese handling (left mixed for now)
```
