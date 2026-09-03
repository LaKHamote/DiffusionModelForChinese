# Reproducibility

## Goal

Experiments should be reproducible from:

```text
config
checkpoint
dataset
code version
seed
```

The project therefore stores experiment state explicitly instead of relying only on command history.

---

## Seeds

Randomness is controlled through explicit seeds.

Main sources of randomness:

```text
global seed
training shuffle seed
training diffusion noise seed
evaluation seed
generation seed
```

These should remain fixed when comparing model variants.

---

## Training randomness

During training, randomness affects:

* batch ordering;
* sampled diffusion time `t`;
* token masking;
* stochastic optimization;
* GPU operations.

The training noise generator has its own seed.

This makes diffusion corruption reproducible independently from other random operations.

---

## Validation

Validation uses fixed evaluation seeds.

For a fixed:

```text
checkpoint
dataset
evaluation seed
```

the same masking pattern is reused.

This allows validation metrics from different epochs to be compared fairly.

---

## Generation

Generation is stochastic.

A generation result is determined by:

```text
checkpoint
length
reverse steps
seed
```

Example:

```text
checkpoint = best_sv.pt
length     = 8
steps      = 50
seed       = 42
```

Using the same values should reproduce the same sampled sequence.

---

## Configuration

Each run is defined by a TOML configuration.

Example:

```text
configs/protocol.toml
```

Configuration includes:

* dataset paths;
* model architecture;
* training parameters;
* optimizer settings;
* diffusion settings;
* checkpoint evaluation settings;
* seeds;
* device configuration.

A copy of the configuration is stored inside the run directory.

---

## Run directory

Typical run:

```text
runs/RUN_NAME/
├── config.toml
├── history.json
├── structural_history.json
├── last.pt
├── best_loss.pt
└── best_sv.pt
```

The run directory should not be reused for unrelated experiments.

---

## Training history

`history.json` records training and validation loss by epoch.

It also records:

```text
best epoch
best validation loss
```

This allows the training trajectory to be inspected without loading every checkpoint.

---

## Structural history

`structural_history.json` stores periodic generation evaluation on validation.

Example:

```json
{
  "epoch": 20,
  "sample_count": 300,
  "valid_count": 250,
  "valid_sv": 0.8333333333,
  "clipped_reveal_probabilities": 0
}
```

Structural evaluation uses the same validation set and deterministic seed across checkpoints.

---

## Checkpoints

A checkpoint stores enough state to continue training.

It includes:

* model parameters;
* optimizer state;
* learning-rate scheduler state;
* training history;
* model configuration;
* trainer configuration;
* evaluation configuration;
* diffusion epsilon;
* vocabulary information;
* random-generator state.

---

## Resume

Training can resume from `last.pt`.

Resume restores:

* model state;
* optimizer state;
* scheduler state;
* Python RNG;
* PyTorch RNG;
* CUDA RNG when available;
* diffusion noise generator state.

The next epoch continues from the stored training history.

---

## Vocabulary fingerprint

The vocabulary has a deterministic fingerprint.

The fingerprint depends on:

* vocabulary version;
* operators;
* morphemes;
* token ordering.

This prevents accidentally loading a checkpoint with a different token-to-ID mapping.

A vocabulary mismatch is treated as an error.

---

## Deterministic vocabulary

Vocabulary construction is deterministic.

Given the same corpus and vocabulary rules, token IDs should remain stable.

This is essential because checkpoint output dimensions and token meanings depend directly on vocabulary ordering.

---

## Checkpoint selection

Different checkpoints represent different objectives.

### `last.pt`

Latest training state.

### `best_loss.pt`

Lowest validation Score Entropy loss.

### `best_sv.pt`

Highest validation known-length structural validity.

Test metrics are not used for checkpoint selection.

---

## Comparing experiments

When comparing two model variants, keep constant whenever possible:

```text
dataset split
vocabulary
training seed
evaluation seed
batch size
number of epochs
reverse steps
generation seed
checkpoint-selection rule
```

Only the experimental variable being studied should change.

---

## Evaluation reproducibility

Reconstruction should record:

```text
checkpoint
split
t
evaluation seed
```

Generation should record:

```text
checkpoint
split
length source
steps
seed
```

Reported results should identify the exact checkpoint used.

---

## Code version

For final experiments, record the Git commit.

Example:

```text
git commit
abc123...
```

This allows the exact implementation used for a result to be recovered later.

---

## Environment

For reproducibility, preserve:

```text
pyproject.toml
uv.lock
```

Install dependencies with:

```text
uv sync
```

`uv.lock` should be committed to the repository.

---

## GPU environment

GPU results can depend on:

* PyTorch version;
* CUDA version;
* GPU architecture;
* deterministic kernel availability.

For important final experiments, record basic environment information such as:

```text
Python version
PyTorch version
CUDA version
GPU model
```

---

## Data integrity

The processed dataset should remain unchanged between comparable experiments.

Important properties include:

```text
train size = 2400
valid size = 300
test size  = 300
morphemes  = 1470
```

If the dataset changes, it should be treated as a new experiment condition.

---

## No silent behavior changes

Reproducibility depends on avoiding hidden transformations.

The current design therefore avoids:

* silent sequence truncation;
* automatic grammar repair;
* implicit vocabulary remapping;
* test-based checkpoint selection.

Unexpected data or configuration mismatches should fail explicitly.

---

## Recommended experiment record

For each important run, record at least:

```text
run name
Git commit
config file
dataset version
checkpoint
epoch
model parameters
training seed
evaluation seed
generation seed
reverse steps
validation metrics
test metrics
```

---

## Minimum reproducible result

A result should ideally be reproducible from:

```text
Git commit
+
uv.lock
+
processed dataset
+
config.toml
+
checkpoint
+
evaluation command
```
