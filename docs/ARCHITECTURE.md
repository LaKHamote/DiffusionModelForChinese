# Architecture

## Overview

The codebase is organized by responsibility.

```text
data
  ↓
encoding
  ↓
diffusion
  ↓
model
  ↓
training
  ↓
evaluation
  ↓
inference
```

The SWWC grammar is kept separate from the learning code.

---

## Project structure

```text
src/
├── adapters/
├── data/
├── diffusion/
├── encoding/
├── evaluation/
├── inference/
├── models/
├── swwc/
├── training/
└── tests/
```

---

## `swwc`

Pure SWWC language layer.

Responsibilities:

* structural symbols;
* operators;
* directions;
* expression tree;
* grammar rules;
* parser;
* serialization.

Example flow:

```text
MH / < 很 , 多 >
      ↓
    parser
      ↓
Expression(
    symbol="MH",
    children=(...)
)
```

This layer does not depend on PyTorch.

---

## `adapters`

Converts external or legacy SWWC data into the internal representation.

Responsibilities:

* raw corpus conversion;
* compatibility handling;
* legacy normalization;
* conversion into valid SWWC expressions.

The internal grammar remains strict even when compatibility is required at the input boundary.

---

## `data`

Handles dataset records.

Responsibilities:

* JSONL loading;
* dataset validation;
* train/valid/test records;
* morpheme inventory;
* dataset split utilities.

This layer works with gold examples before model batching.

---

## `encoding`

Converts SWWC concepts into model tokens and IDs.

Responsibilities:

* vocabulary;
* token IDs;
* model special tokens;
* sequence encoding;
* padding;
* clean candidate IDs;
* vocabulary fingerprinting.

Example:

```text
MH / < 很 , 多 > END
      ↓
 vocabulary
      ↓
[12, 36, 37, 811, 38, 405, 39, 2]
```

The exact IDs depend on the vocabulary.

---

## `diffusion`

Implements the discrete diffusion process.

Responsibilities:

* diffusion schedule;
* forward masking;
* time sampling;
* reverse sampling.

Forward:

```text
gold
  ↓
sample t
  ↓
MASK corruption
  ↓
x_t
```

Reverse:

```text
all MASK
  ↓
reverse steps
  ↓
clean sequence
```

---

## `models`

Contains neural network components.

Current main components:

```text
ScoreTransformer
AbsorbingScoreModel
TimeEmbedding
```

### Transformer

Receives:

```text
token IDs
+
diffusion time t
```

and produces token log-scores for every sequence position.

### Absorbing score model

Adds the known time-dependent scale of the absorbing diffusion process to the Transformer residual scores.

---

## `training`

Contains the training pipeline.

Responsibilities:

* batching;
* Score Entropy loss;
* optimizer steps;
* validation loss;
* trainer loop;
* checkpointing;
* run persistence;
* configuration loading.

Training flow:

```text
GoldExample
   ↓
batch
   ↓
sample t
   ↓
forward corruption
   ↓
model
   ↓
Score Entropy
   ↓
backpropagation
   ↓
optimizer
```

---

## `evaluation`

Contains model evaluation that does not change model parameters.

Responsibilities:

* reconstruction;
* structural signatures;
* structural validity;
* known-length generation;
* supported vs canonical validity;
* operator statistics;
* qualitative inspection;
* score calibration.

Evaluation is kept separate from training logic.

---

## `inference`

Provides reusable operations for manual model exploration.

Current modes:

```text
complete
generate
```

### Complete

Input:

```text
MASK / < 很 , 多 > END
```

Output:

```text
MH / < 很 , 多 > END
```

### Generate

Input:

```text
length = 8
```

Initial state:

```text
MASK MASK MASK MASK MASK MASK MASK MASK
```

Output may be:

```text
CO-SYN / < 美 , 定 > END
```

---

## `tests`

Tests follow the same module organization as the source code.

Examples:

```text
src/tests/diffusion/
src/tests/evaluation/
src/tests/training/
src/tests/inference/
```

Tests cover both isolated components and integration behavior.

---

## Scripts

Command-line entry points live in:

```text
scripts/
```

Main scripts:

```text
train.py
evaluate.py
infer.py
smoke_overfit.py
export_swwc_dataset.py
```

Scripts should mainly orchestrate existing `src/` functionality.

Core logic should remain inside reusable modules.

---

## Configuration

Experiment configuration lives in:

```text
configs/
```

Main configurations:

```text
dev.toml
dev-long.toml
smoke.toml
protocol.toml
```

Configuration defines:

* dataset paths;
* model architecture;
* training parameters;
* optimizer;
* diffusion;
* checkpoint evaluation;
* run settings.

---

## Checkpoints

Training checkpoints contain:

* model state;
* optimizer state;
* scheduler state;
* training history;
* configuration metadata;
* vocabulary information;
* RNG state.

This allows deterministic resume and guards against loading a checkpoint with an incompatible vocabulary.

---

## Dependency direction

The intended dependency direction is approximately:

```text
swwc
 ↑
adapters / data
 ↑
encoding
 ↑
diffusion / models
 ↑
training
 ↑
evaluation / inference
 ↑
scripts
```

Lower-level modules should not depend on command-line scripts.

---

## Main runtime flow

```text
Raw corpus
    ↓
adapter
    ↓
SWWC expression
    ↓
dataset validation
    ↓
vocabulary / encoding
    ↓
training batch
    ↓
forward diffusion
    ↓
Transformer
    ↓
absorbing score parameterization
    ↓
Score Entropy
    ↓
optimizer update
    ↓
checkpoint
    ↓
evaluation / inference
```

---

## Design principle

Each layer should have one clear responsibility.

In particular:

* SWWC grammar does not know about neural networks;
* model code does not parse raw corpus formats;
* diffusion does not decide experiment metrics;
* training does not use test data for model selection;
* scripts orchestrate modules instead of containing core research logic.
