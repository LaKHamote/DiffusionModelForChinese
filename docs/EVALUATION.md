# Evaluation

## Overview

Evaluation is split into two different tasks:

```text
reconstruction
generation
```

They answer different questions and should not be interpreted as the same metric.

---

## Reconstruction

Reconstruction starts from a gold SWWC expression and masks part of it.

Example:

```text
gold:
MH / < 很 , 多 > END

noisy:
MASK / < 很 , 多 > END

prediction:
MH / < 很 , 多 > END
```

The model receives part of the original expression and predicts the missing tokens.

---

## Reconstruction noise

Evaluation uses fixed diffusion times:

```text
t = 0.2
t = 0.5
t = 0.8
```

Because:

```text
mask_probability = t
```

these correspond approximately to:

```text
20% masking
50% masking
80% masking
```

The actual masked fraction may differ slightly because masking is sampled independently for each token.

Qualitative examples are normally shown at:

```text
t = 0.5
```

---

## `masked`

Fraction of active tokens that were actually replaced by `MASK`.

Example:

```text
t = 0.5
masked = 0.514
```

means approximately 51.4% of active tokens were masked in that evaluation sample.

---

## `token`

Accuracy only on positions that were masked.

Visible tokens are not counted.

Example:

```text
token = 0.688
```

means 68.8% of hidden tokens were reconstructed correctly.

---

## `exact`

Fraction of complete reconstructed sequences that exactly match the gold sequence.

One wrong token makes the entire example incorrect.

Example:

```text
gold:
LEX [ SUF / < 善 , 于 > ] END

pred:
LEX [ SUF / < 善 , 是 > ] END
```

gives:

```text
exact=False
```

---

## `struct`

Structural match with the gold expression.

Lexical leaf identity is ignored.

Example:

```text
gold:
MH / < 共 , 有 > END

pred:
MH / < 一 , 十 > END
```

gives:

```text
exact=False
struct=True
```

because both expressions have the same structural form.

---

## `valid`

Checks whether the prediction is a grammatically valid SWWC expression.

It does not need to match the gold structure.

Example:

```text
gold:
MH / < 很 , 多 > END

pred:
CO-SYN / < 很 , 多 > END
```

can produce:

```text
exact=False
struct=False
valid=True
```

The prediction is structurally different from the gold, but still grammatically valid.

---

## Reconstruction metric hierarchy

Conceptually:

```text
exact
  ↓
struct
  ↓
valid
```

`exact` is the strictest.

`valid` only asks whether the generated expression is well formed.

---

## Generation

Generation does not start from a partially observed gold expression.

It starts from:

```text
MASK MASK MASK ...
```

The model receives only the active sequence length.

Example:

```text
length = 8
```

starts from:

```text
MASK MASK MASK MASK MASK MASK MASK MASK
```

and may generate:

```text
CO-SYN / < 层 , 到 > END
```

---

## Known-length generation

Current generation is known-length.

The correct number of active positions is supplied externally.

The model does not receive:

* the original word;
* the original morphemes;
* the gold operator;
* the gold structure.

Because there is no paired target, generation does not report:

```text
token
exact
struct
```

These metrics would not have a meaningful gold reference.

---

## Reverse steps

The baseline uses:

```text
50 reverse steps
```

The process moves from almost fully masked:

```text
t ≈ 1
```

toward:

```text
t = 0
```

Tokens are progressively revealed.

---

## `SV-supported`

Structural validity under the grammar required to reproduce the observed corpus.

It accepts:

```text
29 canonical operators
+ VC
+ PRA
```

Example:

```text
VC / < 音 , 破 > END
```

can be:

```text
supported=True
```

---

## `SV-canonical`

Structural validity restricted to the 29 canonical operators.

The same expression:

```text
VC / < 音 , 破 > END
```

is:

```text
canonical=False
```

because `VC` is legacy.

---

## Supported vs canonical

Example:

```text
CO-SYN / < 层 , 到 > END
```

can be:

```text
supported=True
canonical=True
```

Example:

```text
VC / < 音 , 破 > END
```

can be:

```text
supported=True
canonical=False
```

Canonical validity concerns operator inventory only.

It does not guarantee semantic correctness.

---

## `supported_only`

Number of generated sequences that are valid under the supported grammar but not under the strict canonical grammar.

Example:

```text
supported_valid = 289
canonical_valid = 280
supported_only = 9
```

means 9 generations depend on non-canonical operators.

---

## Operator counts

Generation also reports the operators used in valid expressions.

Example:

```text
CO-SYN   74
MH       32
SUF      22
VC        9
```

Counts represent operator nodes, not sequences.

A nested expression may contribute more than one operator.

Example:

```text
LEX [ SUF / < 善 , 于 > ] END
```

contains:

```text
LEX
SUF
```

and therefore contributes two operator nodes.

---

## `clipped`

The reverse sampler converts scores into reveal probabilities.

If a calculated probability exceeds `1`, it must be clipped.

Example:

```text
clipped=0
```

means no reverse probability required artificial correction.

This is also used as a numerical calibration diagnostic.

---

## Qualitative reconstruction examples

Typical output:

```text
word=共有

gold:
MH / < 共 , 有 > END

noisy:
MH MASK MASK MASK , MASK > MASK

pred:
MH / < 一 , 十 > END

exact=False
struct=True
valid=True
```

This shows lexical failure but successful structural recovery.

---

## Qualitative generation examples

Typical output:

```text
length=8
supported=True
canonical=True

pred:
MH / < 大 , 通 > END
```

There is no paired gold expression.

The sample is evaluated only for structural validity and operator properties.

---

## Validation and test

Validation is used for:

* model monitoring;
* checkpoint selection;
* structural checkpoint selection.

Test is used only for final or retrospective evaluation.

Test metrics must not determine which checkpoint is selected.

---

## Checkpoint metrics

### `best_loss`

Selected using the lowest validation Score Entropy loss.

### `best_sv`

Selected using validation known-length structural validity.

These objectives can select different epochs because reconstruction loss and multi-step generation quality are not identical objectives.

---

## Interpretation

A model can simultaneously have:

```text
low exact accuracy
high structural accuracy
very high validity
```

This is not contradictory.

It means the model may fail to recover the exact lexical content while still learning the structural grammar.

Example:

```text
gold:
MH / < 共 , 有 > END

pred:
MH / < 一 , 十 > END
```

demonstrates this separation directly.

---

## Main evaluation flow

```text
checkpoint
   ↓
VALID
   ├── reconstruction at t=0.2
   ├── reconstruction at t=0.5
   ├── reconstruction at t=0.8
   └── known-length generation
   ↓
TEST
   ├── reconstruction at t=0.2
   ├── reconstruction at t=0.5
   ├── reconstruction at t=0.8
   └── known-length generation
```
