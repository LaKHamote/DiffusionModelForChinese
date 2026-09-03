# Results

## Overview

This file records the main experimental runs and their observed results.

Results are exploratory unless explicitly marked as final.

---

## Development — 3 epochs

Run:

```text
dev-full-001
```

Model:

```text
Parameters   1.22M
Epochs       3
```

Best validation loss:

```text
epoch 3
valid loss = 16.9315
```

### Validation

```text
t=0.2  token=0.598  exact=0.580  struct=0.580  valid=0.643
t=0.5  token=0.627  exact=0.243  struct=0.253  valid=0.317
t=0.8  token=0.627  exact=0.087  struct=0.093  valid=0.113
```

Known-length generation:

```text
SV = 0.280
```

### Test

```text
t=0.2  token=0.633  exact=0.590  struct=0.590  valid=0.637
t=0.5  token=0.635  exact=0.257  struct=0.260  valid=0.323
t=0.8  token=0.641  exact=0.080  struct=0.080  valid=0.113
```

Known-length generation:

```text
SV = 0.283
```

### Observation

Three epochs were insufficient for strong reverse generation.

---

## Development — 30 epochs

Run:

```text
dev-long-001
```

Model:

```text
Parameters   1.22M
Epochs       30
```

Best validation loss:

```text
epoch 12
valid loss = 14.6511
```

### Best-loss checkpoint

Validation:

```text
t=0.2  token=0.642  exact=0.607  struct=0.823  valid=0.937
t=0.5  token=0.673  exact=0.257  struct=0.637  valid=0.837
t=0.8  token=0.670  exact=0.090  struct=0.400  valid=0.757

generation SV = 0.767
```

Test:

```text
t=0.2  token=0.665  exact=0.607  struct=0.850  valid=0.930
t=0.5  token=0.680  exact=0.273  struct=0.653  valid=0.883
t=0.8  token=0.675  exact=0.080  struct=0.430  valid=0.787

generation SV = 0.737
```

### Last checkpoint

Epoch:

```text
30
```

Known-length generation:

```text
Validation SV = 0.800
Test SV       = 0.800
```

### Observation

Validation loss stopped improving much earlier than generation quality.

This motivated separate checkpoint selection for:

```text
best_loss
best_sv
```

---

## Protocol baseline

Run:

```text
protocol-baseline-001
```

Model:

```text
Parameters      33,616,361
Model size      33.62M
Epochs          100
Batch size      32
Reverse steps   50
```

Baseline configuration:

```text
absorbing MASK diffusion
Score Entropy
absorbing score parameterization
no depth embedding
no structural regularization
no grammar repair
```

---

## Protocol baseline — checkpoint selection

Best validation loss:

```text
epoch 4
valid loss = 14.7200
```

Best supported structural-validity checkpoint:

```text
epoch 90
```

This confirms that validation loss and multi-step generation quality can prefer very different checkpoints.

---

## Protocol baseline — reconstruction

Checkpoint:

```text
best_sv.pt
epoch 90
```

### Validation

|   t | Masked | Token | Exact | Struct | Valid |
| --: | -----: | ----: | ----: | -----: | ----: |
| 0.2 |  0.204 | 0.647 | 0.603 |  0.887 | 0.997 |
| 0.5 |  0.514 | 0.675 | 0.273 |  0.807 | 0.997 |
| 0.8 |  0.810 | 0.674 | 0.107 |  0.650 | 0.997 |

### Test

|   t | Masked | Token | Exact | Struct | Valid |
| --: | -----: | ----: | ----: | -----: | ----: |
| 0.2 |  0.204 | 0.680 | 0.617 |  0.930 | 0.997 |
| 0.5 |  0.497 | 0.688 | 0.293 |  0.780 | 0.997 |
| 0.8 |  0.800 | 0.683 | 0.087 |  0.650 | 0.997 |

---

## Protocol baseline — known-length generation

### Validation

```text
samples          300
supported valid  297
SV-supported     0.990

canonical valid  286
SV-canonical     0.953

supported-only    11
clipped            0
```

### Test

```text
samples          300
supported valid  289
SV-supported     0.963

canonical valid  280
SV-canonical     0.933

supported-only     9
clipped            0
```

---

## Supported vs canonical validity

The difference between supported and canonical validity was entirely caused by generated `VC`.

Validation:

```text
supported-only sequences = 11
VC nodes                 = 11
```

Test:

```text
supported-only sequences = 9
VC nodes                 = 9
```

`PRA` did not appear in these valid generated samples.

---

## Generated operator distribution

Protocol baseline test generation:

```text
CO-SYN      74
MH          32
MH-ADV      25
SUF         22
LEX         16
MH-CLS      10
VO          10
VC           9
CO           5
MH-LOC       5
CO-ANT       4
DC           3
MH-ATT       3
CO-CAT       2
CO-SEQ       2
MH-SIM       1
PRE          1
RC           1
RED-DIST     1
RED-KIN      1
```

Total:

```text
operator nodes       227
non-canonical nodes    9
```

---

## Main observations

### Structure emerges without explicit structural supervision

The baseline has:

```text
no depth embedding
no structural regularization
no grammar repair
```

but still reaches very high structural validity.

---

### Structural learning and lexical recovery are different

At test `t = 0.8`:

```text
token   = 0.683
exact   = 0.087
struct  = 0.650
valid   = 0.997
```

The model often fails to recover the exact lexical sequence while still recovering or producing valid structure.

---

### Generation improves after validation loss plateaus

The best validation-loss checkpoint occurs at:

```text
epoch 4
```

while the best observed supported-generation checkpoint occurs at:

```text
epoch 90
```

This is one of the main empirical findings of the current baseline.

---

### Reverse sampling is numerically stable

Observed:

```text
clipped = 0
```

for the reported generation evaluations.

This supports the absorbing score parameterization used by the model.

---

## Current protocol targets

Target structural validity:

```text
SV > 0.95
```

Observed on test:

```text
SV-supported = 0.963
SV-canonical = 0.933
```

Therefore:

```text
supported target   reached
canonical target   not yet reached
```

---

## Interpretation

The current baseline provides evidence that the model learns substantial SWWC structural regularity.

The strongest current result is:

```text
96.3% supported structural validity
93.3% strict canonical structural validity
```

under known-length generation.

These values should be interpreted together with the limitations documented in:

```text
docs/LIMITATIONS.md
```

especially:

* known-length generation;
* corpus-wide vocabulary;
* mostly structurally IID split;
* limited depth coverage;
* test-set exposure during development.
