# Definitions and Design Decisions

## Goal

The model learns to represent and generate the structural composition of Chinese compounds using SWWC expressions.

The objective is not only to recover the original morphemes, but also to learn:

* structural operators;
* composition direction;
* delimiters and hierarchy;
* valid SWWC expression structure.

---

## Representation

Each example is represented as a flat sequence of SWWC tokens.

Example:

```text
各国
MH / < 各 , 国 > END
```

The sequence contains:

* structural operators, such as `MH` and `CO-SYN`;
* direction markers, such as `/`;
* structural delimiters, such as `<`, `>`, `,`, `[`, `]`;
* morphemes;
* `END`.

The baseline maximum sequence length is:

```text
30 tokens
```

Sequences longer than the configured maximum are rejected rather than truncated.

---

## Vocabulary

The model vocabulary contains:

* model special tokens;
* structural operators;
* directions;
* delimiters;
* corpus morphemes.

Special tokens:

```text
PAD
MASK
END
SUBST
UNK
```

`PAD` is used only for batching.

`MASK` is the absorbing diffusion state.

`END` is part of the sequence and is learned by the model.

`SUBST` and `UNK` are reserved but are not clean generation candidates.

---

## Structural operators

The implementation supports:

```text
29 canonical SWWC operators
+ VC
+ PRA
```

`VC` is preserved because it occurs in the corpus even though it is considered legacy in the canonical specification.

`PRA` is preserved as an observed annotation wrapper.

For this reason, two structural validity definitions are used:

### Supported validity

Accepts the complete grammar required to reproduce the corpus.

This includes:

```text
canonical operators + VC + PRA
```

### Canonical validity

Requires every structural operator to belong to the 29 canonical operators.

A sequence can therefore be:

```text
supported=True
canonical=False
```

Example:

```text
VC / < 音 , 破 > END
```

Canonical validity only concerns structural grammar. It does not mean that the generated word is semantically correct.

---

## Model input

The model receives a token sequence at diffusion time `t`.

During training, this sequence is a corrupted version of the gold SWWC expression.

Example:

```text
gold:
MH / < 各 , 国 > END

corrupted:
MH MASK < 各 , 国 > MASK
```

The model must predict the missing clean tokens.

---

## Diffusion time `t`

`t` represents the amount of noise.

The baseline uses:

```text
mask_probability(t) = t
```

Therefore:

```text
t = 0.2  → approximately 20% masking
t = 0.5  → approximately 50% masking
t = 0.8  → approximately 80% masking
t → 1    → almost completely MASK
```

During training, `t` is sampled continuously rather than being restricted to a few fixed values.

The fixed values `0.2`, `0.5`, and `0.8` are mainly used for evaluation.

Qualitative reconstruction examples are normally shown at:

```text
t = 0.5
```

---

## Forward corruption

For every active token, independently:

```text
keep token       with probability 1 - t
replace by MASK  with probability t
```

`PAD` is never corrupted.

`END` is an active token and can therefore become `MASK`.

Example at approximately `t = 0.5`:

```text
gold:
MH / < 主 , 体 > END

corrupted:
MH / MASK 主 MASK 体 > MASK
```

The corruption mask is sampled independently for every token.

---

## Training target

The model predicts scores for possible clean tokens.

Loss is calculated only at positions that were actually replaced by `MASK`.

Visible tokens do not contribute directly to the denoising loss.

Clean candidates include:

* structural operators;
* directions;
* delimiters;
* morphemes;
* `END`.

The following tokens are excluded from clean predictions:

```text
PAD
MASK
SUBST
UNK
```

---

## Model

The protocol baseline uses a Transformer.

Main configuration:

```text
Parameters      33.62M
d_model         512
heads           8
layers          10
FF dimension    2048
max length      30
```

The baseline intentionally does not use:

* structural depth embeddings;
* structural regularization;
* grammar repair after generation.

These can later be evaluated as separate ablations.

---

## Score parameterization

The Transformer predicts residual log-scores.

The known absorbing diffusion scale is added analytically.

The score scale depends on:

```text
(1 - t) / t
```

This prevents the Transformer from having to learn the complete change in score magnitude across diffusion time.

This is particularly important near:

```text
t → 1
```

where the input is almost entirely `MASK`.

---

## Training loss

Training uses absorbing Score Entropy.

Conceptually:

```text
gold expression
      ↓
sample t
      ↓
apply random MASK corruption
      ↓
Transformer predicts clean-token scores
      ↓
Score Entropy loss on MASK positions
      ↓
optimizer update
```

The optimizer is AdamW.

The learning rate follows a cosine decay schedule.

Gradient clipping is applied during training.

---

## Training flow

For each training batch:

1. Load gold SWWC expressions.
2. Pad sequences to the batch length.
3. Sample diffusion time `t`.
4. Independently mask active tokens according to `t`.
5. Run the corrupted sequence through the Transformer.
6. Compute Score Entropy only at masked positions.
7. Backpropagate the loss.
8. Clip gradients.
9. Update model parameters.
10. Update the learning-rate scheduler.

---

## Validation during training

Validation uses fixed diffusion times:

```text
0.2
0.5
0.8
```

The corruption is deterministic for a fixed evaluation seed.

This makes validation results comparable between epochs.

Two checkpoint objectives are currently relevant:

### `best_loss`

Checkpoint with the lowest validation Score Entropy loss.

### `best_sv`

Checkpoint with the highest validation known-length structural validity.

The test split is not used for checkpoint selection.

---

## Reconstruction evaluation

Reconstruction starts from a gold expression and hides part of it.

Example:

```text
gold:
MH / < 很 , 多 > END

noisy:
MASK / < 很 , 多 > END

prediction:
MH / < 很 , 多 > END
```

Metrics:

### `masked`

Fraction of active tokens that actually became `MASK`.

### `token`

Accuracy only on masked positions.

### `exact`

The entire reconstructed sequence must exactly match the gold sequence.

### `struct`

The structural form must match the gold structure.

Leaf identities are ignored.

Example:

```text
gold: 神 END
pred: 修 END
```

produces:

```text
exact=False
struct=True
```

### `valid`

The prediction must form a grammatically valid supported SWWC expression.

It does not need to match the gold expression.

---

## Known-length generation

Generation begins with an all-`MASK` sequence.

Example for length 8:

```text
MASK MASK MASK MASK MASK MASK MASK MASK
```

The model receives only the number of active positions.

It does not receive:

* the original word;
* morphemes;
* structural operators;
* directions;
* gold structure.

The reverse diffusion process progressively replaces `MASK` tokens with clean tokens.

The baseline uses:

```text
50 reverse steps
```

Once a token is revealed, it remains fixed.

---

## Generation length

Current generation is known-length generation.

The length is supplied externally.

Example:

```text
length = 8
```

may generate:

```text
CO-SYN / < 层 , 到 > END
```

The model currently does not decide the sequence length itself.

Fully unconditional length generation is a separate future experiment.

---

## Reverse sampling

The reverse process starts close to:

```text
t = 1
```

and moves toward:

```text
t = 0
```

Conceptually:

```text
MASK MASK MASK MASK MASK MASK MASK MASK

↓

MASK / < MASK , MASK > MASK

↓

CO-SYN / < MASK , 到 > END

↓

CO-SYN / < 层 , 到 > END
```

Sampling is stochastic and controlled by a random seed.

Using the same:

```text
checkpoint
length
steps
seed
```

produces reproducible generation.

---

## Structural validity

Generation reports two versions of structural validity.

### `SV-supported`

Fraction of generated sequences valid under the corpus-supported grammar.

### `SV-canonical`

Fraction of generated sequences that are valid and use only canonical operators.

Example:

```text
CO-SYN / < 层 , 到 > END
```

can be:

```text
supported=True
canonical=True
```

while:

```text
VC / < 音 , 破 > END
```

can be:

```text
supported=True
canonical=False
```

---

## Reverse clipping

The reverse process converts model scores into reveal probabilities.

A healthy calibrated model should produce valid probabilities directly.

`clipped=0` means no reveal probability had to be artificially limited to `1`.

The current baseline normally produces:

```text
clipped=0
```

---

## Inference modes

### Complete

Receives a partially masked SWWC sequence.

Example:

```text
MASK / < 很 , 多 > END
```

The model fills the masked positions.

This directly corresponds to the denoising task used during training.

### Generate

Receives only a sequence length.

Example:

```text
length = 8
```

The model generates from all `MASK` using the reverse diffusion process.

---

## Baseline design principles

The baseline is intentionally simple.

It uses:

* flat token sequences;
* absorbing `MASK` diffusion;
* Transformer score model;
* Score Entropy training;
* known-length reverse generation;
* no structural depth embedding;
* no structural regularizer;
* no post-generation grammar correction.

This makes it possible to measure how much structural behavior emerges directly from the diffusion objective and the training data.

---

## Main experimental flow

```text
SWWC gold corpus
      ↓
parse and validate expressions
      ↓
build vocabulary
      ↓
encode flat token sequences
      ↓
sample diffusion time t
      ↓
randomly replace tokens with MASK
      ↓
Transformer score prediction
      ↓
Score Entropy loss
      ↓
training
      ↓
validation reconstruction
      ↓
validation known-length generation
      ↓
checkpoint selection
      ↓
final evaluation
```
