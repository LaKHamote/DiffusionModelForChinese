# Limitations

## Overview

The current baseline is designed to validate the training and generation pipeline.

Its results should not yet be interpreted as a complete test of structural generalization.

---

## Known-length generation

Generation currently receives the target sequence length.

Example:

```text id="w33r3n"
length = 8
```

The model starts from:

```text id="o06yhs"
MASK MASK MASK MASK MASK MASK MASK MASK
```

It does not need to decide when the sequence should end.

Therefore current generation is not fully unconditional.

---

## Corpus-wide vocabulary

The baseline vocabulary is built from the complete corpus.

Training sees:

```text id="pclqmu"
1,351 morphemes
```

while the full corpus contains:

```text id="ah2npb"
1,470 morphemes
```

This means evaluation morphemes can already exist in the vocabulary even if they were never observed during training.

The current setup should not be treated as a strict lexical-OOV experiment.

---

## Structural split

The current train/valid/test split is mostly structurally IID.

Most structural signatures observed in validation and test already occur in training.

Therefore high structural validity does not directly imply strong zero-shot structural generalization.

---

## Operator coverage

Some operators are absent from training or occur very rarely.

Observed training-absent operators include:

```text id="tu2q7c"
SP
RED2
TRY
REP
DISJ
UNF
ALT
PRA
```

Evaluation examples involving these operators may combine:

* unseen operators;
* unseen morphemes;
* unusual structure;
* greater depth.

These factors are not isolated in the current split.

---

## Structural depth

Training reaches a maximum observed structural depth of:

```text id="bcqc23"
2
```

Test reaches depth 3 only once.

Therefore the current dataset does not provide a strong test of recursive depth generalization.

---

## Legacy `VC`

The corpus contains `VC`, although it is considered legacy relative to the canonical operator inventory.

The implementation preserves it to reproduce the gold data exactly.

This creates two validity definitions:

```text id="3uyrjz"
SV-supported
SV-canonical
```

Results should specify which definition is being reported.

---

## `PRA`

`PRA` is preserved because it occurs in the gold annotations.

It is not part of the canonical operator inventory used for strict canonical validity.

Its presence also makes some evaluation examples structurally unusual relative to training.

---

## Structural validity is not semantic validity

A generated expression can be grammatically valid while being linguistically strange.

Example:

```text id="xs09y1"
CO-SYN / < 媳 , 弃 > END
```

may be structurally valid even if the lexical combination is not meaningful.

Therefore:

```text id="86e6ui"
canonical_valid=True
```

does not mean:

```text id="pqk2x9"
linguistically correct
```

---

## Exact match is strict

Exact accuracy requires every token to match the gold sequence.

A prediction can therefore have:

```text id="n9mymx"
exact=False
struct=True
valid=True
```

This is expected and reflects the separation between lexical and structural learning.

---

## Checkpoint objective mismatch

Validation Score Entropy and generation structural validity are related but not identical objectives.

The best validation-loss checkpoint may not be the best generation checkpoint.

This is why the project tracks separate checkpoint criteria.

---

## Current structural checkpoint

The current `best_sv` selection is based on supported structural validity.

Strict canonical structural validity may select a different epoch.

This should be separated in future runs if canonical validity becomes a primary objective.

---

## Test-set exposure

The current test split has already been inspected during development.

It should not be treated as a pristine blind holdout for final confirmatory claims.

Future final experiments should use:

* a newly frozen test split;
* or an untouched challenge set.

---

## Dataset size

The current gold corpus contains only:

```text id="i1qm50"
3,000 examples
```

This limits coverage of:

* rare operators;
* rare directions;
* deep structures;
* unusual compositions.

Results may therefore be sensitive to the observed corpus distribution.

---

## Rare direction marker

The direction marker:

```text id="50asq5"
‡
```

occurs only once in the current corpus.

Its behavior cannot be meaningfully evaluated from this dataset alone.

---

## No structural regularization

The baseline intentionally uses no explicit structural regularization.

This makes it useful for measuring structure learned directly from the diffusion objective.

It also means grammar is learned only from data rather than explicitly encouraged by the loss.

---

## No structural depth embedding

The baseline does not use structural depth as model input.

Depth is preserved in the dataset but ignored by the Transformer.

A depth-aware model should be treated as a separate ablation.

---

## No grammar repair

Generated sequences are evaluated exactly as produced.

The system does not automatically:

* repair delimiters;
* replace invalid operators;
* force `END`;
* correct malformed structures.

This keeps structural validity measurements honest, but also means invalid generations remain invalid.

---

## Main interpretation

Current results mainly demonstrate that:

> an absorbing discrete diffusion model can learn substantial SWWC structural regularity from the available corpus.

They do not yet establish:

* fully unconditional generation;
* strict lexical generalization;
* deep recursive generalization;
* robust zero-shot operator learning;
* semantic correctness of generated compounds.
