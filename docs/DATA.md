# Data

## Dataset

The current gold dataset contains 3,000 human-verified Chinese compound examples.

```text
train   2,400
valid     300
test      300
total    3,000
```

The split is fixed and reused across experiments.

---

## Example format

Each example contains:

* the original word;
* frequency metadata;
* the flat SWWC token sequence;
* structural depth for each token.

Example:

```json
{
  "word": "各国",
  "freq": 1.0,
  "tokens": ["MH", "/", "<", "各", ",", "国", ">", "END"],
  "depths": [0, 0, 0, 1, 0, 1, 0, 0]
}
```

Processed files use JSONL.

Default paths:

```text
data/processed/train.jsonl
data/processed/valid.jsonl
data/processed/test.jsonl
```

---

## Sequence representation

A word is represented as a flat SWWC expression.

Example:

```text
各国

MH / < 各 , 国 > END
```

The sequence may contain:

* structural operators;
* direction markers;
* delimiters;
* morphemes;
* `END`.

`END` is part of the model sequence.

---

## Length

The configured model maximum is:

```text
30 tokens
```

Observed maximum lengths:

```text
train   14
valid   12
test    18
```

Examples longer than the configured maximum are rejected.

They are never silently truncated.

---

## Structural depth

Observed maximum depth:

```text
train   2
valid   2
test    3
```

Only one test example reaches depth 3:

```text
越来越

PRA / < REP / < 越 , CO / < 来 , 越 > > >
```

The current baseline does not use depth embeddings.

Depth information is preserved in the processed dataset for analysis and future ablations.

---

## Morphemes

The complete corpus contains:

```text
1,470 unique morphemes
```

Training alone contains:

```text
1,351 unique morphemes
```

Therefore:

```text
119 morphemes
```

appear only in validation or test.

The current baseline vocabulary is built from the complete corpus.

This means the baseline is not a strict lexical-OOV experiment.

Lexical generalization should be evaluated separately.

---

## Vocabulary

The current model vocabulary contains:

```text
5       special tokens
31      supported operators
2       directions
5       delimiters
1,470   morphemes
-----
1,513   tokens
```

Special tokens:

```text
PAD
MASK
END
SUBST
UNK
```

Reliability tags are part of the SWWC language definition but are not included in the current model vocabulary because they do not occur in the dataset.

---

## Structural operators

The implementation supports:

```text
29 canonical operators
+ VC
+ PRA
```

### `VC`

`VC` is considered legacy in the canonical specification, but it occurs in the observed corpus.

The dataset contains:

```text
109 VC occurrences
```

It is therefore preserved instead of being automatically remapped.

### `PRA`

`PRA` is preserved as an observed annotation wrapper.

It appears only in evaluation data.

---

## Directions

The corpus uses two direction markers:

```text
/
‡
```

Observed `/` occurrences:

```text
train   1,728
valid     207
test      223
```

`‡` occurs only once in the complete dataset and only in training.

---

## Structural signatures

A structural signature removes lexical leaf identity while preserving structural form.

Example:

```text
MH / < 很 , 多 > END
```

and:

```text
MH / < 一 , 十 > END
```

share the same structural signature.

Observed unique structural signatures:

```text
train   45
valid   26
test    26
```

Most validation and test signatures are already represented in training.

The current random split is therefore mostly structurally IID.

---

## Unseen structural patterns

Validation contains one structural signature unseen in training:

```text
PRA / DISJ
```

Test contains one unseen structural composition involving:

```text
PRA / REP / CO
```

Some operators also appear only in evaluation.

Operators absent from training include:

```text
SP
RED2
TRY
REP
DISJ
UNF
ALT
PRA
```

Not all of them necessarily occur in both validation and test.

---

## Validation-only and test-only structures

Observed evaluation-specific structures include:

Validation:

```text
是不是
PRA / DISJ
```

Test:

```text
越来越
PRA / REP / CO
```

These examples combine operator novelty with other factors such as lexical novelty and structural depth.

They should not be interpreted as isolated zero-shot operator tests.

---

## Composite leaves

Leaves are not required to correspond to single Chinese characters.

Composite lexical leaves occur in the corpus and are preserved as provided.

The loader does not assume:

```text
word == concatenation of leaves
```

The SWWC annotation is treated as the structural gold source.

---

## Dataset validation

Every processed example is checked before training.

Validation includes:

* valid token/depth lengths;
* valid structural symbols;
* parser success;
* grammar validation;
* exact parse/serialization round-trip;
* valid terminal `END`;
* no silent truncation.

Invalid examples cause an explicit error.

---

## Split integrity

The current 3,000-example split has been audited for:

* duplicate examples;
* overlap between splits;
* token/depth mismatches.

No duplicate or cross-split overlap was found in the current processed gold split.

---

## Important limitations

The current dataset is useful for baseline development, but it does not cleanly isolate every type of generalization.

In particular:

* lexical OOV and structural novelty can be confounded;
* validation and test are mostly structurally IID;
* depth 3 is represented by only one example;
* several operators have little or no training coverage;
* the current test set has been inspected during development.

Future confirmatory experiments should use dedicated challenge sets for:

* lexical OOV;
* unseen operators;
* unseen structural signatures;
* deeper recursion;
* strict canonical grammar evaluation.
