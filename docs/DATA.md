# Data and structural encodings

## Three domains: reported dataset/model characteristics

| Attribute | SWWC | SWPC | Joint SWPC–SWWC |
| --- | ---: | ---: | ---: |
| Train | 2,400 | 3,010 | 2,351 |
| Validation | 300 | 378 | 290 |
| Test | 300 | 379 | 293 |
| Total | 3,000 | 3,767 | 2,934 |
| Domain vocabulary size | 1,513 | 707 | 623 |
| Maximum **training** operator depth | 2 | 4 | 5 |

Total annotated records across all domain datasets: **9,701**. The paper reports parser–serializer consistency on all 9,701 records; this is a **data integrity / encoding result**, not a generation accuracy score. These counts are reported in the shared paper/PR materials, not independently recomputed from the checkout here.

Data files are JSONL in the existing SWWC workflow. A prior example:

```json
{"word":"各国","freq":1.0,"tokens":["MH","/","<","各",",","国",">","END"],"depths":[0,0,0,1,0,1,0,0]}
```

Different domain corpora may carry different identifiers and metadata. **Verify concrete filenames and schemas for SWPC and joint** rather than assuming every record has a `word` field.

## Serialization and domains

- `swwc`: word-level operators, morphemes, direction/lexicalization markers, delimiters.
- `swpc`: character layout operators, graphical primitives, orientation/variant markers, delimiters.
- `swpc_swwc`: a single sequence containing word operators and nested character sub-expressions; permits `MSEQ` for groups of character structures corresponding to a multi-character morphological unit.

Example reported in the PR:

```text
SWWC: LEX [ MH-ADV / < 之 , 所以 > ] END
Joint: LEX [ MH-ADV / < Pp , MSEQ / < LR / < Ry , Sr > , Cz > > ] END
```

`MSEQ` is an **operator**, not an evaluation metric. Its precise permitted arity/context should be formalized from the actual grammar implementation. See [Domains](DOMAINS.md).

## SWWC legacy inventory: do not extrapolate to other domains

The original SWWC-specific documentation reports 1,470 corpus morphemes, 1,351 observed in train, a complete-corpus vocabulary of 1,513 tokens and 31 supported operators (29 canonical plus legacy `VC` and `PRA`). In that original split, `‡` occurred once, several operators were absent from training, and train maximum depth was 2. These **SWWC-specific** properties must not be stated as if they applied to SWPC or joint.

The historical SWWC representation includes composite/multi-character leaves; never assume word text is simply a concatenation of single-character leaf tokens.

## Integrity and leakage considerations

- Preserve per-domain train/valid/test partitions and version metadata.
- Verify token IDs and depth annotations round-trip through the appropriate parser/serializer.
- Record vocabulary construction policy (complete corpus vs train only) for each domain. The original SWWC vocabulary includes validation/test morphemes, so its tests are **not strict lexical OOV** tests.
- Structural novelty and rare operators may be entangled with word identity, length, and depth.
- No automatic truncation or silent semantic cleanup should occur.
- Exact dataset and data conversion commands for SWPC/joint need to be added after inspecting the current source tree.
