# Domain-aware grammar encoding

## Why there are three domains

The PR extends an originally SWWC-specific pipeline to three distinct grammatical representations exposed through `DomainKind`. Each domain has its own content symbols, operators, parsing rules and valid output language; the diffusion machinery can be shared without collapsing the grammar distinctions.

| Domain | Key | What a leaf represents | What an operator represents |
| --- | --- | --- | --- |
| SWWC-BNF | `swwc` | Morpheme / possibly composite lexical constituent | Word-level morphology and grammatical relations. |
| SWPC-BNF | `swpc` | Character primitive, component, or licensed leaf | Internal spatial/graphical composition and orientation. |
| Joint SWPC–SWWC | `swpc_swwc` | Primitive codes / domain-permitted atomic constituents | A nested combination of word-level and character-level composition. |

## Joint is hierarchical, not text concatenation

Word-level relations are preserved while character-level representations can be substituted for word constituents, yielding a **single flat token sequence representing one nested tree**.

Example from the PR:

```text
Word-level SWWC:
LEX [ MH-ADV / < 之 , 所以 > ] END

Joint:
LEX [ MH-ADV / < Pp , MSEQ / < LR / < Ry , Sr > , Cz > > ] END
```

At the word level, `之` and `所以` are constituents. In the combined representation they can be expressed using character-structure codes; `MSEQ` groups the decompositions of the multi-character constituent `所以` so that it remains one morphological unit at the parent operator. `MSEQ` is an **operator**, not MSEQ/MSEQ error metric.

The domain-aware parser must distinguish SWWC morphological operators from SWPC graphical operators by family and parsing context. An accepted joint sequence may contain (i) SWPC-only, (ii) SWWC-only, (iii) both, or (iv) neither operator family, under the implemented grammar rules.

## Vocabulary and serialization

The encoder serializes annotated recursive structure as grammar tokens, such as operators, orientation markers, delimiters, leaf values and an explicit `END`, then maps them to domain-specific integer IDs. Hierarchy is recoverable through operators and balanced delimiters. Per-token depth is recorded separately in the dataset. There are **no BPE merges within the structural encoding**.

Reported domain vocabularies: SWWC **1,513**, SWPC **707**, joint **623**. A unified code path does not mean a union of all token inventories: the joint inventory reflects the specific serialization of the combined dataset and its primitive codes.

## Important version boundary

The legacy SWWC corpus supported 31 operators (29 canonical + `VC` and `PRA` for compatibility), although descriptions of the original linguistic grammar use other operator counts. These numbers belong to **different specification/version conventions**. The paper and code docs must declare the exact grammar version and operator inventory for each experiment instead of mixing inventories.

## What still requires source-code verification

1. Exact `DomainKind` declaration, enum values and current source module names.
2. Detailed operator-family dispatch, parser arity and nesting constraints for joint expressions.
3. Formal `MSEQ` grammar production, permitted children and handling of atomic/composite constituents.
4. Token vocabulary construction for each domain, including special symbols and disambiguation of shared symbols.
5. Whether structural depth is fed to the neural network or only logged for validation/analysis.
6. Parser–serializer round-trip tests and dataset conversion commands across all 9,701 records.

Document these from the implementation or tests, not from assumptions about BNF theory.
