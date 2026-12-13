# Definitions and modeling decisions

## Grammar-aware structural tokenizer / encoding

A domain-specific encoder maps a **previously annotated grammatical tree** to an ordered sequence of discrete grammatical symbols. Operators, primitive components/morphemes, orientation and variant markers, delimiters, special symbols, and structural nesting are represented explicitly rather than learned by frequency-based BPE merging.

- **Tokenizer:** identifies/serializes grammatical units.
- **Structural encoding:** maps the serialized units to deterministic domain-specific token IDs, retaining depth annotations in the data layer.
- **Parser/serializer round-trip:** verifies that well-formed serialized expressions reconstruct their original structure.
- **Not** a raw-Chinese-text decomposition system and **not** a learned neural tree parser.

The implementation is domain-aware using `DomainKind` with `swwc`, `swpc`, `swpc_swwc`. See [Domains](DOMAINS.md).

## SWWC, SWPC, joint and MSEQ

- **SWWC:** morphological relations between word constituents.
- **SWPC:** internal spatial/graphical relations between character components.
- **Joint:** a single hierarchical expression containing nested nodes from both grammatical systems, not a pair of disjoint inputs.
- **MSEQ:** a joint-domain operator used to group a sequence of character-level structures representing a multi-character morphological unit. It is not a metric and cannot be replaced by arbitrary SWPC layout operators without changing the intended composition.

## Model and corruption

The small diffusion models use time-conditioned Transformers, an absorbing `MASK` state, and a score entropy objective. In the original SWWC implementation, active tokens are independently masked with probability `t` (a specific schedule/implementation detail to verify for each reported run). `PAD` is excluded from corruption; active `END` can be masked. Clean predictions exclude reserved non-content states such as `PAD` and `MASK`.

The selected baseline experiments do not use post-generation grammar repair. **Recording per-token depth in data does not prove that the Transformer consumes a depth embedding.** Confirm this against configuration and model forward signature before claiming it in the paper.

## Reconstruction vs generation

- **Paired reconstruction:** starts with a corrupted *gold* sequence and attempts exact recovery. SA is whole-sequence exact accuracy, typically reported for `t = 0.2`, `0.5`, and `0.8`.
- **Known-length generation:** starts with all active positions masked and is told the target sequence length only. It has no paired lexical target; evaluate validity, composition, and distributions, not gold exact match.

## Validity terms

- **SV-supported:** fraction of generations accepted by the full implemented domain grammar.
- **SV-canonical / SVR:** fraction accepted by its canonical subset under the current evaluation convention. `SVR <= SV-supported`.
- **SWPC v1:** reported supported and canonical validity coincide, since no stricter canonical subset is defined.
- **Syntactic validity does not imply lexical plausibility, correct target decomposition, or semantic correctness.**

The meaning of *valid* is inherently **domain-specific**; raw validity rates across domains are not directly comparable as a measure of equivalent task difficulty.

## Checkpoints

`last.pt`: final epoch; `best_loss.pt`: lowest validation score entropy; `best_sv.pt`: periodic validation validity criterion. Selection for the PR results is described as comparing these candidates by validation **SVR**, then applying the selected model to held-out test.
