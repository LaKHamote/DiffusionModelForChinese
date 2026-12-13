# Limitations and boundaries of inference

## Representations vs learning

A parser–serializer round-trip proves a *representation* is internally consistent on checked examples, **not** that a diffusion model learned the grammar. SVR measures syntactic validity of free generations, not correct decomposition of a given character/word. Formal validity also does not guarantee semantic plausibility.

## Generation setting

- The model receives the active sequence length and starts from fully masked positions.
- It does not receive a lexical identifier, reference morphemes/components, or a gold tree during generation.
- Therefore known-length generation is neither word-conditioned parsing nor unconstrained length discovery.
- No post-generation grammar repair is applied to the selected baseline experiments.

## Data and grammar coverage

- Domains have different datasets, sequence lengths, vocabulary sizes, supported operators and syntactic rules; raw SVR cannot alone rank their grammar-learning ability.
- Rare operator types, rare orientation markers, multi-character leaves, and deep nesting are not uniformly covered.
- In the legacy SWWC split, several operators were absent in training, the reversed orientation marker appeared once, and the maximum training depth was only 2.
- The original SWWC vocabulary was built from the full dataset, so it is not strict lexical OOV evaluation.
- The original test set had been inspected during development and should not be presented as a fresh blind holdout.

## Joint representation and validity

The joint model is tested on a richer, differently distributed space. The reported valid joint generations underrepresent both operator depth ≥3 and cross-level compositions. Those generated percentages are **conditional on being grammar-valid**, whereas gold percentages describe all references; this is a descriptive mismatch, not proof of a depth-caused failure. `MSEQ` recovery is unreliable in observed qualitative examples, but its full error rate needs a denominator-based analysis.

## Parameter scaling

The PR compared 8/16/32-layer models with remaining architecture and training hyperparameters held fixed within each domain. SVR did not improve monotonically, but this is not proof that scaling cannot help: exact parameter totals, optimization budget, seeds and depth-frequency effects matter. The reported values are single experimental conditions, not multi-seed confidence intervals.

## Unmeasured properties

- Semantic correctness and lexical plausibility.
- Fully unconditional generation of length.
- Well-powered structural novelty/generalization on separate challenge splits.
- Reliable Trap Detection Rate without official annotated traps.
- Semantic similarity under the proposed protocol.
- Comparisons with strong autoregressive or grammar-sampling baselines, which remain needed for claims about generative advantage.

## Next experiments (not claims from current results)

Condition generation on the actual word/character, evaluate validity by length and depth, compare parser-aware/grammar-sampling and autoregressive baselines, analyze operator confusion (including `MSEQ`), and repeat multiple seeds.
