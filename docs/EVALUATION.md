# Evaluation and interpretation

## Two distinct protocols

### Paired reconstruction

Corrupt a reference expression at a controlled diffusion time `t`, let the model predict the masked positions, and compare to the same gold sequence. Report at `t ∈ {0.2, 0.5, 0.8}`.

- `masked`: observed fraction of corrupted active tokens.
- `token`: accuracy on originally masked positions.
- **SA / `exact`:** exact match over the whole reconstructed sequence; one wrong token makes the example incorrect.
- `struct`: same structural signature as gold when leaf identities are ignored (provided a comparable parse/signature exists).
- `valid`: accepted as a grammar expression, whether or not it matches the gold.

For paired inputs: exact agreement is stricter than structural signature match, which is stricter than *the same-expression* grammatical acceptance. Keep metric denominators and parser failure handling explicit.

### Known-length generation

Begin with active positions entirely `MASK`; provide the **length**, not a word, character, or reference structure. Reverse sample for 50 steps in reported experiments and evaluate the output with the domain-specific grammar.

\[
SV_{supported} = \frac{N_{supported}}{N_{generated}},\qquad
SVR = SV_{canonical} = \frac{N_{canonical}}{N_{generated}}.
\]

All generations—including malformed ones—belong in the denominator. `supported_only = N_supported − N_canonical`. The parser accepts no grammar repair in the reported protocol. For SWPC v1, SV-supported and SVR are identical by the implemented definitions.

**Never call an exact reconstruction score “generation validity,” and never infer ability to decompose a particular word from known-length SVR.** A syntactically valid output can correspond to a different word or be semantically implausible.

## Additional diagnostics introduced by the PR

- Operator counts and per-category error breakdown for masked reconstruction.
- Supported-only and noncanonical-operator diagnostics.
- Structural signatures, operator nesting depths, and length-conditioned analyses.
- For joint expressions: SWPC-only, SWWC-only, both-domain, neither-domain classifications.
- `MSEQ` occurrence and masked reconstruction behavior.
- Qualitative `complete`/`generate` examples and reverse trajectories.
- **SG (Structural Generalization):** exact reconstruction on a subset flagged structurally novel relative to training. The current eligible subset is too small/confounded for stable confirmatory claims.

Trap Detection Rate and semantic similarity are not established by the current small-model evaluation; do not report either as an achieved metric.

## Important comparison pitfalls

1. **Different grammars ≠ identical difficulty.** SWWC, SWPC, joint use distinct vocabularies, lengths, datasets, and validity rules.
2. **Depth bias vs validity bias:** the PR/paper compare depth distributions in *all gold* with depth in *valid generated* expressions. This reveals a descriptive distributional shift, not causal evidence of depth-conditioned invalidity. Re-evaluate validity by depth, controlling for length, before claiming deeper examples fail more often.
3. **Checkpoint selection:** `best_sv.pt` need not maximize canonical SVR if its monitored signal was supported validity. The reported selection procedure compares `last`, `best_loss`, and `best_sv` using validation SVR, never test SVR.
4. **Scaling:** report exact parameter counts when available. 8/16/32 layers are architecture depth multipliers; they are not guaranteed 1×/2×/4× total parameter counts.
5. **Playground:** five samples at a selected length are qualitative evidence, not a population estimate. Trace mask counters should be checked for batch-vs-sample aggregation.

## Report minimum

Record domain, git SHA, config path, vocabulary fingerprint, checkpoint and epoch, split, number of examples, corruption time, generation length source, reverse steps, random seeds, metrics (supported AND canonical) and denominator.
