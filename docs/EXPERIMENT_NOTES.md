# Experiment notes and change log

## From SWWC-only to domain-aware

The original project focused on SWWC. PR #3 (merged as `285b91f`) introduced `DomainKind`, SWPC and joint SWPC–SWWC encoding, shared training and evaluation infrastructure, MSEQ support, and domain/checkpoint consistency checks. This is a **refactor plus new representations**, not merely three extra vocabularies.

## Core invariants

- Input is an annotated grammatical expression, not raw text.
- Structural serialization preserves operator order, grammar delimiters, orientation, and nested subexpressions.
- The model learns from discrete token sequences with absorbing MASK noise.
- Generation is known-length, from all MASK, without gold lexical content.
- Grammar acceptance is evaluated *after* generation, without repair.
- Evaluation distinguishes exact paired reconstruction from generative validity.

## Experiment matrix

| Domain | Depth scale | Layer count | Status from PR |
| --- | --- | ---: | --- |
| SWWC | 1× / 2× / 4× | 8 / 16 / 32 | Completed |
| SWPC | 1× / 2× / 4× | 8 / 16 / 32 | Completed |
| Joint | 1× / 2× / 4× | 8 / 16 / 32 | Completed |

PR reports 9 runs, 3 checkpoint candidates/run, and independent valid/test evaluations (54 reports). These are reported artifacts, not checked against run directories in this documentation exercise.

## Key experiment observations

- High SWWC generation SVR coexists with much lower paired SA.
- Joint generation validity is lower, and valid joint samples underrepresent deeper and cross-level expressions.
- `MSEQ` can be confused with more frequent graphical layout operators, producing grammar-valid but gold-inexact completions.
- Increasing the number of layers did not yield consistent SVR gains.
- Small-model outcomes should not be interpreted as direct improvement in LLaDA: the pretrained model/adapters are an independent experimental line in the paper.

## Historical note

The original SWWC experiment used ~33.62M parameters and 10 layers. The later selected 1× configurations use ~35M parameters and 8 layers. These are **different experiments**. Original numbers and commentary are preserved verbatim in `HISTORY_SWWC_BASELINE.md`.
