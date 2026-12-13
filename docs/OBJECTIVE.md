# Research objectives and measurable claims

## Primary goal

Create an operational **grammar-guided structural tokenization and evaluation** framework for three formal representations—SWWC word morphology, SWPC character composition, and their nested joint SWPC–SWWC form—and test whether discrete diffusion models learn to generate valid symbolic expressions.

## Research questions

1. Can a domain-specific structural tokenizer serialize and parse annotated grammatical trees consistently?
2. Can small absorbing-state discrete diffusion models generate syntax accepted by the corresponding formal grammar, without grammar-constrained sampling?
3. How do exact reconstruction, structural validity, hierarchy depth and cross-domain composition vary by domain?
4. Does increasing Transformer depth from 8 to 16 or 32 layers systematically improve canonical SVR?

## What the implementation currently measures

| Measure | Operational meaning | Current interpretation |
| --- | --- | --- |
| Parser–serializer consistency | Encoded annotation can be parsed/serialized without changing its structure | Data pipeline integrity. |
| SA | Exact paired reconstruction at specified corruption `t` | Much stricter than validity. |
| SV-supported | Generated sequence accepted by full supported grammar | Domain-specific syntactic well-formedness. |
| SVR / SV-canonical | Generated sequence satisfies canonical grammar | Primary reported generation validity. |
| SG | Exact reconstruction on structurally novel subset | Exploratory; limited eligible sample. |
| Hierarchical composition | Depth and operator-family mix | Distributional diagnostics, not semantic correctness. |
| TDR | Detect semantically implausible traps | Not currently estimable without labels. |
| Semantic similarity | Compare lexical/semantic meaning | Not measured by small-model evaluator. |

The early SWWC Stage 9 document suggested target thresholds (SA >80%, SG >60%, TDR >70%, SVR >95%, semantic similarity >0.85). They are **historical protocol targets, not achieved experimental results**, and may require revision for different grammars and tasks.

## Scope split with pretrained LLM studies

The LLaDA and other pretrained LLM probes/LoRA adapters discussed in the paper are not the same trained model as these small diffusion Transformers. Small-model validity cannot be presented as evidence that learned representations were transferred into LLaDA. State explicitly when discussing a separate model family or fine-tuning process.
