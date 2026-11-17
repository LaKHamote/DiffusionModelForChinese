# Objective

O foco atual deste repositório é o componente **SWWC-Diffusion**: aprender e gerar representações estruturais SWWC com discrete absorbing diffusion.

A avaliação de Stage 9 distingue a definição das métricas do protocolo da operacionalização usada pelo modelo atual.

| Métrica | Definição do protocolo | Meta | Estado atual |
| --- | --- | ---: | --- |
| **SA — Structural Accuracy** | expressão predita exatamente igual ao gold | > 80% | fórmula implementada; operacionalizada por paired reconstruction em múltiplos níveis de ruído |
| **SG — Structural Generalization** | exact match em profundidade ou composição estrutural não vista no treino | > 60% | implementada; amostra atual de generalização é insuficiente para uma estimativa estável |
| **TDR — Trap Detection Rate** | detecção correta de estruturas semanticamente implausíveis | > 70% | fórmula implementada; resultado indisponível sem as anotações oficiais de traps |
| **SVR — Structural Validity Rate** | geração sintaticamente válida sob o inventário canônico SWWC | > 95% | implementada em known-length all-MASK generation |
| **Semantic Similarity** | cosine similarity entre embeddings da geração e do target | > 0.85 | fora do escopo atual desta implementação; tratado na frente de avaliação com LLM |

## Scope

Este repositório não assume que todos os componentes descritos no protocolo serão implementados nesta mesma frente de trabalho.

O escopo atual inclui:

- representação e parsing SWWC;
- discrete absorbing diffusion;
- Transformer de score;
- treinamento por Score Entropy;
- reverse sampling;
- métricas estruturais e diagnósticos de Stage 9.

Componentes dependentes de avaliação por LLM são tratados separadamente.
