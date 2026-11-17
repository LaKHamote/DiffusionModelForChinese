# SWPC-SWWC — relatório de cobertura

Dataset intermediário: preserva a estrutura SWWC e associa todas as alternativas SWPC por caractere.
Não é ainda a serialização final de tokens/depths do novo domínio.

- SWWC de origem: **3000** registros
- SWPC de origem: **3767** registros; **3728** chaves
- Completos: **2934** (97.80%)
- Incompletos: **66** (2.20%)
- Caracteres ausentes distintos: **24**
- Morfemas afetados distintos: **26**
- Ocorrências de caracteres cobertas: **5222/5288**

## Divisão por split

| Split original SWWC | Completos | Incompletos | Total |
|---|---:|---:|---:|
| train | 2351 | 49 | 2400 |
| valid | 290 | 10 | 300 |
| test | 293 | 7 | 300 |

## Caracteres que precisam de representação SWPC

| Caractere | Ocorrências | Palavras afetadas |
|---|---:|---|
| 然 | 19 | 仍然 | 依然 | 偶然 | 固然 | 天然 | 当然 | 必然 | 忽然 | 既然 | 显然 | 果然 | 然 | 然后 | 然而 | 突然 | 自然 | 自然界 | 自然科学 | 虽然 |
| 计 | 7 | 估计 | 统计 | 计 | 计划 | 计算 | 计算机 | 设计 |
| 认 | 5 | 否认 | 承认 | 认为 | 认真 | 认识 |
| 状 | 5 | 形状 | 状 | 状况 | 状态 | 症状 |
| 熟 | 3 | 成熟 | 熟 | 熟悉 |
| 落 | 3 | 落 | 落后 | 落实 |
| 套 | 2 | 一套 | 套 |
| 染 | 2 | 感染 | 污染 |
| 案 | 2 | 方案 | 案件 |
| 燃 | 2 | 燃料 | 燃烧 |
| 冲 | 2 | 冲 | 冲突 |
| 花 | 2 | 棉花 | 花 |
| 福 | 1 | 幸福 |
| 境 | 1 | 环境 |
| 颜 | 1 | 颜色 |
| 请 | 1 | 请 |
| 喝 | 1 | 喝 |
| 谓 | 1 | 所谓 |
| 遵 | 1 | 遵守 |
| 慧 | 1 | 智慧 |
| 圈 | 1 | 圈 |
| 幅 | 1 | 幅 |
| 辐 | 1 | 辐射 |
| 擦 | 1 | 擦 |

## Arquivos

- `train.jsonl`, `valid.jsonl`, `test.jsonl`: exemplos completos no split SWWC de origem
- `combined_complete.jsonl`: todos os completos
- `combined_incomplete.jsonl`: registros incompletos com ausências explícitas
- `missing_characters.csv`: caracteres ausentes, frequência e palavras afetadas
- `missing_morphemes.csv`: morfemas afetados e caracteres ausentes
- `coverage_report.json`: resumo estruturado

## Limitações

- JSONL é uma linha física por registro; para leitura humana use o Markdown/CSV ou formate um registro com `json.dumps(..., indent=2)`.
- Os três splits preservam a atribuição SWWC; o índice SWPC reúne os três splits SWPC. Isso permite construir a representação, mas exige decidir o protocolo de avaliação antes do treinamento.
- `swpc_alternatives` preserva todas as alternativas, inclusive suas origens; nenhuma é selecionada nesta etapa.
- A expansão usa caracteres Unicode individuais; chaves SWPC multicaractere não são utilizadas como substitutas de sequências.
