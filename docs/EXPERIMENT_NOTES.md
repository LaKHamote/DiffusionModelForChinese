# Projeto

## Representação
- Cada palavra vira uma sequência SWWC.
- END faz parte da sequência.
- PAD não participa da difusão.

## Treinamento
- t é sorteado continuamente.
- Cada token ativo vira MASK com probabilidade t.
- PAD nunca é mascarado.
- END pode ser mascarado.

## Avaliação
- t = 0.2
- t = 0.5
- t = 0.8
- Exemplos qualitativos: t = 0.5

## Geração
- Começa com tudo MASK.
- Comprimento conhecido.
- 50 passos reversos.
- Sem pós-processamento.

## Métricas
- token: acerto nos MASKs.
- exact: sequência inteira igual ao gold.
- struct: estrutura igual ao gold.
- valid: gramática válida.
- SV-supported: inclui VC/PRA.
- SV-canonical: apenas operadores canônicos.

## Checkpoints
- best_loss: menor validation DSE.
- best_sv: maior validation SV.
- TEST não participa da seleção.

## Decisões de baseline
- 33.6M parâmetros.
- Sem depth embedding.
- Sem regularização estrutural.
- Sem grammar repair.