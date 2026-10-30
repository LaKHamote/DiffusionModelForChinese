"""Constrói os JSONL de treinamento do domínio SWPC-SWWC."""

import json
from collections import Counter
from math import ceil
from pathlib import Path

from src.swwc.parser import parse as parse_swwc
from src.swwc.serialization import flatten as flatten_swwc
from src.swpc.parser import parse as parse_swpc
from src.swpc.serialization import flatten as flatten_swpc

from src.swpc_swwc.expression import Expression
from src.swpc_swwc.parser import parse as parse_combined
from src.swpc_swwc.serialization import flatten as flatten_combined
from src.swpc_swwc.symbols import SWWC_OPERATORS


ROOT = Path("data/processed/swpc_swwc")
OUT = ROOT / "model"
SPLITS = ("train", "valid", "test")


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def remove_end(tokens, depths):
    """Remove somente o END final e verifica a sequência."""
    if not tokens or tokens[-1] != "END":
        raise ValueError("Sequência sem END final")

    if "END" in tokens[:-1]:
        raise ValueError("END interno encontrado")

    if len(tokens) != len(depths):
        raise ValueError("tokens e depths com tamanhos diferentes")

    if depths[-1] != 0:
        raise ValueError("END deve ter profundidade zero")

    return tokens[:-1], depths[:-1]


def copy_expression(node):
    """Copia uma Expression antiga para o domínio combinado."""
    return Expression(
        symbol=node.symbol,
        direction=node.direction,
        children=tuple(
            copy_expression(child)
            for child in node.children
        ),
    )


def select_swpc(char_record, statistics):
    """Seleciona uma alternativa SWPC de modo determinístico."""
    alternatives = char_record["swpc_alternatives"]

    if not alternatives:
        raise ValueError(
            f"Caractere sem SWPC: {char_record['char']!r}"
        )

    if len(alternatives) > 1:
        statistics["ambiguous_character_occurrences"] += 1

    # Ordenação lexical estável dos tokens.
    # Não implica preferência linguística.
    selected = min(
        alternatives,
        key=lambda alt: (
            tuple(alt["tokens"]),
            tuple(alt["depths"]),
        ),
    )

    tokens, depths = remove_end(
        selected["tokens"],
        selected["depths"],
    )

    original = parse_swpc(tokens)
    flat = flatten_swpc(original)

    if list(flat.tokens) != list(tokens):
        raise ValueError("Tokens SWPC não preservados")

    if list(flat.depths) != list(depths):
        raise ValueError("Depths SWPC inconsistentes")

    return copy_expression(original)


def expand_tree(node, leaves, position, statistics):
    """Substitui recursivamente folhas SWWC por árvores SWPC."""

    if node.children:
        children = []

        for child in node.children:
            expanded, position = expand_tree(
                child, leaves, position, statistics
            )
            children.append(expanded)

        return Expression(
            symbol=node.symbol,
            direction=node.direction,
            children=tuple(children),
        ), position

    if position >= len(leaves):
        raise ValueError("Faltam folhas no JSONL intermediário")

    leaf = leaves[position]
    morpheme = leaf["morpheme"]
    characters = leaf["characters"]

    if not characters:
        raise ValueError(f"Morfema sem caracteres: {morpheme}")

    if node.symbol != morpheme:
        raise ValueError(
            f"Folha divergente: {node.symbol!r} != {morpheme!r}"
        )

    if "".join(c["char"] for c in characters) != morpheme:
        raise ValueError(
            f"Segmentação inconsistente: {morpheme!r}"
        )

    trees = tuple(
        select_swpc(char, statistics)
        for char in characters
    )

    if len(trees) == 1:
        return trees[0], position + 1

    statistics["mseq_occurrences"] += 1

    return Expression(
        symbol="MSEQ",
        direction="/",
        children=trees,
    ), position + 1


def swwc_shape(node):
    """Estrutura morfológica ignorando as folhas literais."""
    if not node.children:
        return ("LEAF",)

    return (
        node.symbol,
        node.direction,
        tuple(swwc_shape(c) for c in node.children),
    )


def combined_shape(node):
    """Abstrai as subárvores gráficas como folhas SWWC."""
    if node.symbol not in SWWC_OPERATORS:
        return ("LEAF",)

    return (
        node.symbol,
        node.direction,
        tuple(combined_shape(c) for c in node.children),
    )


def convert_record(record, split, statistics):
    source = record["swwc"]

    if record["missing_characters"]:
        raise ValueError("Registro incompleto no split completo")

    tokens, depths = remove_end(
        source["tokens"],
        source["depths"],
    )

    original = parse_swwc(tokens)
    original_flat = flatten_swwc(original)

    if list(original_flat.tokens) != list(tokens):
        raise ValueError("Tokens SWWC inconsistentes")

    if list(original_flat.depths) != list(depths):
        raise ValueError("Depths SWWC inconsistentes")

    combined, consumed = expand_tree(
        original,
        record["leaves"],
        0,
        statistics,
    )

    if consumed != len(record["leaves"]):
        raise ValueError("Nem todas as folhas foram consumidas")

    if swwc_shape(original) != combined_shape(combined):
        raise ValueError("Estrutura morfológica foi alterada")

    flat = flatten_combined(combined)

    # Round-trip: serialize -> parse -> compare.
    recovered = parse_combined(flat.tokens)

    if recovered != combined:
        raise ValueError("Round-trip combinado falhou")

    result_tokens = [*flat.tokens, "END"]
    result_depths = [*flat.depths, 0]

    if len(result_tokens) != len(result_depths):
        raise ValueError("Tamanho de tokens/depths divergente")

    if record["source"]["split"] != split:
        raise ValueError("Proveniência do split inconsistente")

    return {
        "word": record["word"],
        "freq": record["freq"],
        "tokens": result_tokens,
        "depths": result_depths,
        "source": record["source"],
    }


def percentile(values, p):
    ordered = sorted(values)
    index = max(0, ceil(len(ordered) * p / 100) - 1)
    return ordered[index]


def length_summary(records):
    lengths = [len(r["tokens"]) for r in records]
    depths = [max(r["depths"]) for r in records]

    return {
        "count": len(records),
        "min": min(lengths),
        "p50": percentile(lengths, 50),
        "p90": percentile(lengths, 90),
        "p95": percentile(lengths, 95),
        "p99": percentile(lengths, 99),
        "max": max(lengths),
        "max_depth": max(depths),
        "above_30": sum(n > 30 for n in lengths),
        "above_64": sum(n > 64 for n in lengths),
        "above_128": sum(n > 128 for n in lengths),
        "above_256": sum(n > 256 for n in lengths),
    }


def main():
    statistics = Counter()
    converted = {}

    # Primeiro converter e validar tudo em memória.
    # Não escrever resultados parciais em caso de erro.
    for split in SPLITS:
        source_path = ROOT / f"{split}.jsonl"
        records = load_jsonl(source_path)
        output = []

        for index, record in enumerate(records, 1):
            try:
                result = convert_record(
                    record, split, statistics
                )
            except Exception as error:
                raise RuntimeError(
                    f"Erro em {split}, registro {index}, "
                    f"palavra {record.get('word')!r}: {error}"
                ) from error

            output.append(result)

        converted[split] = output

    all_records = [
        record
        for split in SPLITS
        for record in converted[split]
    ]

    expected = len(
        load_jsonl(ROOT / "combined_complete.jsonl")
    )

    if len(all_records) != expected:
        raise ValueError(
            f"Total convertido {len(all_records)} != {expected}"
        )

    report = {
        "domain": "swpc_swwc",
        "selection_policy": "lexicographic_swpc_tokens",
        "total": len(all_records),
        "statistics": dict(statistics),
        "splits": {
            split: length_summary(converted[split])
            for split in SPLITS
        },
        "overall": length_summary(all_records),
    }

    OUT.mkdir(parents=True, exist_ok=True)

    for split in SPLITS:
        path = OUT / f"{split}.jsonl"

        with path.open("w", encoding="utf-8") as f:
            for record in converted[split]:
                f.write(
                    json.dumps(record, ensure_ascii=False)
                    + "\n"
                )

    report_path = OUT / "build_report.json"

    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n=== SWPC-SWWC: DATASET CONVERTIDO ===")

    for split in SPLITS:
        stats = report["splits"][split]
        print(
            f"{split:5s}: {stats['count']:4d} exemplos "
            f"| max_len={stats['max']} "
            f"| max_depth={stats['max_depth']}"
        )

    print("\n=== COMPRIMENTOS GERAIS ===")
    print(json.dumps(
        report["overall"],
        ensure_ascii=False,
        indent=2,
    ))

    print("\n=== ESTATÍSTICAS ===")
    print(dict(statistics))

    print("\nArquivos gerados em:", OUT)


if __name__ == "__main__":
    main()
