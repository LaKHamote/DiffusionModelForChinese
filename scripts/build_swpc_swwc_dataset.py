#!/usr/bin/env python3
"""Build an auditable SWPC-SWWC intermediate dataset from existing splits.

Run from repository root: uv run python scripts/build_swpc_swwc_dataset.py
Does not change SWWC or SWPC source files.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from src.swwc.parser import parse

SWWC_DIR = Path('data/processed/swwc')
SWPC_DIR = Path('data/processed/swpc_v1')
OUT_DIR = Path('data/processed/swpc_swwc')
SPLITS = ('train', 'valid', 'test')


def read_splits(directory: Path):
    for split in SPLITS:
        path = directory / f'{split}.jsonl'
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open(encoding='utf-8') as handle:
            for line_no, line in enumerate(handle, 1):
                if line.strip():
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f'Invalid JSON at {path}:{line_no}') from exc
                    yield split, line_no, record


def leaf_symbols(node):
    if not node.children:
        yield node.symbol
    else:
        for child in node.children:
            yield from leaf_symbols(child)


def write_jsonl(path: Path, rows):
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')


def write_csv(path: Path, fieldnames, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    # Validate inputs and parse all SWWC structures before writing outputs.
    swpc_index = defaultdict(list)
    swpc_count = Counter()
    for split, line_no, record in read_splits(SWPC_DIR):
        char = record['char']
        if not isinstance(char, str) or not char:
            raise ValueError(f'Invalid SWPC char in {split}:{line_no}')
        swpc_count[split] += 1
        swpc_index[char].append({
            'hanzi_id': record.get('hanzi_id'),
            'tokens': record['tokens'],
            'depths': record['depths'],
            'source_split': split,
            'source_line': line_no,
        })

    complete, incomplete = [], []
    split_counts = Counter()
    missing_char_occurrences = Counter()
    missing_char_words = defaultdict(set)
    missing_morph_occurrences = Counter()
    missing_morph_words = defaultdict(set)
    alternative_char_occurrences = Counter()
    multi_char_morphs = set()
    total_char_occurrences = 0
    matched_char_occurrences = 0

    for split, line_no, record in read_splits(SWWC_DIR):
        split_counts[split] += 1
        tokens = record['tokens']
        if not tokens or tokens[-1] != 'END':
            raise ValueError(f'SWWC sequence missing END at {split}:{line_no}')
        try:
            tree = parse(tokens[:-1])
        except Exception as exc:
            raise ValueError(f'Invalid SWWC structure at {split}:{line_no}: {exc}') from exc

        morphemes = list(leaf_symbols(tree))
        word = record['word']
        leaf_data = []
        absent_for_word = set()
        for morpheme in morphemes:
            if len(morpheme) > 1:
                multi_char_morphs.add(morpheme)
            chars = []
            missing_here = []
            for char in morpheme:
                alternatives = swpc_index.get(char, [])
                total_char_occurrences += 1
                if alternatives:
                    matched_char_occurrences += 1
                    if len(alternatives) > 1:
                        alternative_char_occurrences[char] += 1
                else:
                    missing_here.append(char)
                    absent_for_word.add(char)
                    missing_char_occurrences[char] += 1
                    missing_char_words[char].add(word)
                chars.append({'char': char, 'swpc_alternatives': alternatives})
            if missing_here:
                missing_morph_occurrences[morpheme] += 1
                missing_morph_words[morpheme].add(word)
            leaf_data.append({
                'morpheme': morpheme,
                'characters': chars,
                'missing_characters': sorted(set(missing_here)),
            })

        # Original token sequence is retained so leaves can be aligned in traversal order.
        output = {
            'word': word,
            'freq': record.get('freq'),
            'source': {'domain': 'swwc', 'split': split, 'line': line_no},
            'swwc': {'tokens': tokens, 'depths': record['depths']},
            'leaves': leaf_data,
            'missing_characters': sorted(absent_for_word),
        }
        (incomplete if absent_for_word else complete).append(output)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT_DIR / 'combined_complete.jsonl', complete)
    write_jsonl(OUT_DIR / 'combined_incomplete.jsonl', incomplete)
    for split in SPLITS:
        write_jsonl(OUT_DIR / f'{split}.jsonl', [r for r in complete if r['source']['split'] == split])

    char_rows = [
        {'character': char, 'occurrences': count, 'affected_words_count': len(missing_char_words[char]),
         'affected_words': ' | '.join(sorted(missing_char_words[char]))}
        for char, count in missing_char_occurrences.most_common()
    ]
    morph_rows = [
        {'morpheme': morph, 'occurrences': count, 'affected_words_count': len(missing_morph_words[morph]),
         'missing_characters': ''.join(sorted({c for c in morph if c not in swpc_index})),
         'affected_words': ' | '.join(sorted(missing_morph_words[morph]))}
        for morph, count in missing_morph_occurrences.most_common()
    ]
    write_csv(OUT_DIR / 'missing_characters.csv',
              ['character', 'occurrences', 'affected_words_count', 'affected_words'], char_rows)
    write_csv(OUT_DIR / 'missing_morphemes.csv',
              ['morpheme', 'occurrences', 'affected_words_count', 'missing_characters', 'affected_words'], morph_rows)

    split_complete = Counter(r['source']['split'] for r in complete)
    split_incomplete = Counter(r['source']['split'] for r in incomplete)
    summary = {
        'swwc_records': sum(split_counts.values()),
        'swpc_records': sum(swpc_count.values()),
        'swpc_unique_keys': len(swpc_index),
        'complete_records': len(complete),
        'incomplete_records': len(incomplete),
        'complete_by_split': dict(split_complete),
        'incomplete_by_split': dict(split_incomplete),
        'missing_unique_characters': len(missing_char_occurrences),
        'missing_unique_morphemes': len(missing_morph_occurrences),
        'character_occurrences': total_char_occurrences,
        'matched_character_occurrences': matched_char_occurrences,
        'multichar_morphemes_unique': len(multi_char_morphs),
        'characters_with_multiple_swpc_records_used': len(alternative_char_occurrences),
    }
    (OUT_DIR / 'coverage_report.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    report = [
        '# SWPC-SWWC — relatório de cobertura', '',
        'Dataset intermediário: preserva a estrutura SWWC e associa todas as alternativas SWPC por caractere.',
        'Não é ainda a serialização final de tokens/depths do novo domínio.', '',
        f'- SWWC de origem: **{summary["swwc_records"]}** registros',
        f'- SWPC de origem: **{summary["swpc_records"]}** registros; **{len(swpc_index)}** chaves',
        f'- Completos: **{len(complete)}** ({len(complete)/sum(split_counts.values()):.2%})',
        f'- Incompletos: **{len(incomplete)}** ({len(incomplete)/sum(split_counts.values()):.2%})',
        f'- Caracteres ausentes distintos: **{len(missing_char_occurrences)}**',
        f'- Morfemas afetados distintos: **{len(missing_morph_occurrences)}**',
        f'- Ocorrências de caracteres cobertas: **{matched_char_occurrences}/{total_char_occurrences}**',
        '', '## Divisão por split', '',
        '| Split original SWWC | Completos | Incompletos | Total |',
        '|---|---:|---:|---:|',
    ]
    for split in SPLITS:
        report.append(f'| {split} | {split_complete[split]} | {split_incomplete[split]} | {split_counts[split]} |')
    report += ['', '## Caracteres que precisam de representação SWPC', '',
               '| Caractere | Ocorrências | Palavras afetadas |', '|---|---:|---|']
    for row in char_rows:
        report.append(f'| {row["character"]} | {row["occurrences"]} | {row["affected_words"]} |')
    report += ['', '## Arquivos', '',
               '- `train.jsonl`, `valid.jsonl`, `test.jsonl`: exemplos completos no split SWWC de origem',
               '- `combined_complete.jsonl`: todos os completos',
               '- `combined_incomplete.jsonl`: registros incompletos com ausências explícitas',
               '- `missing_characters.csv`: caracteres ausentes, frequência e palavras afetadas',
               '- `missing_morphemes.csv`: morfemas afetados e caracteres ausentes',
               '- `coverage_report.json`: resumo estruturado', '',
               '## Limitações', '',
               '- JSONL é uma linha física por registro; para leitura humana use o Markdown/CSV ou formate um registro com `json.dumps(..., indent=2)`.',
               '- Os três splits preservam a atribuição SWWC; o índice SWPC reúne os três splits SWPC. Isso permite construir a representação, mas exige decidir o protocolo de avaliação antes do treinamento.',
               '- `swpc_alternatives` preserva todas as alternativas, inclusive suas origens; nenhuma é selecionada nesta etapa.',
               '- A expansão usa caracteres Unicode individuais; chaves SWPC multicaractere não são utilizadas como substitutas de sequências.',
               '']
    (OUT_DIR / 'coverage_report.md').write_text('\n'.join(report), encoding='utf-8')

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f'\nArquivos gerados em {OUT_DIR}/')
    for path in sorted(OUT_DIR.iterdir()):
        if path.is_file():
            print(' -', path.name)


if __name__ == '__main__':
    main()
