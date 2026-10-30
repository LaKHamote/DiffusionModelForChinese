"""Análise da validade estrutural dos domínios."""

from dataclasses import dataclass
from typing import Protocol

from src.domain import DomainKind
from src.encoding.tokens import (
    END_TOKEN,
    MODEL_SPECIAL_TOKENS,
)
from src.evaluation.metrics import (
    MetricError,
    sequence_signature,
)
from src.swwc.symbols import (
    CANONICAL_OPERATORS,
    SUPPORTED_OPERATORS as SWWC_OPERATORS,
)
from src.swpc.parser import (
    ParseError as SwpcParseError,
    parse as parse_swpc,
)
from src.swpc_swwc.parser import (
    ParseError as CombinedParseError,
    parse as parse_combined,
)


class StructuralNode(Protocol):
    symbol: str
    children: tuple["StructuralNode", ...]


@dataclass(frozen=True)
class StructureAnalysis:
    supported_valid: bool
    canonical_valid: bool
    operators: tuple[str, ...]


def analyze_structure(
    tokens: tuple[str, ...],
    *,
    domain: DomainKind | str = DomainKind.SWWC,
) -> StructureAnalysis:
    try:
        resolved_domain = DomainKind(domain)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"unsupported domain {domain!r}"
        ) from error

    if resolved_domain is DomainKind.SWWC:
        return _analyze_swwc(tokens)

    if resolved_domain is DomainKind.SWPC:
        return _analyze_swpc(tokens)

    if resolved_domain is DomainKind.SWPC_SWWC:
        return _analyze_combined(tokens)

    raise ValueError(
        f"unsupported domain {resolved_domain!r}"
    )


def _analyze_swwc(
    tokens: tuple[str, ...],
) -> StructureAnalysis:
    try:
        signature = sequence_signature(tokens)
    except MetricError:
        return _invalid_analysis()

    operators = _collect_operators(signature)

    canonical_valid = all(
        operator in CANONICAL_OPERATORS
        for operator in operators
    )

    return StructureAnalysis(
        supported_valid=True,
        canonical_valid=canonical_valid,
        operators=operators,
    )


def _valid_sequence_boundary(
    tokens: tuple[str, ...],
) -> bool:
    """Verifica END e ausência de tokens especiais internos."""

    if not tokens or tokens[-1] != END_TOKEN:
        return False

    if END_TOKEN in tokens[:-1]:
        return False

    forbidden = set(MODEL_SPECIAL_TOKENS) - {END_TOKEN}

    return not bool(set(tokens[:-1]) & forbidden)


def _analyze_swpc(
    tokens: tuple[str, ...],
) -> StructureAnalysis:
    if not _valid_sequence_boundary(tokens):
        return _invalid_analysis()

    try:
        expression = parse_swpc(tokens[:-1])
    except SwpcParseError:
        return _invalid_analysis()

    operators = _collect_operators(expression)

    # SWPC v1 não distingue validade canônica
    # de validade suportada.
    return StructureAnalysis(
        supported_valid=True,
        canonical_valid=True,
        operators=operators,
    )


def _analyze_combined(
    tokens: tuple[str, ...],
) -> StructureAnalysis:
    """Avalia a gramática hierárquica SWPC-SWWC."""

    if not _valid_sequence_boundary(tokens):
        return _invalid_analysis()

    try:
        expression = parse_combined(tokens[:-1])
    except CombinedParseError:
        return _invalid_analysis()

    operators = _collect_operators(expression)

    # Apenas os operadores da camada SWWC podem
    # tornar uma estrutura suportada não canônica.
    #
    # Operadores SWPC e MSEQ são neutros nessa
    # classificação.
    canonical_valid = all(
        operator not in SWWC_OPERATORS
        or operator in CANONICAL_OPERATORS
        for operator in operators
    )

    return StructureAnalysis(
        supported_valid=True,
        canonical_valid=canonical_valid,
        operators=operators,
    )


def _invalid_analysis() -> StructureAnalysis:
    return StructureAnalysis(
        supported_valid=False,
        canonical_valid=False,
        operators=(),
    )


def _collect_operators(
    node: StructuralNode,
) -> tuple[str, ...]:
    if not node.children:
        return ()

    operators = [node.symbol]

    for child in node.children:
        operators.extend(
            _collect_operators(child)
        )

    return tuple(operators)
