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
)
from src.swpc.parser import (
    ParseError as SwpcParseError,
)
from src.swpc.parser import (
    parse as parse_swpc,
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
        resolved_domain = DomainKind(
            domain
        )
    except (
        TypeError,
        ValueError,
    ) as error:
        raise ValueError(
            f"unsupported domain {domain!r}"
        ) from error

    if resolved_domain is DomainKind.SWWC:
        return _analyze_swwc(
            tokens
        )

    return _analyze_swpc(
        tokens
    )


def _analyze_swwc(
    tokens: tuple[str, ...],
) -> StructureAnalysis:
    try:
        signature = sequence_signature(
            tokens
        )
    except MetricError:
        return _invalid_analysis()

    operators = _collect_operators(
        signature
    )

    canonical_valid = all(
        operator in CANONICAL_OPERATORS
        for operator in operators
    )

    return StructureAnalysis(
        supported_valid=True,
        canonical_valid=canonical_valid,
        operators=operators,
    )


def _analyze_swpc(
    tokens: tuple[str, ...],
) -> StructureAnalysis:
    if not tokens:
        return _invalid_analysis()

    if tokens[-1] != END_TOKEN:
        return _invalid_analysis()

    if END_TOKEN in tokens[:-1]:
        return _invalid_analysis()

    forbidden = (
        set(
            MODEL_SPECIAL_TOKENS
        )
        - {
            END_TOKEN,
        }
    )

    if (
        set(
            tokens[:-1]
        )
        & forbidden
    ):
        return _invalid_analysis()

    try:
        expression = parse_swpc(
            tokens[:-1]
        )
    except SwpcParseError:
        return _invalid_analysis()

    operators = _collect_operators(
        expression
    )

    # SWPC v1 currently has no narrower "canonical"
    # structural subset analogous to SWWC. The field
    # is retained for API compatibility only: every
    # supported-valid SWPC expression maps to True.
    return StructureAnalysis(
        supported_valid=True,
        canonical_valid=True,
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

    operators = [
        node.symbol
    ]

    for child in node.children:
        operators.extend(
            _collect_operators(
                child
            )
        )

    return tuple(
        operators
    )
