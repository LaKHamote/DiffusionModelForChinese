from dataclasses import dataclass

from src.evaluation.metrics import (
    MetricError,
    sequence_signature,
)
from src.evaluation.signatures import StructuralSignature
from src.swwc.symbols import CANONICAL_OPERATORS


@dataclass(frozen=True)
class StructureAnalysis:
    supported_valid: bool
    canonical_valid: bool
    operators: tuple[str, ...]


def analyze_structure(
    tokens: tuple[str, ...],
) -> StructureAnalysis:
    try:
        signature = sequence_signature(
            tokens
        )
    except MetricError:
        return StructureAnalysis(
            supported_valid=False,
            canonical_valid=False,
            operators=(),
        )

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


def _collect_operators(
    signature: StructuralSignature,
) -> tuple[str, ...]:
    if not signature.children:
        return ()

    operators = [
        signature.symbol
    ]

    for child in signature.children:
        operators.extend(
            _collect_operators(
                child
            )
        )

    return tuple(
        operators
    )
