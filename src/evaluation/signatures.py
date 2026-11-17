from dataclasses import dataclass
from typing import Protocol


LEAF = "LEAF"


class ExpressionLike(Protocol):
    symbol: str
    direction: str | None
    children: tuple["ExpressionLike", ...]


@dataclass(frozen=True)
class StructuralSignature:
    symbol: str
    direction: str | None
    children: tuple["StructuralSignature", ...] = ()


def structural_signature(
    expression: ExpressionLike,
) -> StructuralSignature:
    if not expression.children:
        return StructuralSignature(
            symbol=LEAF,
            direction=None,
        )

    return StructuralSignature(
        symbol=expression.symbol,
        direction=expression.direction,
        children=tuple(
            structural_signature(child)
            for child in expression.children
        ),
    )
