from dataclasses import dataclass

from src.swwc.expression import Expression


LEAF = "LEAF"


@dataclass(frozen=True)
class StructuralSignature:
    symbol: str
    direction: str | None
    children: tuple["StructuralSignature", ...] = ()


def structural_signature(
    expression: Expression,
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
