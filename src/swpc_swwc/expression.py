"""Representação de árvores do domínio combinado SWPC-SWWC."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Expression:
    symbol: str
    children: tuple["Expression", ...] = ()
    direction: str | None = None

    @property
    def is_leaf(self) -> bool:
        """Indica se o nó não possui filhos."""
        return not self.children
