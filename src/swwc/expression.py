from dataclasses import dataclass


@dataclass(frozen=True)
class Expression:
    symbol: str
    children: tuple["Expression", ...] = ()
    direction: str | None = None
