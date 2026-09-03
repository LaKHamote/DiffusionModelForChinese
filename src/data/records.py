from dataclasses import dataclass

from src.encoding.sequence import ModelSequence


@dataclass(frozen=True)
class GoldExample:
    word: str
    freq: float
    sequence: ModelSequence
