from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from src.data.records import GoldExample
from src.encoding.candidates import (
    clean_candidate_ids,
)
from src.encoding.depths import (
    PROTOCOL_MAX_STRUCTURAL_DEPTH,
)
from src.encoding.sequence import (
    SequenceError,
    pad,
)
from src.encoding.vocabulary import (
    ModelVocabulary,
    VocabularyError,
)


@dataclass(frozen=True)
class TrainingBatch:
    x0: Tensor
    depths: Tensor
    attention_mask: Tensor


class TrainingBatchError(ValueError):
    pass


def build_training_batch(
    examples: Sequence[GoldExample],
    *,
    vocabulary: ModelVocabulary,
    max_len: int,
    device: torch.device | str | None = None,
) -> TrainingBatch:
    if not examples:
        raise TrainingBatchError(
            "examples cannot be empty"
        )

    if (
        isinstance(max_len, bool)
        or not isinstance(max_len, int)
        or max_len <= 0
    ):
        raise TrainingBatchError(
            "max_len must be a positive integer"
        )

    candidate_ids = frozenset(
        clean_candidate_ids(
            vocabulary
        )
    )

    encoded_rows = []
    depth_rows = []
    attention_rows = []

    for example in examples:
        try:
            padded = pad(
                example.sequence,
                max_len=max_len,
            )

            token_ids = vocabulary.encode(
                padded.tokens,
                strict=True,
            )
        except (
            SequenceError,
            VocabularyError,
        ) as error:
            raise TrainingBatchError(
                f"cannot encode "
                f"{example.word!r}: {error}"
            ) from error

        for position, (
            token_id,
            active,
            depth,
        ) in enumerate(
            zip(
                token_ids,
                padded.attention_mask,
                padded.depths,
                strict=True,
            )
        ):
            if (
                active
                and token_id
                not in candidate_ids
            ):
                raise TrainingBatchError(
                    f"{example.word!r} contains "
                    f"non-clean token "
                    f"{padded.tokens[position]!r} "
                    f"at position {position}"
                )

            if (
                active
                and depth
                > PROTOCOL_MAX_STRUCTURAL_DEPTH
            ):
                raise TrainingBatchError(
                    f"{example.word!r} has "
                    f"depth {depth} at position "
                    f"{position}, exceeding "
                    "protocol maximum "
                    f"{PROTOCOL_MAX_STRUCTURAL_DEPTH}"
                )

        encoded_rows.append(
            token_ids
        )

        depth_rows.append(
            padded.depths
        )

        attention_rows.append(
            padded.attention_mask
        )

    return TrainingBatch(
        x0=torch.tensor(
            encoded_rows,
            dtype=torch.long,
            device=device,
        ),
        depths=torch.tensor(
            depth_rows,
            dtype=torch.long,
            device=device,
        ),
        attention_mask=torch.tensor(
            attention_rows,
            dtype=torch.bool,
            device=device,
        ),
    )
