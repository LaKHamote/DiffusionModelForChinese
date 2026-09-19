import pytest

from src.data.records import GoldExample
from src.encoding.sequence import (
    ModelSequence,
)
from src.encoding.vocabulary import (
    ModelVocabulary,
)
from src.training.batch import (
    TrainingBatchError,
    build_training_batch,
)


def make_example() -> GoldExample:
    return GoldExample(
        word="计算",
        freq=1.0,
        sequence=ModelSequence(
            tokens=(
                "CO-SYN",
                "/",
                "<",
                "计",
                ",",
                "算",
                ">",
                "END",
            ),
            depths=(
                0,
                0,
                0,
                1,
                0,
                1,
                0,
                0,
            ),
        ),
    )


def describe_training_batch() -> None:

    def context_valid_examples() -> None:

        def it_preserves_tokens_depths_and_padding() -> None:
            vocabulary = ModelVocabulary(
                morphemes=(
                    "计",
                    "算",
                )
            )

            batch = build_training_batch(
                (make_example(),),
                vocabulary=vocabulary,
                max_len=10,
            )

            assert batch.x0.shape == (
                1,
                10,
            )

            assert batch.depths.tolist() == [
                [
                    0,
                    0,
                    0,
                    1,
                    0,
                    1,
                    0,
                    0,
                    0,
                    0,
                ]
            ]

            assert (
                batch.attention_mask
                .tolist()
                == [
                    [
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        False,
                        False,
                    ]
                ]
            )

            assert (
                batch.x0[
                    0,
                    -1,
                ].item()
                == vocabulary.pad_id
            )

    def context_unknown_morpheme() -> None:

        def it_rejects_tokens_outside_the_vocabulary() -> None:
            vocabulary = ModelVocabulary(
                morphemes=(
                    "计",
                )
            )

            with pytest.raises(
                TrainingBatchError
            ):
                build_training_batch(
                    (make_example(),),
                    vocabulary=vocabulary,
                    max_len=10,
                )

    def context_non_clean_tokens() -> None:

        def it_rejects_mask_in_x0() -> None:
            example = GoldExample(
                word="bad",
                freq=1.0,
                sequence=ModelSequence(
                    tokens=(
                        "MASK",
                        "END",
                    ),
                    depths=(
                        0,
                        0,
                    ),
                ),
            )

            vocabulary = ModelVocabulary()

            with pytest.raises(
                TrainingBatchError
            ):
                build_training_batch(
                    (example,),
                    vocabulary=vocabulary,
                    max_len=4,
                )
