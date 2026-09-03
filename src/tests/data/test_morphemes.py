from src.data.morphemes import (
    build_morpheme_inventory,
)
from src.data.records import GoldExample
from src.encoding.sequence import ModelSequence


def describe_morpheme_inventory() -> None:

    def context_frequency_ordering() -> None:

        def it_orders_by_frequency_then_token() -> None:
            examples = (
                GoldExample(
                    word="one",
                    freq=1.0,
                    sequence=ModelSequence(
                        tokens=(
                            "CO",
                            "/",
                            "<",
                            "a",
                            ",",
                            "b",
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
                ),
                GoldExample(
                    word="two",
                    freq=1.0,
                    sequence=ModelSequence(
                        tokens=(
                            "CO",
                            "/",
                            "<",
                            "a",
                            ",",
                            "c",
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
                ),
            )

            assert build_morpheme_inventory(
                examples
            ) == (
                "a",
                "b",
                "c",
            )

    def context_size_limit() -> None:

        def it_can_limit_the_inventory() -> None:
            example = GoldExample(
                word="one",
                freq=1.0,
                sequence=ModelSequence(
                    tokens=(
                        "CO",
                        "/",
                        "<",
                        "a",
                        ",",
                        "b",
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

            assert build_morpheme_inventory(
                (example,),
                max_size=1,
            ) == (
                "a",
            )
