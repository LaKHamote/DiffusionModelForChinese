import pytest

from src.evaluation.error_analysis import (
    ErrorAnalysisError,
    classify_gold_token,
    reconstruction_error_breakdown,
)


MORPHEMES = frozenset(
    {
        "朋",
        "友",
        "交",
        "验",
        "转",
        "化",
        "所以",
    }
)


def describe_classify_gold_token() -> None:

    def context_structural_tokens() -> None:

        @pytest.mark.parametrize(
            ("token", "expected"),
            (
                ("CO-SYN", "operator"),
                ("VC", "operator"),
                ("PRA", "operator"),
                ("/", "direction"),
                ("‡", "direction"),
                ("<", "delimiter"),
                (">", "delimiter"),
                (",", "delimiter"),
                ("[", "delimiter"),
                ("]", "delimiter"),
                ("END", "END"),
                (
                    "{verified}",
                    "reliability",
                ),
            ),
        )
        def it_classifies_structural_tokens(
            token: str,
            expected: str,
        ) -> None:
            assert (
                classify_gold_token(
                    token,
                    morphemes=MORPHEMES,
                )
                == expected
            )

    def context_morphemes() -> None:

        @pytest.mark.parametrize(
            "token",
            (
                "朋",
                "所以",
            ),
        )
        def it_classifies_morphemes(
            token: str,
        ) -> None:
            assert (
                classify_gold_token(
                    token,
                    morphemes=MORPHEMES,
                )
                == "morpheme"
            )


def describe_reconstruction_error_breakdown() -> None:

    def context_mixed_errors() -> None:

        def it_counts_token_and_sequence_errors() -> None:
            references = (
                (
                    "CO-SYN",
                    "/",
                    "<",
                    "朋",
                    ",",
                    "友",
                    ">",
                    "END",
                ),
                (
                    "VC",
                    "/",
                    "<",
                    "转",
                    ",",
                    "化",
                    ">",
                    "END",
                ),
            )

            predictions = (
                (
                    "MH",
                    "‡",
                    "[",
                    "交",
                    ",",
                    "验",
                    ">",
                    "END",
                ),
                (
                    "RC",
                    "/",
                    "<",
                    "转",
                    ",",
                    "化",
                    ">",
                    "END",
                ),
            )

            result = reconstruction_error_breakdown(
                references,
                predictions,
                morphemes=tuple(MORPHEMES),
            )

            assert result.total_token_errors == 6

            assert result.non_exact_sequences == 2

            counts = {
                item.category: (
                    item.token_errors,
                    item.affected_sequences,
                )
                for item in result.categories
            }

            assert counts["operator"] == (
                2,
                2,
            )

            assert counts["direction"] == (
                1,
                1,
            )

            assert counts["delimiter"] == (
                1,
                1,
            )

            assert counts["morpheme"] == (
                2,
                1,
            )

            assert counts["END"] == (
                0,
                0,
            )

    def context_invalid_pairs() -> None:

        def it_rejects_different_sequence_lengths() -> None:
            with pytest.raises(ErrorAnalysisError):
                reconstruction_error_breakdown(
                    (
                        (
                            "朋",
                            "END",
                        ),
                    ),
                    (("朋",),),
                    morphemes=tuple(MORPHEMES),
                )


def describe_swpc_error_classification() -> None:
    from src.domain import DomainKind
    from src.encoding.vocabulary import ModelVocabulary

    def context_swpc_vocabulary() -> None:

        def it_distinguishes_structure_from_content() -> None:
            vocabulary = ModelVocabulary(
                domain=DomainKind.SWPC,
                content_tokens=(
                    "Aa",
                    "Tp↓",
                    "Cc_4",
                ),
            )

            assert classify_gold_token(
                "TB",
                vocabulary=vocabulary,
            ) == "operator"

            assert classify_gold_token(
                "/",
                vocabulary=vocabulary,
            ) == "direction"

            assert classify_gold_token(
                "<",
                vocabulary=vocabulary,
            ) == "delimiter"

            assert classify_gold_token(
                "Aa",
                vocabulary=vocabulary,
            ) == "content"

            assert classify_gold_token(
                "Cc_4",
                vocabulary=vocabulary,
            ) == "content"
