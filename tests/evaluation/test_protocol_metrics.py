import pytest
import torch

from src.evaluation.protocol_metrics import (
    ProtocolMetricError,
    semantic_similarity,
    structural_accuracy,
    structural_generalization,
    structural_validity_rate,
    trap_detection_rate,
)


def describe_structural_accuracy() -> None:

    def context_paired_predictions() -> None:

        def it_uses_exact_sequence_match() -> None:
            references = (
                (
                    "山",
                    "END",
                ),
                (
                    "CO",
                    "/",
                    "<",
                    "山",
                    ",",
                    "河",
                    ">",
                    "END",
                ),
            )

            predictions = (
                (
                    "山",
                    "END",
                ),
                (
                    "CO-SYN",
                    "/",
                    "<",
                    "山",
                    ",",
                    "河",
                    ">",
                    "END",
                ),
            )

            result = structural_accuracy(
                predictions,
                references,
            )

            assert result.correct == 1
            assert result.total == 2
            assert result.rate == 0.5


def describe_structural_generalization() -> None:

    def context_novel_subset() -> None:

        def it_scores_only_novel_examples() -> None:
            references = (
                (
                    "山",
                    "END",
                ),
                (
                    "河",
                    "END",
                ),
                (
                    "人",
                    "END",
                ),
            )

            predictions = (
                (
                    "错",
                    "END",
                ),
                (
                    "河",
                    "END",
                ),
                (
                    "人",
                    "END",
                ),
            )

            result = structural_generalization(
                predictions,
                references,
                (
                    False,
                    True,
                    True,
                ),
            )

            assert result.correct == 2
            assert result.total == 2
            assert result.rate == 1.0

    def context_without_novel_examples() -> None:

        def it_is_undefined() -> None:
            with pytest.raises(ProtocolMetricError):
                structural_generalization(
                    (
                        (
                            "山",
                            "END",
                        ),
                    ),
                    (
                        (
                            "山",
                            "END",
                        ),
                    ),
                    (False,),
                )


def describe_trap_detection_rate() -> None:

    def context_official_trap_cases() -> None:

        def it_counts_correct_detections() -> None:
            result = trap_detection_rate(
                (
                    True,
                    False,
                    True,
                    True,
                )
            )

            assert result.correct == 3
            assert result.total == 4
            assert result.rate == 0.75


def describe_structural_validity_rate() -> None:

    def context_generated_expressions() -> None:

        def it_requires_canonical_swwc_syntax() -> None:
            predictions = (
                (
                    "CO-SYN",
                    "/",
                    "<",
                    "山",
                    ",",
                    "河",
                    ">",
                    "END",
                ),
                (
                    "CO-SYN",
                    "/",
                    "<",
                    "山",
                    ",",
                    "河",
                    "END",
                ),
            )

            result = structural_validity_rate(predictions)

            assert result.correct == 1
            assert result.total == 2
            assert result.rate == 0.5


def describe_semantic_similarity() -> None:

    def context_paired_embeddings() -> None:

        def it_returns_mean_cosine() -> None:
            generated = torch.tensor(
                [
                    [
                        1.0,
                        0.0,
                    ],
                    [
                        0.0,
                        1.0,
                    ],
                ]
            )

            target = torch.tensor(
                [
                    [
                        1.0,
                        0.0,
                    ],
                    [
                        1.0,
                        0.0,
                    ],
                ]
            )

            result = semantic_similarity(
                generated,
                target,
            )

            assert result.total == 2
            assert result.mean_cosine == pytest.approx(0.5)

    def context_zero_vectors() -> None:

        def it_rejects_undefined_cosine() -> None:
            with pytest.raises(ProtocolMetricError):
                semantic_similarity(
                    torch.zeros(
                        (
                            1,
                            2,
                        )
                    ),
                    torch.ones(
                        (
                            1,
                            2,
                        )
                    ),
                )


def describe_swpc_structural_validity_rate() -> None:
    from src.domain import DomainKind

    def context_generated_expressions() -> None:

        def it_scores_swpc_grammar_validity() -> None:
            predictions = (
                (
                    "TB",
                    "/",
                    "<",
                    "Aa",
                    ",",
                    "Ab",
                    ">",
                    "END",
                ),
                (
                    "TB",
                    "/",
                    "<",
                    "Aa",
                    ",",
                    "bad",
                    ">",
                    "END",
                ),
            )

            result = structural_validity_rate(
                predictions,
                domain=DomainKind.SWPC,
            )

            assert result.correct == 1
            assert result.total == 2
            assert result.rate == 0.5
