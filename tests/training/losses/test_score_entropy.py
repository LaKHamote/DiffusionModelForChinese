import pytest
import torch

from src.diffusion.schedule import LinearMaskSchedule
from src.training.losses.score_entropy import (
    AbsorbingScoreEntropyLoss,
    ScoreEntropyError,
)


VOCAB_SIZE = 6

PAD_ID = 0
MASK_ID = 1
END_ID = 2

CANDIDATE_IDS = (
    2,
    3,
    4,
    5,
)


def make_loss() -> AbsorbingScoreEntropyLoss:
    return AbsorbingScoreEntropyLoss(
        schedule=LinearMaskSchedule(),
        vocab_size=VOCAB_SIZE,
        candidate_ids=CANDIDATE_IDS,
    )


def describe_absorbing_score_entropy_loss() -> None:

    def context_masked_positions() -> None:

        def it_matches_the_closed_form_at_half_time() -> None:
            loss_fn = make_loss()

            log_scores = torch.zeros(
                1,
                1,
                VOCAB_SIZE,
            )

            x0 = torch.tensor(
                [[3]],
                dtype=torch.long,
            )

            masked = torch.tensor(
                [[True]]
            )

            loss = loss_fn(
                log_scores,
                x0,
                masked,
                torch.tensor(0.5),
            )

            rate = 1.0 - 1e-4

            mask_probability = (
                rate * 0.5
            )

            keep_probability = (
                1.0
                - mask_probability
            )

            ratio = (
                keep_probability
                / mask_probability
            )

            hazard = (
                rate
                / keep_probability
            )

            expected = (
                hazard
                * (
                    4.0
                    + ratio
                    * (
                        torch.log(
                            torch.tensor(
                                ratio
                            )
                        ).item()
                        - 1.0
                    )
                )
            )

            assert loss.item() == pytest.approx(
                expected,
                rel=1e-6,
            )

        def it_approaches_zero_at_the_optimum() -> None:
            loss_fn = make_loss()

            log_scores = torch.full(
                (
                    1,
                    1,
                    VOCAB_SIZE,
                ),
                -20.0,
            )

            log_scores[
                0,
                0,
                3,
            ] = 0.0

            x0 = torch.tensor(
                [[3]],
                dtype=torch.long,
            )

            masked = torch.tensor(
                [[True]]
            )

            loss = loss_fn(
                log_scores,
                x0,
                masked,
                torch.tensor(0.5),
            )

            assert loss.item() == pytest.approx(
                0.0,
                abs=1e-6,
            )

        def it_ignores_unmasked_positions() -> None:
            loss_fn = make_loss()

            log_scores = torch.randn(
                1,
                2,
                VOCAB_SIZE,
            )

            x0 = torch.tensor(
                [[3, 4]],
                dtype=torch.long,
            )

            masked = torch.tensor(
                [[False, False]]
            )

            loss = loss_fn(
                log_scores,
                x0,
                masked,
                torch.tensor(0.5),
            )

            assert loss.item() == 0.0

    def context_time_weighting() -> None:

        def it_uses_the_linear_schedule_ratio() -> None:
            loss_fn = make_loss()

            log_scores = torch.zeros(
                1,
                1,
                VOCAB_SIZE,
            )

            x0 = torch.tensor(
                [[3]],
                dtype=torch.long,
            )

            masked = torch.tensor(
                [[True]]
            )

            loss = loss_fn(
                log_scores,
                x0,
                masked,
                torch.tensor(0.25),
            )

            rate = 1.0 - 1e-4

            mask_probability = (
                rate * 0.25
            )

            keep_probability = (
                1.0
                - mask_probability
            )

            ratio = (
                keep_probability
                / mask_probability
            )

            hazard = (
                rate
                / keep_probability
            )

            expected = (
                hazard
                * (
                    4.0
                    + ratio
                    * (
                        torch.log(
                            torch.tensor(
                                ratio
                            )
                        ).item()
                        - 1.0
                    )
                )
            )

            assert loss.item() == pytest.approx(
                expected,
                rel=1e-6,
            )

        def it_supports_different_times_per_example() -> None:
            loss_fn = make_loss()

            log_scores = torch.zeros(
                2,
                1,
                VOCAB_SIZE,
            )

            x0 = torch.tensor(
                [
                    [3],
                    [4],
                ],
                dtype=torch.long,
            )

            masked = torch.tensor(
                [
                    [True],
                    [True],
                ]
            )

            result = loss_fn(
                log_scores,
                x0,
                masked,
                torch.tensor(
                    [0.25, 0.75]
                ),
                reduction="none",
            )

            assert result.shape == (
                2,
                1,
            )

            assert (
                result[0, 0].item()
                != result[1, 0].item()
            )

    def context_candidate_space() -> None:

        def it_excludes_non_candidate_scores_from_the_positive_term() -> None:
            loss_fn = make_loss()

            baseline = torch.zeros(
                1,
                1,
                VOCAB_SIZE,
            )

            changed = baseline.clone()

            changed[
                0,
                0,
                MASK_ID,
            ] = 100.0

            changed[
                0,
                0,
                PAD_ID,
            ] = 100.0

            x0 = torch.tensor(
                [[3]],
                dtype=torch.long,
            )

            masked = torch.tensor(
                [[True]]
            )

            first = loss_fn(
                baseline,
                x0,
                masked,
                torch.tensor(0.5),
            )

            second = loss_fn(
                changed,
                x0,
                masked,
                torch.tensor(0.5),
            )

            torch.testing.assert_close(
                first,
                second,
            )

        def it_rejects_a_masked_target_outside_the_candidate_space() -> None:
            loss_fn = make_loss()

            with pytest.raises(
                ScoreEntropyError
            ):
                loss_fn(
                    torch.zeros(
                        1,
                        1,
                        VOCAB_SIZE,
                    ),
                    torch.tensor(
                        [[PAD_ID]],
                        dtype=torch.long,
                    ),
                    torch.tensor(
                        [[True]]
                    ),
                    torch.tensor(0.5),
                )

    def context_reduction() -> None:

        def it_returns_per_position_loss_when_requested() -> None:
            loss_fn = make_loss()

            result = loss_fn(
                torch.zeros(
                    2,
                    3,
                    VOCAB_SIZE,
                ),
                torch.tensor(
                    [
                        [3, 4, 5],
                        [3, 4, 5],
                    ],
                    dtype=torch.long,
                ),
                torch.tensor(
                    [
                        [True, False, True],
                        [False, True, False],
                    ]
                ),
                torch.tensor(
                    [0.5, 0.5]
                ),
                reduction="none",
            )

            assert result.shape == (
                2,
                3,
            )

            assert result[0, 1].item() == 0.0
            assert result[1, 0].item() == 0.0
            assert result[1, 2].item() == 0.0

        def it_rejects_unknown_reduction() -> None:
            loss_fn = make_loss()

            with pytest.raises(
                ScoreEntropyError
            ):
                loss_fn(
                    torch.zeros(
                        1,
                        1,
                        VOCAB_SIZE,
                    ),
                    torch.tensor(
                        [[3]],
                        dtype=torch.long,
                    ),
                    torch.tensor(
                        [[True]]
                    ),
                    torch.tensor(0.5),
                    reduction="banana",
                )

    def context_invalid_time() -> None:

        def it_rejects_diffusion_boundaries() -> None:
            loss_fn = make_loss()

            with pytest.raises(
                ScoreEntropyError
            ):
                loss_fn(
                    torch.zeros(
                        1,
                        1,
                        VOCAB_SIZE,
                    ),
                    torch.tensor(
                        [[3]],
                        dtype=torch.long,
                    ),
                    torch.tensor(
                        [[True]]
                    ),
                    torch.tensor(0.0),
                )
