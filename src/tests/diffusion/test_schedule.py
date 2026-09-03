import pytest
import torch

from src.diffusion.schedule import (
    LinearMaskSchedule,
    ScheduleError,
)


def describe_linear_mask_schedule() -> None:

    def context_mask_probability() -> None:

        def it_has_clean_and_fully_masked_endpoints() -> None:
            schedule = LinearMaskSchedule()

            t = torch.tensor(
                [0.0, 1.0]
            )

            torch.testing.assert_close(
                schedule.mask_probability(t),
                torch.tensor(
                    [0.0, 1.0]
                ),
            )

        def it_is_linear_in_time() -> None:
            schedule = LinearMaskSchedule()

            t = torch.tensor(
                [0.2, 0.5, 0.8]
            )

            torch.testing.assert_close(
                schedule.mask_probability(t),
                t,
            )

        def it_complements_keep_probability() -> None:
            schedule = LinearMaskSchedule()

            t = torch.tensor(
                [0.1, 0.4, 0.9]
            )

            total = (
                schedule.mask_probability(t)
                + schedule.keep_probability(t)
            )

            torch.testing.assert_close(
                total,
                torch.ones_like(t),
            )

    def context_hazard_rate() -> None:

        def it_matches_the_linear_survival_process() -> None:
            schedule = LinearMaskSchedule()

            t = torch.tensor(
                [0.0, 0.5, 0.75]
            )

            torch.testing.assert_close(
                schedule.hazard_rate(t),
                torch.tensor(
                    [1.0, 2.0, 4.0]
                ),
            )

        def it_rejects_the_singular_endpoint() -> None:
            schedule = LinearMaskSchedule()

            with pytest.raises(ScheduleError):
                schedule.hazard_rate(
                    torch.tensor(1.0)
                )

    def context_reverse_reveal_probability() -> None:

        def it_computes_the_conditional_reveal_probability() -> None:
            schedule = LinearMaskSchedule()

            probability = schedule.reveal_probability(
                current_t=torch.tensor(0.8),
                earlier_t=torch.tensor(0.5),
            )

            torch.testing.assert_close(
                probability,
                torch.tensor(0.375),
            )

        def it_reveals_everything_when_returning_to_zero() -> None:
            schedule = LinearMaskSchedule()

            probability = schedule.reveal_probability(
                current_t=torch.tensor(
                    [0.2, 0.5, 1.0]
                ),
                earlier_t=torch.tensor(0.0),
            )

            torch.testing.assert_close(
                probability,
                torch.ones(3),
            )

        def it_returns_zero_at_the_clean_boundary() -> None:
            schedule = LinearMaskSchedule()

            probability = schedule.reveal_probability(
                current_t=torch.tensor(0.0),
                earlier_t=torch.tensor(0.0),
            )

            torch.testing.assert_close(
                probability,
                torch.tensor(0.0),
            )

        def it_supports_batched_times() -> None:
            schedule = LinearMaskSchedule()

            probability = schedule.reveal_probability(
                current_t=torch.tensor(
                    [1.0, 0.8, 0.5]
                ),
                earlier_t=torch.tensor(
                    [0.8, 0.4, 0.25]
                ),
            )

            torch.testing.assert_close(
                probability,
                torch.tensor(
                    [0.2, 0.5, 0.5]
                ),
            )

        def it_rejects_forward_time_order() -> None:
            schedule = LinearMaskSchedule()

            with pytest.raises(ScheduleError):
                schedule.reveal_probability(
                    current_t=torch.tensor(0.4),
                    earlier_t=torch.tensor(0.6),
                )

    def context_invalid_time() -> None:

        def it_rejects_values_outside_the_unit_interval() -> None:
            schedule = LinearMaskSchedule()

            with pytest.raises(ScheduleError):
                schedule.mask_probability(
                    torch.tensor(-0.1)
                )

            with pytest.raises(ScheduleError):
                schedule.mask_probability(
                    torch.tensor(1.1)
                )

        def it_rejects_integer_time_tensors() -> None:
            schedule = LinearMaskSchedule()

            with pytest.raises(ScheduleError):
                schedule.mask_probability(
                    torch.tensor(1)
                )

    def context_analytic_reverse_scale() -> None:

        def it_combines_with_the_true_score_sum_to_match_reveal_probability() -> None:
            schedule = LinearMaskSchedule()

            current = torch.tensor(0.8)
            earlier = torch.tensor(0.5)

            scale = schedule.reverse_score_scale(
                current_t=current,
                earlier_t=earlier,
            )

            true_score_sum = torch.tensor(
                (1.0 - 0.8) / 0.8
            )

            analytic_reveal = (
                scale
                * true_score_sum
            )

            ideal_reveal = (
                schedule.reveal_probability(
                    current_t=current,
                    earlier_t=earlier,
                )
            )

            torch.testing.assert_close(
                analytic_reveal,
                ideal_reveal,
            )

        def it_has_the_expected_scale() -> None:
            schedule = LinearMaskSchedule()

            scale = schedule.reverse_score_scale(
                current_t=torch.tensor(0.8),
                earlier_t=torch.tensor(0.5),
            )

            torch.testing.assert_close(
                scale,
                torch.tensor(1.5),
            )