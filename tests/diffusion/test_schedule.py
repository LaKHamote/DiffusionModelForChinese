import pytest
import torch

from src.diffusion.schedule import (
    LinearMaskSchedule,
    ScheduleError,
)


def describe_linear_mask_schedule() -> None:

    def context_protocol_probability() -> None:

        def it_implements_one_minus_epsilon_times_t() -> None:
            schedule = LinearMaskSchedule(
                epsilon=1e-4
            )

            t = torch.tensor(
                [
                    0.0,
                    0.25,
                    0.5,
                    0.75,
                    1.0,
                ],
                dtype=torch.float64,
            )

            expected = torch.tensor(
                [
                    0.0,
                    0.249975,
                    0.49995,
                    0.749925,
                    0.9999,
                ],
                dtype=torch.float64,
            )

            torch.testing.assert_close(
                schedule.mask_probability(t),
                expected,
                rtol=0.0,
                atol=1e-12,
            )

        def it_preserves_epsilon_at_t1() -> None:
            schedule = LinearMaskSchedule(
                epsilon=1e-4
            )

            result = (
                schedule.keep_probability(
                    torch.tensor(
                        1.0,
                        dtype=torch.float64,
                    )
                )
            )

            assert (
                result.item()
                == pytest.approx(
                    1e-4
                )
            )

    def context_hazard_rate() -> None:

        def it_matches_the_protocol_sigma_derivative() -> None:
            schedule = LinearMaskSchedule(
                epsilon=1e-4
            )

            t = torch.tensor(
                [
                    0.0,
                    0.5,
                    0.75,
                ],
                dtype=torch.float64,
            )

            rate = 0.9999

            expected = (
                rate
                / (
                    1.0
                    - rate * t
                )
            )

            torch.testing.assert_close(
                schedule.hazard_rate(t),
                expected,
            )

        def it_is_finite_at_t1() -> None:
            schedule = LinearMaskSchedule(
                epsilon=1e-4
            )

            result = (
                schedule.hazard_rate(
                    torch.tensor(
                        1.0,
                        dtype=torch.float64,
                    )
                )
            )

            assert (
                result.item()
                == pytest.approx(
                    9999.0
                )
            )

    def context_reveal_probability() -> None:

        def it_matches_the_conditional_mask_process() -> None:
            schedule = LinearMaskSchedule()

            current = torch.tensor(
                0.8,
                dtype=torch.float64,
            )

            earlier = torch.tensor(
                0.5,
                dtype=torch.float64,
            )

            result = (
                schedule.reveal_probability(
                    current_t=current,
                    earlier_t=earlier,
                )
            )

            assert (
                result.item()
                == pytest.approx(
                    0.375
                )
            )

        def it_is_zero_without_time_change() -> None:
            schedule = LinearMaskSchedule()

            t = torch.tensor(
                0.5
            )

            result = (
                schedule.reveal_probability(
                    current_t=t,
                    earlier_t=t,
                )
            )

            assert (
                result.item()
                == pytest.approx(
                    0.0
                )
            )

    def context_reverse_score_scale() -> None:

        def it_uses_the_same_schedule() -> None:
            schedule = LinearMaskSchedule()

            current = torch.tensor(
                0.8,
                dtype=torch.float64,
            )

            earlier = torch.tensor(
                0.5,
                dtype=torch.float64,
            )

            rate = 0.9999

            expected = (
                rate
                * (
                    0.8
                    - 0.5
                )
                / (
                    1.0
                    - rate * 0.8
                )
            )

            result = (
                schedule.reverse_score_scale(
                    current_t=current,
                    earlier_t=earlier,
                )
            )

            assert (
                result.item()
                == pytest.approx(
                    expected
                )
            )

        def it_recovers_the_reveal_probability() -> None:
            schedule = LinearMaskSchedule()

            current = torch.tensor(
                0.8,
                dtype=torch.float64,
            )

            earlier = torch.tensor(
                0.5,
                dtype=torch.float64,
            )

            scale = (
                schedule.reverse_score_scale(
                    current_t=current,
                    earlier_t=earlier,
                )
            )

            true_score_sum = (
                schedule.keep_probability(
                    current
                )
                / schedule.mask_probability(
                    current
                )
            )

            analytic = (
                scale
                * true_score_sum
            )

            expected = (
                schedule.reveal_probability(
                    current_t=current,
                    earlier_t=earlier,
                )
            )

            torch.testing.assert_close(
                analytic,
                expected,
            )

    def context_invalid_transition() -> None:

        def it_rejects_earlier_time_above_current() -> None:
            schedule = LinearMaskSchedule()

            with pytest.raises(
                ScheduleError
            ):
                schedule.reveal_probability(
                    current_t=torch.tensor(
                        0.4
                    ),
                    earlier_t=torch.tensor(
                        0.5
                    ),
                )

    def context_invalid_time() -> None:

        @pytest.mark.parametrize(
            "time",
            (
                -0.1,
                1.1,
            ),
        )
        def it_rejects_out_of_range_time(
            time,
        ) -> None:
            schedule = LinearMaskSchedule()

            with pytest.raises(
                ScheduleError
            ):
                schedule.mask_probability(
                    torch.tensor(
                        time
                    )
                )

        def it_rejects_integer_time() -> None:
            schedule = LinearMaskSchedule()

            with pytest.raises(
                ScheduleError
            ):
                schedule.mask_probability(
                    torch.tensor(
                        1
                    )
                )

    def context_invalid_epsilon() -> None:

        @pytest.mark.parametrize(
            "epsilon",
            (
                0.0,
                -0.1,
                0.5,
                1.0,
                float("inf"),
                float("nan"),
            ),
        )
        def it_rejects_invalid_values(
            epsilon,
        ) -> None:
            with pytest.raises(
                ScheduleError
            ):
                LinearMaskSchedule(
                    epsilon=epsilon
                )
