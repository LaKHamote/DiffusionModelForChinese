import pytest
import torch

from src.diffusion.time import (
    TimeSamplingError,
    UniformTimeSampler,
)


def describe_uniform_time_sampler() -> None:

    def context_valid_sampling() -> None:

        def it_returns_one_time_per_example() -> None:
            sampler = UniformTimeSampler(
                epsilon=1e-4,
            )

            t = sampler.sample(
                batch_size=8,
            )

            assert t.shape == (8,)

        def it_samples_inside_the_safe_interval() -> None:
            epsilon = 0.1

            sampler = UniformTimeSampler(
                epsilon=epsilon,
            )

            t = sampler.sample(
                batch_size=10_000,
            )

            assert torch.all(
                t >= epsilon
            )

            assert torch.all(
                t < 1.0 - epsilon
            )

        def it_uses_the_requested_dtype() -> None:
            sampler = UniformTimeSampler(
                epsilon=1e-4,
            )

            t = sampler.sample(
                batch_size=4,
                dtype=torch.float64,
            )

            assert t.dtype == torch.float64

        def it_is_reproducible_with_a_seeded_generator() -> None:
            sampler = UniformTimeSampler(
                epsilon=1e-4,
            )

            first_generator = torch.Generator()
            first_generator.manual_seed(42)

            second_generator = torch.Generator()
            second_generator.manual_seed(42)

            first = sampler.sample(
                batch_size=10,
                generator=first_generator,
            )

            second = sampler.sample(
                batch_size=10,
                generator=second_generator,
            )

            assert torch.equal(
                first,
                second,
            )

    def context_distribution() -> None:

        def it_is_centered_near_one_half() -> None:
            sampler = UniformTimeSampler(
                epsilon=0.1,
            )

            generator = torch.Generator()
            generator.manual_seed(42)

            t = sampler.sample(
                batch_size=100_000,
                generator=generator,
            )

            assert t.mean().item() == pytest.approx(
                0.5,
                abs=0.01,
            )

    def context_invalid_epsilon() -> None:

        @pytest.mark.parametrize(
            "epsilon",
            (
                0.0,
                -0.1,
                0.5,
                0.8,
            ),
        )
        def it_rejects_invalid_values(
            epsilon,
        ) -> None:
            with pytest.raises(
                TimeSamplingError
            ):
                UniformTimeSampler(
                    epsilon=epsilon,
                )

    def context_invalid_batch_size() -> None:

        @pytest.mark.parametrize(
            "batch_size",
            (
                0,
                -1,
                True,
            ),
        )
        def it_rejects_invalid_values(
            batch_size,
        ) -> None:
            sampler = UniformTimeSampler(
                epsilon=1e-4,
            )

            with pytest.raises(
                TimeSamplingError
            ):
                sampler.sample(
                    batch_size=batch_size,
                )

    def context_invalid_dtype() -> None:

        def it_rejects_integer_dtype() -> None:
            sampler = UniformTimeSampler(
                epsilon=1e-4,
            )

            with pytest.raises(
                TimeSamplingError
            ):
                sampler.sample(
                    batch_size=4,
                    dtype=torch.long,
                )
