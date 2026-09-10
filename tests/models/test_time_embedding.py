import pytest
import torch

from src.models.time_embedding import (
    SinusoidalTimeEmbedding,
    TimeEmbeddingError,
)


def describe_sinusoidal_time_embedding() -> None:

    def context_valid_time() -> None:

        def it_returns_the_expected_shape() -> None:
            embedding = SinusoidalTimeEmbedding(
                32
            )

            result = embedding(
                torch.tensor(
                    [0.1, 0.5, 0.9]
                )
            )

            assert result.shape == (
                3,
                32,
            )

        def it_is_deterministic() -> None:
            embedding = SinusoidalTimeEmbedding(
                32
            )

            t = torch.tensor(
                [0.25, 0.75]
            )

            assert torch.equal(
                embedding(t),
                embedding(t),
            )

        def it_distinguishes_different_times() -> None:
            embedding = SinusoidalTimeEmbedding(
                32
            )

            result = embedding(
                torch.tensor(
                    [0.2, 0.8]
                )
            )

            assert not torch.equal(
                result[0],
                result[1],
            )

        def it_accepts_diffusion_boundaries() -> None:
            embedding = SinusoidalTimeEmbedding(
                32
            )

            result = embedding(
                torch.tensor(
                    [0.0, 1.0]
                )
            )

            assert torch.all(
                torch.isfinite(result)
            )

    def context_invalid_dimension() -> None:

        @pytest.mark.parametrize(
            "dimension",
            (
                0,
                -2,
                31,
            ),
        )
        def it_rejects_invalid_values(
            dimension,
        ) -> None:
            with pytest.raises(
                TimeEmbeddingError
            ):
                SinusoidalTimeEmbedding(
                    dimension
                )
