import torch
from torch import Tensor


class TimeSamplingError(ValueError):
    pass


class UniformTimeSampler:
    def __init__(
        self,
        *,
        epsilon: float,
    ) -> None:
        if (
            isinstance(epsilon, bool)
            or not isinstance(epsilon, (int, float))
            or not 0 < epsilon < 0.5
        ):
            raise TimeSamplingError(
                "epsilon must satisfy 0 < epsilon < 0.5"
            )

        self.epsilon = float(epsilon)

    def sample(
        self,
        batch_size: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size <= 0
        ):
            raise TimeSamplingError(
                "batch_size must be a positive integer"
            )

        if not dtype.is_floating_point:
            raise TimeSamplingError(
                "dtype must be floating point"
            )

        uniform = torch.rand(
            batch_size,
            device=device,
            dtype=dtype,
            generator=generator,
        )

        return (
            self.epsilon
            + uniform * (1.0 - 2.0 * self.epsilon)
        )
