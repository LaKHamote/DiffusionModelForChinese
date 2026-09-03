import math

import torch
from torch import Tensor, nn


class TimeEmbeddingError(ValueError):
    pass


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(
        self,
        dimension: int,
        *,
        scale: float = 1000.0,
        max_period: float = 10_000.0,
    ) -> None:
        super().__init__()

        if (
            isinstance(dimension, bool)
            or not isinstance(dimension, int)
            or dimension <= 0
            or dimension % 2 != 0
        ):
            raise TimeEmbeddingError(
                "dimension must be a positive even integer"
            )

        if not math.isfinite(scale) or scale <= 0:
            raise TimeEmbeddingError(
                "scale must be finite and positive"
            )

        if not math.isfinite(max_period) or max_period <= 1:
            raise TimeEmbeddingError(
                "max_period must be finite and greater than 1"
            )

        half = dimension // 2

        frequencies = torch.exp(
            -math.log(max_period)
            * torch.arange(
                half,
                dtype=torch.float32,
            )
            / half
        )

        self.dimension = dimension
        self.scale = float(scale)

        self.register_buffer(
            "frequencies",
            frequencies,
        )

    def forward(
        self,
        t: Tensor,
    ) -> Tensor:
        if not isinstance(t, Tensor):
            raise TimeEmbeddingError(
                "t must be a torch.Tensor"
            )

        if not t.is_floating_point():
            raise TimeEmbeddingError(
                "t must use a floating dtype"
            )

        if t.ndim != 1:
            raise TimeEmbeddingError(
                "t must have shape [batch]"
            )

        if not torch.all(torch.isfinite(t)):
            raise TimeEmbeddingError(
                "t must be finite"
            )

        if torch.any((t < 0) | (t > 1)):
            raise TimeEmbeddingError(
                "t must be in [0, 1]"
            )

        frequencies = self.frequencies.to(
            dtype=t.dtype,
        )

        angles = (
            t[:, None]
            * self.scale
            * frequencies[None, :]
        )

        return torch.cat(
            (
                torch.sin(angles),
                torch.cos(angles),
            ),
            dim=-1,
        )
