import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from src.models.time_embedding import SinusoidalTimeEmbedding


class TransformerError(ValueError):
    pass


@dataclass(frozen=True)
class TransformerConfig:
    vocab_size: int
    pad_id: int
    max_len: int
    d_model: int
    n_heads: int
    n_layers: int
    ff_dim: int
    dropout: float = 0.1
    time_scale: float = 1000.0

    def __post_init__(self) -> None:
        integer_fields = {
            "vocab_size": self.vocab_size,
            "max_len": self.max_len,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "ff_dim": self.ff_dim,
        }

        for name, value in integer_fields.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise TransformerError(
                    f"{name} must be a positive integer"
                )

        if (
            isinstance(self.pad_id, bool)
            or not isinstance(self.pad_id, int)
            or self.pad_id < 0
            or self.pad_id >= self.vocab_size
        ):
            raise TransformerError(
                "pad_id must be a valid vocabulary id"
            )

        if self.d_model % self.n_heads != 0:
            raise TransformerError(
                "d_model must be divisible by n_heads"
            )

        if self.d_model % 2 != 0:
            raise TransformerError(
                "d_model must be even for time embedding"
            )

        if (
            isinstance(self.dropout, bool)
            or not isinstance(self.dropout, (int, float))
            or not math.isfinite(self.dropout)
            or not 0 <= self.dropout < 1
        ):
            raise TransformerError(
                "dropout must satisfy 0 <= dropout < 1"
            )

        if (
            isinstance(self.time_scale, bool)
            or not isinstance(self.time_scale, (int, float))
            or not math.isfinite(self.time_scale)
            or self.time_scale <= 0
        ):
            raise TransformerError(
                "time_scale must be finite and positive"
            )


class ScoreTransformer(nn.Module):
    def __init__(
        self,
        config: TransformerConfig,
    ) -> None:
        super().__init__()

        self.config = config

        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.d_model,
            padding_idx=config.pad_id,
        )

        self.position_embedding = nn.Embedding(
            config.max_len,
            config.d_model,
        )

        self.time_embedding = SinusoidalTimeEmbedding(
            config.d_model,
            scale=config.time_scale,
        )

        self.time_mlp = nn.Sequential(
            nn.Linear(
                config.d_model,
                config.d_model,
            ),
            nn.SiLU(),
            nn.Linear(
                config.d_model,
                config.d_model,
            ),
        )

        self.input_dropout = nn.Dropout(
            config.dropout
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.ff_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.n_layers,
            norm=nn.LayerNorm(
                config.d_model
            ),
            enable_nested_tensor=False,
        )

        self.output_projection = nn.Linear(
            config.d_model,
            config.vocab_size,
        )

    def forward(
        self,
        x_t: Tensor,
        t: Tensor,
    ) -> Tensor:
        self._validate_inputs(
            x_t=x_t,
            t=t,
        )

        batch_size, sequence_length = (
            x_t.shape
        )

        t = self._batch_time(
            t=t,
            batch_size=batch_size,
        )

        positions = torch.arange(
            sequence_length,
            device=x_t.device,
        )

        hidden = (
            self.token_embedding(x_t)
            + self.position_embedding(
                positions
            )[None, :, :]
        )

        time_condition = self.time_mlp(
            self.time_embedding(
                t.to(
                    dtype=hidden.dtype,
                )
            )
        )

        hidden = (
            hidden
            + time_condition[:, None, :]
        )

        hidden = self.input_dropout(
            hidden
        )

        padding_mask = (
            x_t == self.config.pad_id
        )

        hidden = self.encoder(
            hidden,
            src_key_padding_mask=padding_mask,
        )

        return self.output_projection(
            hidden
        )

    def _batch_time(
        self,
        *,
        t: Tensor,
        batch_size: int,
    ) -> Tensor:
        if t.ndim == 0:
            return t.expand(
                batch_size
            )

        if (
            t.ndim != 1
            or t.shape[0] != batch_size
        ):
            raise TransformerError(
                "t must be scalar or have shape [batch]"
            )

        return t

    def _validate_inputs(
        self,
        *,
        x_t: Tensor,
        t: Tensor,
    ) -> None:
        if not isinstance(x_t, Tensor):
            raise TransformerError(
                "x_t must be a torch.Tensor"
            )

        if x_t.dtype != torch.long:
            raise TransformerError(
                "x_t must use torch.long"
            )

        if x_t.ndim != 2:
            raise TransformerError(
                "x_t must have shape [batch, sequence]"
            )

        if (
            x_t.shape[0] == 0
            or x_t.shape[1] == 0
        ):
            raise TransformerError(
                "x_t cannot have empty dimensions"
            )

        if (
            x_t.shape[1]
            > self.config.max_len
        ):
            raise TransformerError(
                f"sequence length {x_t.shape[1]} "
                f"exceeds max_len={self.config.max_len}"
            )

        if torch.any(
            (x_t < 0)
            | (x_t >= self.config.vocab_size)
        ):
            raise TransformerError(
                "x_t contains invalid token ids"
            )

        if not isinstance(t, Tensor):
            raise TransformerError(
                "t must be a torch.Tensor"
            )

        if not t.is_floating_point():
            raise TransformerError(
                "t must use a floating dtype"
            )

        if t.device != x_t.device:
            raise TransformerError(
                "t and x_t must be on the same device"
            )

        if not torch.all(torch.isfinite(t)):
            raise TransformerError(
                "t must be finite"
            )

        if torch.any((t < 0) | (t > 1)):
            raise TransformerError(
                "t must be in [0, 1]"
            )


def count_trainable_parameters(
    model: nn.Module,
) -> int:
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
