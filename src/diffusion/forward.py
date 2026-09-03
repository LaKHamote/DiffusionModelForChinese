from dataclasses import dataclass

import torch
from torch import Tensor

from src.diffusion.schedule import LinearMaskSchedule


@dataclass(frozen=True)
class ForwardSample:
    x_t: Tensor
    masked_positions: Tensor


class ForwardProcessError(ValueError):
    pass


class MaskForwardProcess:
    def __init__(
        self,
        *,
        schedule: LinearMaskSchedule,
        mask_id: int,
        pad_id: int,
    ) -> None:
        _validate_token_id(mask_id, "mask_id")
        _validate_token_id(pad_id, "pad_id")

        if mask_id == pad_id:
            raise ForwardProcessError(
                "mask_id and pad_id must be different"
            )

        self.schedule = schedule
        self.mask_id = mask_id
        self.pad_id = pad_id

    def sample(
        self,
        x0: Tensor,
        t: Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> ForwardSample:
        self._validate_x0(x0)
        probability = self._batch_probability(
            x0=x0,
            t=t,
        )

        eligible = x0 != self.pad_id

        random = torch.rand(
            x0.shape,
            device=x0.device,
            dtype=probability.dtype,
            generator=generator,
        )

        masked_positions = (
            random < probability[:, None]
        ) & eligible

        x_t = torch.where(
            masked_positions,
            torch.full_like(
                x0,
                self.mask_id,
            ),
            x0,
        )

        return ForwardSample(
            x_t=x_t,
            masked_positions=masked_positions,
        )

    def _batch_probability(
        self,
        *,
        x0: Tensor,
        t: Tensor,
    ) -> Tensor:
        if not isinstance(t, Tensor):
            raise ForwardProcessError(
                "t must be a torch.Tensor"
            )

        if t.device != x0.device:
            raise ForwardProcessError(
                "t and x0 must be on the same device"
            )

        probability = self.schedule.mask_probability(t)

        if probability.ndim == 0:
            return probability.expand(
                x0.shape[0]
            )

        if probability.ndim != 1:
            raise ForwardProcessError(
                "t must be scalar or have shape [batch]"
            )

        if probability.shape[0] != x0.shape[0]:
            raise ForwardProcessError(
                "batched t must match x0 batch size"
            )

        return probability

    def _validate_x0(
        self,
        x0: Tensor,
    ) -> None:
        if not isinstance(x0, Tensor):
            raise ForwardProcessError(
                "x0 must be a torch.Tensor"
            )

        if x0.dtype != torch.long:
            raise ForwardProcessError(
                "x0 must use torch.long token ids"
            )

        if x0.ndim != 2:
            raise ForwardProcessError(
                "x0 must have shape [batch, sequence]"
            )

        if x0.shape[0] == 0 or x0.shape[1] == 0:
            raise ForwardProcessError(
                "x0 cannot have empty dimensions"
            )

        if torch.any(x0 < 0):
            raise ForwardProcessError(
                "x0 cannot contain negative token ids"
            )

        if torch.any(x0 == self.mask_id):
            raise ForwardProcessError(
                "clean x0 cannot already contain MASK"
            )


def _validate_token_id(
    token_id: int,
    name: str,
) -> None:
    if (
        isinstance(token_id, bool)
        or not isinstance(token_id, int)
        or token_id < 0
    ):
        raise ForwardProcessError(
            f"{name} must be a non-negative integer"
        )
