import torch
from torch import Tensor


PROTOCOL_MAX_STRUCTURAL_DEPTH = 5
UNKNOWN_DEPTH_ID = (
    PROTOCOL_MAX_STRUCTURAL_DEPTH + 1
)
DEPTH_VOCAB_SIZE = (
    UNKNOWN_DEPTH_ID + 1
)


class DepthEncodingError(ValueError):
    pass


def noisy_depth_ids(
    depths: Tensor,
    masked_positions: Tensor,
) -> Tensor:
    if (
        not isinstance(depths, Tensor)
        or depths.dtype != torch.long
        or depths.ndim != 2
    ):
        raise DepthEncodingError(
            "depths must be a [batch, sequence] "
            "torch.long tensor"
        )

    if (
        not isinstance(masked_positions, Tensor)
        or masked_positions.dtype != torch.bool
        or masked_positions.shape != depths.shape
    ):
        raise DepthEncodingError(
            "masked_positions must be boolean "
            "with the same shape as depths"
        )

    if (
        masked_positions.device
        != depths.device
    ):
        raise DepthEncodingError(
            "depths and masked_positions "
            "must use the same device"
        )

    if torch.any(
        (depths < 0)
        | (
            depths
            > PROTOCOL_MAX_STRUCTURAL_DEPTH
        )
    ):
        raise DepthEncodingError(
            "clean structural depths must "
            f"be in [0, "
            f"{PROTOCOL_MAX_STRUCTURAL_DEPTH}]"
        )

    return torch.where(
        masked_positions,
        torch.full_like(
            depths,
            UNKNOWN_DEPTH_ID,
        ),
        depths,
    )
