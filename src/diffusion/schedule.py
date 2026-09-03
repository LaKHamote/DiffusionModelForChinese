import torch
from torch import Tensor


class ScheduleError(ValueError):
    pass


class LinearMaskSchedule:
    def mask_probability(
        self,
        t: Tensor,
    ) -> Tensor:
        _validate_time(t)
        return t

    def keep_probability(
        self,
        t: Tensor,
    ) -> Tensor:
        return 1.0 - self.mask_probability(t)

    def hazard_rate(
        self,
        t: Tensor,
    ) -> Tensor:
        _validate_time(t)

        if torch.any(t >= 1):
            raise ScheduleError(
                "hazard rate is defined only for t < 1"
            )

        return 1.0 / (1.0 - t)

    def reveal_probability(
        self,
        current_t: Tensor,
        earlier_t: Tensor,
    ) -> Tensor:
        current_t, earlier_t = torch.broadcast_tensors(
            current_t,
            earlier_t,
        )

        _validate_transition(
            current_t,
            earlier_t,
        )

        current_mask = self.mask_probability(
            current_t
        )
        earlier_mask = self.mask_probability(
            earlier_t
        )

        return torch.where(
            current_mask > 0,
            (
                current_mask
                - earlier_mask
            )
            / current_mask,
            torch.zeros_like(current_mask),
        )

    def reverse_score_scale(
        self,
        current_t: Tensor,
        earlier_t: Tensor,
    ) -> Tensor:
        current_t, earlier_t = torch.broadcast_tensors(
            current_t,
            earlier_t,
        )

        _validate_transition(
            current_t,
            earlier_t,
        )

        current_keep = self.keep_probability(
            current_t
        )

        if torch.any(current_keep <= 0):
            raise ScheduleError(
                "analytic reverse scale requires current_t < 1"
            )

        mask_delta = (
            self.mask_probability(current_t)
            - self.mask_probability(earlier_t)
        )

        return (
            mask_delta
            / current_keep
        )


def _validate_transition(
    current_t: Tensor,
    earlier_t: Tensor,
) -> None:
    _validate_time(current_t)
    _validate_time(earlier_t)

    if torch.any(
        earlier_t > current_t
    ):
        raise ScheduleError(
            "earlier_t cannot exceed current_t"
        )


def _validate_time(
    t: Tensor,
) -> None:
    if not isinstance(t, Tensor):
        raise ScheduleError(
            "time must be a torch.Tensor"
        )

    if not t.is_floating_point():
        raise ScheduleError(
            "time tensor must use a floating dtype"
        )

    if not torch.all(
        torch.isfinite(t)
    ):
        raise ScheduleError(
            "time must be finite"
        )

    if torch.any(
        (t < 0)
        | (t > 1)
    ):
        raise ScheduleError(
            "time must be in [0, 1]"
        )
