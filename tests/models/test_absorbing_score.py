from types import SimpleNamespace

import torch
from torch import nn

from src.models.absorbing_score import (
    AbsorbingScoreModel,
)


class ZeroBackbone(nn.Module):
    def __init__(
        self,
        vocab_size: int,
    ) -> None:
        super().__init__()

        self.config = SimpleNamespace(
            vocab_size=vocab_size
        )

    def forward(
        self,
        x_t,
        t,
    ):
        return torch.zeros(
            (
                *x_t.shape,
                self.config.vocab_size,
            ),
            dtype=torch.float32,
            device=x_t.device,
        )


def describe_absorbing_score_model() -> None:

    def context_zero_residual() -> None:

        def it_has_the_exact_absorbing_score_mass() -> None:
            candidate_ids = (
                0,
                1,
                2,
                3,
            )

            model = AbsorbingScoreModel(
                backbone=ZeroBackbone(
                    vocab_size=6
                ),
                candidate_ids=candidate_ids,
            )

            x_t = torch.full(
                (
                    4,
                    3,
                ),
                4,
                dtype=torch.long,
            )

            times = torch.tensor(
                [
                    0.2,
                    0.5,
                    0.8,
                    0.999,
                ]
            )

            log_scores = model(
                x_t,
                times,
            )

            candidates = torch.tensor(
                candidate_ids
            )

            score_sum = (
                log_scores
                .index_select(
                    dim=-1,
                    index=candidates,
                )
                .exp()
                .sum(dim=-1)
            )

            rate = 1.0 - 1e-4

            expected = (
                (
                    1.0
                    - rate * times
                )
                / (
                    rate * times
                )
            )

            for row in range(
                x_t.shape[0]
            ):
                torch.testing.assert_close(
                    score_sum[row],
                    expected[row].expand(
                        x_t.shape[1]
                    ),
                    rtol=1e-5,
                    atol=1e-6,
                )

        def it_sets_the_current_state_score_to_one() -> None:
            model = AbsorbingScoreModel(
                backbone=ZeroBackbone(
                    vocab_size=6
                ),
                candidate_ids=(
                    0,
                    1,
                    2,
                    3,
                ),
            )

            x_t = torch.tensor(
                [
                    [4, 4],
                    [4, 4],
                ],
                dtype=torch.long,
            )

            log_scores = model(
                x_t,
                torch.tensor(
                    [
                        0.2,
                        0.8,
                    ]
                ),
            )

            current = log_scores.gather(
                dim=-1,
                index=x_t.unsqueeze(-1),
            )

            torch.testing.assert_close(
                current,
                torch.zeros_like(
                    current
                ),
            )
