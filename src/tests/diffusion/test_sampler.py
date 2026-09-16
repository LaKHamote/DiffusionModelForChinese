import pytest
import torch
from torch import nn

from src.diffusion.sampler import (
    MaskReverseSampler,
    ReverseSamplerError,
)
from src.diffusion.schedule import LinearMaskSchedule


PAD_ID = 0
MASK_ID = 1
END_ID = 2
A_ID = 3
B_ID = 4
C_ID = 5

VOCAB_SIZE = 6


class OracleModel(nn.Module):
    def __init__(
        self,
        target_ids: torch.Tensor,
    ) -> None:
        super().__init__()
        self.register_buffer(
            "target_ids",
            target_ids,
        )

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        logits = torch.full(
            (
                *x_t.shape,
                VOCAB_SIZE,
            ),
            -1e9,
            device=x_t.device,
        )

        logits.scatter_(
            dim=-1,
            index=self.target_ids[
                :x_t.shape[0],
                :x_t.shape[1],
            ].unsqueeze(-1),
            value=0.0,
        )

        return logits


def make_sampler() -> MaskReverseSampler:
    return MaskReverseSampler(
        schedule=LinearMaskSchedule(),
        vocab_size=VOCAB_SIZE,
        candidate_ids=(
            END_ID,
            A_ID,
            B_ID,
            C_ID,
        ),
        mask_id=MASK_ID,
        pad_id=PAD_ID,
    )


def describe_mask_reverse_sampler() -> None:

    def context_reverse_process() -> None:

        def it_reconstructs_clean_candidates_from_all_mask() -> None:
            sampler = make_sampler()

            target = torch.tensor(
                [
                    [
                        A_ID,
                        B_ID,
                        C_ID,
                        END_ID,
                        PAD_ID,
                        PAD_ID,
                    ]
                ],
                dtype=torch.long,
            )

            attention_mask = torch.tensor(
                [
                    [
                        True,
                        True,
                        True,
                        True,
                        False,
                        False,
                    ]
                ]
            )

            model = OracleModel(
                target
            )

            generator = torch.Generator()
            generator.manual_seed(42)

            result = sampler.sample(
                model=model,
                attention_mask=attention_mask,
                steps=10,
                generator=generator,
            )

            assert torch.equal(
                result.x0,
                target,
            )

        def it_finishes_with_no_active_mask_tokens() -> None:
            sampler = make_sampler()

            target = torch.tensor(
                [
                    [
                        A_ID,
                        B_ID,
                        END_ID,
                    ]
                ],
                dtype=torch.long,
            )

            result = sampler.sample(
                model=OracleModel(target),
                attention_mask=torch.ones(
                    1,
                    3,
                    dtype=torch.bool,
                ),
                steps=5,
            )

            assert not torch.any(
                result.x0 == MASK_ID
            )

        def it_never_modifies_padding_positions() -> None:
            sampler = make_sampler()

            target = torch.tensor(
                [
                    [
                        A_ID,
                        END_ID,
                        PAD_ID,
                        PAD_ID,
                    ]
                ],
                dtype=torch.long,
            )

            attention_mask = torch.tensor(
                [
                    [
                        True,
                        True,
                        False,
                        False,
                    ]
                ]
            )

            result = sampler.sample(
                model=OracleModel(target),
                attention_mask=attention_mask,
                steps=5,
            )

            assert torch.equal(
                result.x0[0, 2:],
                torch.tensor(
                    [
                        PAD_ID,
                        PAD_ID,
                    ]
                ),
            )

    def context_infilling() -> None:

        def it_keeps_known_tokens_fixed_even_against_the_model() -> None:
            sampler = make_sampler()

            # The model "wants" to write B/C everywhere, but positions 0
            # and 3 are clamped as known -- they must survive unchanged
            # through every reverse step.
            model_target = torch.tensor(
                [
                    [
                        B_ID,
                        B_ID,
                        C_ID,
                        C_ID,
                    ]
                ],
                dtype=torch.long,
            )

            attention_mask = torch.ones(
                1,
                4,
                dtype=torch.bool,
            )

            known_tokens = torch.tensor(
                [
                    [
                        A_ID,
                        PAD_ID,
                        PAD_ID,
                        END_ID,
                    ]
                ],
                dtype=torch.long,
            )

            known_mask = torch.tensor(
                [
                    [
                        True,
                        False,
                        False,
                        True,
                    ]
                ]
            )

            generator = torch.Generator()
            generator.manual_seed(42)

            result = sampler.sample(
                model=OracleModel(model_target),
                attention_mask=attention_mask,
                steps=10,
                generator=generator,
                known_tokens=known_tokens,
                known_mask=known_mask,
            )

            assert torch.equal(
                result.x0,
                torch.tensor(
                    [
                        [
                            A_ID,
                            B_ID,
                            C_ID,
                            END_ID,
                        ]
                    ]
                ),
            )

        def it_rejects_known_tokens_without_known_mask() -> None:
            sampler = make_sampler()

            with pytest.raises(
                ReverseSamplerError
            ):
                sampler.sample(
                    model=OracleModel(
                        torch.tensor([[A_ID]])
                    ),
                    attention_mask=torch.ones(
                        1,
                        1,
                        dtype=torch.bool,
                    ),
                    steps=2,
                    known_tokens=torch.tensor(
                        [[A_ID]]
                    ),
                )

        def it_rejects_known_mask_over_padding() -> None:
            sampler = make_sampler()

            with pytest.raises(
                ReverseSamplerError
            ):
                sampler.sample(
                    model=OracleModel(
                        torch.tensor([[A_ID, PAD_ID]])
                    ),
                    attention_mask=torch.tensor(
                        [[True, False]]
                    ),
                    steps=2,
                    known_tokens=torch.tensor(
                        [[A_ID, A_ID]]
                    ),
                    known_mask=torch.tensor(
                        [[True, True]]
                    ),
                )

        def it_rejects_mask_id_as_a_known_token() -> None:
            sampler = make_sampler()

            with pytest.raises(
                ReverseSamplerError
            ):
                sampler.sample(
                    model=OracleModel(
                        torch.tensor([[A_ID]])
                    ),
                    attention_mask=torch.ones(
                        1,
                        1,
                        dtype=torch.bool,
                    ),
                    steps=2,
                    known_tokens=torch.tensor(
                        [[MASK_ID]]
                    ),
                    known_mask=torch.ones(
                        1,
                        1,
                        dtype=torch.bool,
                    ),
                )

    def context_reveal_schedule() -> None:

        def it_has_monotonically_fewer_masks() -> None:
            sampler = make_sampler()

            target = torch.tensor(
                [
                    [
                        A_ID,
                        B_ID,
                        C_ID,
                        END_ID,
                    ]
                ],
                dtype=torch.long,
            )

            generator = torch.Generator()
            generator.manual_seed(42)

            result = sampler.sample(
                model=OracleModel(target),
                attention_mask=torch.ones(
                    1,
                    4,
                    dtype=torch.bool,
                ),
                steps=10,
                generator=generator,
            )

            assert result.remaining_masks[0] == 4
            assert result.remaining_masks[-1] == 0

            assert all(
                later <= earlier
                for earlier, later in zip(
                    result.remaining_masks[:-1],
                    result.remaining_masks[1:],
                    strict=True,
                )
            )

        def it_reveals_everything_in_a_single_step() -> None:
            sampler = make_sampler()

            target = torch.tensor(
                [
                    [
                        A_ID,
                        B_ID,
                        END_ID,
                    ]
                ],
                dtype=torch.long,
            )

            result = sampler.sample(
                model=OracleModel(target),
                attention_mask=torch.ones(
                    1,
                    3,
                    dtype=torch.bool,
                ),
                steps=1,
            )

            assert result.remaining_masks == (
                3,
                0,
            )

    def context_model_mode() -> None:

        def it_restores_training_mode() -> None:
            sampler = make_sampler()

            target = torch.tensor(
                [
                    [
                        A_ID,
                        END_ID,
                    ]
                ],
                dtype=torch.long,
            )

            model = OracleModel(target)
            model.train()

            sampler.sample(
                model=model,
                attention_mask=torch.ones(
                    1,
                    2,
                    dtype=torch.bool,
                ),
                steps=2,
            )

            assert model.training

    def context_candidate_space() -> None:

        def it_rejects_mask_as_candidate() -> None:
            with pytest.raises(
                ReverseSamplerError
            ):
                MaskReverseSampler(
                    schedule=LinearMaskSchedule(),
                    vocab_size=VOCAB_SIZE,
                    candidate_ids=(
                        MASK_ID,
                        A_ID,
                    ),
                    mask_id=MASK_ID,
                    pad_id=PAD_ID,
                )

        def it_rejects_pad_as_candidate() -> None:
            with pytest.raises(
                ReverseSamplerError
            ):
                MaskReverseSampler(
                    schedule=LinearMaskSchedule(),
                    vocab_size=VOCAB_SIZE,
                    candidate_ids=(
                        PAD_ID,
                        A_ID,
                    ),
                    mask_id=MASK_ID,
                    pad_id=PAD_ID,
                )

    def context_invalid_inputs() -> None:

        def it_rejects_non_boolean_attention_mask() -> None:
            sampler = make_sampler()

            with pytest.raises(
                ReverseSamplerError
            ):
                sampler.sample(
                    model=OracleModel(
                        torch.tensor(
                            [[A_ID]]
                        )
                    ),
                    attention_mask=torch.ones(
                        1,
                        1,
                    ),
                    steps=2,
                )

        def it_rejects_empty_examples() -> None:
            sampler = make_sampler()

            with pytest.raises(
                ReverseSamplerError
            ):
                sampler.sample(
                    model=OracleModel(
                        torch.tensor(
                            [[PAD_ID]]
                        )
                    ),
                    attention_mask=torch.zeros(
                        1,
                        1,
                        dtype=torch.bool,
                    ),
                    steps=2,
                )

        def it_rejects_non_positive_step_count() -> None:
            sampler = make_sampler()

            with pytest.raises(
                ReverseSamplerError
            ):
                sampler.sample(
                    model=OracleModel(
                        torch.tensor(
                            [[A_ID]]
                        )
                    ),
                    attention_mask=torch.ones(
                        1,
                        1,
                        dtype=torch.bool,
                    ),
                    steps=0,
                )
