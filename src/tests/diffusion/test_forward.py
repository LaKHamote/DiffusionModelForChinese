import pytest
import torch

from src.diffusion.forward import (
    ForwardProcessError,
    MaskForwardProcess,
)
from src.diffusion.schedule import LinearMaskSchedule


MASK_ID = 1
PAD_ID = 0


def make_process() -> MaskForwardProcess:
    return MaskForwardProcess(
        schedule=LinearMaskSchedule(),
        mask_id=MASK_ID,
        pad_id=PAD_ID,
    )


def describe_mask_forward_process() -> None:

    def context_clean_boundary() -> None:

        def it_preserves_every_token_at_t_zero() -> None:
            process = make_process()

            x0 = torch.tensor(
                [
                    [5, 6, 7, 8, 0],
                    [9, 10, 11, 0, 0],
                ],
                dtype=torch.long,
            )

            sample = process.sample(
                x0,
                torch.tensor(0.0),
            )

            assert torch.equal(
                sample.x_t,
                x0,
            )

            assert not torch.any(
                sample.masked_positions
            )

    def context_fully_noisy_boundary() -> None:

        def it_masks_every_non_pad_token_at_t_one() -> None:
            process = make_process()

            x0 = torch.tensor(
                [
                    [5, 6, 7, 8, 0],
                    [9, 10, 11, 0, 0],
                ],
                dtype=torch.long,
            )

            sample = process.sample(
                x0,
                torch.tensor(1.0),
            )

            assert torch.equal(
                sample.x_t,
                torch.tensor(
                    [
                        [1, 1, 1, 1, 0],
                        [1, 1, 1, 0, 0],
                    ],
                    dtype=torch.long,
                ),
            )

        def it_never_marks_pad_as_masked() -> None:
            process = make_process()

            x0 = torch.tensor(
                [
                    [5, 6, 0, 0],
                ],
                dtype=torch.long,
            )

            sample = process.sample(
                x0,
                torch.tensor(1.0),
            )

            assert torch.equal(
                sample.masked_positions,
                torch.tensor(
                    [
                        [True, True, False, False],
                    ]
                ),
            )

        def it_masks_end_like_any_other_active_token() -> None:
            process = make_process()

            end_id = 2

            x0 = torch.tensor(
                [
                    [5, 6, end_id, PAD_ID],
                ],
                dtype=torch.long,
            )

            sample = process.sample(
                x0,
                torch.tensor(1.0),
            )

            assert sample.x_t[0, 2].item() == MASK_ID
            assert sample.masked_positions[0, 2].item()

    def context_batched_time() -> None:

        def it_applies_a_different_noise_level_per_example() -> None:
            process = make_process()

            x0 = torch.tensor(
                [
                    [5, 6, 7, 0],
                    [8, 9, 10, 0],
                ],
                dtype=torch.long,
            )

            t = torch.tensor(
                [0.0, 1.0]
            )

            sample = process.sample(
                x0,
                t,
            )

            assert torch.equal(
                sample.x_t[0],
                x0[0],
            )

            assert torch.equal(
                sample.x_t[1],
                torch.tensor(
                    [1, 1, 1, 0],
                    dtype=torch.long,
                ),
            )

    def context_intermediate_time() -> None:

        def it_is_reproducible_with_the_same_generator_seed() -> None:
            process = make_process()

            x0 = torch.arange(
                10,
                110,
                dtype=torch.long,
            ).reshape(10, 10)

            first_generator = torch.Generator()
            first_generator.manual_seed(42)

            second_generator = torch.Generator()
            second_generator.manual_seed(42)

            first = process.sample(
                x0,
                torch.tensor(0.5),
                generator=first_generator,
            )

            second = process.sample(
                x0,
                torch.tensor(0.5),
                generator=second_generator,
            )

            assert torch.equal(
                first.x_t,
                second.x_t,
            )

            assert torch.equal(
                first.masked_positions,
                second.masked_positions,
            )

        def it_masks_some_but_not_all_positions() -> None:
            process = make_process()

            x0 = torch.arange(
                10,
                1010,
                dtype=torch.long,
            ).reshape(10, 100)

            generator = torch.Generator()
            generator.manual_seed(42)

            sample = process.sample(
                x0,
                torch.tensor(0.5),
                generator=generator,
            )

            masked_count = (
                sample.masked_positions
                .sum()
                .item()
            )

            assert 400 < masked_count < 600

    def context_input_integrity() -> None:

        def it_does_not_mutate_x0() -> None:
            process = make_process()

            x0 = torch.tensor(
                [
                    [5, 6, 7, 0],
                ],
                dtype=torch.long,
            )

            original = x0.clone()

            process.sample(
                x0,
                torch.tensor(1.0),
            )

            assert torch.equal(
                x0,
                original,
            )

        def it_returns_a_boolean_mask_with_the_same_shape() -> None:
            process = make_process()

            x0 = torch.tensor(
                [
                    [5, 6, 7],
                    [8, 9, 10],
                ],
                dtype=torch.long,
            )

            sample = process.sample(
                x0,
                torch.tensor(0.5),
            )

            assert (
                sample.masked_positions.shape
                == x0.shape
            )

            assert (
                sample.masked_positions.dtype
                == torch.bool
            )

    def context_invalid_clean_state() -> None:

        def it_rejects_existing_mask_tokens() -> None:
            process = make_process()

            x0 = torch.tensor(
                [
                    [5, MASK_ID, 7],
                ],
                dtype=torch.long,
            )

            with pytest.raises(
                ForwardProcessError
            ):
                process.sample(
                    x0,
                    torch.tensor(0.5),
                )

        def it_rejects_non_long_token_ids() -> None:
            process = make_process()

            with pytest.raises(
                ForwardProcessError
            ):
                process.sample(
                    torch.tensor(
                        [[5.0, 6.0]]
                    ),
                    torch.tensor(0.5),
                )

        def it_rejects_non_batched_input() -> None:
            process = make_process()

            with pytest.raises(
                ForwardProcessError
            ):
                process.sample(
                    torch.tensor(
                        [5, 6, 7],
                        dtype=torch.long,
                    ),
                    torch.tensor(0.5),
                )

    def context_invalid_time_shape() -> None:

        def it_rejects_batch_size_mismatch() -> None:
            process = make_process()

            x0 = torch.tensor(
                [
                    [5, 6],
                    [7, 8],
                ],
                dtype=torch.long,
            )

            with pytest.raises(
                ForwardProcessError
            ):
                process.sample(
                    x0,
                    torch.tensor(
                        [0.2, 0.4, 0.6]
                    ),
                )

        def it_rejects_matrix_shaped_time() -> None:
            process = make_process()

            x0 = torch.tensor(
                [
                    [5, 6],
                    [7, 8],
                ],
                dtype=torch.long,
            )

            with pytest.raises(
                ForwardProcessError
            ):
                process.sample(
                    x0,
                    torch.tensor(
                        [
                            [0.2],
                            [0.4],
                        ]
                    ),
                )

    def context_configuration() -> None:

        def it_rejects_equal_mask_and_pad_ids() -> None:
            with pytest.raises(
                ForwardProcessError
            ):
                MaskForwardProcess(
                    schedule=LinearMaskSchedule(),
                    mask_id=1,
                    pad_id=1,
                )
