import torch

from src.encoding.depths import (
    UNKNOWN_DEPTH_ID,
    noisy_depth_ids,
)


def describe_noisy_depth_ids() -> None:

    def context_masked_positions() -> None:

        def it_hides_the_gold_depth() -> None:
            depths = torch.tensor(
                [
                    [
                        0,
                        1,
                        2,
                        0,
                    ]
                ],
                dtype=torch.long,
            )

            masked = torch.tensor(
                [
                    [
                        False,
                        True,
                        False,
                        True,
                    ]
                ]
            )

            result = noisy_depth_ids(
                depths,
                masked,
            )

            assert result.tolist() == [
                [
                    0,
                    UNKNOWN_DEPTH_ID,
                    2,
                    UNKNOWN_DEPTH_ID,
                ]
            ]
