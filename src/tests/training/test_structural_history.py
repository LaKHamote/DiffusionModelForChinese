from src.training.run import (
    StructuralEvaluation,
    best_structural_evaluation,
    read_structural_history,
    write_structural_history,
)


def describe_structural_history() -> None:

    def context_roundtrip() -> None:

        def it_preserves_structural_evaluations(
            tmp_path,
        ) -> None:
            evaluations = (
                StructuralEvaluation(
                    epoch=5,
                    sample_count=300,
                    valid_count=210,
                    valid_sv=0.7,
                    clipped_reveal_probabilities=0,
                ),
                StructuralEvaluation(
                    epoch=10,
                    sample_count=300,
                    valid_count=240,
                    valid_sv=0.8,
                    clipped_reveal_probabilities=0,
                ),
            )

            path = (
                tmp_path
                / "structural_history.json"
            )

            write_structural_history(
                path,
                evaluations,
            )

            loaded = read_structural_history(
                path
            )

            assert loaded == evaluations

    def context_checkpoint_selection() -> None:

        def it_selects_the_highest_validation_sv() -> None:
            evaluations = (
                StructuralEvaluation(
                    epoch=5,
                    sample_count=300,
                    valid_count=225,
                    valid_sv=0.75,
                    clipped_reveal_probabilities=0,
                ),
                StructuralEvaluation(
                    epoch=10,
                    sample_count=300,
                    valid_count=240,
                    valid_sv=0.8,
                    clipped_reveal_probabilities=0,
                ),
                StructuralEvaluation(
                    epoch=15,
                    sample_count=300,
                    valid_count=237,
                    valid_sv=0.79,
                    clipped_reveal_probabilities=0,
                ),
            )

            best = best_structural_evaluation(
                evaluations
            )

            assert best is not None
            assert best.epoch == 10
            assert best.valid_sv == 0.8

        def it_prefers_the_earliest_epoch_on_a_tie() -> None:
            evaluations = (
                StructuralEvaluation(
                    epoch=10,
                    sample_count=300,
                    valid_count=240,
                    valid_sv=0.8,
                    clipped_reveal_probabilities=0,
                ),
                StructuralEvaluation(
                    epoch=15,
                    sample_count=300,
                    valid_count=240,
                    valid_sv=0.8,
                    clipped_reveal_probabilities=0,
                ),
            )

            best = best_structural_evaluation(
                evaluations
            )

            assert best is not None
            assert best.epoch == 10
