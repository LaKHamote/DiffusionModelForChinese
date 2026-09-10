from src.training.config import (
    load_experiment_config,
)


def describe_experiment_config() -> None:

    def context_dev_config() -> None:

        def it_loads_the_project_configuration() -> None:
            config = load_experiment_config(
                "configs/dev.toml"
            )

            assert config.data.vocabulary_scope == "corpus"
            assert config.model.max_len == 30
            assert config.trainer.max_len == 30
            assert config.trainer.epochs == 3
            assert config.evaluation.times == (
                0.2,
                0.5,
                0.8,
            )
            assert (
                config.checkpoint.generation_interval
                == 1
            )

            assert (
                config.checkpoint.generation_steps
                == 50
            )

            assert (
                config.checkpoint.generation_batch_size
                == 64
            )
