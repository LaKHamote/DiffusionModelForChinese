import argparse
from dataclasses import dataclass
from pathlib import Path

from src.data.dataset import load_gold_dataset
from src.evaluation.generalization import (
    StructuralNovelty,
    build_training_structure_profile,
    classify_structural_novelty,
    observe_structure,
)
from src.training.config import load_experiment_config


@dataclass(frozen=True)
class ClassifiedExample:
    word: str
    max_depth: int
    novelty: StructuralNovelty


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze structural novelty "
            "relative to the training split."
        )
    )

    parser.add_argument(
        "config",
        nargs="?",
        type=Path,
        default=Path(
            "configs/protocol.toml"
        ),
    )

    args = parser.parse_args()

    config = load_experiment_config(
        args.config
    )

    train = load_gold_dataset(
        config.data.train_path
    )

    valid = load_gold_dataset(
        config.data.valid_path
    )

    test = load_gold_dataset(
        config.data.test_path
    )

    train_observations = tuple(
        observe_structure(
            tokens=example.sequence.tokens,
            depths=example.sequence.depths,
        )
        for example
        in train
    )

    profile = (
        build_training_structure_profile(
            train_observations
        )
    )

    print(
        "TRAIN PROFILE"
    )

    print(
        f"examples={len(train)}"
    )

    print(
        f"max_depth="
        f"{profile.max_depth}"
    )

    print(
        f"signatures="
        f"{len(profile.signature_keys)}"
    )

    print(
        f"operators="
        f"{len(profile.operators)}"
    )

    print(
        f"operator_edges="
        f"{len(profile.operator_edges)}"
    )

    _analyze_split(
        "VALID",
        valid,
        profile,
    )

    _analyze_split(
        "TEST",
        test,
        profile,
    )


def _is_sg_candidate(
    novelty: StructuralNovelty,
) -> bool:
    return (
        novelty.novel_depth
        or novelty.novel_composition
    )


def _analyze_split(
    name,
    examples,
    profile,
) -> None:
    classified = []

    for example in examples:
        observation = (
            observe_structure(
                tokens=example.sequence.tokens,
                depths=example.sequence.depths,
            )
        )

        novelty = (
            classify_structural_novelty(
                observation,
                profile,
            )
        )

        classified.append(
            ClassifiedExample(
                word=example.word,
                max_depth=(
                    observation.max_depth
                ),
                novelty=novelty,
            )
        )

    novel_depth = sum(
        item.novelty.novel_depth
        for item in classified
    )

    novel_signature = sum(
        item.novelty.novel_signature
        for item in classified
    )

    novel_operator = sum(
        item.novelty.novel_operator
        for item in classified
    )

    novel_composition = sum(
        item.novelty.novel_composition
        for item in classified
    )

    sg_candidates = tuple(
        item
        for item in classified
        if _is_sg_candidate(
            item.novelty
        )
    )

    structurally_novel = tuple(
        item
        for item in classified
        if item.novelty.structurally_novel
    )

    print(
        f"\n{name}"
    )

    print(
        f"examples={len(classified)}"
    )

    print(
        f"novel_depth={novel_depth}"
    )

    print(
        f"novel_signature="
        f"{novel_signature}"
    )

    print(
        f"unseen_operator="
        f"{novel_operator}"
    )

    print(
        f"novel_composition="
        f"{novel_composition}"
    )

    print(
        f"sg_candidates="
        f"{len(sg_candidates)}"
    )

    print(
        "structurally_novel_diagnostic="
        f"{len(structurally_novel)}"
    )

    if not structurally_novel:
        return

    print(
        "\nSTRUCTURALLY NOVEL EXAMPLES"
    )

    for item in structurally_novel:
        novelty = item.novelty

        labels = []

        if novelty.novel_depth:
            labels.append(
                "depth"
            )

        if novelty.novel_signature:
            labels.append(
                "signature"
            )

        if novelty.novel_operator:
            labels.append(
                "operator"
            )

        if novelty.novel_composition:
            labels.append(
                "composition"
            )

        details = []

        if novelty.unseen_operators:
            details.append(
                "operators="
                + ",".join(
                    novelty.unseen_operators
                )
            )

        if novelty.unseen_operator_edges:
            details.append(
                "edges="
                + ",".join(
                    f"{parent}->{child}"
                    for parent, child
                    in novelty.unseen_operator_edges
                )
            )

        suffix = (
            " "
            + " ".join(
                details
            )
            if details
            else ""
        )

        sg_candidate = (
            "yes"
            if _is_sg_candidate(
                novelty
            )
            else "no"
        )

        print(
            f"{item.word} "
            f"depth={item.max_depth} "
            f"sg_candidate="
            f"{sg_candidate} "
            f"novel="
            f"{','.join(labels)}"
            f"{suffix}"
        )


if __name__ == "__main__":
    main()
