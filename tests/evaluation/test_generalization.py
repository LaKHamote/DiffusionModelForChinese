from src.evaluation.generalization import (
    build_training_structure_profile,
    classify_structural_novelty,
    observe_structure,
)


def binary(
    operator: str,
):
    return (
        operator,
        "/",
        "<",
        "甲",
        ",",
        "乙",
        ">",
        "END",
    )


def nested(
    outer: str,
    inner: str,
):
    return (
        outer,
        "[",
        inner,
        "/",
        "<",
        "甲",
        ",",
        "乙",
        ">",
        "]",
        "END",
    )


def depths(
    tokens,
    maximum: int,
):
    result = [0 for _ in tokens]

    result[len(result) // 2] = maximum

    return tuple(result)


def describe_structural_generalization() -> None:

    def context_training_profile() -> None:

        def it_records_seen_structure() -> None:
            mh = binary("MH")

            lex_suf = nested(
                "LEX",
                "SUF",
            )

            profile = build_training_structure_profile(
                (
                    observe_structure(
                        tokens=mh,
                        depths=depths(
                            mh,
                            1,
                        ),
                    ),
                    observe_structure(
                        tokens=lex_suf,
                        depths=depths(
                            lex_suf,
                            2,
                        ),
                    ),
                )
            )

            assert profile.max_depth == 2

            assert "MH" in (profile.operators)

            assert (
                "LEX",
                "SUF",
            ) in profile.operator_edges

    def context_seen_example() -> None:

        def it_is_not_structurally_novel() -> None:
            train = binary("MH")

            observation = observe_structure(
                tokens=train,
                depths=depths(
                    train,
                    1,
                ),
            )

            profile = build_training_structure_profile((observation,))

            novelty = classify_structural_novelty(
                observation,
                profile,
            )

            assert not novelty.structurally_novel

    def context_novel_depth() -> None:

        def it_detects_greater_depth() -> None:
            tokens = binary("MH")

            train = observe_structure(
                tokens=tokens,
                depths=depths(
                    tokens,
                    1,
                ),
            )

            evaluation = observe_structure(
                tokens=tokens,
                depths=depths(
                    tokens,
                    3,
                ),
            )

            profile = build_training_structure_profile((train,))

            novelty = classify_structural_novelty(
                evaluation,
                profile,
            )

            assert novelty.novel_depth
            assert novelty.structurally_novel

    def context_unseen_operator() -> None:

        def it_detects_operator_novelty() -> None:
            train_tokens = binary("MH")

            eval_tokens = binary("VC")

            profile = build_training_structure_profile(
                (
                    observe_structure(
                        tokens=train_tokens,
                        depths=depths(
                            train_tokens,
                            1,
                        ),
                    ),
                )
            )

            novelty = classify_structural_novelty(
                observe_structure(
                    tokens=eval_tokens,
                    depths=depths(
                        eval_tokens,
                        1,
                    ),
                ),
                profile,
            )

            assert novelty.unseen_operators == ("VC",)

            assert novelty.novel_operator
            assert novelty.structurally_novel

    def context_novel_operator_composition() -> None:

        def it_detects_unseen_parent_child_relation() -> None:
            train_a = nested(
                "LEX",
                "SUF",
            )

            train_b = binary("MH")

            evaluation = nested(
                "LEX",
                "MH",
            )

            profile = build_training_structure_profile(
                (
                    observe_structure(
                        tokens=train_a,
                        depths=depths(
                            train_a,
                            2,
                        ),
                    ),
                    observe_structure(
                        tokens=train_b,
                        depths=depths(
                            train_b,
                            1,
                        ),
                    ),
                )
            )

            novelty = classify_structural_novelty(
                observe_structure(
                    tokens=evaluation,
                    depths=depths(
                        evaluation,
                        2,
                    ),
                ),
                profile,
            )

            assert novelty.unseen_operators == ()

            assert novelty.unseen_operator_edges == (
                (
                    "LEX",
                    "MH",
                ),
            )

            assert novelty.novel_composition
            assert novelty.structurally_novel


def describe_swpc_structural_generalization() -> None:
    from src.domain import DomainKind

    def context_nested_layout() -> None:

        def it_observes_swpc_operator_composition() -> None:
            tokens = (
                "TB",
                "/",
                "<",
                "LR",
                "/",
                "<",
                "Aa",
                ",",
                "Ab",
                ">",
                ",",
                "Ac",
                ">",
                "END",
            )

            token_depths = (
                0,
                0,
                0,
                1,
                1,
                1,
                2,
                1,
                2,
                1,
                0,
                1,
                0,
                0,
            )

            observation = observe_structure(
                tokens=tokens,
                depths=token_depths,
                domain=DomainKind.SWPC,
            )

            assert observation.max_depth == 2
            assert observation.operators == (
                "TB",
                "LR",
            )
            assert observation.operator_edges == (
                (
                    "TB",
                    "LR",
                ),
            )
