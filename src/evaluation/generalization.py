from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from src.evaluation.metrics import MetricError, sequence_signature


class StructuralGeneralizationError(ValueError):
    pass


@dataclass(frozen=True)
class StructureObservation:
    max_depth: int
    signature_key: tuple
    operators: tuple[str, ...]
    operator_edges: tuple[
        tuple[str, str],
        ...
    ]


@dataclass(frozen=True)
class TrainingStructureProfile:
    max_depth: int
    signature_keys: frozenset[tuple]
    operators: frozenset[str]
    operator_edges: frozenset[
        tuple[str, str]
    ]


@dataclass(frozen=True)
class StructuralNovelty:
    novel_depth: bool
    novel_signature: bool
    unseen_operators: tuple[str, ...]
    unseen_operator_edges: tuple[
        tuple[str, str],
        ...
    ]

    @property
    def novel_operator(self) -> bool:
        return bool(
            self.unseen_operators
        )

    @property
    def novel_composition(self) -> bool:
        return bool(
            self.unseen_operator_edges
        )

    @property
    def structurally_novel(self) -> bool:
        return any(
            (
                self.novel_depth,
                self.novel_signature,
                self.novel_operator,
                self.novel_composition,
            )
        )


def observe_structure(
    *,
    tokens: Sequence[str],
    depths: Sequence[int],
) -> StructureObservation:
    if not tokens:
        raise StructuralGeneralizationError(
            "tokens cannot be empty"
        )

    if len(tokens) != len(
        depths
    ):
        raise StructuralGeneralizationError(
            "tokens and depths must have "
            "the same length"
        )

    try:
        signature = sequence_signature(
            tokens
        )
    except MetricError as error:
        raise StructuralGeneralizationError(
            "invalid SWWC sequence"
        ) from error

    operators, edges = (
        _operator_structure(
            signature
        )
    )

    return StructureObservation(
        max_depth=max(
            depths
        ),
        signature_key=(
            _signature_key(
                signature
            )
        ),
        operators=tuple(
            operators
        ),
        operator_edges=tuple(
            edges
        ),
    )


def build_training_structure_profile(
    observations: Iterable[
        StructureObservation
    ],
) -> TrainingStructureProfile:
    observations = tuple(
        observations
    )

    if not observations:
        raise StructuralGeneralizationError(
            "training observations "
            "cannot be empty"
        )

    return TrainingStructureProfile(
        max_depth=max(
            observation.max_depth
            for observation
            in observations
        ),
        signature_keys=frozenset(
            observation.signature_key
            for observation
            in observations
        ),
        operators=frozenset(
            operator
            for observation
            in observations
            for operator
            in observation.operators
        ),
        operator_edges=frozenset(
            edge
            for observation
            in observations
            for edge
            in observation.operator_edges
        ),
    )


def classify_structural_novelty(
    observation: StructureObservation,
    profile: TrainingStructureProfile,
) -> StructuralNovelty:
    unseen_operators = tuple(
        sorted(
            set(
                observation.operators
            )
            - profile.operators
        )
    )

    unseen_edges = tuple(
        sorted(
            set(
                observation.operator_edges
            )
            - profile.operator_edges
        )
    )

    return StructuralNovelty(
        novel_depth=(
            observation.max_depth
            > profile.max_depth
        ),
        novel_signature=(
            observation.signature_key
            not in profile.signature_keys
        ),
        unseen_operators=(
            unseen_operators
        ),
        unseen_operator_edges=(
            unseen_edges
        ),
    )


def _signature_key(
    signature,
) -> tuple:
    return (
        signature.symbol,
        getattr(
            signature,
            "direction",
            None,
        ),
        tuple(
            _signature_key(
                child
            )
            for child
            in signature.children
        ),
    )


def _operator_structure(
    signature,
) -> tuple[
    list[str],
    list[tuple[str, str]],
]:
    operators: list[str] = []
    edges: list[
        tuple[str, str]
    ] = []

    def visit(
        node,
        parent_operator: str | None,
    ) -> None:
        if not node.children:
            return

        current_operator = (
            node.symbol
        )

        operators.append(
            current_operator
        )

        if parent_operator is not None:
            edges.append(
                (
                    parent_operator,
                    current_operator,
                )
            )

        for child in node.children:
            visit(
                child,
                current_operator,
            )

    visit(
        signature,
        None,
    )

    return operators, edges
