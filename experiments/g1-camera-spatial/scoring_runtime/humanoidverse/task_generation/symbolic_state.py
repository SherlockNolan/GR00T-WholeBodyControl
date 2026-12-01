"""Small deterministic symbolic state machine for semantic programs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from .schemas import FailureCode, Predicate, TaskGenerationError

SUPPORTED_PREDICATES = {
    "hand_free",
    "holding",
    "holding_both",
    "object_not_held",
    "inside",
    "on",
    "open",
    "closed",
    "pressed",
    "reachable",
    "robot_in",
}


@dataclass
class SymbolicState:
    holding: dict[str, str | None] = field(default_factory=lambda: {"left": None, "right": None})
    object_support: dict[str, str | None] = field(default_factory=dict)
    object_container: dict[str, str | None] = field(default_factory=dict)
    articulation_state: dict[str, str] = field(default_factory=dict)
    pressed_objects: set[str] = field(default_factory=set)
    reachable_objects: set[str] = field(default_factory=set)
    robot_region: str | None = None

    def copy(self) -> "SymbolicState":
        return SymbolicState(
            holding=dict(self.holding),
            object_support=dict(self.object_support),
            object_container=dict(self.object_container),
            articulation_state=dict(self.articulation_state),
            pressed_objects=set(self.pressed_objects),
            reachable_objects=set(self.reachable_objects),
            robot_region=self.robot_region,
        )

    def satisfies(self, predicate: Predicate) -> bool:
        self._validate_predicate(predicate)
        args = predicate.arguments
        name = predicate.predicate
        if name == "hand_free":
            return self.holding.get(args["hand"]) is None
        if name == "holding":
            return self.holding.get(args["hand"]) == args["object"]
        if name == "holding_both":
            return all(self.holding.get(side) == args["object"] for side in ("left", "right"))
        if name == "object_not_held":
            return args["object"] not in self.holding.values()
        if name == "inside":
            return self.object_container.get(args["object"]) == args["container"]
        if name == "on":
            return self.object_support.get(args["object"]) == args["support"]
        if name in {"open", "closed"}:
            return self.articulation_state.get(args["object"]) == name
        if name == "pressed":
            return args["object"] in self.pressed_objects
        if name == "reachable":
            return args["object"] in self.reachable_objects
        if name == "robot_in":
            return self.robot_region == args["region"]
        raise AssertionError(name)

    def require_all(self, predicates: tuple[Predicate, ...]) -> None:
        unsatisfied = [
            predicate.to_dict() for predicate in predicates if not self.satisfies(predicate)
        ]
        if unsatisfied:
            raise TaskGenerationError(
                FailureCode.SYMBOLIC_PRECONDITION_FAILED,
                f"Unsatisfied symbolic preconditions: {unsatisfied}",
                stage="symbolic_validation",
                details={"unsatisfied": unsatisfied},
            )

    def apply(self, predicate: Predicate) -> None:
        self._validate_predicate(predicate)
        args = predicate.arguments
        name = predicate.predicate
        if name == "holding_both":
            obj = args["object"]
            if any(self.holding.get(side) not in {None, obj} for side in ("left", "right")):
                raise TaskGenerationError(
                    FailureCode.SYMBOLIC_PRECONDITION_FAILED,
                    "Bimanual grasp requires both hands to be available",
                    stage="symbolic_effect",
                )
            self.holding.update(left=obj, right=obj)
            self.object_support[obj] = None
            self.object_container[obj] = None
        elif name == "holding":
            hand = args["hand"]
            obj = args["object"]
            if self.holding.get(hand) not in {None, obj}:
                raise TaskGenerationError(
                    FailureCode.SYMBOLIC_PRECONDITION_FAILED,
                    f"Hand {hand!r} already holds {self.holding[hand]!r}",
                    stage="symbolic_effect",
                )
            for other_hand, held in self.holding.items():
                if held == obj and other_hand != hand:
                    raise TaskGenerationError(
                        FailureCode.SYMBOLIC_PRECONDITION_FAILED,
                        f"Object {obj!r} is already held by {other_hand!r}",
                        stage="symbolic_effect",
                    )
            self.holding[hand] = obj
            self.object_support[obj] = None
            self.object_container[obj] = None
        elif name == "hand_free":
            self.holding[args["hand"]] = None
        elif name == "object_not_held":
            for hand, held in self.holding.items():
                if held == args["object"]:
                    self.holding[hand] = None
        elif name == "inside":
            self.object_container[args["object"]] = args["container"]
            self.object_support[args["object"]] = None
        elif name == "on":
            self.object_support[args["object"]] = args["support"]
            self.object_container[args["object"]] = None
        elif name in {"open", "closed"}:
            self.articulation_state[args["object"]] = name
        elif name == "pressed":
            self.pressed_objects.add(args["object"])
        elif name == "reachable":
            self.reachable_objects.add(args["object"])
        elif name == "robot_in":
            self.robot_region = args["region"]

    def apply_all(self, predicates: tuple[Predicate, ...]) -> None:
        for predicate in predicates:
            self.apply(predicate)

    @staticmethod
    def _validate_predicate(predicate: Predicate) -> None:
        if predicate.predicate not in SUPPORTED_PREDICATES:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"Unsupported predicate {predicate.predicate!r}",
                stage="symbolic_validation",
            )
        required: Mapping[str, set[str]] = {
            "hand_free": {"hand"},
            "holding": {"hand", "object"},
            "holding_both": {"object"},
            "object_not_held": {"object"},
            "inside": {"object", "container"},
            "on": {"object", "support"},
            "open": {"object"},
            "closed": {"object"},
            "pressed": {"object"},
            "reachable": {"object"},
            "robot_in": {"region"},
        }
        actual = set(predicate.arguments)
        if actual != required[predicate.predicate]:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"Predicate {predicate.predicate!r} requires {sorted(required[predicate.predicate])}, got {sorted(actual)}",
                stage="symbolic_validation",
            )
