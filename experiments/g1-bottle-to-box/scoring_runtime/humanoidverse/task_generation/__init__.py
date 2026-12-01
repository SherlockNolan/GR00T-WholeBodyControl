"""Programmatic G1 semantic-task and dataset generation frontend.

This package only produces authoring targets for the existing interactive
SONIC/IK rollout ABI.  It never owns physical state or controller actions.
"""

from .schemas import (
    FailureCode,
    InteractionSemantic,
    SceneInstance,
    SceneTemplate,
    SemanticTask,
    TaskGenerationError,
    TaskGoal,
)

__all__ = [
    "FailureCode",
    "InteractionSemantic",
    "SceneInstance",
    "SceneTemplate",
    "SemanticTask",
    "TaskGoal",
    "TaskGenerationError",
]
