"""Strict catalog for the single-page interaction-binding workbench."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from .scene_graph import SceneGraph
from .schemas import InteractionTemplate, SceneInstance


WORKSPACE_CATALOG_SCHEMA = "g1_interaction_binding_workspace_catalog_v1"
WORKSPACE_ARGUMENTS = {"object", "target"}


def _mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{context} must be a mapping")
    return value


def _text(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} must be a non-empty string")
    return value.strip()


def _repo_path(value: str | Path, repo_root: Path) -> Path:
    path = Path(value).expanduser()
    return (repo_root / path).resolve() if not path.is_absolute() else path.resolve()


@dataclass(frozen=True)
class InteractionBindingWorkspace:
    workspace_id: str
    label: str
    scene_instance_path: Path
    interaction_template_path: Path
    object_name: str
    object_argument: str

    @classmethod
    def from_dict(
        cls, value: Any, *, repo_root: str | Path, index: int
    ) -> "InteractionBindingWorkspace":
        data = _mapping(value, f"workspaces[{index}]")
        expected = {
            "id",
            "label",
            "scene_instance",
            "interaction_template",
            "object",
            "object_argument",
        }
        if set(data) != expected:
            raise ValueError(
                f"workspaces[{index}] fields must be exactly {sorted(expected)}"
            )
        repo = Path(repo_root).expanduser().resolve()
        argument = _text(data["object_argument"], f"workspaces[{index}].object_argument")
        if argument not in WORKSPACE_ARGUMENTS:
            raise ValueError(
                f"workspaces[{index}].object_argument must be one of "
                f"{sorted(WORKSPACE_ARGUMENTS)}"
            )
        workspace = cls(
            workspace_id=_text(data["id"], f"workspaces[{index}].id"),
            label=_text(data["label"], f"workspaces[{index}].label"),
            scene_instance_path=_repo_path(
                _text(data["scene_instance"], f"workspaces[{index}].scene_instance"),
                repo,
            ),
            interaction_template_path=_repo_path(
                _text(
                    data["interaction_template"],
                    f"workspaces[{index}].interaction_template",
                ),
                repo,
            ),
            object_name=_text(data["object"], f"workspaces[{index}].object"),
            object_argument=argument,
        )
        workspace.validate()
        return workspace

    def validate(self) -> None:
        if not self.scene_instance_path.is_file():
            raise ValueError(
                f"Workspace {self.workspace_id!r} scene does not exist: "
                f"{self.scene_instance_path}"
            )
        if not self.interaction_template_path.is_file():
            raise ValueError(
                f"Workspace {self.workspace_id!r} template does not exist: "
                f"{self.interaction_template_path}"
            )
        scene = SceneInstance.from_path(self.scene_instance_path)
        obj = SceneGraph(scene).get_object(self.object_name)
        template = InteractionTemplate.from_path(self.interaction_template_path)
        categories = template.argument_categories.get(self.object_argument)
        if categories is None and self.object_argument == "object":
            categories = (template.object_category,)
        if categories is not None and obj.category not in categories:
            raise ValueError(
                f"Workspace {self.workspace_id!r} binds {self.object_name!r} category "
                f"{obj.category!r} to {self.object_argument!r}, but template "
                f"{template.template_id!r} allows {list(categories)!r}"
            )
        if template.semantic.value not in obj.interaction_modes:
            raise ValueError(
                f"Workspace {self.workspace_id!r} object {self.object_name!r} does not "
                f"declare interaction mode {template.semantic.value!r}"
            )

    @property
    def option(self) -> str:
        template = InteractionTemplate.from_path(self.interaction_template_path)
        return f"{self.label}｜{self.object_name}｜{template.template_id}"

    def matches_draft(self, draft: Mapping[str, Any]) -> bool:
        scene = SceneInstance.from_path(self.scene_instance_path)
        repo_root = Path(__file__).resolve().parents[2]
        scene_mjcf = _repo_path(scene.base_mjcf_path, repo_root)
        scene_metadata = _repo_path(
            scene.derived_scene_metadata_path or scene.scene_metadata_path,
            repo_root,
        )
        return bool(
            Path(str(draft.get("scene_instance_path", ""))).expanduser().resolve()
            == self.scene_instance_path
            and Path(
                str(draft.get("interaction_template_path", ""))
            ).expanduser().resolve()
            == self.interaction_template_path
            and str(draft.get("object_name", "")) == self.object_name
            and str(draft.get("object_argument", "")) == self.object_argument
            and Path(str(draft.get("scene_mjcf_path", ""))).expanduser().resolve()
            == scene_mjcf
            and Path(
                str(draft.get("scene_metadata_path", ""))
            ).expanduser().resolve()
            == scene_metadata
        )


def load_interaction_binding_workspaces(
    path: str | Path, *, repo_root: str | Path
) -> tuple[InteractionBindingWorkspace, ...]:
    resolved = Path(path).expanduser().resolve()
    payload = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    data = _mapping(payload, "workspace_catalog")
    expected = {"schema", "workspaces"}
    if set(data) != expected:
        raise ValueError(f"Workspace catalog fields must be exactly {sorted(expected)}")
    if data["schema"] != WORKSPACE_CATALOG_SCHEMA:
        raise ValueError(
            f"Expected {WORKSPACE_CATALOG_SCHEMA}, got {data['schema']!r}"
        )
    raw_workspaces = data["workspaces"]
    if not isinstance(raw_workspaces, list) or not raw_workspaces:
        raise ValueError("Workspace catalog requires a non-empty workspaces list")
    workspaces = tuple(
        InteractionBindingWorkspace.from_dict(
            item, repo_root=repo_root, index=index
        )
        for index, item in enumerate(raw_workspaces)
    )
    ids = [item.workspace_id for item in workspaces]
    options = [item.option for item in workspaces]
    if len(set(ids)) != len(ids):
        raise ValueError("Workspace ids must be unique")
    if len(set(options)) != len(options):
        raise ValueError("Workspace display options must be unique")
    return workspaces


def workspace_from_draft(draft: Mapping[str, Any]) -> InteractionBindingWorkspace:
    """Represent a CLI-opened draft that is not listed in the shared catalog."""

    return InteractionBindingWorkspace(
        workspace_id="current_cli_project",
        label="当前命令行项目",
        scene_instance_path=Path(str(draft["scene_instance_path"])).resolve(),
        interaction_template_path=Path(
            str(draft["interaction_template_path"])
        ).resolve(),
        object_name=str(draft["object_name"]),
        object_argument=str(draft["object_argument"]),
    )
