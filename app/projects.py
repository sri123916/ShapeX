"""
Project Storage — Manages saved CAD projects with file-based persistence.

Each project stores:
  - id, name, created_at, updated_at
  - shapes: list of {prompt, description, dsl, image_base64}
"""
import json
import os
import uuid
from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel, Field

PROJECTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "projects_data")


class ShapeEntry(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    prompt: str
    description: str
    dsl: dict
    image_base64: str
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())


class Project(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: str
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    shapes: List[ShapeEntry] = Field(default_factory=list)
    thumbnail: Optional[str] = None  # base64 of first shape image


def _ensure_dir():
    os.makedirs(PROJECTS_DIR, exist_ok=True)


def _project_path(project_id: str) -> str:
    return os.path.join(PROJECTS_DIR, f"{project_id}.json")


def save_project(project: Project) -> Project:
    _ensure_dir()
    project.updated_at = datetime.now().isoformat()
    if project.shapes and not project.thumbnail:
        project.thumbnail = project.shapes[0].image_base64
    with open(_project_path(project.id), "w") as f:
        f.write(project.model_dump_json(indent=2))
    return project


def load_project(project_id: str) -> Optional[Project]:
    path = _project_path(project_id)
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return Project(**json.load(f))


def list_projects() -> List[Project]:
    _ensure_dir()
    projects = []
    for fname in os.listdir(PROJECTS_DIR):
        if fname.endswith(".json"):
            try:
                with open(os.path.join(PROJECTS_DIR, fname), "r") as f:
                    projects.append(Project(**json.load(f)))
            except Exception:
                continue
    projects.sort(key=lambda p: p.updated_at, reverse=True)
    return projects


def delete_project(project_id: str) -> bool:
    path = _project_path(project_id)
    if os.path.exists(path):
        os.remove(path)
        return True
    return False


def add_shape_to_project(project_id: str, shape: ShapeEntry) -> Optional[Project]:
    project = load_project(project_id)
    if not project:
        return None
    project.shapes.append(shape)
    project.thumbnail = project.shapes[0].image_base64
    return save_project(project)


def remove_shape_from_project(project_id: str, shape_id: str) -> Optional[Project]:
    project = load_project(project_id)
    if not project:
        return None
    project.shapes = [s for s in project.shapes if s.id != shape_id]
    project.thumbnail = project.shapes[0].image_base64 if project.shapes else None
    return save_project(project)

