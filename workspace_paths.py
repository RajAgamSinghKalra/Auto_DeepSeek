"""Filesystem target policy independent of model and browser dependencies."""
from datetime import datetime
from pathlib import Path
from uuid import uuid4


def resolve_workspace_path(workspace: Path, default_save_dir: Path, filepath: str | None,
                           *, full_access: bool, allow_none: bool = False) -> Path:
    root = workspace.expanduser().resolve()
    if filepath is None and allow_none:
        name = f"autodeepseek_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}.txt"
        candidate = default_save_dir.expanduser().resolve() / name
    elif filepath:
        candidate = Path(filepath).expanduser()
        if not candidate.is_absolute():
            candidate = (Path.cwd() if full_access else root) / candidate
    else:
        raise ValueError("filepath is required")

    candidate = candidate.resolve()
    if not full_access:
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Access denied: path '{candidate}' is outside the workspace") from exc
    return candidate
