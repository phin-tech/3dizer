"""Portable path and data-store resolution for 3dizer.

All repo-relative paths are derived from ``Path(__file__).resolve()``, so
symlinked CLI entry points invoked from arbitrary working directories always
find sibling modules, presets, and stage scripts.

Data directory precedence (mirrors ``bin/3dizer-home``):
1. ``$THREEDIZER_HOME`` (if non-empty)
2. ``data_dir`` in ``${XDG_CONFIG_HOME:-~/.config}/3dizer/config.toml``
3. ``${XDG_DATA_HOME:-~/.local/share}/3dizer`` (default)
"""

from __future__ import annotations

import os
import shutil
import tomllib
from pathlib import Path


APP_NAME = "3dizer"


def repo_root() -> Path:
    """Return the real repository root directory, following symlinks."""
    return Path(__file__).resolve().parent.parent


def presets_dir() -> Path:
    return repo_root() / "presets"


def scripts_dir() -> Path:
    return repo_root() / "scripts"


def assets_dir() -> Path:
    return repo_root() / "assets"


def notebooks_dir() -> Path:
    return repo_root() / "notebooks"


def web_dir() -> Path:
    return repo_root() / "web"


def web_dist_dir() -> Path:
    return web_dir() / "dist"


def config_dir() -> Path:
    """Return ``${XDG_CONFIG_HOME:-~/.config}/3dizer``."""
    xdg_config = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if xdg_config:
        return Path(os.path.expandvars(xdg_config)).expanduser() / APP_NAME
    return Path.home() / ".config" / APP_NAME


def config_path() -> Path:
    """Return the path to the user's ``config.toml``."""
    return config_dir() / "config.toml"


def default_data_dir() -> Path:
    """Return ``${XDG_DATA_HOME:-~/.local/share}/3dizer``."""
    xdg_data = os.environ.get("XDG_DATA_HOME", "").strip()
    if xdg_data:
        return Path(os.path.expandvars(xdg_data)).expanduser() / APP_NAME
    return Path.home() / ".local" / "share" / APP_NAME


def _expand_path(raw: str) -> Path:
    return Path(os.path.expandvars(raw.strip())).expanduser().resolve()


def _read_config_data_dir(cfg_path: Path | None = None) -> Path | None:
    path = cfg_path if cfg_path is not None else config_path()
    if not path.is_file():
        return None
    try:
        with path.open("rb") as fh:
            data = tomllib.load(fh)
    except (OSError, tomllib.TOMLDecodeError):
        return None
    raw = data.get("data_dir")
    if isinstance(raw, str) and raw.strip():
        return _expand_path(raw)
    return None


def resolve_data_dir(create: bool = True) -> Path:
    """Resolve the persistent runtime data directory using the standard precedence."""
    env_home = os.environ.get("THREEDIZER_HOME", "").strip()
    if env_home:
        target = _expand_path(env_home)
    else:
        cfg_dir = _read_config_data_dir()
        target = cfg_dir if cfg_dir is not None else default_data_dir().resolve()

    if create:
        target.mkdir(parents=True, exist_ok=True)
    return target


def runs_dir(create: bool = True) -> Path:
    path = resolve_data_dir(create=create) / "runs"
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def envs_dir(create: bool = True) -> Path:
    path = resolve_data_dir(create=create) / "envs"
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def models_dir(create: bool = True) -> Path:
    path = resolve_data_dir(create=create) / "models"
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def uploads_dir(create: bool = True) -> Path:
    path = resolve_data_dir(create=create) / "uploads"
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def logs_dir(create: bool = True) -> Path:
    path = resolve_data_dir(create=create) / "logs"
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def find_blender(explicit: str | None = None) -> str | None:
    """Locate a Blender binary, checking explicit override, env, PATH, and standard macOS locations."""
    candidates: list[str] = []
    if explicit:
        candidates.append(explicit)
    env_blender = os.environ.get("THREEDIZER_BLENDER", "").strip()
    if env_blender:
        candidates.append(env_blender)
    on_path = shutil.which("blender")
    if on_path:
        candidates.append(on_path)
    candidates.extend(
        [
            "/opt/homebrew/bin/blender",
            "/usr/local/bin/blender",
            "/Applications/Blender.app/Contents/MacOS/Blender",
        ]
    )
    for cand in candidates:
        p = Path(cand).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    return None


def find_uv() -> str | None:
    on_path = shutil.which("uv")
    if on_path:
        return on_path
    for cand in ("/opt/homebrew/bin/uv", "/usr/local/bin/uv", str(Path.home() / ".local/bin/uv")):
        if Path(cand).is_file() and os.access(cand, os.X_OK):
            return cand
    return None


def find_colab_cli() -> str | None:
    on_path = shutil.which("colab")
    if on_path:
        return on_path
    for cand in (
        str(Path.home() / ".local/bin/colab"),
        "/opt/homebrew/bin/colab",
        "/usr/local/bin/colab",
    ):
        if Path(cand).is_file() and os.access(cand, os.X_OK):
            return cand
    return None


def find_modal_cli() -> str | None:
    on_path = shutil.which("modal")
    if on_path:
        return on_path
    for cand in (
        str(Path.home() / ".local/bin/modal"),
        "/opt/homebrew/bin/modal",
        "/usr/local/bin/modal",
    ):
        if Path(cand).is_file() and os.access(cand, os.X_OK):
            return cand
    return None
