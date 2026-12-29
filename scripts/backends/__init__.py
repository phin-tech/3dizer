"""Shared helpers for 3dizer Stage 2 high-poly generation backends."""

from __future__ import annotations

import os
import platform
import shutil
import struct
import sys
import tomllib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def config_path() -> Path:
    """Return the XDG config path for 3dizer."""
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / "3dizer" / "config.toml"


def load_config_dict() -> dict[str, Any]:
    """Load user config.toml if it exists; return empty dict otherwise."""
    cfg = config_path()
    if cfg.is_file():
        try:
            with cfg.open("rb") as fh:
                data = tomllib.load(fh)
            if isinstance(data, dict):
                return data
        except Exception:
            return {}
    return {}


def resolve_data_dir(explicit: str | Path | None = None) -> Path:
    """Resolve <DATA_DIR> using the shared 3dizer precedence chain.

    Precedence:
      1. explicit argument (if provided)
      2. lib.paths.get_data_dir() if available
      3. $THREEDIZER_HOME
      4. data_dir in ${XDG_CONFIG_HOME:-~/.config}/3dizer/config.toml
      5. ${XDG_DATA_HOME:-~/.local/share}/3dizer
    """
    if explicit:
        return Path(explicit).expanduser().resolve()

    env_home = os.environ.get("THREEDIZER_HOME")
    if env_home:
        return Path(env_home).expanduser().resolve()

    try:
        from lib import paths as lib_paths  # type: ignore[import-not-found]

        getter = getattr(lib_paths, "data_dir", None) or getattr(
            lib_paths, "get_data_dir", None
        )
        if callable(getter):
            return Path(getter()).expanduser().resolve()
    except Exception:
        pass

    cfg = load_config_dict()
    if cfg.get("data_dir"):
        return Path(str(cfg["data_dir"])).expanduser().resolve()

    xdg_data = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg_data) if xdg_data else Path.home() / ".local" / "share"
    return (base / "3dizer").resolve()


def env_python(data_dir: Path, env_name: str) -> Path:
    """Return path to the Python binary inside an isolated uv venv."""
    win_py = data_dir / "envs" / env_name / "Scripts" / "python.exe"
    if win_py.exists():
        return win_py
    return data_dir / "envs" / env_name / "bin" / "python"


def repo_checkout_dir(data_dir: Path, repo_name: str) -> Path:
    """Return path to a cloned third-party model repository."""
    return data_dir / "models" / "repos" / repo_name


def default_hf_home(data_dir: Path, target: str) -> str:
    """Resolve HF_HOME respecting environment override and Colab Drive cache."""
    if os.environ.get("HF_HOME"):
        return os.environ["HF_HOME"]
    if target in ("colab", "colab-drive"):
        cfg = load_config_dict()
        drive_cache = (
            cfg.get("colab", {}).get("drive_cache")
            if isinstance(cfg.get("colab"), dict)
            else None
        )
        base = drive_cache or "/content/drive/MyDrive/3dizer-cache"
        return f"{base.rstrip('/')}/hf"
    return str(data_dir / "models" / "hf")


def detect_target() -> str:
    """Auto-detect bootstrap target: mac, colab, or cuda-12gb."""
    if os.environ.get("COLAB_RELEASE_TAG") or Path("/content").is_dir():
        return "colab"
    if platform.system() == "Darwin":
        return "mac"
    if shutil.which("nvidia-smi"):
        return "cuda-12gb"
    return "mac"


def detect_compute() -> str:
    """Auto-detect default Stage 2 compute backend: mac, colab, or cuda."""
    target = detect_target()
    if target == "cuda-12gb":
        return "cuda"
    return target


def find_blender() -> str | None:
    """Locate Blender binary on macOS or Linux."""
    candidates = [
        os.environ.get("THREEDIZER_BLENDER"),
        os.environ.get("BLENDER_BIN"),
        shutil.which("blender"),
        "/opt/homebrew/bin/blender",
        "/usr/local/bin/blender",
        "/Applications/Blender.app/Contents/MacOS/Blender",
    ]
    for cand in candidates:
        if cand and Path(cand).is_file() and os.access(cand, os.X_OK):
            return cand
    return None


def is_colab_or_cuda_compute(compute: str) -> bool:
    return compute in ("cuda", "colab", "colab-drive")


def read_glb_magic_info(glb_path: Path) -> dict[str, Any]:
    """Read GLB binary header without external dependencies."""
    data = glb_path.read_bytes()
    if len(data) < 20:
        raise ValueError(f"GLB file too small ({len(data)} bytes): {glb_path}")
    magic, version, length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF":
        raise ValueError(f"Invalid GLB magic {magic!r} in {glb_path}")
    chunk_len, chunk_type = struct.unpack_from("<I4s", data, 12)
    return {
        "magic": magic.decode("ascii"),
        "version": version,
        "length": length,
        "json_chunk_length": chunk_len if chunk_type == b"JSON" else 0,
        "file_size": len(data),
    }


def bootstrap_hint(backend: str, compute: str = "mac") -> str:
    """Return an actionable bootstrap command string for a missing backend."""
    target = {
        "mac": "mac",
        "cuda": "cuda-12gb",
        "colab": "colab",
        "colab-drive": "colab",
    }.get(compute, "mac")
    script = REPO_ROOT / "scripts" / "00_bootstrap.py"
    return (
        f"python3 {script} --target {target} --backends {backend}"
    )
