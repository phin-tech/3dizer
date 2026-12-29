"""Configuration loading and preset merging for 3dizer.

Merge precedence (lowest -> highest):
1. Built-in defaults
2. User ``${XDG_CONFIG_HOME:-~/.config}/3dizer/config.toml``
3. Selected quality preset (``presets/<name>.toml``)
4. Explicit CLI flags
"""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from lib import paths


VALID_BACKENDS = ("hunyuan", "trellis", "triposg", "mock")
VALID_PAINTERS = ("native", "hunyuan", "none")
VALID_COMPUTES = ("mac", "modal", "colab", "colab-drive", "runpod", "cuda")
VALID_COMPUTE_CONFIG = VALID_COMPUTES + ("auto",)
VALID_COLAB_GPUS = ("L4", "A100", "H100")
VALID_MODAL_GPUS = ("L4", "L40S", "A100", "H100")
VALID_TOPOLOGIES = ("auto", "quads", "tris")
VALID_RIGS = ("none", "humanoid", "quadruped", "auto")
VALID_RIGGERS = ("auto", "template", "unirig")
VALID_COLLISIONS = ("none", "convex", "trimesh")
VALID_NORMAL_FORMATS = ("opengl", "directx")
VALID_PIXEL_VIEWS = ("side", "iso", "topdown", "tactics", "custom")
VALID_PIXEL_OUTLINES = ("selective", "black", "none")
VALID_PIXEL_DITHERS = ("none", "bayer2", "bayer4")


DEFAULT_CONFIG: dict[str, Any] = {
    "default_preset": "indie",
    "default_backend": "hunyuan",
    "default_compute": "mac",
    "cuda_host": {
        "ssh": "",
        "remote_bin": "~/.local/bin/3dize",
        "vram_gb": 12,
    },
    "colab": {
        "gpu": "L4",
        "transport": "cli",
        "drive_cache": "/content/drive/MyDrive/3dizer-cache",
        "local_drive_dir": "",
        "session_name": "3dizer-warm",
    },
    "modal": {
        "app_name": "3dizer-worker",
        "gpu": "L40S",
        "endpoint_url": "",
        "auth_token": "",
    },
    "runpod": {
        "endpoint_id": "",
        "api_key": "",
        "timeout_s": 600,
    },
}


@dataclass
class CudaHostConfig:
    ssh: str = ""
    remote_bin: str = "~/.local/bin/3dize"
    vram_gb: int = 12


@dataclass
class ColabConfig:
    gpu: str = "L4"
    transport: str = "cli"
    drive_cache: str = "/content/drive/MyDrive/3dizer-cache"
    local_drive_dir: str = ""
    session_name: str = "3dizer-warm"


@dataclass
class ModalConfig:
    app_name: str = "3dizer-worker"
    gpu: str = "L40S"
    endpoint_url: str = ""
    auth_token: str = ""


@dataclass
class RunpodConfig:
    endpoint_id: str = ""
    api_key: str = ""
    timeout_s: int = 600


@dataclass
class ResolvedConfig:
    preset: str = "indie"
    backend: str = "hunyuan"
    painter: str = "native"
    compute: str = "mac"
    rig_compute: str = "mac"
    colab_gpu: str = "L4"
    modal_gpu: str = "L40S"
    faces: int = 5000
    tex_size: int = 2048
    topology: str = "auto"
    normal_format: str = "opengl"
    cage_extrusion: float = 0.05
    symmetry: bool = False
    height: float | None = None
    seed: int = 42
    low_vram: bool = False
    rig: str = "none"
    rigger: str = "auto"
    fingers: bool = False
    test_anim: bool = False
    landmarks: str | None = None
    collision: str = "none"
    no_preview: bool = False
    force_rembg: bool = False
    pixel: bool = False
    pixel_size: int = 64
    pixel_view: str = "topdown"
    pixel_pitch: float | None = None
    pixel_dirs: int | None = None
    pixel_anims: str | None = None
    pixel_fps: float = 10.0
    pixel_palette: str = "dead-cells-32"
    pixel_outline: str = "selective"
    pixel_dither: str = "none"
    pixel_bands: int = 3
    pixel_inflate: str | None = None
    pixel_anim_glb: str | None = None
    default_preset: str = "indie"
    default_backend: str = "hunyuan"
    default_compute: str = "mac"
    cuda_host: CudaHostConfig = field(default_factory=CudaHostConfig)
    colab: ColabConfig = field(default_factory=ColabConfig)
    modal: ModalConfig = field(default_factory=ModalConfig)
    runpod: RunpodConfig = field(default_factory=RunpodConfig)
    config_file: str | None = None
    preset_file: str | None = None

    def effective_height(self) -> float:
        """Return explicit height, or 1.8m for humanoid rigs and 1.0m otherwise."""
        if self.height is not None:
            return float(self.height)
        return 1.8 if self.rig == "humanoid" else 1.0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["effective_height"] = self.effective_height()
        return data


def load_toml_file(path: Path) -> dict[str, Any]:
    with path.open("rb") as fh:
        return tomllib.load(fh)


def load_user_config(cfg_path: Path | None = None) -> tuple[dict[str, Any], Path | None]:
    """Load user config.toml if present, returning (raw_dict, resolved_path_or_None)."""
    path = cfg_path if cfg_path is not None else paths.config_path()
    if not path.is_file():
        return {}, None
    return load_toml_file(path), path


def list_presets() -> list[str]:
    pdir = paths.presets_dir()
    if not pdir.is_dir():
        return []
    return sorted(p.stem for p in pdir.glob("*.toml"))


def load_preset(name_or_path: str) -> tuple[dict[str, Any], Path]:
    """Load a preset by name (from repo ``presets/``) or direct TOML file path."""
    candidate = Path(name_or_path)
    if candidate.is_file():
        return load_toml_file(candidate), candidate.resolve()

    preset_file = paths.presets_dir() / f"{name_or_path}.toml"
    if not preset_file.is_file():
        available = ", ".join(list_presets()) or "<none>"
        raise FileNotFoundError(
            f"Unknown preset '{name_or_path}'. Available presets: {available}"
        )
    return load_toml_file(preset_file), preset_file.resolve()


def _resolve_auto_compute(compute: str, cuda_host: CudaHostConfig, colab: ColabConfig) -> str:
    if compute != "auto":
        return compute
    if cuda_host.ssh.strip():
        return "cuda"
    return "mac"


def resolve_config(
    cli_overrides: dict[str, Any] | None = None,
    *,
    cfg_path: Path | None = None,
) -> ResolvedConfig:
    """Merge defaults -> user config.toml -> selected preset -> CLI flags."""
    overrides = {k: v for k, v in (cli_overrides or {}).items() if v is not None}

    # 1. Built-in defaults
    merged_cuda = dict(DEFAULT_CONFIG["cuda_host"])
    merged_colab = dict(DEFAULT_CONFIG["colab"])
    merged_modal = dict(DEFAULT_CONFIG["modal"])
    merged_runpod = dict(DEFAULT_CONFIG["runpod"])
    default_preset = str(DEFAULT_CONFIG["default_preset"])
    default_backend = str(DEFAULT_CONFIG["default_backend"])
    default_compute = str(DEFAULT_CONFIG["default_compute"])

    # 2. User config.toml
    user_cfg, used_cfg_path = load_user_config(cfg_path)
    if isinstance(user_cfg.get("default_preset"), str) and user_cfg["default_preset"].strip():
        default_preset = user_cfg["default_preset"].strip()
    if isinstance(user_cfg.get("default_backend"), str) and user_cfg["default_backend"].strip():
        default_backend = user_cfg["default_backend"].strip()
    if isinstance(user_cfg.get("default_compute"), str) and user_cfg["default_compute"].strip():
        default_compute = user_cfg["default_compute"].strip()

    user_cuda = user_cfg.get("cuda_host")
    if isinstance(user_cuda, dict):
        merged_cuda.update(user_cuda)

    user_colab = user_cfg.get("colab")
    if isinstance(user_colab, dict):
        merged_colab.update(user_colab)

    user_modal = user_cfg.get("modal")
    if isinstance(user_modal, dict):
        merged_modal.update(user_modal)

    user_runpod = user_cfg.get("runpod")
    if isinstance(user_runpod, dict):
        merged_runpod.update(user_runpod)

    cuda_host = CudaHostConfig(
        ssh=str(merged_cuda.get("ssh", "")),
        remote_bin=str(merged_cuda.get("remote_bin", "~/.local/bin/3dize")),
        vram_gb=int(merged_cuda.get("vram_gb", 12)),
    )
    colab = ColabConfig(
        gpu=str(merged_colab.get("gpu", "L4")),
        transport=str(merged_colab.get("transport", "cli")),
        drive_cache=str(merged_colab.get("drive_cache", "/content/drive/MyDrive/3dizer-cache")),
        local_drive_dir=str(merged_colab.get("local_drive_dir", "")),
        session_name=str(merged_colab.get("session_name", "3dizer-warm")),
    )
    modal = ModalConfig(
        app_name=str(merged_modal.get("app_name", "3dizer-worker")),
        gpu=str(merged_modal.get("gpu", "L40S")),
        endpoint_url=str(merged_modal.get("endpoint_url", "")),
        auth_token=str(merged_modal.get("auth_token", "")),
    )
    runpod = RunpodConfig(
        endpoint_id=str(merged_runpod.get("endpoint_id", "")),
        api_key=str(merged_runpod.get("api_key", "")),
        timeout_s=int(merged_runpod.get("timeout_s", 600)),
    )

    # Start with defaults/config baseline values
    values: dict[str, Any] = {
        "preset": default_preset,
        "backend": default_backend,
        "painter": "native",
        "compute": _resolve_auto_compute(default_compute, cuda_host, colab),
        "rig_compute": None,
        "colab_gpu": colab.gpu,
        "modal_gpu": modal.gpu,
        "faces": 5000,
        "tex_size": 2048,
        "topology": "auto",
        "normal_format": "opengl",
        "cage_extrusion": 0.05,
        "symmetry": False,
        "height": None,
        "seed": 42,
        "low_vram": False,
        "rig": "none",
        "rigger": "auto",
        "fingers": False,
        "test_anim": False,
        "landmarks": None,
        "collision": "none",
        "no_preview": False,
        "force_rembg": False,
    }

    # Allow top-level user config keys to set defaults if present
    for key in (
        "painter",
        "faces",
        "tex_size",
        "topology",
        "normal_format",
        "cage_extrusion",
        "symmetry",
        "seed",
        "low_vram",
        "rigger",
        "collision",
    ):
        if key in user_cfg and user_cfg[key] is not None:
            values[key] = user_cfg[key]

    # 3. Selected preset
    preset_choice = str(overrides.get("preset", default_preset))
    preset_data, preset_file = load_preset(preset_choice)
    values["preset"] = str(preset_data.get("name", Path(preset_choice).stem))
    for key in ("backend", "painter", "faces", "tex_size", "topology", "normal_format", "cage_extrusion", "symmetry"):
        if key in preset_data and preset_data[key] is not None:
            values[key] = preset_data[key]

    # 4. Explicit CLI flags
    for key, val in overrides.items():
        if key in values:
            values[key] = val

    # Normalize colab transport -> colab-drive when config transport == "drive" and compute == "colab"
    compute_val = _resolve_auto_compute(str(values["compute"]), cuda_host, colab)
    if compute_val == "colab" and "compute" not in overrides and colab.transport == "drive":
        compute_val = "colab-drive"
    values["compute"] = compute_val

    # Default rig_compute to compute if not explicitly set
    if values["rig_compute"] is None:
        values["rig_compute"] = values["compute"]
    else:
        values["rig_compute"] = _resolve_auto_compute(str(values["rig_compute"]), cuda_host, colab)

    return ResolvedConfig(
        preset=str(values["preset"]),
        backend=str(values["backend"]),
        painter=str(values["painter"]),
        compute=str(values["compute"]),
        rig_compute=str(values["rig_compute"]),
        colab_gpu=str(values["colab_gpu"]),
        modal_gpu=str(values["modal_gpu"]),
        faces=int(values["faces"]),
        tex_size=int(values["tex_size"]),
        topology=str(values["topology"]),
        normal_format=str(values["normal_format"]),
        cage_extrusion=float(values["cage_extrusion"]),
        symmetry=bool(values["symmetry"]),
        height=float(values["height"]) if values["height"] is not None else None,
        seed=int(values["seed"]),
        low_vram=bool(values["low_vram"]),
        rig=str(values["rig"]),
        rigger=str(values["rigger"]),
        fingers=bool(values["fingers"]),
        test_anim=bool(values["test_anim"]),
        landmarks=str(values["landmarks"]) if values["landmarks"] else None,
        collision=str(values["collision"]),
        no_preview=bool(values["no_preview"]),
        force_rembg=bool(values["force_rembg"]),
        default_preset=default_preset,
        default_backend=default_backend,
        default_compute=default_compute,
        cuda_host=cuda_host,
        colab=colab,
        modal=modal,
        runpod=runpod,
        config_file=str(used_cfg_path) if used_cfg_path else None,
        preset_file=str(preset_file),
    )
