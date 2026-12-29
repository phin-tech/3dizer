#!/usr/bin/env python3
"""Bootstrap isolated uv virtualenvs, repositories, and weights for 3dizer.

Supports targets:
  - mac       : Apple Silicon MPS + MLX (Hunyuan3D-2.1-mlx, trellis-mac, TripoSG)
  - cuda-12gb : RTX 4070 12GB CUDA (Hunyuan3D-2.1 mmgp offload, TRELLIS, TripoSG, UniRig)
  - colab     : Google Colab L4/A100/H100 (native CUDA + Google Drive HF_HOME cache)
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.backends import (
    default_hf_home,
    detect_target,
    env_python,
    find_blender,
    repo_checkout_dir,
    resolve_data_dir,
)

VALID_TARGETS = ("mac", "cuda-12gb", "colab")
VALID_BACKENDS = ("hunyuan", "trellis", "triposg")


def _parse_backends(raw: str) -> list[str]:
    items = [part.strip().lower() for part in raw.split(",") if part.strip()]
    if not items:
        return list(VALID_BACKENDS)
    unknown = [b for b in items if b not in VALID_BACKENDS]
    if unknown:
        raise SystemExit(
            f"Unknown backend(s): {', '.join(unknown)}. "
            f"Choose from: {', '.join(VALID_BACKENDS)}"
        )
    # Preserve order while deduplicating
    seen: set[str] = set()
    out: list[str] = []
    for b in items:
        if b not in seen:
            seen.add(b)
            out.append(b)
    return out


def build_plan(
    target: str,
    backends: list[str],
    data_dir: Path,
    skip_weights: bool = False,
) -> dict[str, Any]:
    """Construct the exact bootstrap execution plan without network/disk side effects."""
    envs_dir = data_dir / "envs"
    repos_dir = data_dir / "models" / "repos"
    hf_home = default_hf_home(data_dir, target)
    weights_dir = data_dir / "models" / "weights"

    envs: list[dict[str, Any]] = []
    repos: list[dict[str, Any]] = []
    weights: list[dict[str, Any]] = []
    advisories: list[str] = []

    # Core environment (image prep, RMBG/BiRefNet, metadata utilities)
    core_pkgs = [
        "numpy",
        "pillow",
        "huggingface_hub",
        "transformers",
        "safetensors",
        "rembg",
        "onnxruntime",
        "trimesh",
        "pygltflib",
    ]
    if target == "mac":
        advisories.append(
            "Apple Silicon target: Metal Cycles is used via local Blender; "
            "run 'xcodebuild -downloadComponent MetalToolchain' if Metal shaders "
            "fail to compile for trellis-mac or MLX."
        )
    elif target == "colab":
        advisories.append(
            f"Colab target: set HF_HOME={hf_home} after mounting Google Drive "
            "('colab drivemount') to cache 20+ GB model weights across VM restarts."
        )
    elif target == "cuda-12gb":
        advisories.append(
            "12 GB CUDA target: Hunyuan3D-DiT runs natively (~10 GB VRAM); "
            "PaintPBR uses mmgp / sequential CPU offloading to stay <= 11 GB VRAM."
        )

    envs.append(
        {
            "name": "env-core",
            "python_version": "3.12",
            "path": str(envs_dir / "env-core"),
            "packages": core_pkgs,
            "commands": [
                ["uv", "venv", "--python", "3.12", str(envs_dir / "env-core")],
                [
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    str(envs_dir / "env-core" / "bin" / "python"),
                    *core_pkgs,
                ],
            ],
        }
    )

    if not skip_weights:
        weights.append(
            {
                "id": "briaai/RMBG-2.0",
                "component": "01_prep_image",
                "env": "env-core",
                "dest": str(hf_home),
                "required": False,
                "note": "Optional higher-accuracy cutout (rembg u2net works without gated HF token).",
            }
        )

    # Opted-in Hunyuan3D-2.1
    if "hunyuan" in backends:
        hy_env = envs_dir / "env-hunyuan"
        hy_py = hy_env / "bin" / "python"
        hy_repo = repos_dir / "Hunyuan3D-2.1"
        repos.append(
            {
                "name": "Hunyuan3D-2.1",
                "url": "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git",
                "path": str(hy_repo),
                "license": "Tencent Hunyuan 3D Community License",
            }
        )

        hy_pkgs = [
            "torch",
            "torchvision",
            "diffusers",
            "transformers",
            "accelerate",
            "safetensors",
            "einops",
            "omegaconf",
            "trimesh",
            "pygltflib",
            "pillow",
            "opencv-python-headless",
            "scikit-image",
            "scipy",
            "huggingface_hub",
            "realesrgan",
            "basicsr",
        ]
        hy_cmds: list[list[str]] = [
            ["uv", "venv", "--python", "3.12", str(hy_env)],
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git",
                str(hy_repo),
            ],
        ]
        if target == "mac":
            hy_pkgs.extend(["mlx", "mlx-lm"])
            hy_mlx_repo = repos_dir / "Hunyuan3D-2.1-mlx"
            repos.append(
                {
                    "name": "Hunyuan3D-2.1-mlx",
                    "url": "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1-mlx.git",
                    "path": str(hy_mlx_repo),
                    "optional": True,
                    "note": "Apple MLX accelerated PaintPBR UNet + Metal rasterizer (~3-5x faster on M5).",
                }
            )
            hy_cmds.append(
                [
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    str(hy_py),
                    *hy_pkgs,
                ]
            )
            hy_cmds.append(
                [
                    "git",
                    "clone",
                    "--depth",
                    "1",
                    "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1-mlx.git",
                    str(hy_mlx_repo),
                ]
            )
        elif target == "cuda-12gb":
            hy_pkgs.extend(["mmgp", "xformers"])
            hy_cmds.append(
                [
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    str(hy_py),
                    "--index-url",
                    "https://download.pytorch.org/whl/cu124",
                    "torch",
                    "torchvision",
                ]
            )
            hy_cmds.append(
                [
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    str(hy_py),
                    *[p for p in hy_pkgs if p not in ("torch", "torchvision")],
                ]
            )
        else:  # colab
            hy_cmds.append(
                [
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    str(hy_py),
                    *hy_pkgs,
                ]
            )

        envs.append(
            {
                "name": "env-hunyuan",
                "python_version": "3.12",
                "path": str(hy_env),
                "packages": hy_pkgs,
                "commands": hy_cmds,
                "substage_isolation": {
                    "02a_shape": "hunyuan3d-dit-v2-1 (~10 GB, exits before paint)",
                    "02b_paint": (
                        "Hunyuan3D-2.1-mlx / MPS attention slicing"
                        if target == "mac"
                        else (
                            "hunyuan3d-paintpbr-v2-1 + mmgp sequential CPU offload (<=11 GB)"
                            if target == "cuda-12gb"
                            else "hunyuan3d-paintpbr-v2-1 native CUDA (~21 GB on L4/A100)"
                        )
                    ),
                },
            }
        )

        if not skip_weights:
            weights.extend(
                [
                    {
                        "id": "tencent/Hunyuan3D-2.1",
                        "subfolders": [
                            "hunyuan3d-dit-v2-1",
                            "hunyuan3d-paintpbr-v2-1",
                        ],
                        "env": "env-hunyuan",
                        "dest": hf_home,
                        "required": True,
                    },
                    {
                        "id": "RealESRGAN_x4plus.pth",
                        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
                        "env": "env-hunyuan",
                        "dest": str(weights_dir / "RealESRGAN_x4plus.pth"),
                        "required": True,
                    },
                ]
            )

    # TRELLIS / TripoSG environment
    if "trellis" in backends or "triposg" in backends:
        tr_env = envs_dir / "env-trellis"
        tr_py = tr_env / "bin" / "python"
        tr_pkgs = [
            "torch",
            "torchvision",
            "diffusers",
            "transformers",
            "accelerate",
            "safetensors",
            "einops",
            "trimesh",
            "pygltflib",
            "pillow",
            "scipy",
            "huggingface_hub",
        ]
        tr_cmds: list[list[str]] = [
            ["uv", "venv", "--python", "3.12", str(tr_env)],
            ["uv", "pip", "install", "--python", str(tr_py), *tr_pkgs],
        ]

        if "trellis" in backends:
            if target == "mac":
                trellis_url = "https://github.com/shivampkumar/trellis-mac.git"
                trellis_name = "trellis-mac"
                trellis_weights = "microsoft/TRELLIS-image-large"
            elif target == "cuda-12gb":
                trellis_url = "https://github.com/microsoft/TRELLIS.git"
                trellis_name = "TRELLIS"
                trellis_weights = "microsoft/TRELLIS-image-large"
            else:
                trellis_url = "https://github.com/microsoft/TRELLIS.git"
                trellis_name = "TRELLIS"
                trellis_weights = "microsoft/TRELLIS.2-4B"

            trellis_repo = repos_dir / trellis_name
            repos.append(
                {
                    "name": trellis_name,
                    "url": trellis_url,
                    "path": str(trellis_repo),
                    "license": "MIT",
                }
            )
            tr_cmds.append(
                ["git", "clone", "--depth", "1", trellis_url, str(trellis_repo)]
            )
            if not skip_weights:
                weights.append(
                    {
                        "id": trellis_weights,
                        "env": "env-trellis",
                        "dest": hf_home,
                        "required": True,
                    }
                )

        if "triposg" in backends:
            tsg_url = "https://github.com/VAST-AI-Research/TripoSG.git"
            tsg_repo = repos_dir / "TripoSG"
            repos.append(
                {
                    "name": "TripoSG",
                    "url": tsg_url,
                    "path": str(tsg_repo),
                    "license": "MIT",
                }
            )
            tr_cmds.append(
                ["git", "clone", "--depth", "1", tsg_url, str(tsg_repo)]
            )
            if not skip_weights:
                weights.append(
                    {
                        "id": "VAST-AI/TripoSG",
                        "env": "env-trellis",
                        "dest": hf_home,
                        "required": True,
                    }
                )

        envs.append(
            {
                "name": "env-trellis",
                "python_version": "3.12",
                "path": str(tr_env),
                "packages": tr_pkgs,
                "commands": tr_cmds,
            }
        )

    # UniRig (CUDA 12GB and Colab)
    if target in ("cuda-12gb", "colab"):
        ur_env = envs_dir / "env-unirig"
        ur_py = ur_env / "bin" / "python"
        ur_repo = repos_dir / "UniRig"
        ur_pkgs = [
            "torch",
            "transformers",
            "safetensors",
            "trimesh",
            "pygltflib",
            "scipy",
            "einops",
            "huggingface_hub",
        ]
        repos.append(
            {
                "name": "UniRig",
                "url": "https://github.com/VAST-AI-Research/UniRig.git",
                "path": str(ur_repo),
                "license": "MIT",
            }
        )
        envs.append(
            {
                "name": "env-unirig",
                "python_version": "3.12",
                "path": str(ur_env),
                "packages": ur_pkgs,
                "commands": [
                    ["uv", "venv", "--python", "3.12", str(ur_env)],
                    [
                        "git",
                        "clone",
                        "--depth",
                        "1",
                        "https://github.com/VAST-AI-Research/UniRig.git",
                        str(ur_repo),
                    ],
                    [
                        "uv",
                        "pip",
                        "install",
                        "--python",
                        str(ur_py),
                        *ur_pkgs,
                    ],
                ],
                "note": "Requires spconv/torch_scatter matching the installed CUDA version.",
            }
        )
        if not skip_weights:
            weights.append(
                {
                    "id": "VAST-AI/UniRig",
                    "env": "env-unirig",
                    "dest": hf_home,
                    "required": True,
                }
            )

    return {
        "target": target,
        "data_dir": str(data_dir),
        "hf_home": hf_home,
        "backends": backends,
        "skip_weights": skip_weights,
        "envs": envs,
        "repos": repos,
        "weights": weights,
        "advisories": advisories,
    }


def check_local_readiness(
    target: str, backends: list[str], data_dir: Path
) -> dict[str, Any]:
    """Inspect local machine tools, venvs, repos, and weight paths offline."""
    blender_bin = find_blender()
    uv_bin = shutil.which("uv")
    git_bin = shutil.which("git")
    sips_bin = shutil.which("sips")
    nvidia_smi = shutil.which("nvidia-smi")

    env_names = ["env-core"]
    if "hunyuan" in backends:
        env_names.append("env-hunyuan")
    if "trellis" in backends or "triposg" in backends:
        env_names.append("env-trellis")
    if target in ("cuda-12gb", "colab"):
        env_names.append("env-unirig")

    envs_status = {}
    for name in env_names:
        py = env_python(data_dir, name)
        envs_status[name] = {
            "python_path": str(py),
            "ready": py.is_file(),
        }

    repo_names = []
    if "hunyuan" in backends:
        repo_names.append("Hunyuan3D-2.1")
        if target == "mac":
            repo_names.append("Hunyuan3D-2.1-mlx")
    if "trellis" in backends:
        repo_names.append("trellis-mac" if target == "mac" else "TRELLIS")
    if "triposg" in backends:
        repo_names.append("TripoSG")
    if target in ("cuda-12gb", "colab"):
        repo_names.append("UniRig")

    repos_status = {}
    for name in repo_names:
        path = repo_checkout_dir(data_dir, name)
        repos_status[name] = {
            "path": str(path),
            "ready": path.is_dir(),
        }

    hf_home = Path(default_hf_home(data_dir, target))
    realesrgan = data_dir / "models" / "weights" / "RealESRGAN_x4plus.pth"

    metal_advisory = None
    if target == "mac" and platform.system() == "Darwin":
        xcodebuild = shutil.which("xcodebuild")
        if not xcodebuild:
            metal_advisory = (
                "xcodebuild not found; install Xcode CLI tools and run "
                "'xcodebuild -downloadComponent MetalToolchain' for trellis-mac."
            )

    all_envs_ready = all(v["ready"] for v in envs_status.values())
    all_repos_ready = all(v["ready"] for v in repos_status.values())

    return {
        "target": target,
        "data_dir": str(data_dir),
        "hf_home": str(hf_home),
        "hf_home_exists": hf_home.is_dir(),
        "realesrgan_present": realesrgan.is_file(),
        "tools": {
            "python": sys.executable,
            "uv": uv_bin,
            "blender": blender_bin,
            "git": git_bin,
            "sips": sips_bin,
            "nvidia_smi": nvidia_smi,
        },
        "envs": envs_status,
        "repos": repos_status,
        "ready": bool(uv_bin and blender_bin and all_envs_ready and all_repos_ready),
        "advisories": [a for a in [metal_advisory] if a],
        "bootstrap_command": (
            f"python3 {SCRIPT_DIR / '00_bootstrap.py'} "
            f"--target {target} --backends {','.join(backends)}"
        ),
    }


def _run_step(cmd: list[str], env: dict[str, str]) -> None:
    print(f"[bootstrap] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, env=env)


def execute_plan(plan: dict[str, Any]) -> None:
    """Execute the bootstrap plan (requires network access for uv/git/HF)."""
    if not shutil.which("uv"):
        raise SystemExit(
            "uv is required for bootstrapping. Install uv from https://docs.astral.sh/uv/"
        )
    if not shutil.which("git"):
        raise SystemExit("git is required for bootstrapping.")

    data_dir = Path(plan["data_dir"])
    (data_dir / "envs").mkdir(parents=True, exist_ok=True)
    (data_dir / "models" / "repos").mkdir(parents=True, exist_ok=True)
    (data_dir / "models" / "weights").mkdir(parents=True, exist_ok=True)
    (data_dir / "runs").mkdir(parents=True, exist_ok=True)

    run_env = os.environ.copy()
    run_env["HF_HOME"] = plan["hf_home"]

    for env_spec in plan["envs"]:
        env_path = Path(env_spec["path"])
        for cmd in env_spec["commands"]:
            if cmd[0] == "uv" and cmd[1] == "venv" and env_path.is_dir():
                print(f"[bootstrap] venv already exists: {env_path}", flush=True)
                continue
            if cmd[0] == "git" and cmd[1] == "clone" and Path(cmd[-1]).is_dir():
                print(f"[bootstrap] repo already exists: {cmd[-1]}", flush=True)
                continue
            _run_step(cmd, run_env)

    if not plan["skip_weights"]:
        for w in plan["weights"]:
            if w.get("url"):
                dest = Path(w["dest"])
                if dest.is_file():
                    print(f"[bootstrap] weight already exists: {dest}", flush=True)
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                _run_step(
                    ["curl", "-L", "--fail", "-o", str(dest), w["url"]],
                    run_env,
                )
            elif w.get("id"):
                py = env_python(data_dir, w["env"])
                if not py.is_file():
                    continue
                dl_code = (
                    "from huggingface_hub import snapshot_download; "
                    f"snapshot_download(repo_id={w['id']!r})"
                )
                subfolders = w.get("subfolders")
                if subfolders:
                    patterns = [f"{s}/*" for s in subfolders]
                    dl_code = (
                        "from huggingface_hub import snapshot_download; "
                        f"snapshot_download(repo_id={w['id']!r}, allow_patterns={patterns!r})"
                    )
                if not w.get("required", True):
                    try:
                        _run_step([str(py), "-c", dl_code], run_env)
                    except subprocess.CalledProcessError:
                        print(
                            f"[bootstrap] optional weight {w['id']} skipped "
                            "(likely gated or unavailable).",
                            flush=True,
                        )
                else:
                    _run_step([str(py), "-c", dl_code], run_env)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Bootstrap isolated uv environments, model repos, and weights for 3dizer."
    )
    parser.add_argument(
        "--target",
        choices=VALID_TARGETS,
        default=None,
        help="Target hardware tier (default: auto-detected).",
    )
    parser.add_argument(
        "--backends",
        default="hunyuan,trellis,triposg",
        help="Comma-separated Stage 2 backends to configure (default: hunyuan,trellis,triposg).",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Override <DATA_DIR> (else THREEDIZER_HOME -> config.toml -> ~/.local/share/3dizer).",
    )
    parser.add_argument(
        "--skip-weights",
        action="store_true",
        help="Set up venvs and repos without downloading model checkpoints.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print structured execution plan JSON without touching network or disk.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Inspect local readiness of tools, venvs, repos, and weights offline.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    target = args.target or detect_target()
    backends = _parse_backends(args.backends)
    data_dir = resolve_data_dir(args.data_dir)

    if args.check:
        report = check_local_readiness(target, backends, data_dir)
        print(json.dumps(report, indent=2))
        return 0

    plan = build_plan(
        target=target,
        backends=backends,
        data_dir=data_dir,
        skip_weights=args.skip_weights,
    )
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    execute_plan(plan)
    print(json.dumps({"status": "ok", "target": target, "data_dir": str(data_dir)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
