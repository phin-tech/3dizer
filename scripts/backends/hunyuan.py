"""Tencent Hunyuan3D-2.1 backend with strict two-substage process isolation.

Why two OS subprocesses?
  - 02a_shape loads `hunyuan3d-dit-v2-1` (~10 GB) -> writes `shape_raw.glb` -> EXITS
    so 100% of VRAM / unified memory is reclaimed by the OS.
  - 02b_paint runs in a brand-new subprocess taking `shape_raw.glb` + `rgba.png` ->
    writes `high_raw.glb`:
      * mac       : prefers Apple MLX (`Hunyuan3D-2.1-mlx`), else MPS attention slicing.
      * cuda low  : RTX 4070 12 GB uses `mmgp` / `enable_model_cpu_offload()` (<= 11 GB).
      * colab     : L4/A100 24 GB+ runs native CUDA `hunyuan3d-paintpbr-v2-1` (~21 GB).
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

from scripts.backends import (
    bootstrap_hint,
    default_hf_home,
    env_python,
    repo_checkout_dir,
)

# Inline worker executed inside <DATA_DIR>/envs/env-hunyuan/bin/python
_SHAPE_WORKER_CODE = r"""
import argparse
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--device", required=True, choices=["mps", "cuda", "cpu"])
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--repo-dir", required=True)
parser.add_argument("--model-id", default="tencent/Hunyuan3D-2.1")
parser.add_argument("--subfolder", default="hunyuan3d-dit-v2-1")
args = parser.parse_args()

repo_dir = Path(args.repo_dir)
for candidate in (repo_dir, repo_dir / "hy3dshape"):
    if candidate.is_dir() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import torch
from PIL import Image
from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

torch.manual_seed(args.seed)
if args.device == "cuda" and torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)

dtype = torch.float16 if args.device in ("cuda", "mps") else torch.float32
pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
    args.model_id,
    subfolder=args.subfolder,
    torch_dtype=dtype,
)
pipe = pipe.to(args.device)

image = Image.open(args.input).convert("RGBA")
mesh = pipe(image=image, seed=args.seed)[0]
out_path = Path(args.output)
out_path.parent.mkdir(parents=True, exist_ok=True)
mesh.export(str(out_path))
print(f"[hunyuan:02a_shape] Wrote {out_path}")
"""

_PAINT_WORKER_CODE = r"""
import argparse
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True, help="Reference RGBA PNG")
parser.add_argument("--mesh", required=True, help="Input untextured shape_raw.glb")
parser.add_argument("--output", required=True, help="Output painted high_raw.glb")
parser.add_argument("--device", required=True, choices=["mps", "cuda", "cpu"])
parser.add_argument("--painter-impl", required=True, choices=["mlx", "mps_sliced", "cuda_native", "cuda_mmgp_offload"])
parser.add_argument("--offload-mode", default="none", choices=["none", "mmgp", "sequential_cpu"])
parser.add_argument("--low-vram", action="store_true")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--repo-dir", required=True)
parser.add_argument("--mlx-repo-dir", default="")
parser.add_argument("--model-id", default="tencent/Hunyuan3D-2.1")
parser.add_argument("--subfolder", default="hunyuan3d-paintpbr-v2-1")
args = parser.parse_args()

out_path = Path(args.output)
out_path.parent.mkdir(parents=True, exist_ok=True)

if args.painter_impl == "mlx" and args.mlx_repo_dir:
    mlx_dir = Path(args.mlx_repo_dir)
    if mlx_dir.is_dir() and str(mlx_dir) not in sys.path:
        sys.path.insert(0, str(mlx_dir))
    import importlib
    if importlib.util.find_spec("mlx") is not None:
        # Delegate to MLX PaintPBR pipeline when installed
        from hy3dpaint_mlx.textureGenPipeline import Hunyuan3DPaintPipeline as MLXPaintPipeline
        pipe = MLXPaintPipeline.from_pretrained(args.model_id, subfolder=args.subfolder)
        pipe(mesh_path=args.mesh, image_path=args.input, output_path=str(out_path))
        print(f"[hunyuan:02b_paint:mlx] Wrote {out_path}")
        sys.exit(0)

repo_dir = Path(args.repo_dir)
for candidate in (repo_dir, repo_dir / "hy3dpaint"):
    if candidate.is_dir() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import torch
import trimesh
from PIL import Image
from hy3dpaint.textureGenPipeline import Hunyuan3DPaintPipeline, Hunyuan3DPaintConfig

torch.manual_seed(args.seed)
if args.device == "cuda" and torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)

conf = Hunyuan3DPaintConfig(max_num_view=6, resolution=768)
paint_pipe = Hunyuan3DPaintPipeline(conf)

if args.painter_impl == "cuda_mmgp_offload" or args.low_vram:
    # Prefer mmgp sequential block offloading on 12 GB GPUs (RTX 4070)
    try:
        from mmgp import offload
        offload.all(paint_pipe, profile=4)
        print("[hunyuan:02b_paint] Enabled mmgp sequential offloading (<=11 GB VRAM)")
    except Exception:
        if hasattr(paint_pipe, "enable_model_cpu_offload"):
            paint_pipe.enable_model_cpu_offload()
            print("[hunyuan:02b_paint] Enabled diffusers enable_model_cpu_offload()")
        elif hasattr(paint_pipe, "enable_sequential_cpu_offload"):
            paint_pipe.enable_sequential_cpu_offload()
            print("[hunyuan:02b_paint] Enabled enable_sequential_cpu_offload()")
elif args.painter_impl == "mps_sliced":
    if hasattr(paint_pipe, "enable_attention_slicing"):
        paint_pipe.enable_attention_slicing()
    print("[hunyuan:02b_paint] Enabled MPS attention slicing")

mesh = trimesh.load(args.mesh, force="mesh")
image = Image.open(args.input).convert("RGBA")
result = paint_pipe(mesh, image=image)
if hasattr(result, "export"):
    result.export(str(out_path))
print(f"[hunyuan:02b_paint:{args.painter_impl}] Wrote {out_path}")
"""


def _resolve_device_and_paint_mode(
    compute: str,
    low_vram: bool,
    data_dir: Path,
    prefer_mlx: bool = True,
) -> tuple[str, str, str]:
    """Return (device, painter_impl, offload_mode) for the target compute tier."""
    if compute == "mac":
        mlx_repo = repo_checkout_dir(data_dir, "Hunyuan3D-2.1-mlx")
        if prefer_mlx and mlx_repo.is_dir():
            return "mps", "mlx", "none"
        return "mps", "mps_sliced", "none"

    if compute == "cuda":
        if low_vram:
            return "cuda", "cuda_mmgp_offload", "mmgp"
        return "cuda", "cuda_native", "none"

    # colab / colab-drive (L4 24 GB / A100 40-80 GB / H100 80 GB)
    if low_vram:
        return "cuda", "cuda_mmgp_offload", "mmgp"
    return "cuda", "cuda_native", "none"


def build_shape_command(
    input_png: Path,
    shape_glb: Path,
    data_dir: Path,
    compute: str = "mac",
    seed: int = 42,
) -> tuple[list[str], dict[str, str]]:
    """Build the isolated 02a_shape subprocess command and environment."""
    py = env_python(data_dir, "env-hunyuan")
    repo_dir = repo_checkout_dir(data_dir, "Hunyuan3D-2.1")
    device = "mps" if compute == "mac" else "cuda"

    cmd = [
        str(py),
        "-c",
        _SHAPE_WORKER_CODE,
        "--input",
        str(input_png),
        "--output",
        str(shape_glb),
        "--device",
        device,
        "--seed",
        str(seed),
        "--repo-dir",
        str(repo_dir),
        "--model-id",
        "tencent/Hunyuan3D-2.1",
        "--subfolder",
        "hunyuan3d-dit-v2-1",
    ]
    env = os.environ.copy()
    env["HF_HOME"] = default_hf_home(data_dir, compute)
    if device == "mps":
        env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    return cmd, env


def build_paint_command(
    input_png: Path,
    shape_glb: Path,
    output_glb: Path,
    data_dir: Path,
    compute: str = "mac",
    seed: int = 42,
    low_vram: bool = False,
    prefer_mlx: bool = True,
) -> tuple[list[str], dict[str, str], dict[str, str]]:
    """Build the isolated 02b_paint subprocess command, env, and mode metadata."""
    py = env_python(data_dir, "env-hunyuan")
    repo_dir = repo_checkout_dir(data_dir, "Hunyuan3D-2.1")
    mlx_repo_dir = repo_checkout_dir(data_dir, "Hunyuan3D-2.1-mlx")
    device, painter_impl, offload_mode = _resolve_device_and_paint_mode(
        compute=compute,
        low_vram=low_vram,
        data_dir=data_dir,
        prefer_mlx=prefer_mlx,
    )

    cmd = [
        str(py),
        "-c",
        _PAINT_WORKER_CODE,
        "--input",
        str(input_png),
        "--mesh",
        str(shape_glb),
        "--output",
        str(output_glb),
        "--device",
        device,
        "--painter-impl",
        painter_impl,
        "--offload-mode",
        offload_mode,
        "--seed",
        str(seed),
        "--repo-dir",
        str(repo_dir),
        "--mlx-repo-dir",
        str(mlx_repo_dir),
        "--model-id",
        "tencent/Hunyuan3D-2.1",
        "--subfolder",
        "hunyuan3d-paintpbr-v2-1",
    ]
    if low_vram:
        cmd.append("--low-vram")

    env = os.environ.copy()
    env["HF_HOME"] = default_hf_home(data_dir, compute)
    if device == "mps":
        env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

    meta = {
        "device": device,
        "painter_impl": painter_impl,
        "offload_mode": offload_mode,
        "hf_home": env["HF_HOME"],
    }
    return cmd, env, meta


def build_execution_plan(
    input_png: Path,
    out_dir: Path,
    data_dir: Path,
    compute: str = "mac",
    substage: str = "all",
    seed: int = 42,
    low_vram: bool = False,
    prefer_mlx: bool = True,
) -> dict[str, Any]:
    """Return structured subprocess plan for 02a_shape and/or 02b_paint."""
    shape_glb = out_dir / "shape_raw.glb"
    high_raw_glb = out_dir / "high_raw.glb"
    steps: list[dict[str, Any]] = []

    if substage in ("all", "shape"):
        s_cmd, s_env = build_shape_command(
            input_png=input_png,
            shape_glb=shape_glb,
            data_dir=data_dir,
            compute=compute,
            seed=seed,
        )
        steps.append(
            {
                "substage": "02a_shape",
                "output": str(shape_glb),
                "cmd": s_cmd,
                "hf_home": s_env["HF_HOME"],
                "device": "mps" if compute == "mac" else "cuda",
                "mps_fallback": s_env.get("PYTORCH_ENABLE_MPS_FALLBACK"),
                "isolated_subprocess": True,
            }
        )

    if substage in ("all", "paint"):
        p_cmd, p_env, p_meta = build_paint_command(
            input_png=input_png,
            shape_glb=shape_glb,
            output_glb=high_raw_glb,
            data_dir=data_dir,
            compute=compute,
            seed=seed,
            low_vram=low_vram,
            prefer_mlx=prefer_mlx,
        )
        steps.append(
            {
                "substage": "02b_paint",
                "input_mesh": str(shape_glb),
                "output": str(high_raw_glb),
                "cmd": p_cmd,
                "isolated_subprocess": True,
                **p_meta,
                "mps_fallback": p_env.get("PYTORCH_ENABLE_MPS_FALLBACK"),
            }
        )

    return {
        "backend": "hunyuan",
        "model_id": "tencent/Hunyuan3D-2.1",
        "compute": compute,
        "substage": substage,
        "low_vram": low_vram,
        "env_python": str(env_python(data_dir, "env-hunyuan")),
        "process_isolated": True,
        "steps": steps,
    }


def _require_env(data_dir: Path, compute: str) -> Path:
    py = env_python(data_dir, "env-hunyuan")
    if not py.is_file():
        raise RuntimeError(
            f"Hunyuan3D-2.1 environment not found at {py}.\n"
            f"Bootstrap it with:\n  {bootstrap_hint('hunyuan', compute)}"
        )
    return py


def run_shape(
    input_png: Path,
    shape_glb: Path,
    data_dir: Path,
    compute: str = "mac",
    seed: int = 42,
) -> dict[str, Any]:
    """Run 02a_shape in an isolated subprocess (exits to free ~10 GB memory)."""
    _require_env(data_dir, compute)
    shape_glb.parent.mkdir(parents=True, exist_ok=True)
    cmd, env = build_shape_command(
        input_png=input_png,
        shape_glb=shape_glb,
        data_dir=data_dir,
        compute=compute,
        seed=seed,
    )
    proc = subprocess.run(cmd, env=env, text=True)
    if proc.returncode != 0 or not shape_glb.is_file():
        raise RuntimeError(
            f"Hunyuan 02a_shape subprocess failed with exit code {proc.returncode}"
        )
    return {
        "substage": "02a_shape",
        "shape_raw_glb": str(shape_glb),
        "device": "mps" if compute == "mac" else "cuda",
        "hf_home": env["HF_HOME"],
    }


def run_paint_only(
    input_png: Path,
    shape_glb: Path,
    output_glb: Path,
    data_dir: Path,
    compute: str = "mac",
    seed: int = 42,
    low_vram: bool = False,
) -> dict[str, Any]:
    """Run 02b_paint in a fresh subprocess on any existing shape_raw.glb mesh."""
    _require_env(data_dir, compute)
    if not shape_glb.is_file():
        raise FileNotFoundError(
            f"Expected existing mesh for 02b_paint at {shape_glb}. "
            "Run with --substage shape (or --substage all) first."
        )
    output_glb.parent.mkdir(parents=True, exist_ok=True)
    cmd, env, meta = build_paint_command(
        input_png=input_png,
        shape_glb=shape_glb,
        output_glb=output_glb,
        data_dir=data_dir,
        compute=compute,
        seed=seed,
        low_vram=low_vram,
    )
    proc = subprocess.run(cmd, env=env, text=True)
    if proc.returncode != 0 or not output_glb.is_file():
        raise RuntimeError(
            f"Hunyuan 02b_paint subprocess failed with exit code {proc.returncode}"
        )
    return {
        "substage": "02b_paint",
        "shape_raw_glb": str(shape_glb),
        "high_raw_glb": str(output_glb),
        **meta,
    }


def run(
    input_png: Path,
    out_dir: Path,
    data_dir: Path,
    compute: str = "mac",
    substage: str = "all",
    seed: int = 42,
    low_vram: bool = False,
    painter: str = "native",
) -> dict[str, Any]:
    """Execute Hunyuan3D-2.1 Stage 2 with subprocess exit between shape and paint."""
    out_dir.mkdir(parents=True, exist_ok=True)
    shape_glb = out_dir / "shape_raw.glb"
    high_raw_glb = out_dir / "high_raw.glb"
    results: dict[str, Any] = {
        "backend": "hunyuan",
        "painter": painter,
        "substage": substage,
        "compute": compute,
        "low_vram": low_vram,
        "process_isolated": True,
    }

    if substage in ("all", "shape"):
        results["shape_step"] = run_shape(
            input_png=input_png,
            shape_glb=shape_glb,
            data_dir=data_dir,
            compute=compute,
            seed=seed,
        )

    if substage == "shape":
        return results

    if painter == "none":
        # User explicitly requested untextured shape copied as high_raw
        import shutil

        shutil.copy2(shape_glb, high_raw_glb)
        results["high_raw_glb"] = str(high_raw_glb)
        return results

    if substage in ("all", "paint"):
        results["paint_step"] = run_paint_only(
            input_png=input_png,
            shape_glb=shape_glb,
            output_glb=high_raw_glb,
            data_dir=data_dir,
            compute=compute,
            seed=seed,
            low_vram=low_vram,
        )
        results["high_raw_glb"] = str(high_raw_glb)

    return results
