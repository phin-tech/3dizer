"""VAST-AI TripoSG (MIT) fast draft Stage 2 backend wrapper."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from scripts.backends import (
    bootstrap_hint,
    default_hf_home,
    env_python,
    repo_checkout_dir,
)

_TRIPOSG_WORKER_CODE = r"""
import argparse
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--device", required=True, choices=["mps", "cuda", "cpu"])
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--repo-dir", required=True)
parser.add_argument("--model-id", default="VAST-AI/TripoSG")
args = parser.parse_args()

repo_dir = Path(args.repo_dir)
if repo_dir.is_dir() and str(repo_dir) not in sys.path:
    sys.path.insert(0, str(repo_dir))

import torch
from PIL import Image
from triposg.pipelines.pipeline_triposg import TripoSGPipeline

dtype = torch.float16 if args.device in ("cuda", "mps") else torch.float32
pipe = TripoSGPipeline.from_pretrained(args.model_id, torch_dtype=dtype).to(args.device)
image = Image.open(args.input).convert("RGBA")
generator = torch.Generator(device=args.device).manual_seed(args.seed)
outputs = pipe(image, generator=generator, num_inference_steps=50)
mesh = outputs.meshes[0]
out_path = Path(args.output)
out_path.parent.mkdir(parents=True, exist_ok=True)
mesh.export(str(out_path))
print(f"[triposg] Wrote {out_path}")
"""


def _resolve_triposg_python(data_dir: Path) -> Path:
    dedicated = env_python(data_dir, "env-triposg")
    if dedicated.is_file():
        return dedicated
    return env_python(data_dir, "env-trellis")


def build_command(
    input_png: Path,
    output_glb: Path,
    data_dir: Path,
    compute: str = "mac",
    seed: int = 42,
) -> tuple[list[str], dict[str, str], dict[str, Any]]:
    py = _resolve_triposg_python(data_dir)
    repo_dir = repo_checkout_dir(data_dir, "TripoSG")
    device = "mps" if compute == "mac" else "cuda"
    cmd = [
        str(py),
        "-c",
        _TRIPOSG_WORKER_CODE,
        "--input",
        str(input_png),
        "--output",
        str(output_glb),
        "--device",
        device,
        "--seed",
        str(seed),
        "--repo-dir",
        str(repo_dir),
        "--model-id",
        "VAST-AI/TripoSG",
    ]
    env = os.environ.copy()
    env["HF_HOME"] = default_hf_home(data_dir, compute)
    if device == "mps":
        env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    meta = {
        "backend": "triposg",
        "model_id": "VAST-AI/TripoSG",
        "device": device,
        "repo_dir": str(repo_dir),
        "hf_home": env["HF_HOME"],
    }
    return cmd, env, meta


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
    out_dir.mkdir(parents=True, exist_ok=True)
    py = _resolve_triposg_python(data_dir)
    if not py.is_file():
        raise RuntimeError(
            f"TripoSG environment not found at {py}.\n"
            f"Bootstrap it with:\n  {bootstrap_hint('triposg', compute)}"
        )

    shape_glb = out_dir / "shape_raw.glb"
    high_raw_glb = out_dir / "high_raw.glb"
    target_glb = shape_glb if (substage == "shape" or painter in ("hunyuan", "none")) else high_raw_glb

    cmd, env, meta = build_command(
        input_png=input_png,
        output_glb=target_glb,
        data_dir=data_dir,
        compute=compute,
        seed=seed,
    )
    if substage != "paint":
        proc = subprocess.run(cmd, env=env, text=True)
        if proc.returncode != 0 or not target_glb.is_file():
            raise RuntimeError(f"TripoSG subprocess failed (rc={proc.returncode})")

    if substage == "shape":
        meta["substage"] = "shape"
        meta["shape_raw_glb"] = str(shape_glb)
        return meta

    if painter == "hunyuan":
        from scripts.backends import hunyuan

        paint_res = hunyuan.run_paint_only(
            input_png=input_png,
            shape_glb=shape_glb,
            output_glb=high_raw_glb,
            data_dir=data_dir,
            compute=compute,
            seed=seed,
            low_vram=low_vram,
        )
        meta["painter"] = "hunyuan"
        meta["paint_step"] = paint_res
        meta["high_raw_glb"] = str(high_raw_glb)
        return meta

    if painter == "none":
        shutil.copy2(shape_glb, high_raw_glb)
        meta["painter"] = "none"
        meta["high_raw_glb"] = str(high_raw_glb)
        return meta

    meta["painter"] = "native"
    meta["high_raw_glb"] = str(high_raw_glb)
    return meta
