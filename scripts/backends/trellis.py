"""Microsoft TRELLIS / trellis-mac Stage 2 backend wrapper."""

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

_TRELLIS_WORKER_CODE = r"""
import argparse
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--variant", required=True, choices=["trellis-mac", "trellis-1.2b", "trellis-2-4b"])
parser.add_argument("--device", required=True, choices=["mps", "cuda"])
parser.add_argument("--low-vram", action="store_true")
parser.add_argument("--untextured", action="store_true")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--repo-dir", required=True)
parser.add_argument("--model-id", required=True)
args = parser.parse_args()

repo_dir = Path(args.repo_dir)
if repo_dir.is_dir() and str(repo_dir) not in sys.path:
    sys.path.insert(0, str(repo_dir))

from PIL import Image
from trellis.pipelines import TrellisImageTo3DPipeline
from trellis.utils import postprocessing_utils

pipe = TrellisImageTo3DPipeline.from_pretrained(args.model_id)
if args.low_vram and hasattr(pipe, "enable_model_cpu_offload"):
    pipe.enable_model_cpu_offload()
else:
    pipe.to(args.device)

image = Image.open(args.input).convert("RGBA")
outputs = pipe.run(image, seed=args.seed)

out_path = Path(args.output)
out_path.parent.mkdir(parents=True, exist_ok=True)
if args.untextured:
    mesh = outputs["mesh"][0]
    glb = postprocessing_utils.to_glb(
        outputs["gaussian"][0],
        mesh,
        simplify=0.95,
        texture_size=512,
    )
    glb.export(str(out_path))
else:
    glb = postprocessing_utils.to_glb(
        outputs["gaussian"][0],
        outputs["mesh"][0],
        simplify=0.95,
        texture_size=1024,
    )
    glb.export(str(out_path))
print(f"[trellis:{args.variant}] Wrote {out_path}")
"""


def _variant_and_model(compute: str, low_vram: bool) -> tuple[str, str, str, str]:
    """Return (variant, device, repo_name, model_id)."""
    if compute == "mac":
        return "trellis-mac", "mps", "trellis-mac", "microsoft/TRELLIS-image-large"
    if compute in ("colab", "colab-drive") and not low_vram:
        return "trellis-2-4b", "cuda", "TRELLIS", "microsoft/TRELLIS.2-4B"
    return "trellis-1.2b", "cuda", "TRELLIS", "microsoft/TRELLIS-image-large"


def build_command(
    input_png: Path,
    output_glb: Path,
    data_dir: Path,
    compute: str = "mac",
    seed: int = 42,
    low_vram: bool = False,
    untextured: bool = False,
) -> tuple[list[str], dict[str, str], dict[str, Any]]:
    py = env_python(data_dir, "env-trellis")
    variant, device, repo_name, model_id = _variant_and_model(compute, low_vram)
    repo_dir = repo_checkout_dir(data_dir, repo_name)

    cmd = [
        str(py),
        "-c",
        _TRELLIS_WORKER_CODE,
        "--input",
        str(input_png),
        "--output",
        str(output_glb),
        "--variant",
        variant,
        "--device",
        device,
        "--seed",
        str(seed),
        "--repo-dir",
        str(repo_dir),
        "--model-id",
        model_id,
    ]
    if low_vram:
        cmd.append("--low-vram")
    if untextured:
        cmd.append("--untextured")

    env = os.environ.copy()
    env["HF_HOME"] = default_hf_home(data_dir, compute)
    if device == "mps":
        env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

    meta = {
        "backend": "trellis",
        "variant": variant,
        "device": device,
        "model_id": model_id,
        "repo_dir": str(repo_dir),
        "hf_home": env["HF_HOME"],
        "low_vram": low_vram,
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
    py = env_python(data_dir, "env-trellis")
    if not py.is_file():
        hint = bootstrap_hint("trellis", compute)
        metal_note = (
            "\nNote on macOS: run 'xcodebuild -downloadComponent MetalToolchain' "
            "if Metal shader compilation is required."
            if compute == "mac"
            else ""
        )
        raise RuntimeError(
            f"TRELLIS environment not found at {py}.\n"
            f"Bootstrap it with:\n  {hint}{metal_note}"
        )

    shape_glb = out_dir / "shape_raw.glb"
    high_raw_glb = out_dir / "high_raw.glb"
    target_glb = shape_glb if (substage == "shape" or painter in ("hunyuan", "none")) else high_raw_glb
    untextured = substage == "shape" or painter in ("hunyuan", "none")

    cmd, env, meta = build_command(
        input_png=input_png,
        output_glb=target_glb,
        data_dir=data_dir,
        compute=compute,
        seed=seed,
        low_vram=low_vram,
        untextured=untextured,
    )
    if substage != "paint":
        proc = subprocess.run(cmd, env=env, text=True)
        if proc.returncode != 0 or not target_glb.is_file():
            raise RuntimeError(f"TRELLIS subprocess failed (rc={proc.returncode})")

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
