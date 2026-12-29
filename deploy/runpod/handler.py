"""RunPod Serverless worker handler for 3dizer.

Uses ``/runpod-volume/3dizer-cache`` Network Volume when mounted (falling back
to ``/tmp/3dizer-cache``). Supports Hunyuan3D-2.1, TRELLIS.2, TripoSG, and UniRig.
"""

from __future__ import annotations

import base64
import binascii
import gc
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


RUNPOD_VOLUME = Path("/runpod-volume")
DEFAULT_VOLUME_CACHE = RUNPOD_VOLUME / "3dizer-cache"
FALLBACK_CACHE = Path("/tmp/3dizer-cache")


def _resolve_cache_root(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return explicit
    if RUNPOD_VOLUME.is_dir():
        return DEFAULT_VOLUME_CACHE
    return FALLBACK_CACHE


def _free_cuda() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _decode_inputs_to_dir(inputs_b64: dict[str, Any], stage_kind: str, in_dir: Path) -> dict[str, Path]:
    if not isinstance(inputs_b64, dict) or not inputs_b64.get("input"):
        raise ValueError("Job input 'inputs_b64' must include a non-empty 'input' field.")
    in_dir.mkdir(parents=True, exist_ok=True)
    decoded: dict[str, Path] = {}
    for key, raw_b64 in inputs_b64.items():
        if not isinstance(raw_b64, str) or not raw_b64.strip():
            continue
        if key == "input":
            fname = "rgba.png" if stage_kind == "gen" else "low.glb"
        elif key == "shape":
            fname = "shape_raw.glb"
        else:
            fname = f"{key}.bin"
        try:
            data = base64.b64decode(raw_b64, validate=False)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"Invalid base64 for input '{key}': {exc}") from exc
        target = in_dir / fname
        target.write_bytes(data)
        decoded[key] = target
    return decoded


def _run_hunyuan_gen(
    inputs: dict[str, Path],
    args: dict[str, Any],
    out_dir: Path,
    out_path: Path,
    hf_home: Path,
) -> None:
    substage = str(args.get("substage", "all"))
    shape_path = out_dir / "shape_raw.glb"
    rgba_path = inputs["input"]

    if substage in ("all", "shape"):
        from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

        shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            "tencent/Hunyuan3D-2.1",
            subfolder="hunyuan3d-dit-v2-1",
            cache_dir=str(hf_home),
        )
        mesh = shape_pipe(
            image=str(rgba_path),
            num_inference_steps=int(args.get("steps", 50)),
            seed=int(args.get("seed", 42)),
        )[0]
        mesh.export(str(shape_path))
        del shape_pipe, mesh
        _free_cuda()
    elif "shape" in inputs:
        shutil.copy2(inputs["shape"], shape_path)
    else:
        raise ValueError("Hunyuan paint-only substage requires 'shape' in inputs_b64.")

    if substage in ("all", "paint"):
        from hy3dpaint.textureGenPipeline import Hunyuan3DPaintConfig, Hunyuan3DPaintPipeline

        conf = Hunyuan3DPaintConfig(
            max_num_view=int(args.get("max_num_view", 6)),
            resolution=int(args.get("paint_res", 512)),
        )
        paint_pipe = Hunyuan3DPaintPipeline(conf)
        paint_pipe(
            mesh_path=str(shape_path),
            image_path=str(rgba_path),
            output_mesh_path=str(out_path),
        )
        del paint_pipe
        _free_cuda()
    else:
        shutil.copy2(shape_path, out_path)


def _run_trellis_gen(
    inputs: dict[str, Path],
    args: dict[str, Any],
    out_path: Path,
    hf_home: Path,
) -> None:
    from PIL import Image
    from trellis2.pipelines import Trellis2ImageTo3DPipeline

    pipe = Trellis2ImageTo3DPipeline.from_pretrained(
        "microsoft/TRELLIS.2-4B",
        cache_dir=str(hf_home),
    )
    if hasattr(pipe, "cuda"):
        pipe.cuda()
    img = Image.open(inputs["input"]).convert("RGBA")
    outputs = pipe.run(img, seed=int(args.get("seed", 42)))
    if hasattr(outputs, "export"):
        outputs.export(str(out_path))
    else:
        outputs[0].export(str(out_path))
    del pipe, outputs
    _free_cuda()


def _run_triposg_gen(
    inputs: dict[str, Path],
    args: dict[str, Any],
    out_path: Path,
    hf_home: Path,
) -> None:
    from PIL import Image
    from triposg.pipelines.pipeline_triposg import TripoSGPipeline

    pipe = TripoSGPipeline.from_pretrained(
        "VAST-AI/TripoSG",
        cache_dir=str(hf_home),
    )
    if hasattr(pipe, "to"):
        pipe.to("cuda")
    img = Image.open(inputs["input"]).convert("RGBA")
    result = pipe(
        img,
        num_inference_steps=int(args.get("steps", 50)),
        seed=int(args.get("seed", 42)),
    )
    mesh = result.meshes[0] if hasattr(result, "meshes") else result[0]
    mesh.export(str(out_path))
    del pipe, result, mesh
    _free_cuda()


def _run_unirig(inputs: dict[str, Path], out_path: Path) -> None:
    mesh_in = inputs["input"]
    unirig_dir = Path(os.environ.get("UNIRIG_DIR", "/opt/UniRig"))
    gen_script = unirig_dir / "launch" / "inference" / "generate_rig.py"
    if not gen_script.is_file():
        raise RuntimeError(f"UniRig inference script not found at {gen_script}")
    cmd = [
        sys.executable,
        str(gen_script),
        "--input",
        str(mesh_in),
        "--output",
        str(out_path),
    ]
    subprocess.run(cmd, cwd=str(unirig_dir), check=True)


def execute_job(job_input: dict[str, Any], *, cache_root: Path | None = None) -> dict[str, Any]:
    """Execute one RunPod Serverless job input dict and return ``{ok, output_filename, glb_b64}``."""
    if not isinstance(job_input, dict):
        raise ValueError("RunPod job 'input' must be a JSON object.")

    stage_kind = str(job_input.get("stage_kind") or "").strip().lower()
    if stage_kind not in ("gen", "rig"):
        raise ValueError(f"Unsupported stage_kind: {stage_kind!r}. Expected 'gen' or 'rig'.")

    args = dict(job_input.get("args") or {})
    default_out = "high_raw.glb" if stage_kind == "gen" else "unirig_raw.glb"
    out_filename = str(job_input.get("output_filename") or default_out)

    croot = _resolve_cache_root(cache_root)
    hf_home = croot / "hf"
    torch_home = croot / "torch"
    hf_home.mkdir(parents=True, exist_ok=True)
    torch_home.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(hf_home))
    os.environ.setdefault("HF_HUB_CACHE", str(hf_home / "hub"))
    os.environ.setdefault("TORCH_HOME", str(torch_home))

    with tempfile.TemporaryDirectory(prefix="3dizer_runpod_") as td:
        work = Path(td)
        in_dir = work / "in"
        out_dir = work / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / out_filename

        inputs = _decode_inputs_to_dir(job_input.get("inputs_b64") or {}, stage_kind, in_dir)

        if stage_kind == "gen":
            backend = str(args.get("backend", "hunyuan")).strip().lower()
            if backend == "hunyuan":
                _run_hunyuan_gen(inputs, args, out_dir, out_path, hf_home)
            elif backend == "trellis":
                _run_trellis_gen(inputs, args, out_path, hf_home)
            elif backend == "triposg":
                _run_triposg_gen(inputs, args, out_path, hf_home)
            else:
                raise ValueError(f"Unsupported RunPod gen backend: {backend!r}")
        else:
            _run_unirig(inputs, out_path)

        if not out_path.is_file():
            raise RuntimeError(f"Stage '{stage_kind}' did not produce expected output: {out_filename}")

        glb_b64 = base64.b64encode(out_path.read_bytes()).decode("ascii")

    return {
        "ok": True,
        "output_filename": out_filename,
        "glb_b64": glb_b64,
    }


def handler(job: dict[str, Any]) -> dict[str, Any]:
    """RunPod Serverless entrypoint."""
    job_input = job.get("input") if isinstance(job, dict) else {}
    try:
        return execute_job(job_input or {})
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


if __name__ == "__main__":
    import runpod

    runpod.serverless.start({"handler": handler})
