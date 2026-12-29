"""Modal serverless GPU worker for 3dizer (`modal deploy scripts/modal_worker.py`).

Bakes C++/CUDA extensions (spconv-cu120, nvdiffrast) and model repos
(Hunyuan3D-2.1, TRELLIS.2, TripoSG, UniRig) into the container image once at
deploy time so cold starts only restore weights from the persistent
``3dizer-weights`` Volume mounted at ``/weights``.
"""

from __future__ import annotations

import base64
import binascii
import gc
import hmac
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

APP_NAME = "3dizer-worker"
WEIGHTS_VOLUME_NAME = "3dizer-weights"
WEIGHTS_MOUNT = "/weights"
VALID_GPUS = ("L4", "L40S", "A100", "H100")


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
        raise ValueError("Payload 'inputs_b64' must include a non-empty 'input' field.")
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


def execute_stage_payload(
    payload: dict[str, Any],
    *,
    weights_root: str | Path = WEIGHTS_MOUNT,
    commit_fn: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Execute a ``gen`` or ``rig`` payload and return ``{ok, output_filename, glb_b64}``."""
    if not isinstance(payload, dict):
        raise ValueError("Payload must be a JSON object.")

    stage_kind = str(payload.get("stage_kind") or "").strip().lower()
    if stage_kind not in ("gen", "rig"):
        raise ValueError(f"Unsupported stage_kind: {stage_kind!r}. Expected 'gen' or 'rig'.")

    args = dict(payload.get("args") or {})
    default_out = "high_raw.glb" if stage_kind == "gen" else "unirig_raw.glb"
    out_filename = str(payload.get("output_filename") or default_out)

    wroot = Path(weights_root)
    hf_home = wroot / "hf"
    torch_home = wroot / "torch"
    hf_home.mkdir(parents=True, exist_ok=True)
    torch_home.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(hf_home))
    os.environ.setdefault("HF_HUB_CACHE", str(hf_home / "hub"))
    os.environ.setdefault("TORCH_HOME", str(torch_home))

    with tempfile.TemporaryDirectory(prefix="3dizer_modal_") as td:
        work = Path(td)
        in_dir = work / "in"
        out_dir = work / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / out_filename

        inputs = _decode_inputs_to_dir(payload.get("inputs_b64") or {}, stage_kind, in_dir)

        if stage_kind == "gen":
            backend = str(args.get("backend", "hunyuan")).strip().lower()
            if backend == "hunyuan":
                _run_hunyuan_gen(inputs, args, out_dir, out_path, hf_home)
            elif backend == "trellis":
                _run_trellis_gen(inputs, args, out_path, hf_home)
            elif backend == "triposg":
                _run_triposg_gen(inputs, args, out_path, hf_home)
            else:
                raise ValueError(f"Unsupported Modal gen backend: {backend!r}")
        else:
            _run_unirig(inputs, out_path)

        if not out_path.is_file():
            raise RuntimeError(f"Stage '{stage_kind}' did not produce expected output: {out_filename}")

        glb_b64 = base64.b64encode(out_path.read_bytes()).decode("ascii")

    if commit_fn is not None:
        try:
            commit_fn()
        except Exception:
            pass

    return {
        "ok": True,
        "output_filename": out_filename,
        "glb_b64": glb_b64,
    }


def verify_bearer_token(auth_header: str | None, expected_token: str | None = None) -> bool:
    """Validate optional ``Authorization: Bearer <token>`` against ``THREEDIZER_MODAL_AUTH_TOKEN``."""
    expected = (
        os.environ.get("THREEDIZER_MODAL_AUTH_TOKEN", "")
        if expected_token is None
        else expected_token
    ).strip()
    if not expected:
        return True
    if not auth_header:
        return False
    parts = auth_header.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return False
    return hmac.compare_digest(parts[1].strip(), expected)


def select_gpu_tier(raw_gpu: str | None) -> str:
    tier = str(raw_gpu or "L40S").strip().upper()
    if tier not in VALID_GPUS:
        raise ValueError(f"Unsupported Modal GPU tier {tier!r}. Expected one of {VALID_GPUS}.")
    return tier


# --- Modal App Definition (active when `modal` is installed during deploy/runtime) ---
try:
    import modal
except ImportError:
    modal = None  # type: ignore[assignment]


if modal is not None:
    app = modal.App(APP_NAME)
    weights_vol = modal.Volume.from_name(WEIGHTS_VOLUME_NAME, create_if_missing=True)

    image = (
        modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
        .apt_install(
            "git",
            "wget",
            "curl",
            "build-essential",
            "ninja-build",
            "ffmpeg",
            "libgl1",
            "libglib2.0-0",
            "libgomp1",
        )
        .env(
            {
                "HF_HOME": f"{WEIGHTS_MOUNT}/hf",
                "HF_HUB_CACHE": f"{WEIGHTS_MOUNT}/hf/hub",
                "TORCH_HOME": f"{WEIGHTS_MOUNT}/torch",
                "UNIRIG_DIR": "/opt/UniRig",
                "CUDA_HOME": "/usr/local/cuda",
                "FORCE_CUDA": "1",
                "PIP_NO_CACHE_DIR": "1",
            }
        )
        .pip_install(
            "torch==2.5.1",
            "torchvision==0.20.1",
            extra_index_url="https://download.pytorch.org/whl/cu124",
        )
        .pip_install(
            "trimesh",
            "Pillow",
            "rembg",
            "einops",
            "timm",
            "diffusers",
            "transformers",
            "accelerate",
            "huggingface_hub",
            "fastapi[standard]",
            "spconv-cu120",
            "omegaconf",
            "pymeshlab",
            "scikit-image",
            "scipy",
        )
        .run_commands(
            # Bake nvdiffrast once at deploy time
            "pip install --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git",
            # Bake Tencent Hunyuan3D-2.1 (hy3dshape + hy3dpaint + RealESRGAN_x4plus.pth)
            "git clone --depth 1 https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git /opt/Hunyuan3D-2.1",
            "pip install -e /opt/Hunyuan3D-2.1/hy3dshape",
            "pip install -e /opt/Hunyuan3D-2.1/hy3dpaint",
            "mkdir -p /opt/Hunyuan3D-2.1/hy3dpaint/ckpt",
            "wget -q -O /opt/Hunyuan3D-2.1/hy3dpaint/ckpt/RealESRGAN_x4plus.pth "
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
            # Bake Microsoft TRELLIS / TRELLIS.2
            "git clone --depth 1 --recurse-submodules https://github.com/microsoft/TRELLIS.git /opt/TRELLIS",
            "pip install -e /opt/TRELLIS || true",
            "git clone --depth 1 https://github.com/microsoft/TRELLIS.2.git /opt/TRELLIS.2 || true",
            "pip install -e /opt/TRELLIS.2 || true",
            # Bake VAST-AI TripoSG
            "git clone --depth 1 https://github.com/VAST-AI-Research/TripoSG.git /opt/TripoSG",
            "pip install -e /opt/TripoSG",
            # Bake VAST-AI UniRig
            "git clone --depth 1 https://github.com/VAST-AI-Research/UniRig.git /opt/UniRig",
            "pip install -r /opt/UniRig/requirements.txt || true",
        )
    )

    _COMMON_OPTS: dict[str, Any] = {
        "image": image,
        "volumes": {WEIGHTS_MOUNT: weights_vol},
        "scaledown_window": 60,
        "timeout": 900,
    }

    @app.function(gpu="L4", **_COMMON_OPTS)
    def run_stage_l4(payload: dict[str, Any]) -> dict[str, Any]:
        return execute_stage_payload(payload, weights_root=WEIGHTS_MOUNT, commit_fn=weights_vol.commit)

    @app.function(gpu="L40S", **_COMMON_OPTS)
    def run_stage_l40s(payload: dict[str, Any]) -> dict[str, Any]:
        return execute_stage_payload(payload, weights_root=WEIGHTS_MOUNT, commit_fn=weights_vol.commit)

    @app.function(gpu="A100", **_COMMON_OPTS)
    def run_stage_a100(payload: dict[str, Any]) -> dict[str, Any]:
        return execute_stage_payload(payload, weights_root=WEIGHTS_MOUNT, commit_fn=weights_vol.commit)

    @app.function(gpu="H100", **_COMMON_OPTS)
    def run_stage_h100(payload: dict[str, Any]) -> dict[str, Any]:
        return execute_stage_payload(payload, weights_root=WEIGHTS_MOUNT, commit_fn=weights_vol.commit)

    _GPU_DISPATCH = {
        "L4": run_stage_l4,
        "L40S": run_stage_l40s,
        "A100": run_stage_a100,
        "H100": run_stage_h100,
    }

    @app.function(image=image, timeout=960)
    @modal.fastapi_endpoint(method="POST")
    def web_run_stage(payload: dict[str, Any], request: Any = None) -> dict[str, Any]:
        from fastapi import HTTPException

        auth_header = request.headers.get("authorization") if request is not None else None
        if not verify_bearer_token(auth_header):
            raise HTTPException(status_code=401, detail="Unauthorized")
        try:
            gpu = select_gpu_tier(payload.get("gpu") if isinstance(payload, dict) else None)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _GPU_DISPATCH[gpu].remote(payload)
