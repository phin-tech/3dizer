#!/usr/bin/env python3
"""Stage 2: Generate canonicalized high-poly PBR mesh (`high.glb`).

Backends:
  - hunyuan : Tencent Hunyuan3D-2.1 (default, opted in; two-substage isolated)
  - trellis : Microsoft TRELLIS / trellis-mac / TRELLIS.2-4B
  - triposg : VAST-AI TripoSG (MIT, fast draft)
  - mock    : Offline headless Blender procedural PBR high-poly generator

Supports mix-and-match painting (`--backend trellis --painter hunyuan`),
substage isolation (`--substage shape | paint | all`), and remote dispatch
(`--compute colab | colab-drive | modal | runpod | cuda`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.backends import (
    canonicalize,
    detect_compute,
    hunyuan,
    load_config_dict,
    procedural_mock,
    resolve_data_dir,
    trellis,
    triposg,
)

VALID_BACKENDS = ("hunyuan", "trellis", "triposg", "mock")
VALID_PAINTERS = ("native", "hunyuan", "none")
VALID_SUBSTAGES = ("all", "shape", "paint")
VALID_COMPUTES = ("mac", "cuda", "colab", "colab-drive", "modal", "runpod")
VALID_COLAB_GPUS = ("L4", "A100", "H100")
VALID_MODAL_GPUS = ("L4", "L40S", "A100", "H100")


def _dispatch_remote(
    compute: str,
    input_png: Path,
    out_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Delegate Stage 2 execution to lib.remote.{colab_cli,colab_drive,modal_cloud,runpod_serverless,ssh_cuda}."""
    cfg = load_config_dict()
    input_files: dict[str, str | Path] = {"input": input_png}
    shape_path = out_dir / "shape_raw.glb"
    if args.substage == "paint" and shape_path.is_file():
        input_files["shape"] = shape_path

    args_dict: dict[str, Any] = {
        "backend": args.backend,
        "painter": args.painter,
        "substage": args.substage,
        "height": args.height,
        "seed": args.seed,
        "low_vram": args.low_vram,
    }
    output_filename = "shape_raw.glb" if args.substage == "shape" else "high_raw.glb"

    if compute == "colab":
        try:
            from lib.remote import colab_cli  # type: ignore[import-not-found]
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Remote compute driver 'lib.remote.colab_cli' is not available. "
                "Use --compute mac or --local-exec."
            ) from exc
        colab_cfg = cfg.get("colab", {}) if isinstance(cfg.get("colab"), dict) else {}
        result_path = colab_cli.run_remote_stage(
            stage_kind="gen",
            input_files=input_files,
            args_dict=args_dict,
            out_dir=out_dir,
            gpu=args.colab_gpu or str(colab_cfg.get("gpu", "L4")),
            session_name=colab_cfg.get("session_name") or None,
            ephemeral=True,
            drive_cache=str(colab_cfg.get("drive_cache") or colab_cli.DEFAULT_DRIVE_CACHE),
            output_filename=output_filename,
        )
        return {"transport": "colab_cli", "result_path": str(result_path)}

    if compute == "colab-drive":
        try:
            from lib.remote import colab_drive  # type: ignore[import-not-found]
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Remote compute driver 'lib.remote.colab_drive' is not available. "
                "Use --compute mac or --local-exec."
            ) from exc
        colab_cfg = cfg.get("colab", {}) if isinstance(cfg.get("colab"), dict) else {}
        result_path = colab_drive.submit_and_wait(
            stage_kind="gen",
            input_files=input_files,
            args_dict=args_dict,
            out_dir=out_dir,
            config_drive_dir=str(colab_cfg.get("local_drive_dir", "")),
            output_filename=output_filename,
        )
        return {"transport": "colab_drive", "result_path": str(result_path)}

    if compute == "modal":
        try:
            from lib.remote import modal_cloud  # type: ignore[import-not-found]
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Remote compute driver 'lib.remote.modal_cloud' is not available. "
                "Use --compute mac or --local-exec."
            ) from exc
        modal_cfg = cfg.get("modal", {}) if isinstance(cfg.get("modal"), dict) else {}
        gpu = args.modal_gpu or str(modal_cfg.get("gpu", "L40S"))
        result_path = modal_cloud.run_remote_stage(
            stage_kind="gen",
            input_files=input_files,
            args_dict=args_dict,
            out_dir=out_dir,
            gpu=gpu,
            app_name=str(modal_cfg.get("app_name", "3dizer-worker")),
            endpoint_url=str(modal_cfg.get("endpoint_url", "")),
            auth_token=str(modal_cfg.get("auth_token", "")),
            output_filename=output_filename,
        )
        return {"transport": "modal_cloud", "gpu": gpu, "result_path": str(result_path)}

    if compute == "runpod":
        try:
            from lib.remote import runpod_serverless  # type: ignore[import-not-found]
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Remote compute driver 'lib.remote.runpod_serverless' is not available. "
                "Use --compute mac or --local-exec."
            ) from exc
        runpod_cfg = cfg.get("runpod", {}) if isinstance(cfg.get("runpod"), dict) else {}
        result_path = runpod_serverless.run_remote_stage(
            stage_kind="gen",
            input_files=input_files,
            args_dict=args_dict,
            out_dir=out_dir,
            endpoint_id=str(runpod_cfg.get("endpoint_id", "")),
            api_key=str(runpod_cfg.get("api_key", "")),
            timeout_s=int(runpod_cfg.get("timeout_s", 600)),
            output_filename=output_filename,
        )
        return {"transport": "runpod_serverless", "result_path": str(result_path)}

    # compute == "cuda"
    try:
        from lib.remote import ssh_cuda  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Remote compute driver 'lib.remote.ssh_cuda' is not available. "
            "Use --compute mac or --local-exec."
        ) from exc
    cuda_cfg = cfg.get("cuda_host", {}) if isinstance(cfg.get("cuda_host"), dict) else {}
    ssh_target = str(cuda_cfg.get("ssh", "")).strip()
    if not ssh_target:
        raise RuntimeError(
            "Remote CUDA host is not configured. Set [cuda_host].ssh in "
            "~/.config/3dizer/config.toml or run with --local-exec on the CUDA host."
        )
    result_path = ssh_cuda.run_remote_stage(
        stage_kind="gen",
        input_files=input_files,
        args_dict=args_dict,
        out_dir=out_dir,
        ssh_target=ssh_target,
        remote_bin=str(cuda_cfg.get("remote_bin", "~/.local/bin/3dize")),
        vram_gb=int(cuda_cfg.get("vram_gb", 12)),
        output_filename=output_filename,
    )
    return {"transport": "ssh_cuda", "ssh_target": ssh_target, "result_path": str(result_path)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 2: Generate high-poly PBR GLB from Stage 1 rgba.png."
    )
    parser.add_argument("--input", required=True, help="Path to Stage 1 rgba.png.")
    parser.add_argument("--out-dir", required=True, help="Directory for Stage 2 outputs.")
    parser.add_argument(
        "--backend",
        choices=VALID_BACKENDS,
        default="hunyuan",
        help="High-poly 3D generator backend (default: hunyuan).",
    )
    parser.add_argument(
        "--painter",
        choices=VALID_PAINTERS,
        default="native",
        help="Texture painter override (e.g. --backend trellis --painter hunyuan).",
    )
    parser.add_argument(
        "--substage",
        choices=VALID_SUBSTAGES,
        default="all",
        help="Run all, shape-only (02a), or paint-only (02b reusing shape_raw.glb).",
    )
    parser.add_argument(
        "--compute",
        choices=VALID_COMPUTES,
        default=None,
        help="Compute target (default: auto-detected).",
    )
    parser.add_argument(
        "--colab-gpu",
        choices=VALID_COLAB_GPUS,
        default="L4",
        help="GPU tier when --compute colab (default: L4).",
    )
    parser.add_argument(
        "--modal-gpu",
        choices=VALID_MODAL_GPUS,
        default="L40S",
        help="GPU tier when --compute modal (default: L40S).",
    )
    parser.add_argument(
        "--height",
        type=float,
        default=1.0,
        help="Canonical output height in meters (default: 1.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic generation seed (default: 42).",
    )
    parser.add_argument(
        "--low-vram",
        action="store_true",
        help="Enable sequential CPU/mmgp offloading (e.g. RTX 4070 12 GB).",
    )
    parser.add_argument(
        "--local-exec",
        action="store_true",
        help="Force local execution even when --compute is cuda/colab/colab-drive/modal/runpod.",
    )
    parser.add_argument(
        "--archetype",
        choices=("auto", "humanoid", "prop"),
        default="auto",
        help="Optional hint for mock backend geometry archetype.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.monotonic()

    input_png = Path(args.input).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = resolve_data_dir()
    compute = args.compute or detect_compute()

    if not input_png.is_file():
        raise SystemExit(f"Input RGBA image not found: {input_png}")

    on_remote = args.local_exec or os.environ.get("THREEDIZER_ON_REMOTE") == "1"
    meta: dict[str, Any] = {
        "input_png": str(input_png),
        "out_dir": str(out_dir),
        "backend": args.backend,
        "painter": args.painter,
        "substage": args.substage,
        "compute": compute,
        "colab_gpu": args.colab_gpu if compute in ("colab", "colab-drive") else None,
        "modal_gpu": args.modal_gpu if compute == "modal" else None,
        "height": args.height,
        "seed": args.seed,
        "low_vram": args.low_vram,
        "data_dir": str(data_dir),
    }

    if compute in ("colab", "colab-drive", "modal", "runpod", "cuda") and not on_remote:
        remote_res = _dispatch_remote(compute, input_png, out_dir, args)
        meta["remote"] = remote_res
    elif args.backend == "mock":
        mock_res = procedural_mock.run(
            input_png=input_png,
            out_dir=out_dir,
            height=args.height,
            seed=args.seed,
            archetype=args.archetype,
            substage=args.substage,
        )
        meta["generation"] = mock_res
    elif args.backend == "hunyuan":
        hy_res = hunyuan.run(
            input_png=input_png,
            out_dir=out_dir,
            data_dir=data_dir,
            compute=compute,
            substage=args.substage,
            seed=args.seed,
            low_vram=args.low_vram,
            painter=args.painter,
        )
        meta["generation"] = hy_res
    elif args.backend == "trellis":
        tr_res = trellis.run(
            input_png=input_png,
            out_dir=out_dir,
            data_dir=data_dir,
            compute=compute,
            substage=args.substage,
            seed=args.seed,
            low_vram=args.low_vram,
            painter=args.painter,
        )
        meta["generation"] = tr_res
    elif args.backend == "triposg":
        ts_res = triposg.run(
            input_png=input_png,
            out_dir=out_dir,
            data_dir=data_dir,
            compute=compute,
            substage=args.substage,
            seed=args.seed,
            low_vram=args.low_vram,
            painter=args.painter,
        )
        meta["generation"] = ts_res
    else:
        raise SystemExit(f"Unsupported backend: {args.backend}")

    meta_path = out_dir / "gen_meta.json"
    if args.substage == "shape":
        meta["elapsed_sec"] = round(time.monotonic() - t0, 3)
        meta["outputs"] = {"shape_raw_glb": str(out_dir / "shape_raw.glb"), "gen_meta": str(meta_path)}
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(meta, indent=2))
        return 0

    raw_glb = out_dir / "high_raw.glb"
    high_glb = out_dir / "high.glb"
    canon_res = canonicalize.canonicalize_glb(
        input_glb=raw_glb,
        output_glb=high_glb,
        target_height=args.height,
        meta_path=meta_path,
        extra_meta={
            **meta,
            "elapsed_sec": round(time.monotonic() - t0, 3),
            "outputs": {
                "high_raw_glb": str(raw_glb),
                "high_glb": str(high_glb),
                "gen_meta": str(meta_path),
            },
        },
    )
    print(json.dumps(canon_res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
