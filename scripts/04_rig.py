#!/usr/bin/env python3
"""Stage 4: Godot 4 SkeletonProfileHumanoid / Quadruped Auto-Rigger + UniRig Adapter."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BLENDER_GODOT_RIG = REPO_ROOT / "scripts" / "blender" / "b_godot_rig.py"
BLENDER_POSTPROCESS = REPO_ROOT / "scripts" / "blender" / "b_postprocess_rig.py"
HUMANOID_SPEC = REPO_ROOT / "assets" / "rigs" / "godot_humanoid.json"
QUADRUPED_SPEC = REPO_ROOT / "assets" / "rigs" / "quadruped.json"


def _resolve_data_dir() -> Path:
    """Resolve <DATA_DIR> following DESIGN.md precedence."""
    env_home = os.environ.get("THREEDIZER_HOME")
    if env_home:
        return Path(env_home).expanduser().resolve()

    xdg_cfg = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    cfg_path = xdg_cfg / "3dizer" / "config.toml"
    if cfg_path.is_file():
        try:
            cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
            if cfg.get("data_dir"):
                return Path(str(cfg["data_dir"])).expanduser().resolve()
        except Exception:
            pass

    xdg_data = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return (xdg_data / "3dizer").resolve()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 4: Auto-rig low.glb for Godot 4")
    parser.add_argument("--input", required=True, help="Path to input low.glb")
    parser.add_argument("--out-dir", required=True, help="Output directory (04_rig/)")
    parser.add_argument("--rig", required=True, choices=["humanoid", "quadruped", "auto"])
    parser.add_argument("--rigger", choices=["auto", "template", "unirig"], default="auto")
    parser.add_argument("--compute", choices=["mac", "cuda", "colab", "colab-drive", "modal", "runpod"], default="mac")
    parser.add_argument("--colab-gpu", choices=["L4", "A100", "H100"], default="L4")
    parser.add_argument("--modal-gpu", choices=["L4", "L40S", "A100", "H100"], default="L40S")
    parser.add_argument("--fingers", action="store_true", help="Include humanoid finger bones")
    parser.add_argument("--test-anim", action="store_true", help="Embed rig_test-loop animation")
    parser.add_argument("--landmarks", default=None, help="Optional user landmarks JSON overrides")
    parser.add_argument("--blender-bin", default="/opt/homebrew/bin/blender", help="Path to Blender binary")
    return parser.parse_args(argv)


def _find_blender(configured: str) -> str:
    if Path(configured).is_file():
        return configured
    found = shutil.which("blender")
    if found:
        return found
    raise FileNotFoundError(
        f"Blender binary not found at '{configured}' and 'blender' is not on PATH."
    )


def _run_blender_script(blender_bin: str, script_path: Path, script_args: list[str]) -> None:
    cmd = [
        blender_bin,
        "--background",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(script_path),
        "--",
        *script_args,
    ]
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Blender script failed (exit {res.returncode}): {script_path.name}")


def _run_template_rigger(args: argparse.Namespace, blender_bin: str, out_dir: Path) -> None:
    rig_type = args.rig if args.rig in {"humanoid", "quadruped"} else "humanoid"
    spec_path = QUADRUPED_SPEC if rig_type == "quadruped" else HUMANOID_SPEC

    output_glb = out_dir / "rigged.glb"
    landmarks_out = out_dir / "landmarks.json"
    meta_out = out_dir / "rig_meta.json"

    script_args = [
        "--input",
        str(Path(args.input).resolve()),
        "--output",
        str(output_glb.resolve()),
        "--rig-spec",
        str(spec_path.resolve()),
        "--landmarks-out",
        str(landmarks_out.resolve()),
        "--meta-out",
        str(meta_out.resolve()),
        "--rig-type",
        rig_type,
    ]
    if args.fingers:
        script_args.append("--fingers")
    if args.test_anim:
        script_args.append("--test-anim")
    if args.landmarks:
        script_args.extend(["--landmarks", str(Path(args.landmarks).resolve())])

    _run_blender_script(blender_bin, BLENDER_GODOT_RIG, script_args)


def _load_user_config() -> dict:
    xdg_cfg = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    cfg_path = xdg_cfg / "3dizer" / "config.toml"
    if cfg_path.is_file():
        try:
            return tomllib.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _dispatch_remote_unirig(args: argparse.Namespace, input_glb: Path, raw_out: Path) -> None:
    """Delegate UniRig inference to lib.remote.{colab_cli,colab_drive,modal_cloud,runpod_serverless,ssh_cuda}."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    cfg = _load_user_config()
    input_files = {"input": input_glb}
    args_dict = {
        "rig": args.rig,
        "rigger": "unirig",
        "fingers": args.fingers,
        "test_anim": args.test_anim,
    }
    out_dir = raw_out.parent
    out_name = raw_out.name

    if args.compute == "colab":
        from lib.remote import colab_cli

        colab_cfg = cfg.get("colab", {}) if isinstance(cfg.get("colab"), dict) else {}
        colab_cli.run_remote_stage(
            stage_kind="rig",
            input_files=input_files,
            args_dict=args_dict,
            out_dir=out_dir,
            gpu=args.colab_gpu or str(colab_cfg.get("gpu", "L4")),
            session_name=colab_cfg.get("session_name") or None,
            ephemeral=True,
            drive_cache=str(colab_cfg.get("drive_cache") or colab_cli.DEFAULT_DRIVE_CACHE),
            output_filename=out_name,
        )
        return

    if args.compute == "colab-drive":
        from lib.remote import colab_drive

        colab_cfg = cfg.get("colab", {}) if isinstance(cfg.get("colab"), dict) else {}
        colab_drive.submit_and_wait(
            stage_kind="rig",
            input_files=input_files,
            args_dict=args_dict,
            out_dir=out_dir,
            config_drive_dir=str(colab_cfg.get("local_drive_dir", "")),
            output_filename=out_name,
        )
        return

    if args.compute == "modal":
        from lib.remote import modal_cloud

        modal_cfg = cfg.get("modal", {}) if isinstance(cfg.get("modal"), dict) else {}
        modal_cloud.run_remote_stage(
            stage_kind="rig",
            input_files=input_files,
            args_dict=args_dict,
            out_dir=out_dir,
            gpu=args.modal_gpu or str(modal_cfg.get("gpu", "L40S")),
            app_name=str(modal_cfg.get("app_name", "3dizer-worker")),
            endpoint_url=str(modal_cfg.get("endpoint_url", "")),
            auth_token=str(modal_cfg.get("auth_token", "")),
            output_filename=out_name,
        )
        return

    if args.compute == "runpod":
        from lib.remote import runpod_serverless

        runpod_cfg = cfg.get("runpod", {}) if isinstance(cfg.get("runpod"), dict) else {}
        runpod_serverless.run_remote_stage(
            stage_kind="rig",
            input_files=input_files,
            args_dict=args_dict,
            out_dir=out_dir,
            endpoint_id=str(runpod_cfg.get("endpoint_id", "")),
            api_key=str(runpod_cfg.get("api_key", "")),
            timeout_s=int(runpod_cfg.get("timeout_s", 600)),
            output_filename=out_name,
        )
        return

    if args.compute == "cuda":
        from lib.remote import ssh_cuda

        cuda_cfg = cfg.get("cuda_host", {}) if isinstance(cfg.get("cuda_host"), dict) else {}
        ssh_target = str(cuda_cfg.get("ssh", "")).strip()
        if not ssh_target:
            raise RuntimeError(
                "Remote CUDA host is not configured. Set [cuda_host].ssh in "
                "~/.config/3dizer/config.toml, or use --rig humanoid --rigger template for local Mac rigging."
            )
        ssh_cuda.run_remote_stage(
            stage_kind="rig",
            input_files=input_files,
            args_dict=args_dict,
            out_dir=out_dir,
            ssh_target=ssh_target,
            remote_bin=str(cuda_cfg.get("remote_bin", "~/.local/bin/3dize")),
            vram_gb=int(cuda_cfg.get("vram_gb", 12)),
            output_filename=out_name,
        )
        return

    raise ValueError(f"Unsupported remote compute target for UniRig: {args.compute}")


def _run_local_unirig(input_glb: Path, raw_out: Path) -> None:
    """Execute VAST-AI-Research/UniRig locally inside <DATA_DIR>/envs/env-unirig."""
    data_dir = _resolve_data_dir()
    unirig_py = data_dir / "envs" / "env-unirig" / "bin" / "python"
    unirig_repo = data_dir / "models" / "UniRig"
    if not unirig_py.is_file():
        raise RuntimeError(
            f"Local UniRig environment not found at '{unirig_py}'. "
            "Bootstrap UniRig on a CUDA host or pass --compute cuda/colab, "
            "or use --rig humanoid --rigger template for offline Mac rigging."
        )
    if not unirig_repo.is_dir():
        raise RuntimeError(
            f"UniRig repository not found at '{unirig_repo}'. "
            "Run scripts/00_bootstrap.py for cuda-12gb/colab first."
        )

    skeleton_fbx = raw_out.with_name("unirig_skeleton.fbx")
    cmd_skel = [
        str(unirig_py),
        "-m",
        "src.inference.skeleton",
        "--input",
        str(input_glb.resolve()),
        "--output",
        str(skeleton_fbx.resolve()),
    ]
    res = subprocess.run(cmd_skel, cwd=str(unirig_repo), check=False)
    if res.returncode != 0:
        raise RuntimeError(f"UniRig skeleton inference failed (exit {res.returncode})")

    cmd_skin = [
        str(unirig_py),
        "-m",
        "src.inference.skin",
        "--input",
        str(skeleton_fbx.resolve()),
        "--output",
        str(raw_out.resolve()),
    ]
    res = subprocess.run(cmd_skin, cwd=str(unirig_repo), check=False)
    if res.returncode != 0:
        raise RuntimeError(f"UniRig skin inference failed (exit {res.returncode})")


def _run_unirig_pipeline(args: argparse.Namespace, blender_bin: str, out_dir: Path) -> None:
    input_glb = Path(args.input).resolve()
    raw_out = out_dir / "unirig_raw.glb"

    on_remote = os.environ.get("THREEDIZER_ON_REMOTE") == "1"
    if args.compute in {"colab", "colab-drive", "modal", "runpod", "cuda"} and not on_remote:
        _dispatch_remote_unirig(args, input_glb, raw_out)
    else:
        _run_local_unirig(input_glb, raw_out)

    if not raw_out.is_file():
        fbx_alt = raw_out.with_suffix(".fbx")
        if fbx_alt.is_file():
            raw_out = fbx_alt
        else:
            raise RuntimeError(f"UniRig did not produce output file at {raw_out}")

    output_glb = out_dir / "rigged.glb"
    meta_out = out_dir / "rig_meta.json"
    pp_args = [
        "--input",
        str(raw_out.resolve()),
        "--output",
        str(output_glb.resolve()),
        "--rig-spec",
        str(HUMANOID_SPEC.resolve()),
        "--meta-out",
        str(meta_out.resolve()),
        "--rig-type",
        args.rig,
    ]
    if args.rig == "humanoid":
        pp_args.append("--remap-humanoid")
    if args.test_anim:
        pp_args.append("--test-anim")

    _run_blender_script(blender_bin, BLENDER_POSTPROCESS, pp_args)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    input_path = Path(args.input)
    if not input_path.is_file():
        print(f"[04_rig] ERROR: Input file not found: {input_path}", file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rigger = args.rigger
    if rigger == "auto":
        rigger = "template" if args.rig in {"humanoid", "quadruped"} else "unirig"

    try:
        blender_bin = _find_blender(args.blender_bin)
        if rigger == "template":
            _run_template_rigger(args, blender_bin, out_dir)
        else:
            _run_unirig_pipeline(args, blender_bin, out_dir)
    except Exception as exc:
        print(f"[04_rig] ERROR: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
