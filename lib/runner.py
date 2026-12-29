"""Pipeline orchestrator and CLI entrypoint for ``bin/3dize``."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from lib import config as cfg_mod
from lib import manifest as manifest_mod
from lib import paths
from lib.remote import colab_cli, modal_cloud, ssh_cuda


SubprocessRunner = Callable[..., subprocess.CompletedProcess[Any]]
StageEventCallback = Callable[[str, str, manifest_mod.RunManifest, dict[str, Any]], None]
LogCallback = Callable[[str], None]


class JobCancelledError(RuntimeError):
    """Raised when a queued or running pipeline job is cancelled."""


def build_stage_command(
    stage: str,
    cfg: cfg_mod.ResolvedConfig,
    run_manifest: manifest_mod.RunManifest,
    *,
    output_path: Path,
    gen_substage: str = "all",
    blender_bin: str | None = None,
    python_bin: str | None = None,
) -> list[str]:
    """Build the exact subprocess command for a pipeline stage."""
    py = python_bin or sys.executable
    scripts = paths.scripts_dir()
    blender = blender_bin or paths.find_blender() or "/opt/homebrew/bin/blender"
    asset_name = str(output_path.stem or run_manifest.data.get("asset_name") or "asset")

    prep_dir = run_manifest.stage_dir("prep", create=False)
    gen_dir = run_manifest.stage_dir("gen", create=False)
    retopo_dir = run_manifest.stage_dir("retopo", create=False)
    rig_dir = run_manifest.stage_dir("rig", create=False)
    pack_dir = run_manifest.stage_dir("pack", create=False)

    if stage == "prep":
        cmd = [
            py,
            str(scripts / "01_prep_image.py"),
            "--input",
            str(run_manifest.data["input_path"]),
            "--out-dir",
            str(prep_dir),
            "--fill-ratio",
            "0.85",
            "--size",
            "1024",
        ]
        if cfg.force_rembg:
            cmd.append("--force-rembg")
        if cfg.rig == "humanoid":
            cmd.append("--check-humanoid-pose")
        return cmd

    if stage == "gen":
        cmd = [
            py,
            str(scripts / "02_generate_highpoly.py"),
            "--input",
            str(prep_dir / "rgba.png"),
            "--out-dir",
            str(gen_dir),
            "--backend",
            cfg.backend,
            "--painter",
            cfg.painter,
            "--substage",
            gen_substage,
            "--compute",
            cfg.compute,
            "--colab-gpu",
            cfg.colab_gpu,
            "--height",
            str(cfg.effective_height()),
            "--seed",
            str(cfg.seed),
        ]
        if cfg.compute == "modal":
            cmd.extend(["--modal-gpu", cfg.modal_gpu])
        if cfg.low_vram:
            cmd.append("--low-vram")
        return cmd

    if stage == "retopo":
        cmd = [
            py,
            str(scripts / "03_retopo_bake.py"),
            "--input",
            str(gen_dir / "high.glb"),
            "--out-dir",
            str(retopo_dir),
            "--faces",
            str(cfg.faces),
            "--tex-size",
            str(cfg.tex_size),
            "--topology",
            cfg.topology,
            "--rig-mode",
            cfg.rig,
            "--normal-format",
            cfg.normal_format,
            "--cage-extrusion",
            str(cfg.cage_extrusion),
        ]
        if cfg.symmetry:
            cmd.append("--symmetry")
        cmd.extend(["--blender-bin", blender])
        return cmd

    if stage == "rig":
        cmd = [
            py,
            str(scripts / "04_rig.py"),
            "--input",
            str(retopo_dir / "low.glb"),
            "--out-dir",
            str(rig_dir),
            "--rig",
            cfg.rig,
            "--rigger",
            cfg.rigger,
            "--compute",
            cfg.rig_compute,
            "--colab-gpu",
            cfg.colab_gpu,
        ]
        if cfg.rig_compute == "modal":
            cmd.extend(["--modal-gpu", cfg.modal_gpu])
        if cfg.fingers:
            cmd.append("--fingers")
        if cfg.test_anim:
            cmd.append("--test-anim")
        if cfg.landmarks:
            cmd.extend(["--landmarks", str(cfg.landmarks)])
        cmd.extend(["--blender-bin", blender])
        return cmd

    if stage == "pack":
        pkg_input = (rig_dir / "rigged.glb") if cfg.rig != "none" else (retopo_dir / "low.glb")
        cmd = [
            py,
            str(scripts / "05_package.py"),
            "--input",
            str(pkg_input),
            "--out-dir",
            str(pack_dir),
            "--out",
            str(output_path),
            "--asset-name",
            asset_name,
            "--collision",
            cfg.collision,
            "--rig-mode",
            cfg.rig,
            "--target-faces",
            str(cfg.faces),
        ]
        if cfg.no_preview:
            cmd.append("--no-preview")
        cmd.extend(["--blender-bin", blender])
        return cmd

    raise ValueError(f"Unknown pipeline stage: {stage}")


def build_pixel_command(
    *,
    input_glb: Path,
    out_dir: Path,
    asset_name: str | None = None,
    size: int = 64,
    view: str = "topdown",
    pitch: float | None = None,
    dirs: int | None = None,
    anims: str | None = None,
    fps: float = 10.0,
    palette: str = "dead-cells-32",
    outline: str = "selective",
    dither: str = "none",
    bands: int = 3,
    inflate: str | None = None,
    anim_glb: str | None = None,
    export_dir: str | None = None,
    blender_bin: str | None = None,
    python_bin: str | None = None,
) -> list[str]:
    """Build the subprocess command for Stage 6 (``06_pixel_sprites.py``)."""
    py = python_bin or sys.executable
    scripts = paths.scripts_dir()
    blender = blender_bin or paths.find_blender() or "/opt/homebrew/bin/blender"
    cmd = [
        py,
        str(scripts / "06_pixel_sprites.py"),
        "--input",
        str(input_glb),
        "--out-dir",
        str(out_dir),
        "--size",
        str(int(size)),
        "--view",
        str(view),
        "--fps",
        str(float(fps)),
        "--palette",
        str(palette),
        "--outline",
        str(outline),
        "--dither",
        str(dither),
        "--bands",
        str(int(bands)),
        "--inflate",
        str(inflate) if inflate not in (None, "") else "auto",
        "--blender-bin",
        blender,
    ]
    if asset_name:
        cmd.extend(["--asset-name", str(asset_name)])
    if pitch is not None:
        cmd.extend(["--pitch", str(float(pitch))])
    if dirs is not None:
        cmd.extend(["--dirs", str(int(dirs))])
    if anims:
        cmd.extend(["--anims", str(anims)])
    if anim_glb:
        cmd.extend(["--anim-glb", str(anim_glb)])
    if export_dir:
        cmd.extend(["--export-dir", str(export_dir)])
    return cmd


def _stage_compute_map(cfg: cfg_mod.ResolvedConfig) -> dict[str, str]:
    return {
        "prep": "mac",
        "gen": cfg.compute,
        "retopo": "mac",
        "rig": cfg.rig_compute if cfg.rig != "none" else "none",
        "pack": "mac",
    }


def _expected_stage_artifacts(stage: str, run_manifest: manifest_mod.RunManifest, output_path: Path) -> dict[str, str]:
    sdir = run_manifest.stage_dir(stage, create=False)
    if stage == "prep":
        return {"rgba": str(sdir / "rgba.png")}
    if stage == "gen":
        return {"high_glb": str(sdir / "high.glb")}
    if stage == "retopo":
        return {"low_glb": str(sdir / "low.glb")}
    if stage == "rig":
        return {"rigged_glb": str(sdir / "rigged.glb")}
    if stage == "pack":
        return {
            "final_glb": str(output_path),
            "report_json": str(sdir / "report.json"),
            "preview_png": str(sdir / "preview.png"),
        }
    return {}


def run_pipeline(
    cfg: cfg_mod.ResolvedConfig,
    *,
    input_path: Path | None = None,
    output_path: Path,
    resume: str | None = None,
    from_stage: str = "prep",
    runner: SubprocessRunner = subprocess.run,
    python_bin: str | None = None,
    run_manifest: manifest_mod.RunManifest | None = None,
    on_stage_event: StageEventCallback | None = None,
    log_callback: LogCallback | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> manifest_mod.RunManifest:
    """Execute the configured 3dizer stages and update ``manifest.json``."""
    compute_map = _stage_compute_map(cfg)
    data_dir = paths.resolve_data_dir(create=True)
    resolved_out = output_path.expanduser()
    if not resolved_out.is_absolute():
        resolved_out = (Path.cwd() / resolved_out).resolve()

    def _emit_log(line: str) -> None:
        if log_callback is not None:
            log_callback(line)
        else:
            print(line)

    def _emit_event(event: str, stage: str, manifest_obj: manifest_mod.RunManifest, extra: dict[str, Any]) -> None:
        if on_stage_event is not None:
            on_stage_event(event, stage, manifest_obj, extra)

    if run_manifest is not None:
        if resume:
            run_manifest.update_params(cfg.to_dict(), compute_targets=compute_map, output_path=resolved_out)
    elif resume:
        run_dir = manifest_mod.find_run(resume)
        run_manifest = manifest_mod.RunManifest.load(run_dir)
        run_manifest.update_params(cfg.to_dict(), compute_targets=compute_map, output_path=resolved_out)
    else:
        if input_path is None:
            raise ValueError("An input image path is required when not using --resume.")
        resolved_in = input_path.expanduser()
        if not resolved_in.is_file():
            raise FileNotFoundError(f"Input image not found: {resolved_in}")
        run_manifest = manifest_mod.RunManifest.create(
            input_path=resolved_in,
            output_path=resolved_out,
            params=cfg.to_dict(),
            compute_targets=compute_map,
        )

    include_rig = cfg.rig != "none"
    stages_to_run, gen_substage = manifest_mod.stages_from(from_stage, include_rig=include_rig)
    blender_bin = paths.find_blender()

    _emit_log(f"[3dize] run_id: {run_manifest.run_id}")
    _emit_log(f"[3dize] run_dir: {run_manifest.run_dir}")
    _emit_log(f"[3dize] stages: {' -> '.join(stages_to_run)}")

    if "rig" not in stages_to_run and not include_rig:
        run_manifest.mark_stage_skipped("rig", reason="--rig none")
        _emit_event("stage_skipped", "rig", run_manifest, {"reason": "--rig none"})

    _emit_event("run_started", stages_to_run[0] if stages_to_run else from_stage, run_manifest, {"stages": list(stages_to_run)})

    child_env = dict(os.environ)
    child_env["THREEDIZER_HOME"] = str(data_dir)
    child_env["PYTHONPATH"] = str(paths.repo_root()) + (
        os.pathsep + child_env["PYTHONPATH"] if child_env.get("PYTHONPATH") else ""
    )

    for stage in stages_to_run:
        if should_cancel is not None and should_cancel():
            raise JobCancelledError(f"Job '{run_manifest.run_id}' cancelled before stage '{stage}'")

        run_manifest.stage_dir(stage, create=True)
        cmd = build_stage_command(
            stage,
            cfg,
            run_manifest,
            output_path=resolved_out,
            gen_substage=gen_substage if stage == "gen" else "all",
            blender_bin=blender_bin,
            python_bin=python_bin,
        )
        stage_compute = compute_map.get(stage, "mac")
        _emit_log(f"[3dize] [{stage}] ({stage_compute}) {' '.join(cmd)}")
        run_manifest.mark_stage_start(stage, compute=stage_compute, command=cmd)
        _emit_event("stage_started", stage, run_manifest, {"compute": stage_compute, "command": cmd})
        t0 = time.monotonic()
        try:
            proc = runner(cmd, env=child_env, check=False)
            elapsed = time.monotonic() - t0
            if should_cancel is not None and should_cancel():
                raise JobCancelledError(f"Job '{run_manifest.run_id}' cancelled during stage '{stage}'")
            if proc.returncode != 0:
                err = f"Stage '{stage}' exited with code {proc.returncode}"
                run_manifest.mark_stage_failed(stage, elapsed, err)
                _emit_event("stage_failed", stage, run_manifest, {"duration_s": round(elapsed, 3), "error": err})
                raise RuntimeError(err)
            artifacts = _expected_stage_artifacts(stage, run_manifest, resolved_out)
            run_manifest.mark_stage_done(stage, elapsed, artifacts=artifacts)
            _emit_log(f"[3dize] [{stage}] done in {elapsed:.2f}s")
            _emit_event("stage_completed", stage, run_manifest, {"duration_s": round(elapsed, 3), "artifacts": artifacts})
        except JobCancelledError:
            raise
        except Exception as exc:
            elapsed = time.monotonic() - t0
            if run_manifest.data["stages"][stage]["status"] != "failed":
                run_manifest.mark_stage_failed(stage, elapsed, str(exc))
                _emit_event("stage_failed", stage, run_manifest, {"duration_s": round(elapsed, 3), "error": str(exc)})
            raise

    _emit_log(f"[3dize] output: {resolved_out}")
    _emit_event("run_completed", stages_to_run[-1] if stages_to_run else from_stage, run_manifest, {"output_path": str(resolved_out)})
    return run_manifest


def _cmd_bootstrap(argv: Sequence[str]) -> int:
    script = paths.scripts_dir() / "00_bootstrap.py"
    if not script.is_file():
        print(f"Error: bootstrap script not found: {script}", file=sys.stderr)
        return 1
    env = dict(os.environ)
    env["THREEDIZER_HOME"] = str(paths.resolve_data_dir(create=True))
    env["PYTHONPATH"] = str(paths.repo_root()) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    proc = subprocess.run([sys.executable, str(script), *argv], env=env, check=False)
    return proc.returncode


def _cmd_colab(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="3dize colab", description="Manage warm Google Colab sessions.")
    parser.add_argument("action", choices=("up", "down", "status"))
    parser.add_argument("--gpu", choices=cfg_mod.VALID_COLAB_GPUS, default=None)
    parser.add_argument("--session", default=None, help="Colab session name (defaults to config [colab].session_name)")
    parser.add_argument("--no-drive", action="store_true", help="Skip mounting Google Drive on 'up'")
    ns = parser.parse_args(argv)

    cfg = cfg_mod.resolve_config({})
    gpu = ns.gpu or cfg.colab.gpu
    session = ns.session or cfg.colab.session_name
    colab_bin = paths.find_colab_cli()
    if not colab_bin:
        print(
            "Error: 'colab' CLI not found. Install Google's official CLI with: uv tool install google-colab-cli",
            file=sys.stderr,
        )
        return 1

    if ns.action == "up":
        res = colab_cli.session_up(session, gpu=gpu, drive_mount=not ns.no_drive, colab_bin=colab_bin)
        print(json.dumps(res, indent=2))
        return 0
    if ns.action == "down":
        res = colab_cli.session_down(session, colab_bin=colab_bin)
        print(json.dumps(res, indent=2))
        return 0 if res["stopped"] else 1
    res = colab_cli.session_status(session, colab_bin=colab_bin)
    print(json.dumps(res, indent=2))
    return 0 if res["active"] else 1


def _cmd_modal(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="3dize modal", description="Deploy or inspect the Modal serverless GPU worker.")
    parser.add_argument("action", choices=("deploy", "status"))
    parser.add_argument("--gpu", choices=cfg_mod.VALID_MODAL_GPUS, default=None)
    ns = parser.parse_args(argv)

    cfg = cfg_mod.resolve_config({})
    gpu = ns.gpu or cfg.modal.gpu
    endpoint_url = os.environ.get("THREEDIZER_MODAL_ENDPOINT", "").strip() or cfg.modal.endpoint_url.strip()

    if ns.action == "deploy":
        try:
            res = modal_cloud.deploy_worker(gpu=gpu, app_name=cfg.modal.app_name)
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(res, indent=2))
        return 0

    res = modal_cloud.worker_status(
        app_name=cfg.modal.app_name,
        gpu=gpu,
        endpoint_url=endpoint_url,
        modal_bin=paths.find_modal_cli(),
    )
    print(json.dumps(res, indent=2))
    return 0 if res["configured"] else 1


def _cmd_pixel(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="3dize pixel",
        description="Render a run_id or .glb into 2D pixel-art spritesheets, normal maps, and Godot 4 resources.",
    )
    parser.add_argument("target", help="Existing run_id (or unique prefix) OR path to a .glb file")
    parser.add_argument("--out-dir", default=None, help="Output directory (defaults to <run_dir>/06_pixel or ./pixel_<stem>)")
    parser.add_argument("--asset-name", default=None, help="Filename prefix for exported sheets")
    parser.add_argument("--size", type=int, default=64, help="Pixel cell size (default: 64)")
    parser.add_argument("--view", choices=cfg_mod.VALID_PIXEL_VIEWS, default="topdown")
    parser.add_argument("--pitch", type=float, default=None, help="Camera tilt in degrees (0..75)")
    parser.add_argument("--dirs", type=int, choices=(1, 2, 4, 8), default=None)
    parser.add_argument("--anims", default=None, help="Comma-separated animation names (e.g. idle,walk,run,slash)")
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--palette", default="dead-cells-32")
    parser.add_argument("--outline", choices=cfg_mod.VALID_PIXEL_OUTLINES, default="selective")
    parser.add_argument("--dither", choices=cfg_mod.VALID_PIXEL_DITHERS, default="none")
    parser.add_argument("--bands", type=int, default=3)
    parser.add_argument("--inflate", default="auto")
    parser.add_argument("--anim-glb", default=None)
    parser.add_argument("--export-dir", default=None)
    ns = parser.parse_args(argv)

    target_path = Path(ns.target).expanduser()
    asset_name = ns.asset_name
    if target_path.is_file():
        input_glb = target_path.resolve()
        out_dir = Path(ns.out_dir).expanduser().resolve() if ns.out_dir else (Path.cwd() / f"pixel_{input_glb.stem}").resolve()
        if not asset_name:
            asset_name = input_glb.stem
    else:
        try:
            run_dir = manifest_mod.find_run(ns.target)
        except Exception as exc:
            print(f"[3dize pixel] ERROR: {exc}", file=sys.stderr)
            return 1
        rm = manifest_mod.RunManifest.load(run_dir)
        input_glb = None
        for rel in ("05_package/final.glb", "04_rig/rigged.glb", "03_game_mesh/low.glb"):
            cand = run_dir / rel
            if cand.is_file():
                input_glb = cand
                break
        if input_glb is None:
            print(f"[3dize pixel] ERROR: No GLB artifact found inside run '{rm.run_id}'", file=sys.stderr)
            return 1
        out_dir = Path(ns.out_dir).expanduser().resolve() if ns.out_dir else (run_dir / "06_pixel").resolve()
        if not asset_name:
            asset_name = str(rm.data.get("asset_name") or input_glb.stem)

    cmd = build_pixel_command(
        input_glb=input_glb,
        out_dir=out_dir,
        asset_name=asset_name,
        size=ns.size,
        view=ns.view,
        pitch=ns.pitch,
        dirs=ns.dirs,
        anims=ns.anims,
        fps=ns.fps,
        palette=ns.palette,
        outline=ns.outline,
        dither=ns.dither,
        bands=ns.bands,
        inflate=ns.inflate,
        anim_glb=ns.anim_glb,
        export_dir=ns.export_dir,
    )
    env = dict(os.environ)
    env["THREEDIZER_HOME"] = str(paths.resolve_data_dir(create=True))
    env["PYTHONPATH"] = str(paths.repo_root()) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    proc = subprocess.run(cmd, env=env, check=False)
    return proc.returncode


def _cmd_runs(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="3dize runs", description="List recent 3dizer runs.")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--json", action="store_true", dest="as_json")
    ns = parser.parse_args(argv)

    rows = manifest_mod.list_runs(limit=ns.limit)
    if ns.as_json:
        print(json.dumps(rows, indent=2))
        return 0
    if not rows:
        print(f"No runs found in {paths.runs_dir(create=False)}")
        return 0
    print(f"{'RUN ID':<38} {'UPDATED':<20} {'STAGES':<30} OUTPUT")
    for row in rows:
        st = " ".join(f"{k[0]}:{v[0]}" for k, v in row["stages"].items())
        print(f"{row['run_id']:<38} {row['updated_at']:<20} {st:<30} {row['output_path']}")
    return 0


def _cmd_serve(argv: Sequence[str]) -> int:
    from lib.server import app as server_app

    parser = argparse.ArgumentParser(prog="3dize serve", description="Run the 3dizer LAN backend server and web UI.")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8432, help="Port number (default: 8432)")
    ns = parser.parse_args(argv)
    return server_app.run_server(host=ns.host, port=ns.port)


def _cmd_service(argv: Sequence[str]) -> int:
    from lib.server import launchd

    parser = argparse.ArgumentParser(prog="3dize service", description="Manage the macOS launchd service for 3dizer.")
    parser.add_argument("action", choices=("install", "uninstall", "status"))
    parser.add_argument("--host", default=launchd.DEFAULT_HOST, help="Bind address for service")
    parser.add_argument("--port", type=int, default=launchd.DEFAULT_PORT, help="Port for service")
    parser.add_argument("--plist-dir", default=None, help="Override LaunchAgents directory (for testing)")
    parser.add_argument("--dry-run", action="store_true", help="Print planned action without modifying launchd or disk")
    ns = parser.parse_args(argv)

    pdir = Path(ns.plist_dir) if ns.plist_dir else None
    if ns.action == "install":
        res = launchd.install_service(host=ns.host, port=ns.port, plist_dir=pdir, dry_run=ns.dry_run)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if ns.action == "uninstall":
        res = launchd.uninstall_service(plist_dir=pdir, dry_run=ns.dry_run)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    res = launchd.service_status(plist_dir=pdir)
    print(json.dumps(res, indent=2))
    return 0


def _cmd_doctor(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="3dize doctor", description="Check local and remote 3dizer dependencies.")
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.parse_args(argv)

    data_dir = paths.resolve_data_dir(create=False)
    cfg_file = paths.config_path()
    cfg = cfg_mod.resolve_config({})
    blender = paths.find_blender()
    uv = paths.find_uv()
    colab = paths.find_colab_cli()
    modal_bin = paths.find_modal_cli()
    modal_endpoint = os.environ.get("THREEDIZER_MODAL_ENDPOINT", "").strip() or cfg.modal.endpoint_url.strip()
    modal_token = bool(os.environ.get("MODAL_TOKEN_ID", "").strip())
    modal_ok = bool(modal_bin or modal_token or modal_endpoint)
    runpod_key = bool(os.environ.get("RUNPOD_API_KEY", "").strip() or cfg.runpod.api_key.strip())
    runpod_ep = os.environ.get("RUNPOD_ENDPOINT_ID", "").strip() or cfg.runpod.endpoint_id.strip()
    runpod_ok = bool(runpod_key and runpod_ep)
    ssh_target = cfg.cuda_host.ssh.strip()
    ssh_ok = ssh_cuda.is_reachable(ssh_target) if (ssh_target and shutil.which("ssh")) else None

    report: dict[str, Any] = {
        "python": {
            "executable": sys.executable,
            "version": sys.version.split()[0],
            "ok": sys.version_info >= (3, 11),
        },
        "repo_root": str(paths.repo_root()),
        "data_dir": {"path": str(data_dir), "exists": data_dir.exists()},
        "config_file": {"path": str(cfg_file), "exists": cfg_file.is_file()},
        "uv": {"path": uv, "ok": uv is not None},
        "blender": {"path": blender, "ok": blender is not None},
        "colab_cli": {"path": colab, "ok": colab is not None},
        "modal": {
            "cli": modal_bin,
            "app_name": cfg.modal.app_name,
            "gpu": cfg.modal.gpu,
            "endpoint_url": modal_endpoint or None,
            "token_env_present": modal_token,
            "ok": modal_ok,
        },
        "runpod": {
            "endpoint_id": runpod_ep or None,
            "api_key_present": runpod_key,
            "ok": runpod_ok,
        },
        "cuda_host": {
            "ssh": ssh_target or None,
            "vram_gb": cfg.cuda_host.vram_gb,
            "reachable": ssh_ok,
        },
        "presets": cfg_mod.list_presets(),
    }

    if "--json" in argv:
        print(json.dumps(report, indent=2))
        return 0

    def _status(flag: bool | None) -> str:
        if flag is True:
            return "OK"
        if flag is False:
            return "MISSING"
        return "SKIP"

    print(f"Python     : {_status(report['python']['ok'])}  ({report['python']['version']} @ {report['python']['executable']})")
    print(f"uv         : {_status(report['uv']['ok'])}  ({uv or 'not found'})")
    print(f"Blender    : {_status(report['blender']['ok'])}  ({blender or 'not found'})")
    print(f"colab CLI  : {_status(report['colab_cli']['ok'])}  ({colab or 'not found - optional'})")
    modal_detail = (
        f"endpoint={modal_endpoint}"
        if modal_endpoint
        else (modal_bin or ("MODAL_TOKEN_ID set" if modal_token else "not configured - optional"))
    )
    print(f"Modal      : {_status(report['modal']['ok'])}  ({modal_detail}, gpu={cfg.modal.gpu})")
    runpod_detail = (
        f"endpoint_id={runpod_ep}"
        if runpod_ok
        else "not configured - optional"
    )
    print(f"RunPod     : {_status(report['runpod']['ok'])}  ({runpod_detail})")
    print(f"Repo root  : {report['repo_root']}")
    print(f"Data dir   : {data_dir} ({'exists' if data_dir.exists() else 'will be created on run'})")
    print(f"Config     : {cfg_file} ({'found' if cfg_file.is_file() else 'using defaults'})")
    print(f"CUDA host  : {ssh_target or 'not configured'} ({'reachable' if ssh_ok is True else 'unreachable' if ssh_ok is False else 'n/a'})")
    print(f"Presets    : {', '.join(report['presets'])}")
    return 0


def build_pipeline_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="3dize",
        description="Turn a single reference image into a Godot 4-ready .glb with PBR textures and optional rigging.",
    )
    parser.add_argument("image", nargs="?", help="Input concept image (.png / .jpg / .webp)")
    parser.add_argument("-o", "--out", required=True, help="Output .glb path")
    parser.add_argument("--resume", default=None, help="Resume an existing run by ID or unique prefix")
    parser.add_argument(
        "--from",
        dest="from_stage",
        choices=manifest_mod.FROM_CHOICES,
        default="prep",
        help="Start/resume from stage (use 'paint' to run Stage 2 paint substage only)",
    )
    parser.add_argument("--preset", default=None, help="Quality preset (draft|mobile|indie|hero or path to .toml)")
    parser.add_argument("--backend", choices=cfg_mod.VALID_BACKENDS, default=None, help="3D generation backend")
    parser.add_argument("--painter", choices=cfg_mod.VALID_PAINTERS, default=None, help="Texture painter override")
    parser.add_argument("--compute", choices=cfg_mod.VALID_COMPUTE_CONFIG, default=None, help="Compute target for Stage 2")
    parser.add_argument("--rig-compute", choices=cfg_mod.VALID_COMPUTE_CONFIG, default=None, help="Compute target override for Stage 4 rigging")
    parser.add_argument("--colab-gpu", choices=cfg_mod.VALID_COLAB_GPUS, default=None, help="Google Colab GPU tier")
    parser.add_argument("--modal-gpu", choices=cfg_mod.VALID_MODAL_GPUS, default=None, help="Modal serverless GPU tier")
    parser.add_argument("--faces", type=int, default=None, help="Target face count for retopology")
    parser.add_argument("--tex-size", type=int, default=None, help="Baked texture resolution (e.g. 1024, 2048, 4096)")
    parser.add_argument("--topology", choices=cfg_mod.VALID_TOPOLOGIES, default=None, help="Retopology mode")
    parser.add_argument("--normal-format", choices=cfg_mod.VALID_NORMAL_FORMATS, default=None, help="Normal map convention")
    parser.add_argument("--cage-extrusion", type=float, default=None, help="Bake raycast cage extrusion distance")
    parser.add_argument("--symmetry", action="store_true", default=None, help="Enable X-symmetry in QuadriFlow retopo")
    parser.add_argument("--height", type=float, default=None, help="Target height in meters (default 1.8 humanoid, 1.0 else)")
    parser.add_argument("--seed", type=int, default=None, help="Generation random seed")
    parser.add_argument("--low-vram", action="store_true", default=None, help="Enable low-VRAM CPU offloading")
    parser.add_argument("--rig", choices=cfg_mod.VALID_RIGS, default=None, help="Rigging mode")
    parser.add_argument("--rigger", choices=cfg_mod.VALID_RIGGERS, default=None, help="Rigging backend")
    parser.add_argument("--fingers", action="store_true", default=None, help="Include finger bones for humanoid rigs")
    parser.add_argument("--test-anim", action="store_true", default=None, help="Embed 2s rig_test-loop deformation clip")
    parser.add_argument("--landmarks", default=None, help="Optional editable landmarks.json path for rigging")
    parser.add_argument("--collision", choices=cfg_mod.VALID_COLLISIONS, default=None, help="Godot collision proxy suffix")
    parser.add_argument("--no-preview", action="store_true", default=None, help="Skip rendering 2x2 preview.png")
    parser.add_argument("--force-rembg", action="store_true", default=None, help="Re-run background removal even if image has alpha")
    parser.add_argument("--pixel", action="store_true", default=False, help="Also render Stage 6 2D pixel spritesheets after packaging")
    parser.add_argument("--pixel-size", type=int, default=64, help="Stage 6 pixel cell size (default: 64)")
    parser.add_argument("--pixel-view", choices=cfg_mod.VALID_PIXEL_VIEWS, default="topdown")
    parser.add_argument("--pixel-pitch", type=float, default=None)
    parser.add_argument("--pixel-dirs", type=int, choices=(1, 2, 4, 8), default=None)
    parser.add_argument("--pixel-anims", default=None)
    parser.add_argument("--pixel-fps", type=float, default=10.0)
    parser.add_argument("--pixel-palette", default="dead-cells-32")
    parser.add_argument("--pixel-outline", choices=cfg_mod.VALID_PIXEL_OUTLINES, default="selective")
    parser.add_argument("--pixel-dither", choices=cfg_mod.VALID_PIXEL_DITHERS, default="none")
    parser.add_argument("--pixel-bands", type=int, default=3)
    parser.add_argument("--pixel-inflate", default="auto")
    parser.add_argument("--pixel-anim-glb", default=None)
    return parser


def cli_main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)

    if args:
        head = args[0]
        if head == "bootstrap":
            return _cmd_bootstrap(args[1:])
        if head == "colab":
            return _cmd_colab(args[1:])
        if head == "modal":
            return _cmd_modal(args[1:])
        if head == "runs":
            return _cmd_runs(args[1:])
        if head == "doctor":
            return _cmd_doctor(args[1:])
        if head == "serve":
            return _cmd_serve(args[1:])
        if head == "service":
            return _cmd_service(args[1:])
        if head == "pixel":
            return _cmd_pixel(args[1:])

    parser = build_pipeline_parser()
    ns = parser.parse_args(args)

    if not ns.resume and not ns.image:
        parser.error("Provide an input image path or --resume <run_id>.")

    overrides: dict[str, Any] = {
        "preset": ns.preset,
        "backend": ns.backend,
        "painter": ns.painter,
        "compute": ns.compute,
        "rig_compute": ns.rig_compute,
        "colab_gpu": ns.colab_gpu,
        "modal_gpu": ns.modal_gpu,
        "faces": ns.faces,
        "tex_size": ns.tex_size,
        "topology": ns.topology,
        "normal_format": ns.normal_format,
        "cage_extrusion": ns.cage_extrusion,
        "symmetry": ns.symmetry,
        "height": ns.height,
        "seed": ns.seed,
        "low_vram": ns.low_vram,
        "rig": ns.rig,
        "rigger": ns.rigger,
        "fingers": ns.fingers,
        "test_anim": ns.test_anim,
        "landmarks": ns.landmarks,
        "collision": ns.collision,
        "no_preview": ns.no_preview,
        "force_rembg": ns.force_rembg,
    }
    try:
        cfg = cfg_mod.resolve_config(overrides)
        if ns.resume and ns.from_stage == "rig" and cfg.rig == "none":
            # Inherit rig mode from existing manifest if user didn't pass --rig
            prev = manifest_mod.RunManifest.load(manifest_mod.find_run(ns.resume))
            prev_rig = prev.data.get("params", {}).get("rig")
            if prev_rig and prev_rig != "none":
                cfg.rig = str(prev_rig)
        rm = run_pipeline(
            cfg,
            input_path=Path(ns.image) if ns.image else None,
            output_path=Path(ns.out),
            resume=ns.resume,
            from_stage=ns.from_stage,
        )
        if ns.pixel:
            final_glb = rm.run_dir / "05_package" / "final.glb"
            src_glb = final_glb if final_glb.is_file() else Path(ns.out).expanduser().resolve()
            px_cmd = build_pixel_command(
                input_glb=src_glb,
                out_dir=rm.run_dir / "06_pixel",
                asset_name=str(rm.data.get("asset_name") or Path(ns.out).stem),
                size=ns.pixel_size,
                view=ns.pixel_view,
                pitch=ns.pixel_pitch,
                dirs=ns.pixel_dirs,
                anims=ns.pixel_anims,
                fps=ns.pixel_fps,
                palette=ns.pixel_palette,
                outline=ns.pixel_outline,
                dither=ns.pixel_dither,
                bands=ns.pixel_bands,
                inflate=ns.pixel_inflate,
                anim_glb=ns.pixel_anim_glb,
            )
            env = dict(os.environ)
            env["THREEDIZER_HOME"] = str(paths.resolve_data_dir(create=True))
            env["PYTHONPATH"] = str(paths.repo_root()) + (
                os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
            )
            proc = subprocess.run(px_cmd, env=env, check=False)
            if proc.returncode != 0:
                return proc.returncode
    except Exception as exc:
        print(f"[3dize] ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
