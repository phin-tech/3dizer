"""SSH/SCP remote execution transport for a local CUDA host (e.g. RTX 4070 12GB box)."""

from __future__ import annotations

import shlex
import subprocess
import uuid
from pathlib import Path
from typing import Any, Callable


RunnerFn = Callable[..., subprocess.CompletedProcess[str]]


def is_reachable(
    ssh_target: str,
    timeout_s: int = 3,
    *,
    runner: RunnerFn = subprocess.run,
) -> bool:
    """Return True if ``ssh_target`` responds quickly to a non-interactive SSH probe."""
    if not ssh_target.strip():
        return False
    cmd = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={int(timeout_s)}",
        ssh_target,
        "true",
    ]
    proc = runner(cmd, check=False, capture_output=True, text=True)
    return proc.returncode == 0


def build_remote_command(
    stage_kind: str,
    remote_in_path: str,
    remote_out_dir: str,
    args_dict: dict[str, Any],
    *,
    remote_bin: str = "~/.local/bin/3dize",
    vram_gb: int = 12,
) -> str:
    """Construct the remote shell command for running a single stage on the CUDA host."""
    remote_script_dir = f"$(dirname $(readlink -f {shlex.quote(remote_bin)} 2>/dev/null || echo {shlex.quote(remote_bin)}))/../scripts"
    parts: list[str] = []

    if stage_kind == "gen":
        parts = [
            "THREEDIZER_ON_REMOTE=1",
            "python3",
            f"{remote_script_dir}/02_generate_highpoly.py",
            "--input",
            shlex.quote(remote_in_path),
            "--out-dir",
            shlex.quote(remote_out_dir),
            "--backend",
            shlex.quote(str(args_dict.get("backend", "hunyuan"))),
            "--painter",
            shlex.quote(str(args_dict.get("painter", "native"))),
            "--substage",
            shlex.quote(str(args_dict.get("substage", "all"))),
            "--compute",
            "cuda",
            "--height",
            shlex.quote(str(args_dict.get("height", 1.0))),
            "--seed",
            shlex.quote(str(args_dict.get("seed", 42))),
        ]
        if vram_gb <= 12 or args_dict.get("low_vram"):
            parts.append("--low-vram")
    elif stage_kind == "rig":
        parts = [
            "THREEDIZER_ON_REMOTE=1",
            "python3",
            f"{remote_script_dir}/04_rig.py",
            "--input",
            shlex.quote(remote_in_path),
            "--out-dir",
            shlex.quote(remote_out_dir),
            "--rig",
            shlex.quote(str(args_dict.get("rig", "auto"))),
            "--rigger",
            shlex.quote(str(args_dict.get("rigger", "unirig"))),
            "--compute",
            "cuda",
        ]
        if args_dict.get("fingers"):
            parts.append("--fingers")
        if args_dict.get("test_anim"):
            parts.append("--test-anim")
    else:
        raise ValueError(f"Unsupported SSH CUDA stage_kind: {stage_kind}")

    return " ".join(parts)


def run_remote_stage(
    stage_kind: str,
    input_files: dict[str, str | Path],
    args_dict: dict[str, Any],
    out_dir: str | Path,
    *,
    ssh_target: str,
    remote_bin: str = "~/.local/bin/3dize",
    vram_gb: int = 12,
    remote_workdir: str = "/tmp/3dizer-remote",
    output_filename: str | None = None,
    cleanup: bool = True,
    runner: RunnerFn = subprocess.run,
) -> Path:
    """Dispatch a single stage (``gen`` or ``rig``) over ``ssh`` / ``scp``."""
    if not ssh_target.strip():
        raise ValueError("SSH target ([cuda_host].ssh) must be configured for remote CUDA execution.")

    local_out_dir = Path(out_dir)
    local_out_dir.mkdir(parents=True, exist_ok=True)
    job8 = uuid.uuid4().hex[:8]
    out_name = output_filename or ("high.glb" if stage_kind == "gen" else "rigged.glb")
    local_out_path = local_out_dir / out_name

    r_job_dir = f"{remote_workdir.rstrip('/')}/{job8}"
    r_in_dir = f"{r_job_dir}/in"
    r_out_dir = f"{r_job_dir}/out"

    try:
        runner(
            ["ssh", ssh_target, f"mkdir -p {shlex.quote(r_in_dir)} {shlex.quote(r_out_dir)}"],
            check=True,
            capture_output=True,
            text=True,
        )

        primary_remote_in = ""
        for key, local_file in input_files.items():
            lpath = Path(local_file)
            rpath = f"{r_in_dir}/{lpath.name}"
            runner(
                ["scp", "-q", str(lpath), f"{ssh_target}:{rpath}"],
                check=True,
                capture_output=True,
                text=True,
            )
            if key == "input" or not primary_remote_in:
                primary_remote_in = rpath

        remote_cmd = build_remote_command(
            stage_kind=stage_kind,
            remote_in_path=primary_remote_in,
            remote_out_dir=r_out_dir,
            args_dict=args_dict,
            remote_bin=remote_bin,
            vram_gb=vram_gb,
        )
        runner(
            ["ssh", ssh_target, remote_cmd],
            check=True,
            capture_output=True,
            text=True,
        )

        runner(
            ["scp", "-q", f"{ssh_target}:{r_out_dir}/{out_name}", str(local_out_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        return local_out_path
    finally:
        if cleanup:
            runner(
                ["ssh", ssh_target, f"rm -rf {shlex.quote(r_job_dir)}"],
                check=False,
                capture_output=True,
                text=True,
            )
