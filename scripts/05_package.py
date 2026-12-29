#!/usr/bin/env python3
"""Stage 5: Package Godot 4 GLB with collision suffixes, lint report, and 2x2 preview sheet."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_BLENDER_BIN = "/opt/homebrew/bin/blender"


def _resolve_blender(blender_bin: str) -> str:
    candidate = Path(blender_bin)
    if candidate.is_file():
        return str(candidate)
    found = shutil.which(blender_bin)
    if found:
        return found
    found = shutil.which("blender")
    if found:
        return found
    raise FileNotFoundError(
        f"Blender binary not found at '{blender_bin}' or on PATH."
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Package a GLB for Godot 4 with collision suffixes, linter report, and 2x2 preview sheet."
    )
    parser.add_argument("--input", required=True, help="Input low.glb or rigged.glb path")
    parser.add_argument("--out-dir", required=True, help="Output directory for final.glb, report.json, preview.png")
    parser.add_argument("--out", required=True, help="Caller destination path for the final .glb")
    parser.add_argument("--asset-name", default=None, help="Primary mesh/asset name (default: stem of --out)")
    parser.add_argument(
        "--collision",
        choices=("none", "convex", "trimesh"),
        default="none",
        help="Godot 4 collision suffix mesh to generate (default: none)",
    )
    parser.add_argument(
        "--rig-mode",
        choices=("none", "humanoid", "quadruped", "auto"),
        default="none",
        help="Rig mode hint for linting (default: none)",
    )
    parser.add_argument(
        "--target-faces",
        type=int,
        default=5000,
        help="Target face budget recorded in report.json (default: 5000)",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Skip rendering the 1024x1024 2x2 preview contact sheet",
    )
    parser.add_argument(
        "--blender-bin",
        default=DEFAULT_BLENDER_BIN,
        help=f"Path to Blender executable (default: {DEFAULT_BLENDER_BIN})",
    )
    return parser.parse_args(argv)


def _run_blender(blender_bin: str, script: Path, extra_args: list[str], label: str) -> int:
    cmd = [
        blender_bin,
        "--background",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(script),
        "--",
        *extra_args,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        print(f"error: Blender {label} failed (exit {proc.returncode})", file=sys.stderr)
        if proc.stdout:
            print("--- blender stdout ---", file=sys.stderr)
            print(proc.stdout[-4000:], file=sys.stderr)
        if proc.stderr:
            print("--- blender stderr ---", file=sys.stderr)
            print(proc.stderr[-4000:], file=sys.stderr)
    return proc.returncode


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        print(f"error: input file not found: {input_path}", file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    dest_glb = Path(args.out).expanduser().resolve()
    dest_glb.parent.mkdir(parents=True, exist_ok=True)

    asset_name = (args.asset_name or dest_glb.stem).strip()
    if not asset_name:
        asset_name = "Asset"

    try:
        blender_bin = _resolve_blender(args.blender_bin)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    blender_dir = Path(__file__).resolve().parent / "blender"
    package_script = blender_dir / "b_package_godot.py"
    preview_script = blender_dir / "b_preview_sheet.py"

    if not package_script.is_file():
        print(f"error: missing Blender script: {package_script}", file=sys.stderr)
        return 1

    t0 = time.monotonic()
    rc = _run_blender(
        blender_bin,
        package_script,
        [
            "--input",
            str(input_path),
            "--out-dir",
            str(out_dir),
            "--out",
            str(dest_glb),
            "--asset-name",
            asset_name,
            "--collision",
            args.collision,
            "--rig-mode",
            args.rig_mode,
            "--target-faces",
            str(args.target_faces),
        ],
        label="package",
    )
    if rc != 0:
        return rc or 1

    final_glb = out_dir / "final.glb"
    report_path = out_dir / "report.json"
    if not final_glb.is_file() or not report_path.is_file() or not dest_glb.is_file():
        print("error: packaging did not produce final.glb, report.json, and --out file", file=sys.stderr)
        return 1

    preview_path = out_dir / "preview.png"
    if not args.no_preview:
        if not preview_script.is_file():
            print(f"error: missing Blender script: {preview_script}", file=sys.stderr)
            return 1
        rc = _run_blender(
            blender_bin,
            preview_script,
            [
                "--input",
                str(final_glb),
                "--out",
                str(preview_path),
            ],
            label="preview",
        )
        if rc != 0:
            return rc or 1
        if not preview_path.is_file():
            print(f"error: preview sheet not produced at {preview_path}", file=sys.stderr)
            return 1

    elapsed = time.monotonic() - t0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    print(
        f"[05_package] ok ({elapsed:.1f}s) "
        f"godot_ready={report.get('godot_ready')} "
        f"tris={report.get('triangles')} mats={report.get('material_count')} "
        f"imgs={report.get('embedded_image_count')} "
        f"collision={args.collision} -> {dest_glb}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
