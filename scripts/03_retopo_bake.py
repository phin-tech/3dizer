#!/usr/bin/env python3
"""Stage 3: Headless Blender retopology, UV0 unwrap, and Cycles PBR/ORM bake."""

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
        description="Retopologize a high-poly GLB and bake BaseColor, Normal, and ORM maps in headless Blender."
    )
    parser.add_argument("--input", required=True, help="Input high-poly .glb path")
    parser.add_argument("--out-dir", required=True, help="Output directory for low.glb, textures/, and bake_meta.json")
    parser.add_argument("--faces", type=int, default=5000, help="Target face budget (default: 5000)")
    parser.add_argument("--tex-size", type=int, default=2048, help="Square texture atlas resolution (default: 2048)")
    parser.add_argument(
        "--topology",
        choices=("auto", "quads", "tris"),
        default="auto",
        help="Target topology mode (default: auto)",
    )
    parser.add_argument(
        "--rig-mode",
        choices=("none", "humanoid", "quadruped", "auto"),
        default="none",
        help="Rig mode hint for auto topology selection (default: none)",
    )
    parser.add_argument(
        "--normal-format",
        choices=("opengl", "directx"),
        default="opengl",
        help="Tangent-space normal map Y convention (default: opengl for Godot 4)",
    )
    parser.add_argument(
        "--cage-extrusion",
        type=float,
        default=0.0,
        help="Bake cage extrusion distance (0 = auto 3%% of bbox diagonal)",
    )
    parser.add_argument(
        "--symmetry",
        action="store_true",
        help="Enable mesh X-symmetry during QuadriFlow remeshing",
    )
    parser.add_argument(
        "--blender-bin",
        default=DEFAULT_BLENDER_BIN,
        help=f"Path to Blender executable (default: {DEFAULT_BLENDER_BIN})",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        print(f"error: input file not found: {input_path}", file=sys.stderr)
        return 1

    if args.faces < 16:
        print(f"error: --faces must be >= 16 (got {args.faces})", file=sys.stderr)
        return 1
    if args.tex_size < 64:
        print(f"error: --tex-size must be >= 64 (got {args.tex_size})", file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir).expanduser().resolve()
    textures_dir = out_dir / "textures"
    textures_dir.mkdir(parents=True, exist_ok=True)

    try:
        blender_bin = _resolve_blender(args.blender_bin)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    blender_script = Path(__file__).resolve().parent / "blender" / "b_retopo_bake.py"
    if not blender_script.is_file():
        print(f"error: missing Blender script: {blender_script}", file=sys.stderr)
        return 1

    cmd = [
        blender_bin,
        "--background",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(blender_script),
        "--",
        "--input",
        str(input_path),
        "--out-dir",
        str(out_dir),
        "--faces",
        str(args.faces),
        "--tex-size",
        str(args.tex_size),
        "--topology",
        args.topology,
        "--rig-mode",
        args.rig_mode,
        "--normal-format",
        args.normal_format,
        "--cage-extrusion",
        str(args.cage_extrusion),
    ]
    if args.symmetry:
        cmd.append("--symmetry")

    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    elapsed = time.monotonic() - t0

    if proc.returncode != 0:
        print(f"error: Blender retopo/bake failed (exit {proc.returncode})", file=sys.stderr)
        if proc.stdout:
            print("--- blender stdout ---", file=sys.stderr)
            print(proc.stdout[-4000:], file=sys.stderr)
        if proc.stderr:
            print("--- blender stderr ---", file=sys.stderr)
            print(proc.stderr[-4000:], file=sys.stderr)
        return proc.returncode or 1

    expected = [
        out_dir / "low.glb",
        out_dir / "bake_meta.json",
        textures_dir / "basecolor.png",
        textures_dir / "normal.png",
        textures_dir / "orm.png",
    ]
    missing = [str(p) for p in expected if not p.is_file()]
    if missing:
        print(f"error: expected outputs missing: {', '.join(missing)}", file=sys.stderr)
        return 1

    try:
        meta = json.loads((out_dir / "bake_meta.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"error: failed reading bake_meta.json: {exc}", file=sys.stderr)
        return 1

    print(
        f"[03_retopo_bake] ok ({elapsed:.1f}s) "
        f"device={meta.get('cycles_device', '?')} "
        f"mode={meta.get('topology_used', '?')} "
        f"faces={meta.get('low_faces', '?')} tris={meta.get('low_tris', '?')} "
        f"-> {out_dir / 'low.glb'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
