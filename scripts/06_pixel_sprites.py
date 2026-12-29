#!/usr/bin/env python3
"""Stage 6: Render 3D .glb into Dead Cells-style 2D pixel spritesheets + normal/specular maps + Godot 4 resources."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_BLENDER_BIN = "/opt/homebrew/bin/blender"
VALID_VIEWS = ("side", "iso", "topdown", "tactics", "custom")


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
    raise FileNotFoundError(f"Blender binary not found at '{blender_bin}' or on PATH.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a rigged or static .glb into 2D pixel spritesheets, normal maps, and Godot 4 resources."
    )
    parser.add_argument("--input", required=True, help="Input final.glb or rigged.glb path")
    parser.add_argument("--out-dir", required=True, help="Output directory (e.g. 06_pixel/)")
    parser.add_argument("--asset-name", default=None, help="Base filename prefix for exported spritesheets")
    parser.add_argument("--size", type=int, default=64, help="Pixel cell width/height (default: 64)")
    parser.add_argument("--view", choices=VALID_VIEWS, default="topdown", help="Camera view preset (default: topdown)")
    parser.add_argument("--pitch", type=float, default=None, help="Override camera tilt in degrees (0..75)")
    parser.add_argument("--dirs", type=int, choices=(1, 2, 4, 8), default=None, help="Compass direction count")
    parser.add_argument("--anims", default=None, help="Comma-separated clip names (e.g. idle,walk,run,slash)")
    parser.add_argument("--fps", type=float, default=10.0, help="Animation playback FPS (default: 10)")
    parser.add_argument("--palette", default="dead-cells-32", help="Palette name, .hex path, or auto-N (default: dead-cells-32)")
    parser.add_argument("--outline", choices=("selective", "black", "none"), default="selective")
    parser.add_argument("--dither", choices=("none", "bayer2", "bayer4"), default="none")
    parser.add_argument("--bands", type=int, default=3, help="Stepped cel-shading bands (default: 3)")
    parser.add_argument("--inflate", default="auto", help="Silhouette normal inflation in meters or 'auto'")
    parser.add_argument("--anim-glb", default=None, help="Optional external .glb/.fbx animation library")
    parser.add_argument("--export-dir", default=None, help="Optional Godot project folder to copy pixel outputs into")
    parser.add_argument("--blender-bin", default=DEFAULT_BLENDER_BIN, help=f"Blender executable (default: {DEFAULT_BLENDER_BIN})")
    return parser.parse_args(argv)


def _copy_to_export_dir(out_dir: Path, asset_name: str, export_dir: Path) -> list[str]:
    export_dir.mkdir(parents=True, exist_ok=True)
    suffixes = (
        "_diffuse.png",
        "_normal.png",
        "_specular.png",
        "_frames.tres",
        "_sprite.tscn",
        "_aseprite.json",
    )
    copied: list[str] = []
    for suf in suffixes:
        src = out_dir / f"{asset_name}{suf}"
        if src.is_file():
            dst = export_dir / src.name
            shutil.copy2(src, dst)
            copied.append(str(dst))
    return copied


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        print(f"error: input GLB not found: {input_path}", file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    asset_name = (args.asset_name or input_path.stem).strip() or "asset"
    if args.inflate is None or str(args.inflate).strip().lower() in ("", "auto"):
        inflate_val = "-1.0"
    else:
        try:
            inflate_val = str(float(args.inflate))
        except ValueError:
            print(f"error: invalid --inflate value '{args.inflate}' (expected float or 'auto')", file=sys.stderr)
            return 1

    try:
        blender_bin = _resolve_blender(args.blender_bin)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    blender_script = Path(__file__).resolve().parent / "blender" / "b_pixel_render.py"
    if not blender_script.is_file():
        print(f"error: missing Blender script: {blender_script}", file=sys.stderr)
        return 1

    blender_args = [
        "--input",
        str(input_path),
        "--out-dir",
        str(out_dir),
        "--asset-name",
        asset_name,
        "--size",
        str(args.size),
        "--view",
        args.view,
        "--fps",
        str(args.fps),
        "--palette",
        args.palette,
        "--outline",
        args.outline,
        "--dither",
        args.dither,
        "--bands",
        str(args.bands),
        "--inflate",
        inflate_val,
    ]
    if args.pitch is not None:
        blender_args.extend(["--pitch", str(args.pitch)])
    if args.dirs is not None:
        blender_args.extend(["--dirs", str(args.dirs)])
    if args.anims:
        blender_args.extend(["--anims", args.anims])
    if args.anim_glb:
        blender_args.extend(["--anim-glb", str(Path(args.anim_glb).expanduser().resolve())])

    cmd = [
        blender_bin,
        "--background",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(blender_script),
        "--",
        *blender_args,
    ]

    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        print(f"error: Blender pixel render failed (exit {proc.returncode})", file=sys.stderr)
        if proc.stdout:
            print("--- blender stdout ---", file=sys.stderr)
            print(proc.stdout[-4000:], file=sys.stderr)
        if proc.stderr:
            print("--- blender stderr ---", file=sys.stderr)
            print(proc.stderr[-4000:], file=sys.stderr)
        return proc.returncode or 1

    meta_path = out_dir / "pixel_meta.json"
    if not meta_path.is_file():
        print(f"error: pixel_meta.json was not written to {out_dir}", file=sys.stderr)
        return 1

    if args.export_dir:
        exp_dir = Path(args.export_dir).expanduser().resolve()
        copied = _copy_to_export_dir(out_dir, asset_name, exp_dir)
        print(f"[06_pixel_sprites] exported {len(copied)} file(s) -> {exp_dir}")

    elapsed = time.monotonic() - t0
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    print(
        f"[06_pixel_sprites] ok ({elapsed:.2f}s) "
        f"size={meta.get('cell_w')}x{meta.get('cell_h')} pitch={meta.get('pitch_deg')} "
        f"clips={len(meta.get('clips') or [])} -> {out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
