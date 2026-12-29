"""Pure-Python stdlib PNG writer and Godot 4 / Aseprite pixel package exporters."""

from __future__ import annotations

import json
import re
import struct
import zipfile
import zlib
from pathlib import Path
from typing import Any

from lib.pixel.palettes import save_palette_hex

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    length = struct.pack(">I", len(data))
    crc = struct.pack(">I", zlib.crc32(chunk_type + data) & 0xFFFFFFFF)
    return length + chunk_type + data + crc


def _coerce_rgba_bytes(rgba_bytes_or_rows: bytes | bytearray | memoryview | Any, width: int, height: int) -> bytes:
    if hasattr(rgba_bytes_or_rows, "tobytes"):
        raw = rgba_bytes_or_rows.tobytes()
    elif isinstance(rgba_bytes_or_rows, (bytes, bytearray, memoryview)):
        raw = bytes(rgba_bytes_or_rows)
    else:
        raise TypeError(
            "rgba_bytes_or_rows must be bytes, bytearray, memoryview, or support .tobytes()"
        )
    expected = width * height * 4
    if len(raw) != expected:
        raise ValueError(f"Expected {expected} RGBA bytes for {width}x{height}, got {len(raw)}")
    return raw


def write_rgba_png(
    path: Path,
    rgba_bytes_or_rows: bytes | bytearray | memoryview | Any,
    width: int,
    height: int,
) -> None:
    """Write an 8-bit RGBA PNG using pure Python stdlib (no Pillow/NumPy required)."""
    if width <= 0 or height <= 0:
        raise ValueError(f"PNG dimensions must be positive, got {width}x{height}")
    raw = _coerce_rgba_bytes(rgba_bytes_or_rows, width, height)
    stride = width * 4

    # Filter type 0 (None) before each scanline.
    filtered = bytearray((stride + 1) * height)
    dst_stride = stride + 1
    for y in range(height):
        src_start = y * stride
        dst_start = y * dst_stride
        filtered[dst_start] = 0
        filtered[dst_start + 1 : dst_start + dst_stride] = raw[src_start : src_start + stride]

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    compressed = zlib.compress(bytes(filtered), level=6)
    png_data = (
        _PNG_SIGNATURE
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(png_data)


def _godot_node_name(asset_name: str) -> str:
    parts = [p for p in re.split(r"[^A-Za-z0-9]+", asset_name) if p]
    if not parts:
        return "PixelSprite"
    base = "".join(p[:1].upper() + p[1:] for p in parts)
    if base[0].isdigit():
        base = "Asset" + base
    return f"{base}Sprite"


def _fmt_float(val: float) -> str:
    rounded = round(float(val), 4)
    if abs(rounded - round(rounded)) < 1e-6:
        return f"{int(round(rounded))}"
    return f"{rounded:g}"


def _pick_default_animation(clips: list[dict[str, Any]]) -> str:
    names = [str(c.get("name", "")) for c in clips if c.get("name")]
    if not names:
        return "default"
    for preferred in ("idle_s", "idle_e", "idle"):
        if preferred in names:
            return preferred
    for name in names:
        if name.startswith("idle_"):
            return name
    return names[0]


def _escape_gd_string(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _build_sprite_frames_tres(
    diffuse_name: str,
    normal_name: str,
    specular_name: str,
    clips: list[dict[str, Any]],
    default_fps: int,
) -> str:
    atlas_defs: list[str] = []
    anim_blocks: list[str] = []
    atlas_idx = 0

    for clip in clips:
        clip_name = str(clip["name"])
        loop = bool(clip.get("loop", True))
        speed = float(clip.get("fps", default_fps))
        frames = clip.get("frames", [])
        frame_entries: list[str] = []

        for f in frames:
            sub_id = f"AtlasTexture_{atlas_idx}"
            atlas_idx += 1
            fx = int(f["x"])
            fy = int(f["y"])
            fw = int(f["w"])
            fh = int(f["h"])
            atlas_defs.append(
                f'[sub_resource type="AtlasTexture" id="{sub_id}"]\n'
                f'atlas = SubResource("CanvasTexture_main")\n'
                f"region = Rect2({fx}, {fy}, {fw}, {fh})\n"
                f"filter_clip = true\n"
            )
            frame_entries.append(
                "{\n"
                '"duration": 1.0,\n'
                f'"texture": SubResource("{sub_id}")\n'
                "}"
            )

        frames_joined = ", ".join(frame_entries)
        anim_blocks.append(
            "{\n"
            f'"frames": [{frames_joined}],\n'
            f'"loop": {"true" if loop else "false"},\n'
            f'"name": &"{_escape_gd_string(clip_name)}",\n'
            f'"speed": {speed:.1f}\n'
            "}"
        )

    # 3 ext_resources + 1 CanvasTexture + atlas_idx AtlasTextures
    load_steps = 3 + 1 + atlas_idx
    header = (
        f'[gd_resource type="SpriteFrames" load_steps={load_steps} format=3]\n\n'
        f'[ext_resource type="Texture2D" path="{_escape_gd_string(diffuse_name)}" id="1_diff"]\n'
        f'[ext_resource type="Texture2D" path="{_escape_gd_string(normal_name)}" id="2_norm"]\n'
        f'[ext_resource type="Texture2D" path="{_escape_gd_string(specular_name)}" id="3_spec"]\n\n'
        '[sub_resource type="CanvasTexture" id="CanvasTexture_main"]\n'
        'diffuse_texture = ExtResource("1_diff")\n'
        'normal_texture = ExtResource("2_norm")\n'
        'specular_texture = ExtResource("3_spec")\n'
        "specular_shininess = 0.5\n"
        "texture_filter = 1\n\n"
    )
    resource_body = "[resource]\nanimations = [" + ", ".join(anim_blocks) + "]\n"
    return header + "\n".join(atlas_defs) + ("\n" if atlas_defs else "") + resource_body


def _build_sprite_tscn(
    asset_name: str,
    frames_filename: str,
    default_anim: str,
    cell_w: int,
    cell_h: int,
    pivot_px: tuple[int, int],
) -> str:
    node_name = _godot_node_name(asset_name)
    offset_x = cell_w / 2.0 - float(pivot_px[0])
    offset_y = cell_h / 2.0 - float(pivot_px[1])
    escaped_anim = _escape_gd_string(default_anim)
    return (
        "[gd_scene load_steps=2 format=3]\n\n"
        f'[ext_resource type="SpriteFrames" path="{_escape_gd_string(frames_filename)}" id="1_frames"]\n\n'
        f'[node name="{node_name}" type="AnimatedSprite2D"]\n'
        "texture_filter = 1\n"
        'sprite_frames = ExtResource("1_frames")\n'
        f'animation = &"{escaped_anim}"\n'
        f'autoplay = "{escaped_anim}"\n'
        f"offset = Vector2({_fmt_float(offset_x)}, {_fmt_float(offset_y)})\n"
    )


def _build_aseprite_json(
    diffuse_filename: str,
    atlas_w: int,
    atlas_h: int,
    cell_w: int,
    cell_h: int,
    clips: list[dict[str, Any]],
    default_fps: int,
    pivot_px: tuple[int, int],
) -> dict[str, Any]:
    frames_out: list[dict[str, Any]] = []
    tags_out: list[dict[str, Any]] = []

    for clip in clips:
        clip_name = str(clip["name"])
        clip_fps = float(clip.get("fps", default_fps))
        duration_ms = max(1, int(round(1000.0 / max(clip_fps, 0.001))))
        start_idx = len(frames_out)
        clip_frames = clip.get("frames", [])
        for i, f in enumerate(clip_frames):
            fx, fy, fw, fh = int(f["x"]), int(f["y"]), int(f["w"]), int(f["h"])
            frames_out.append(
                {
                    "filename": f"{clip_name} {i}.aseprite",
                    "frame": {"x": fx, "y": fy, "w": fw, "h": fh},
                    "rotated": False,
                    "trimmed": False,
                    "spriteSourceSize": {"x": 0, "y": 0, "w": fw, "h": fh},
                    "sourceSize": {"w": cell_w, "h": cell_h},
                    "duration": duration_ms,
                }
            )
        if clip_frames:
            tags_out.append(
                {
                    "name": clip_name,
                    "from": start_idx,
                    "to": len(frames_out) - 1,
                    "direction": "forward",
                }
            )

    return {
        "frames": frames_out,
        "meta": {
            "app": "3dizer",
            "version": "1.0",
            "image": diffuse_filename,
            "format": "RGBA8888",
            "size": {"w": int(atlas_w), "h": int(atlas_h)},
            "scale": "1",
            "frameTags": tags_out,
            "pivot": {"x": int(pivot_px[0]), "y": int(pivot_px[1])},
        },
    }


def export_pixel_package(
    *,
    out_dir: Path,
    asset_name: str,
    cell_w: int,
    cell_h: int,
    atlas_diffuse_bytes: bytes,
    atlas_normal_bytes: bytes,
    atlas_specular_bytes: bytes,
    atlas_w: int,
    atlas_h: int,
    clips: list[dict[str, Any]],
    pivot_px: tuple[int, int],
    view: str,
    pitch_deg: float,
    dirs_count: int,
    directions: list[str],
    fps: int,
    palette_name: str,
    palette_rgb: list[tuple[int, int, int]],
    outline: str,
    dither: str,
    ortho_scale: float,
) -> dict[str, Any]:
    """Write the complete Stage 6 pixel atlas, Godot 4 resources, Aseprite JSON, and zip bundle."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    diffuse_filename = f"{asset_name}_diffuse.png"
    normal_filename = f"{asset_name}_normal.png"
    specular_filename = f"{asset_name}_specular.png"
    frames_filename = f"{asset_name}_frames.tres"
    scene_filename = f"{asset_name}_sprite.tscn"
    aseprite_filename = f"{asset_name}_aseprite.json"
    palette_filename = "palette.hex"
    meta_filename = "pixel_meta.json"
    zip_filename = f"{asset_name}_pixel_bundle.zip"

    write_rgba_png(target_dir / diffuse_filename, atlas_diffuse_bytes, atlas_w, atlas_h)
    write_rgba_png(target_dir / normal_filename, atlas_normal_bytes, atlas_w, atlas_h)
    write_rgba_png(target_dir / specular_filename, atlas_specular_bytes, atlas_w, atlas_h)

    save_palette_hex(palette_rgb, target_dir / palette_filename)

    tres_text = _build_sprite_frames_tres(
        diffuse_name=diffuse_filename,
        normal_name=normal_filename,
        specular_name=specular_filename,
        clips=clips,
        default_fps=fps,
    )
    (target_dir / frames_filename).write_text(tres_text, encoding="utf-8")

    default_anim = _pick_default_animation(clips)
    tscn_text = _build_sprite_tscn(
        asset_name=asset_name,
        frames_filename=frames_filename,
        default_anim=default_anim,
        cell_w=cell_w,
        cell_h=cell_h,
        pivot_px=pivot_px,
    )
    (target_dir / scene_filename).write_text(tscn_text, encoding="utf-8")

    aseprite_data = _build_aseprite_json(
        diffuse_filename=diffuse_filename,
        atlas_w=atlas_w,
        atlas_h=atlas_h,
        cell_w=cell_w,
        cell_h=cell_h,
        clips=clips,
        default_fps=fps,
        pivot_px=pivot_px,
    )
    (target_dir / aseprite_filename).write_text(
        json.dumps(aseprite_data, indent=2) + "\n",
        encoding="utf-8",
    )

    cols = max(1, int(atlas_w) // max(1, int(cell_w)))
    rows = max(1, int(atlas_h) // max(1, int(cell_h)))
    files_map = {
        "diffuse": diffuse_filename,
        "normal": normal_filename,
        "specular": specular_filename,
        "frames_tres": frames_filename,
        "sprite_tscn": scene_filename,
        "aseprite_json": aseprite_filename,
        "palette": palette_filename,
        "meta": meta_filename,
        "bundle_zip": zip_filename,
    }
    meta: dict[str, Any] = {
        "asset_name": asset_name,
        "cell_w": int(cell_w),
        "cell_h": int(cell_h),
        "cols": cols,
        "rows": rows,
        "atlas_w": int(atlas_w),
        "atlas_h": int(atlas_h),
        "view": view,
        "pitch_deg": float(pitch_deg),
        "dirs_count": int(dirs_count),
        "directions": list(directions),
        "fps": int(fps),
        "palette": palette_name,
        "outline": outline,
        "dither": dither,
        "pivot_px": [int(pivot_px[0]), int(pivot_px[1])],
        "ortho_scale": float(ortho_scale),
        "default_animation": default_anim,
        "clips": clips,
        "files": files_map,
    }
    (target_dir / meta_filename).write_text(
        json.dumps(meta, indent=2) + "\n",
        encoding="utf-8",
    )

    bundle_members = [
        diffuse_filename,
        normal_filename,
        specular_filename,
        frames_filename,
        scene_filename,
        aseprite_filename,
        palette_filename,
        meta_filename,
    ]
    zip_path = target_dir / zip_filename
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in bundle_members:
            zf.write(target_dir / fname, arcname=fname)

    return meta
