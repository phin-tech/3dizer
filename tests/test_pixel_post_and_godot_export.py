"""Unit tests for Camp A palettes, OKLab NumPy stylizer, and Godot 4 exporters."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
import zlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.paths import find_blender
from lib.pixel import (
    export_pixel_package,
    list_palettes,
    load_palette_rgb,
    save_palette_hex,
    write_rgba_png,
)
from lib.pixel.palettes import is_auto_palette, parse_auto_palette_size


def _parse_png_chunks(data: bytes) -> list[tuple[bytes, bytes]]:
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise AssertionError("Missing PNG signature")
    pos = 8
    chunks: list[tuple[bytes, bytes]] = []
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        expected_crc = struct.unpack(">I", data[pos + 8 + length : pos + 12 + length])[0]
        actual_crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise AssertionError(f"CRC mismatch on chunk {ctype!r}")
        chunks.append((ctype, payload))
        pos += 12 + length
    return chunks


def _run_in_blender_python(expr: str) -> str:
    blender = find_blender()
    if not blender:
        raise unittest.SkipTest("Blender binary not found for NumPy stylizer tests")
    proc = subprocess.run(
        [
            blender,
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python-expr",
            expr,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Blender python test failed (rc={proc.returncode}).\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout


class TestPalettes(unittest.TestCase):
    def test_builtin_palettes_load_with_expected_counts(self) -> None:
        expected = {
            "sweetie-16": 16,
            "endesga-32": 32,
            "dead-cells-32": 32,
            "apollo-48": 48,
        }
        names = list_palettes()
        self.assertEqual(names, sorted(names))
        for auto_name in ("auto-16", "auto-24", "auto-32"):
            self.assertIn(auto_name, names)
            self.assertTrue(is_auto_palette(auto_name))
        self.assertEqual(parse_auto_palette_size("auto-24"), 24)
        self.assertIsNone(parse_auto_palette_size("sweetie-16"))

        for name, count in expected.items():
            self.assertIn(name, names)
            colors = load_palette_rgb(name)
            self.assertEqual(len(colors), count, f"{name} should have {count} colors")
            self.assertEqual(len(set(colors)), count, f"{name} colors must be unique")
            for r, g, b in colors:
                self.assertTrue(0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255)

        sweetie = load_palette_rgb("sweetie-16")
        self.assertEqual(sweetie[0], (0x1A, 0x1C, 0x2C))
        self.assertEqual(sweetie[-1], (0x33, 0x3C, 0x57))

    def test_hex_comments_and_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "custom.hex"
            p.write_text(
                "# header comment\n"
                "; semicolon comment\n"
                "#ff0088 ; inline comment\n"
                "00aaff # trailing comment\n"
                "\n"
                "102030\n",
                encoding="utf-8",
            )
            loaded = load_palette_rgb(p)
            self.assertEqual(loaded, [(255, 0, 136), (0, 170, 255), (16, 32, 48)])

            out = Path(td) / "saved.hex"
            save_palette_hex(loaded, out)
            self.assertEqual(load_palette_rgb(out), loaded)


class TestStylizeViaBlenderPython(unittest.TestCase):
    def test_oklab_stylizer_contracts(self) -> None:
        script = f"""
import sys
sys.path.insert(0, {str(REPO_ROOT)!r})
import numpy as np
from lib.pixel.palettes import load_palette_rgb, srgb_to_oklab, oklab_to_srgb, fit_auto_palette_oklab
from lib.pixel.stylize import stylize_frame

# 1. OKLab round-trip accuracy
samples = np.array([
    [0.0, 0.0, 0.0],
    [1.0, 1.0, 1.0],
    [0.8, 0.2, 0.15],
    [0.12, 0.45, 0.92],
    [0.35, 0.72, 0.41],
    [0.95, 0.82, 0.31],
], dtype=np.float32)
rt = oklab_to_srgb(srgb_to_oklab(samples))
err = float(np.max(np.abs(rt - samples)))
assert err < 1e-4, f"OKLab round-trip error too large: {{err}}"

# 2. Deterministic auto-palette fitting with dark anchor
alb_frames = [np.full((16, 16, 3), [0.35, 0.55, 0.88], dtype=np.float32)]
alp_frames = [np.ones((16, 16), dtype=np.float32)]
alb_frames[0][:8, :8] = [0.85, 0.32, 0.28]
auto_a = fit_auto_palette_oklab(alb_frames, alp_frames, n_colors=16, seed=42)
auto_b = fit_auto_palette_oklab(alb_frames, alp_frames, n_colors=16, seed=42)
assert auto_a.shape == (16, 3) and auto_a.dtype == np.uint8
assert np.array_equal(auto_a, auto_b), "Auto palette must be deterministic"
auto_lab = srgb_to_oklab(auto_a.astype(np.float32) / 255.0)
assert float(np.min(auto_lab[:, 0])) <= 0.35, "Auto palette must include dark outline anchor"

pal_u8 = np.array(load_palette_rgb("dead-cells-32"), dtype=np.uint8)
pal_set = set(map(tuple, pal_u8.tolist()))

# 3. 4-neighbor outline test on a 4x4 square (diagonal corners MUST stay transparent!)
H, W = 12, 12
alb = np.full((H, W, 3), [0.42, 0.55, 0.80], dtype=np.float32)
alpha = np.zeros((H, W), dtype=np.float32)
alpha[4:8, 4:8] = 1.0
nrm = np.zeros((H, W, 3), dtype=np.float32)
nrm[..., 2] = 1.0
depth = np.full((H, W), 5.0, dtype=np.float32)
met = np.full((H, W), 0.2, dtype=np.float32)
rgh = np.full((H, W), 0.5, dtype=np.float32)

res_sel = stylize_frame(alb, alpha, nrm, depth, met, rgh, pal_u8, outline="selective")
diff = res_sel["diffuse"]
# Check N/S/E/W edges are opaque
assert diff[3, 5, 3] == 255 and diff[8, 5, 3] == 255
assert diff[5, 3, 3] == 255 and diff[5, 8, 3] == 255
# Check diagonal corners around [4:8, 4:8] remain strictly transparent (alpha == 0)
for cy, cx in ((3, 3), (3, 8), (8, 3), (8, 8)):
    assert diff[cy, cx, 3] == 0, f"Diagonal corner ({{cy}}, {{cx}}) must not be outlined!"
# Check selective outline lightness <= 0.35
outline_L = srgb_to_oklab(diff[3, 5, :3].astype(np.float32) / 255.0)[0]
assert outline_L <= 0.35 + 1e-4, f"Selective outline too bright: L={{outline_L}}"
# Check outline normal is outward-tilted: above square (3,5) tilts +Y up -> G < 128; below (8,5) tilts -Y -> G > 128
assert res_sel["normal"][3, 5, 3] == 255
assert res_sel["normal"][3, 5, 1] < 128, f"Top outline normal should tilt up (G<128), got {{res_sel['normal'][3,5]}}"
assert res_sel["normal"][8, 5, 1] > 128, f"Bottom outline normal should tilt down (G>128), got {{res_sel['normal'][8,5]}}"
# Background normal
assert tuple(res_sel["normal"][0, 0].tolist()) == (128, 128, 255, 0)
# Outline specular
assert tuple(res_sel["specular"][3, 5].tolist()) == (0, 0, 0, 255)
assert tuple(res_sel["specular"][0, 0].tolist()) == (0, 0, 0, 0)

# 4. Black outline check
res_blk = stylize_frame(alb, alpha, nrm, depth, met, rgh, pal_u8, outline="black")
assert tuple(res_blk["diffuse"][3, 5].tolist()) == (16, 18, 22, 255)

# 5. No-outline strict palette membership check
res_none = stylize_frame(alb, alpha, nrm, depth, met, rgh, pal_u8, outline="none")
fg_mask = alpha >= 0.5
assert int(np.sum(res_none["diffuse"][..., 3] > 0)) == int(np.sum(fg_mask))
for px in res_none["diffuse"][fg_mask, :3]:
    assert tuple(px.tolist()) in pal_set, f"Foreground color {{tuple(px.tolist())}} not in palette!"

# 6. Godot 4 2D +Y-down normal convention test
n_alb = np.full((1, 5, 3), 0.5, dtype=np.float32)
n_alpha = np.ones((1, 5), dtype=np.float32)
n_cam = np.array([[
    [0.0, 1.0, 0.0],   # up -> G = 0
    [0.0, -1.0, 0.0],  # down -> G = 255
    [1.0, 0.0, 0.0],   # right -> R = 255
    [-1.0, 0.0, 0.0],  # left -> R = 0
    [0.0, 0.0, 1.0],   # out -> B = 255
]], dtype=np.float32)
n_depth = np.ones((1, 5), dtype=np.float32)
n_met = np.array([[1.0, 0.0, 0.5, 0.0, 0.8]], dtype=np.float32)
n_rgh = np.array([[0.0, 1.0, 0.5, 0.2, 0.1]], dtype=np.float32)
res_n = stylize_frame(n_alb, n_alpha, n_cam, n_depth, n_met, n_rgh, pal_u8, outline="none")
norm_out = res_n["normal"][0]
assert norm_out[0, 1] == 0, f"Up normal (0,+1,0) must have G=0, got {{norm_out[0]}}"
assert norm_out[1, 1] == 255, f"Down normal (0,-1,0) must have G=255, got {{norm_out[1]}}"
assert norm_out[2, 0] == 255, f"Right normal (+1,0,0) must have R=255, got {{norm_out[2]}}"
assert norm_out[3, 0] == 0, f"Left normal (-1,0,0) must have R=0, got {{norm_out[3]}}"
assert norm_out[4, 2] == 255, f"Out normal (0,0,+1) must have B=255, got {{norm_out[4]}}"
assert res_n["specular"][0, 0, 0] == 255
assert res_n["specular"][0, 1, 0] == 0

# 7. Interior depth jump crease darkens the farther pixel (not the closer pixel)
# Use a fine palette so small darkening differences are preserved clearly.
ramp = np.linspace(0, 255, 64, dtype=np.uint8)
gray_pal = np.stack([ramp, ramp, ramp], axis=-1)
d_alb = np.full((6, 10, 3), 0.72, dtype=np.float32)
d_alpha = np.ones((6, 10), dtype=np.float32)
d_nrm = np.zeros((6, 10, 3), dtype=np.float32)
d_nrm[..., 2] = 1.0
d_depth = np.full((6, 10), 2.0, dtype=np.float32)
d_depth[:, 5:] = 8.0  # right half is significantly farther
d_met = np.zeros((6, 10), dtype=np.float32)
d_rgh = np.full((6, 10), 0.7, dtype=np.float32)
res_d = stylize_frame(d_alb, d_alpha, d_nrm, d_depth, d_met, d_rgh, gray_pal, outline="none")
# Closer edge x=4 should stay brighter than farther crease edge x=5
closer_L = int(res_d["diffuse"][3, 4, 0])
farther_crease_L = int(res_d["diffuse"][3, 5, 0])
farther_interior_L = int(res_d["diffuse"][3, 8, 0])
assert farther_crease_L < closer_L, f"Farther crease ({{farther_crease_L}}) must be darker than closer pixel ({{closer_L}})"
assert farther_crease_L < farther_interior_L, f"Farther crease ({{farther_crease_L}}) must be darker than interior ({{farther_interior_L}})"

# 8. Bands and Bayer dithering sanity check (all combinations run cleanly)
for bands in (2, 3, 4):
    for dither in ("none", "bayer2", "bayer4"):
        out = stylize_frame(d_alb, d_alpha, d_nrm, d_depth, d_met, d_rgh, pal_u8, bands=bands, dither=dither)
        assert out["diffuse"].shape == (6, 10, 4)
        assert out["normal"].shape == (6, 10, 4)
        assert out["specular"].shape == (6, 10, 4)

# Bayer dithering strictly affects transition zone (ndotl near threshold 0.35 for bands=3)
grad_n = np.zeros((8, 16, 3), dtype=np.float32)
# Flat lit region (ndotl == 0.90) vs transition region (ndotl == 0.35)
grad_n[:, :8, 2] = 0.90
grad_n[:, :8, 0] = np.sqrt(1.0 - 0.90**2)
grad_n[:, 8:, 2] = 0.35
grad_n[:, 8:, 0] = np.sqrt(1.0 - 0.35**2)
g_alb = np.full((8, 16, 3), 0.72, dtype=np.float32)
g_alp = np.ones((8, 16), dtype=np.float32)
g_dep = np.ones((8, 16), dtype=np.float32)
g_met = np.zeros((8, 16), dtype=np.float32)
g_rgh = np.full((8, 16), 0.5, dtype=np.float32)
out_nodith = stylize_frame(g_alb, g_alp, grad_n, g_dep, g_met, g_rgh, gray_pal, bands=3, dither="none", light_dir=(0.0, 0.0, 1.0), outline="none")
out_bayer4 = stylize_frame(g_alb, g_alp, grad_n, g_dep, g_met, g_rgh, gray_pal, bands=3, dither="bayer4", light_dir=(0.0, 0.0, 1.0), outline="none")
assert np.array_equal(out_nodith["diffuse"][:, :8], out_bayer4["diffuse"][:, :8]), "Bayer dither must NOT affect flat regions"
assert not np.array_equal(out_nodith["diffuse"][:, 8:], out_bayer4["diffuse"][:, 8:]), "Bayer dither should pattern transition region"

print("BLENDER_STYLIZE_OK")
"""
        stdout = _run_in_blender_python(script)
        self.assertIn("BLENDER_STYLIZE_OK", stdout)


class TestGodotExport(unittest.TestCase):
    def test_write_rgba_png_valid(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            png_path = Path(td) / "test.png"
            raw = bytes([255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 128, 128, 255, 0])
            write_rgba_png(png_path, raw, 2, 2)
            data = png_path.read_bytes()
            chunks = _parse_png_chunks(data)
            self.assertEqual(chunks[0][0], b"IHDR")
            w, h, bit_depth, color_type, comp, flt, interlace = struct.unpack(">IIBBBBB", chunks[0][1])
            self.assertEqual((w, h, bit_depth, color_type, comp, flt, interlace), (2, 2, 8, 6, 0, 0, 0))
            idat = b"".join(payload for ctype, payload in chunks if ctype == b"IDAT")
            decomp = zlib.decompress(idat)
            self.assertEqual(len(decomp), (2 * 4 + 1) * 2)
            self.assertEqual(decomp[0], 0)
            self.assertEqual(decomp[1:9], raw[:8])
            self.assertEqual(decomp[9], 0)
            self.assertEqual(decomp[10:18], raw[8:])
            self.assertEqual(chunks[-1][0], b"IEND")

    def test_export_pixel_package_and_bundle(self) -> None:
        cell_w, cell_h = 16, 16
        atlas_w, atlas_h = 32, 32
        blank_rgba = bytes([10, 20, 30, 255]) * (atlas_w * atlas_h)
        norm_rgba = bytes([128, 128, 255, 255]) * (atlas_w * atlas_h)
        spec_rgba = bytes([64, 64, 64, 255]) * (atlas_w * atlas_h)
        clips = [
            {
                "name": "idle_s",
                "loop": True,
                "fps": 8,
                "frames": [
                    {"x": 0, "y": 0, "w": 16, "h": 16},
                    {"x": 16, "y": 0, "w": 16, "h": 16},
                ],
            },
            {
                "name": "slash_s",
                "loop": False,
                "fps": 12,
                "frames": [
                    {"x": 0, "y": 16, "w": 16, "h": 16},
                    {"x": 16, "y": 16, "w": 16, "h": 16},
                ],
            },
        ]
        pal = load_palette_rgb("sweetie-16")

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "06_pixel"
            meta = export_pixel_package(
                out_dir=out_dir,
                asset_name="dark_knight",
                cell_w=cell_w,
                cell_h=cell_h,
                atlas_diffuse_bytes=blank_rgba,
                atlas_normal_bytes=norm_rgba,
                atlas_specular_bytes=spec_rgba,
                atlas_w=atlas_w,
                atlas_h=atlas_h,
                clips=clips,
                pivot_px=(8, 14),
                view="iso",
                pitch_deg=26.565,
                dirs_count=8,
                directions=["S", "SE", "E", "NE", "N", "NW", "W", "SW"],
                fps=10,
                palette_name="sweetie-16",
                palette_rgb=pal,
                outline="selective",
                dither="bayer2",
                ortho_scale=2.4,
            )

            expected_files = [
                "dark_knight_diffuse.png",
                "dark_knight_normal.png",
                "dark_knight_specular.png",
                "dark_knight_frames.tres",
                "dark_knight_sprite.tscn",
                "dark_knight_aseprite.json",
                "palette.hex",
                "pixel_meta.json",
                "dark_knight_pixel_bundle.zip",
            ]
            for fname in expected_files:
                fpath = out_dir / fname
                self.assertTrue(fpath.is_file(), f"Missing exported file {fname}")
                self.assertGreater(fpath.stat().st_size, 0, f"Empty file {fname}")

            # Validate PNG headers
            for suffix in ("diffuse", "normal", "specular"):
                chunks = _parse_png_chunks((out_dir / f"dark_knight_{suffix}.png").read_bytes())
                self.assertEqual(chunks[0][0], b"IHDR")

            # Validate Godot 4 SpriteFrames .tres
            tres = (out_dir / "dark_knight_frames.tres").read_text(encoding="utf-8")
            self.assertIn('[gd_resource type="SpriteFrames" load_steps=8 format=3]', tres)
            self.assertIn('[sub_resource type="CanvasTexture" id="CanvasTexture_main"]', tres)
            self.assertIn('diffuse_texture = ExtResource("1_diff")', tres)
            self.assertIn('normal_texture = ExtResource("2_norm")', tres)
            self.assertIn('specular_texture = ExtResource("3_spec")', tres)
            self.assertIn("specular_shininess = 0.5", tres)
            self.assertIn("texture_filter = 1", tres)
            self.assertEqual(tres.count('type="AtlasTexture"'), 4)
            self.assertIn('&"idle_s"', tres)
            self.assertIn('&"slash_s"', tres)
            self.assertIn('"loop": false', tres)

            # Validate Godot 4 AnimatedSprite2D .tscn
            tscn = (out_dir / "dark_knight_sprite.tscn").read_text(encoding="utf-8")
            self.assertIn("[gd_scene load_steps=2 format=3]", tscn)
            self.assertIn('[node name="DarkKnightSprite" type="AnimatedSprite2D"]', tscn)
            self.assertIn("texture_filter = 1", tscn)
            self.assertIn('sprite_frames = ExtResource("1_frames")', tscn)
            self.assertIn('animation = &"idle_s"', tscn)
            self.assertIn('autoplay = "idle_s"', tscn)
            # cell_w/2 - pivot_x = 8 - 8 = 0; cell_h/2 - pivot_y = 8 - 14 = -6
            self.assertIn("offset = Vector2(0, -6)", tscn)

            # Validate Aseprite JSON
            ase = json.loads((out_dir / "dark_knight_aseprite.json").read_text(encoding="utf-8"))
            self.assertEqual(len(ase["frames"]), 4)
            self.assertEqual(ase["meta"]["size"], {"w": 32, "h": 32})
            self.assertEqual(ase["meta"]["pivot"], {"x": 8, "y": 14})
            self.assertEqual(
                ase["meta"]["frameTags"],
                [
                    {"name": "idle_s", "from": 0, "to": 1, "direction": "forward"},
                    {"name": "slash_s", "from": 2, "to": 3, "direction": "forward"},
                ],
            )

            # Validate pixel_meta.json schema
            meta_on_disk = json.loads((out_dir / "pixel_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta_on_disk, meta)
            for key in (
                "asset_name",
                "cell_w",
                "cell_h",
                "cols",
                "rows",
                "atlas_w",
                "atlas_h",
                "view",
                "pitch_deg",
                "dirs_count",
                "directions",
                "fps",
                "palette",
                "outline",
                "dither",
                "pivot_px",
                "ortho_scale",
                "default_animation",
                "clips",
                "files",
            ):
                self.assertIn(key, meta_on_disk)
            self.assertEqual(meta_on_disk["cols"], 2)
            self.assertEqual(meta_on_disk["rows"], 2)
            self.assertEqual(meta_on_disk["pivot_px"], [8, 14])
            self.assertEqual(meta_on_disk["default_animation"], "idle_s")

            # Validate zip archive contents
            with zipfile.ZipFile(out_dir / "dark_knight_pixel_bundle.zip", "r") as zf:
                names = set(zf.namelist())
                self.assertEqual(names, set(expected_files[:-1]))

    def test_side_view_defaults_to_idle_e(self) -> None:
        rgba = bytes([0, 0, 0, 0]) * (16 * 16)
        clips = [
            {"name": "run_e", "loop": True, "fps": 10, "frames": [{"x": 0, "y": 0, "w": 16, "h": 16}]},
            {"name": "idle_e", "loop": True, "fps": 8, "frames": [{"x": 0, "y": 0, "w": 16, "h": 16}]},
        ]
        with tempfile.TemporaryDirectory() as td:
            meta = export_pixel_package(
                out_dir=Path(td),
                asset_name="hero",
                cell_w=16,
                cell_h=16,
                atlas_diffuse_bytes=rgba,
                atlas_normal_bytes=rgba,
                atlas_specular_bytes=rgba,
                atlas_w=16,
                atlas_h=16,
                clips=clips,
                pivot_px=(8, 15),
                view="side",
                pitch_deg=0.0,
                dirs_count=2,
                directions=["E", "W"],
                fps=10,
                palette_name="endesga-32",
                palette_rgb=load_palette_rgb("endesga-32"),
                outline="selective",
                dither="none",
                ortho_scale=2.0,
            )
            self.assertEqual(meta["default_animation"], "idle_e")
            tscn = (Path(td) / "hero_sprite.tscn").read_text(encoding="utf-8")
            self.assertIn('autoplay = "idle_e"', tscn)
            self.assertIn("offset = Vector2(0, -7)", tscn)


if __name__ == "__main__":
    unittest.main()
