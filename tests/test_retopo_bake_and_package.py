"""End-to-end integration tests for Stage 3 (retopo+bake) and Stage 5 (package+lint+preview)."""

from __future__ import annotations

import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BLENDER_BIN = "/opt/homebrew/bin/blender"
SCRIPT_03 = REPO_ROOT / "scripts" / "03_retopo_bake.py"
SCRIPT_05 = REPO_ROOT / "scripts" / "05_package.py"


def parse_glb_json(glb_path: Path) -> dict:
    raw = glb_path.read_bytes()
    if len(raw) < 20:
        raise AssertionError(f"GLB too short: {glb_path}")
    magic, version, length = struct.unpack_from("<III", raw, 0)
    if magic != 0x46546C67:
        raise AssertionError(f"Invalid GLB magic {hex(magic)} in {glb_path}")
    if version != 2:
        raise AssertionError(f"Unexpected GLB version {version} in {glb_path}")
    if length != len(raw):
        raise AssertionError(f"GLB header length {length} != actual size {len(raw)}")
    chunk_len, chunk_type = struct.unpack_from("<II", raw, 12)
    if chunk_type != 0x4E4F534A:
        raise AssertionError(f"First GLB chunk is not JSON ({hex(chunk_type)})")
    return json.loads(raw[20 : 20 + chunk_len].decode("utf-8"))


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def decode_png_stats(png_path: Path) -> dict:
    """Pure-stdlib 8-bit PNG decoder returning dimensions and per-channel min/max/mean/std."""
    data = png_path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise AssertionError(f"Not a PNG file: {png_path}")

    pos = 8
    width = height = bit_depth = color_type = 0
    idat = bytearray()
    while pos < len(data):
        clen, ctype = struct.unpack_from(">I4s", data, pos)
        chunk = data[pos + 8 : pos + 8 + clen]
        pos += 12 + clen
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, _comp, _filt, interlace = struct.unpack(">IIBBBBB", chunk)
            if bit_depth != 8 or interlace != 0:
                raise AssertionError(f"Unsupported PNG format bit_depth={bit_depth} interlace={interlace}")
        elif ctype == b"IDAT":
            idat.extend(chunk)
        elif ctype == b"IEND":
            break

    channels_map = {0: 1, 2: 3, 4: 2, 6: 4}
    if color_type not in channels_map:
        raise AssertionError(f"Unsupported PNG color_type={color_type}")
    ch = channels_map[color_type]
    raw = zlib.decompress(bytes(idat))
    stride = width * ch
    out = bytearray(height * stride)

    for y in range(height):
        src_start = y * (stride + 1)
        filt = raw[src_start]
        row_src = raw[src_start + 1 : src_start + 1 + stride]
        dst_start = y * stride
        prev_start = (y - 1) * stride
        for x in range(stride):
            v = row_src[x]
            a = out[dst_start + x - ch] if x >= ch else 0
            b = out[prev_start + x] if y > 0 else 0
            c = out[prev_start + x - ch] if (y > 0 and x >= ch) else 0
            if filt == 0:
                r = v
            elif filt == 1:
                r = (v + a) & 0xFF
            elif filt == 2:
                r = (v + b) & 0xFF
            elif filt == 3:
                r = (v + ((a + b) >> 1)) & 0xFF
            elif filt == 4:
                r = (v + _paeth(a, b, c)) & 0xFF
            else:
                raise AssertionError(f"Unknown PNG filter {filt}")
            out[dst_start + x] = r

    # Compute per-channel statistics (sample step for speed on 1024x1024).
    total_px = width * height
    step = max(1, total_px // 4096)
    stats = []
    for c_idx in range(min(3, ch)):
        vals = [out[i * ch + c_idx] for i in range(0, total_px, step)]
        n = len(vals)
        mean = sum(vals) / n
        var = sum((v - mean) ** 2 for v in vals) / n
        stats.append(
            {
                "min": min(vals),
                "max": max(vals),
                "mean": mean,
                "std": math.sqrt(var),
            }
        )
    return {"width": width, "height": height, "channels": ch, "rgb_stats": stats}


def generate_synthetic_highpoly(out_glb: Path) -> None:
    """Create a >10k-face displaced multi-color PBR GLB with a tiny floating dust island."""
    expr = rf"""
import bpy, bmesh, math, os
import numpy as np
from mathutils import Vector

bpy.ops.wm.read_factory_settings(use_empty=True)

# Displaced high-poly UV sphere (~10,752 faces, resting on z=0).
bpy.ops.mesh.primitive_uv_sphere_add(segments=128, ring_count=84, radius=0.5, location=(0.0, 0.0, 0.5))
obj = bpy.context.active_object
obj.name = "SculptedHigh"
mesh = obj.data

for v in mesh.vertices:
    p = v.co
    theta = math.atan2(p.y, p.x)
    phi = math.acos(max(-1.0, min(1.0, p.z / max(p.length, 1e-6))))
    disp = 0.06 * math.sin(6.0 * theta) * math.sin(5.0 * phi) + 0.03 * math.cos(10.0 * phi)
    v.co = p.normalized() * (0.5 + disp)

# Shift so min z == 0.0 in Blender (+Y up in glTF).
obj.location = (0.0, 0.0, 0.0)
min_z = min(v.co.z for v in mesh.vertices)
for v in mesh.vertices:
    v.co.z -= min_z
mesh.update()

# Add a tiny disconnected floating dust tetrahedron (< 0.5% faces & volume).
bm = bmesh.new()
bm.from_mesh(mesh)
dv = [
    bm.verts.new((1.2, 0.0, 0.8)),
    bm.verts.new((1.21, 0.0, 0.8)),
    bm.verts.new((1.2, 0.01, 0.8)),
    bm.verts.new((1.2, 0.0, 0.81)),
]
bm.faces.new((dv[0], dv[1], dv[2]))
bm.faces.new((dv[0], dv[2], dv[3]))
bm.faces.new((dv[0], dv[3], dv[1]))
bm.faces.new((dv[1], dv[3], dv[2]))
bm.to_mesh(mesh)
bm.free()

bpy.ops.object.shade_smooth()

# Generate procedural multi-color basecolor and metallic-roughness PNGs for glTF export.
tex_dir = os.path.dirname(r"{out_glb}")
res = 256
yy, xx = np.mgrid[0:res, 0:res] / float(res)

bc = np.zeros((res, res, 4), dtype=np.float32)
bc[..., 0] = 0.25 + 0.70 * (0.5 + 0.5 * np.sin(xx * math.pi * 6.0))
bc[..., 1] = 0.20 + 0.65 * (0.5 + 0.5 * np.cos(yy * math.pi * 5.0))
bc[..., 2] = 0.15 + 0.75 * ((np.floor(xx * 6) + np.floor(yy * 6)) % 2)
bc[..., 3] = 1.0
bc_img = bpy.data.images.new("high_bc", res, res, alpha=False, float_buffer=False)
bc_img.colorspace_settings.name = "sRGB"
bc_img.pixels.foreach_set(bc.ravel())
bc_path = os.path.join(tex_dir, "high_bc.png")
bc_img.filepath_raw = bc_path
bc_img.file_format = "PNG"
bc_img.save()

mr = np.zeros((res, res, 4), dtype=np.float32)
mr[..., 0] = 1.0  # unused/AO
mr[..., 1] = 0.18 + 0.72 * xx  # roughness gradient
mr[..., 2] = np.where(yy > 0.5, 0.9, 0.05)  # half metallic, half dielectric
mr[..., 3] = 1.0
mr_img = bpy.data.images.new("high_mr", res, res, alpha=False, float_buffer=False)
mr_img.colorspace_settings.name = "Non-Color"
mr_img.pixels.foreach_set(mr.ravel())
mr_path = os.path.join(tex_dir, "high_mr.png")
mr_img.filepath_raw = mr_path
mr_img.file_format = "PNG"
mr_img.save()

mat = bpy.data.materials.new("HighPBR")
nt = mat.node_tree
bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")

bc_node = nt.nodes.new("ShaderNodeTexImage")
bc_node.image = bpy.data.images.load(bc_path, check_existing=False)
bc_node.image.colorspace_settings.name = "sRGB"
nt.links.new(bc_node.outputs["Color"], bsdf.inputs["Base Color"])

mr_node = nt.nodes.new("ShaderNodeTexImage")
mr_node.image = bpy.data.images.load(mr_path, check_existing=False)
mr_node.image.colorspace_settings.name = "Non-Color"
sep = nt.nodes.new("ShaderNodeSeparateColor")
sep.mode = "RGB"
nt.links.new(mr_node.outputs["Color"], sep.inputs["Color"])
nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

mesh.materials.append(mat)

bpy.ops.export_scene.gltf(
    filepath=r"{out_glb}",
    export_format="GLB",
    export_yup=True,
    export_materials="EXPORT",
    export_image_format="AUTO",
)
"""
    proc = subprocess.run(
        [BLENDER_BIN, "--background", "--factory-startup", "--python-exit-code", "1", "--python-expr", expr],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed generating synthetic high-poly GLB:\n{proc.stdout}\n{proc.stderr}")


class TestRetopoBakeAndPackage(unittest.TestCase):
    tmp_root: Path
    high_glb: Path
    quads_dir: Path
    tris_dir: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_root = Path(tempfile.mkdtemp(prefix="3dizer_test_m3_"))
        cls.high_glb = cls.tmp_root / "high_synth.glb"
        cls.quads_dir = cls.tmp_root / "retopo_quads"
        cls.tris_dir = cls.tmp_root / "retopo_tris"
        generate_synthetic_highpoly(cls.high_glb)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp_root, ignore_errors=True)

    def _assert_valid_low_glb(self, out_dir: Path) -> dict:
        low_glb = out_dir / "low.glb"
        meta_path = out_dir / "bake_meta.json"
        bc_png = out_dir / "textures" / "basecolor.png"
        nm_png = out_dir / "textures" / "normal.png"
        orm_png = out_dir / "textures" / "orm.png"

        for p in (low_glb, meta_path, bc_png, nm_png, orm_png):
            self.assertTrue(p.is_file(), f"Missing output file: {p}")

        # Validate textures are 512x512, non-black, and non-uniform.
        for label, png_path in (("basecolor", bc_png), ("normal", nm_png), ("orm", orm_png)):
            st = decode_png_stats(png_path)
            self.assertEqual((st["width"], st["height"]), (512, 512), f"{label} size mismatch")
            max_vals = [c["max"] for c in st["rgb_stats"]]
            stds = [c["std"] for c in st["rgb_stats"]]
            self.assertGreater(max(max_vals), 20, f"{label} appears pitch black: {st}")
            self.assertGreater(max(stds), 1.0, f"{label} appears uniform/flat: {st}")

        # Validate glTF 2.0 JSON chunk invariants.
        gltf = parse_glb_json(low_glb)
        materials = gltf.get("materials", [])
        images = gltf.get("images", [])
        textures = gltf.get("textures", [])

        self.assertEqual(len(materials), 1, f"Expected 1 material, got {len(materials)}")
        self.assertEqual(len(images), 3, f"Expected 3 embedded images, got {len(images)}")
        self.assertGreaterEqual(len(textures), 3, f"Expected >= 3 textures, got {len(textures)}")

        mat0 = materials[0]
        pbr = mat0.get("pbrMetallicRoughness", {})
        self.assertIn("baseColorTexture", pbr, "Missing baseColorTexture")
        self.assertIn("normalTexture", mat0, "Missing normalTexture")
        self.assertIn("metallicRoughnessTexture", pbr, "Missing metallicRoughnessTexture")
        self.assertIn("occlusionTexture", mat0, "Missing occlusionTexture")
        self.assertEqual(
            pbr["metallicRoughnessTexture"]["index"],
            mat0["occlusionTexture"]["index"],
            "ORM texture index must be shared between metallicRoughnessTexture and occlusionTexture",
        )

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(meta["high_faces"], 10000)
        self.assertGreater(meta["cleanup"]["removed_dust_faces"], 0, "Tiny floating dust island should be removed")
        self.assertGreater(meta["low_faces"], 0)
        return meta

    def test_01_retopo_bake_quads_and_package_convex(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_03),
                "--input",
                str(self.high_glb),
                "--out-dir",
                str(self.quads_dir),
                "--faces",
                "800",
                "--tex-size",
                "512",
                "--topology",
                "quads",
                "--blender-bin",
                BLENDER_BIN,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"03_retopo_bake quads failed:\n{proc.stdout}\n{proc.stderr}")
        meta = self._assert_valid_low_glb(self.quads_dir)
        self.assertEqual(meta["topology_resolved"], "quads")
        self.assertGreater(meta["quad_ratio"], 0.5, f"Expected mostly quads, got {meta}")

        # Run Stage 5 packaging with convex hull collision + 2x2 preview sheet.
        pkg_dir = self.tmp_root / "pkg_convex"
        dest_glb = self.tmp_root / "godot_out" / "relic_orb.glb"
        proc_pkg = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_05),
                "--input",
                str(self.quads_dir / "low.glb"),
                "--out-dir",
                str(pkg_dir),
                "--out",
                str(dest_glb),
                "--collision",
                "convex",
                "--target-faces",
                "800",
                "--blender-bin",
                BLENDER_BIN,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_pkg.returncode, 0, f"05_package failed:\n{proc_pkg.stdout}\n{proc_pkg.stderr}")

        final_glb = pkg_dir / "final.glb"
        report_path = pkg_dir / "report.json"
        preview_png = pkg_dir / "preview.png"

        for p in (final_glb, dest_glb, report_path, preview_png):
            self.assertTrue(p.is_file(), f"Missing Stage 5 output: {p}")

        # Check glTF collision node suffix.
        gltf = parse_glb_json(final_glb)
        node_names = [n.get("name", "") for n in gltf.get("nodes", [])]
        self.assertTrue(
            any(name.endswith("-convcolonly") for name in node_names),
            f"Expected *-convcolonly node in {node_names}",
        )

        # Check linter report.
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertTrue(report["godot_ready"], f"Report not godot_ready: {report}")
        self.assertEqual(report["embedded_image_count"], 3)
        self.assertEqual(report["material_count"], 1)
        self.assertTrue(report["orm_shared"])
        self.assertLess(abs(report["floor_offset_y"]), 0.05)

        # Check preview.png is 1024x1024 and non-uniform.
        prev_stats = decode_png_stats(preview_png)
        self.assertEqual((prev_stats["width"], prev_stats["height"]), (1024, 1024))
        self.assertGreater(max(c["std"] for c in prev_stats["rgb_stats"]), 5.0)

    def test_02_retopo_bake_tris_and_package_trimesh(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_03),
                "--input",
                str(self.high_glb),
                "--out-dir",
                str(self.tris_dir),
                "--faces",
                "800",
                "--tex-size",
                "512",
                "--topology",
                "tris",
                "--blender-bin",
                BLENDER_BIN,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"03_retopo_bake tris failed:\n{proc.stdout}\n{proc.stderr}")
        meta = self._assert_valid_low_glb(self.tris_dir)
        self.assertEqual(meta["topology_resolved"], "tris")
        self.assertLessEqual(meta["low_tris"], 1200)

        pkg_dir = self.tmp_root / "pkg_trimesh"
        dest_glb = self.tmp_root / "godot_out" / "relic_statue.glb"
        proc_pkg = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_05),
                "--input",
                str(self.tris_dir / "low.glb"),
                "--out-dir",
                str(pkg_dir),
                "--out",
                str(dest_glb),
                "--collision",
                "trimesh",
                "--target-faces",
                "800",
                "--no-preview",
                "--blender-bin",
                BLENDER_BIN,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_pkg.returncode, 0, f"05_package trimesh failed:\n{proc_pkg.stdout}\n{proc_pkg.stderr}")
        self.assertFalse((pkg_dir / "preview.png").exists())

        gltf = parse_glb_json(pkg_dir / "final.glb")
        node_names = [n.get("name", "") for n in gltf.get("nodes", [])]
        self.assertTrue(
            any(name.endswith("-colonly") for name in node_names),
            f"Expected *-colonly node in {node_names}",
        )
        report = json.loads((pkg_dir / "report.json").read_text(encoding="utf-8"))
        self.assertTrue(report["godot_ready"], f"Report not godot_ready: {report}")


if __name__ == "__main__":
    unittest.main()
