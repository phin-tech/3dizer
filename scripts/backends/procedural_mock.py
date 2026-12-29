"""Procedural high-poly PBR mock backend powered by headless Blender 5.3.1.

Synthesizes a realistic ~25k–40k triangle subdivided & displaced PBR GLB derived
from the dominant colors and silhouette aspect ratio of `rgba.png`, enabling full
offline end-to-end testing of all 5 pipeline stages (retopo, normal/AO/ORM ray
baking, Godot humanoid rigging, and packaging) without downloaded AI weights.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from scripts.backends import find_blender

_BLENDER_MOCK_SCRIPT = r"""
import json
import math
import sys
import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
rgba_path, out_glb, height_str, seed_str, archetype_arg, meta_json = argv[:6]
target_height = float(height_str)
seed = int(seed_str)
rng = np.random.default_rng(seed)

# ---------------------------------------------------------------------------
# Sample dominant colors and foreground aspect ratio from rgba.png
# ---------------------------------------------------------------------------
primary = np.array([0.28, 0.48, 0.72], dtype=np.float32)
secondary = np.array([0.82, 0.62, 0.24], dtype=np.float32)
trim = np.array([0.16, 0.18, 0.22], dtype=np.float32)
fg_aspect = 1.6 if target_height >= 1.4 else 1.0

try:
    img = bpy.data.images.load(rgba_path)
    w, h = img.size[0], img.size[1]
    pixels = np.array(img.pixels[:], dtype=np.float32).reshape((h, w, 4))
    mask = pixels[:, :, 3] > 0.1
    if mask.any():
        ys, xs = np.where(mask)
        fg_w = max(1, int(xs.max() - xs.min() + 1))
        fg_h = max(1, int(ys.max() - ys.min() + 1))
        fg_aspect = fg_h / float(fg_w)
        fg_rgb = pixels[mask][:, :3]
        # Quantize lightly and sort by luminance to pick primary / accent / dark trim
        lum = 0.2126 * fg_rgb[:, 0] + 0.7152 * fg_rgb[:, 1] + 0.0722 * fg_rgb[:, 2]
        order = np.argsort(lum)
        n = len(order)
        trim = np.clip(fg_rgb[order[: max(1, n // 5)]].mean(axis=0), 0.05, 0.95)
        primary = np.clip(fg_rgb[order[n // 4 : max(n // 4 + 1, (3 * n) // 4)]].mean(axis=0), 0.08, 0.95)
        secondary = np.clip(fg_rgb[order[max(0, (4 * n) // 5) :]].mean(axis=0), 0.15, 0.98)
        # Boost slight saturation difference for visual clarity
        if float(np.linalg.norm(secondary - primary)) < 0.08:
            secondary = np.clip(primary * 0.7 + np.array([0.28, 0.22, 0.05], dtype=np.float32), 0.0, 1.0)
except Exception as exc:
    print(f"[mock] Image sampling fallback ({exc})", file=sys.stderr)

if archetype_arg == "humanoid":
    archetype = "humanoid"
elif archetype_arg == "prop":
    archetype = "prop"
else:
    archetype = "humanoid" if (target_height >= 1.4 or fg_aspect >= 1.35) else "prop"

# ---------------------------------------------------------------------------
# Clear scene
# ---------------------------------------------------------------------------
bpy.ops.wm.read_factory_settings(use_empty=True)

# ---------------------------------------------------------------------------
# Generate real packed PBR texture images (glTF-friendly BaseColor / Rough / Metal)
# ---------------------------------------------------------------------------
def make_pbr_material(name, base_rgb, accent_rgb, base_rough=0.48, base_metal=0.25, tex_size=512):
    yy, xx = np.mgrid[0:tex_size, 0:tex_size].astype(np.float32) / float(tex_size)
    # Deterministic multi-frequency surface pattern for armor/panel detail
    p1 = np.sin((xx * 14.0 + seed * 0.3) * math.pi) * np.cos((yy * 14.0) * math.pi)
    p2 = np.sin((xx * 38.0 - yy * 26.0) * math.pi) * 0.5
    noise = rng.normal(0.0, 0.04, size=(tex_size, tex_size)).astype(np.float32)
    blend = np.clip(0.5 + 0.32 * p1 + 0.18 * p2 + noise, 0.0, 1.0)

    rgb = (
        base_rgb[None, None, :] * (1.0 - 0.38 * blend[:, :, None])
        + accent_rgb[None, None, :] * (0.38 * blend[:, :, None])
    )
    # Subtle panel seams
    seam_x = np.abs(((xx * 8.0) % 1.0) - 0.5) > 0.47
    seam_y = np.abs(((yy * 8.0) % 1.0) - 0.5) > 0.47
    seams = (seam_x | seam_y).astype(np.float32)
    rgb = np.clip(rgb * (1.0 - 0.25 * seams[:, :, None]), 0.0, 1.0)

    rgba_tex = np.ones((tex_size, tex_size, 4), dtype=np.float32)
    rgba_tex[:, :, :3] = rgb

    rough_vals = np.clip(base_rough + 0.22 * (blend - 0.5) + 0.18 * seams, 0.08, 0.96)
    metal_vals = np.clip(base_metal + 0.18 * (1.0 - blend) - 0.2 * seams, 0.0, 1.0)

    def create_img(img_name, arr, colorspace):
        bl_img = bpy.data.images.new(img_name, width=tex_size, height=tex_size, alpha=True)
        bl_img.colorspace_settings.name = colorspace
        bl_img.pixels.foreach_set(arr.ravel())
        bl_img.pack()
        return bl_img

    bc_img = create_img(f"{name}_basecolor", rgba_tex, "sRGB")

    # glTF packs metallic (B) and roughness (G) in Non-Color linear image
    mr_tex = np.ones((tex_size, tex_size, 4), dtype=np.float32)
    mr_tex[:, :, 0] = 1.0
    mr_tex[:, :, 1] = rough_vals
    mr_tex[:, :, 2] = metal_vals
    mr_img = create_img(f"{name}_mr", mr_tex, "Non-Color")

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")

    tex_bc = nt.nodes.new("ShaderNodeTexImage")
    tex_bc.image = bc_img
    nt.links.new(tex_bc.outputs["Color"], bsdf.inputs["Base Color"])

    tex_mr = nt.nodes.new("ShaderNodeTexImage")
    tex_mr.image = mr_img
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(tex_mr.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

    return mat

mat_body = make_pbr_material("MockPBR_Main", primary, secondary, base_rough=0.45, base_metal=0.22)
mat_trim = make_pbr_material("MockPBR_Trim", trim, secondary, base_rough=0.35, base_metal=0.68)

# Shared procedural displacement texture for genuine surface relief
disp_tex = bpy.data.textures.new("MockRelief", type="CLOUDS")
disp_tex.noise_scale = 0.28
disp_tex.noise_depth = 3

def add_part(kind, name, loc, scale, rot=(0.0, 0.0, 0.0), subsurf=2, disp_strength=0.008, mat=None, segs=24, rings=14):
    if kind == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(segments=segs, ring_count=rings, radius=1.0, location=loc, rotation=rot)
    elif kind == "cyl":
        bpy.ops.mesh.primitive_cylinder_add(vertices=segs, radius=1.0, depth=2.0, location=loc, rotation=rot)
    else:
        bpy.ops.mesh.primitive_cube_add(size=2.0, location=loc, rotation=rot)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)

    # Smart bevel on cubes for crisp edges
    if kind == "cube":
        bev = obj.modifiers.new("Bevel", "BEVEL")
        bev.width = min(scale) * 0.14
        bev.segments = 2

    if subsurf > 0:
        sub = obj.modifiers.new("Subsurf", "SUBSURF")
        sub.levels = subsurf
        sub.render_levels = subsurf

    if disp_strength > 0.0:
        disp = obj.modifiers.new("Displace", "DISPLACE")
        disp.texture = disp_tex
        disp.strength = disp_strength
        disp.mid_level = 0.5

    bpy.ops.object.modifier_apply(modifier=obj.modifiers[0].name) if obj.modifiers else None
    while obj.modifiers:
        bpy.ops.object.modifier_apply(modifier=obj.modifiers[0].name)

    if mat is not None:
        obj.data.materials.clear()
        obj.data.materials.append(mat)
    return obj

parts = []
if archetype == "humanoid":
    # Symmetric A-pose humanoid mannequin facing -Y in Blender (+Z in glTF)
    # Proportions normalized to ~1.8m tall (canonicalize.py will scale exactly to target_height)
    # Torso & pelvis
    parts.append(add_part("cube", "Pelvis", (0.0, 0.0, 0.90), (0.145, 0.095, 0.105), subsurf=2, disp_strength=0.006, mat=mat_trim))
    parts.append(add_part("cube", "Abdomen", (0.0, 0.0, 1.09), (0.135, 0.09, 0.12), subsurf=2, disp_strength=0.006, mat=mat_body))
    parts.append(add_part("cube", "Chest", (0.0, -0.005, 1.32), (0.185, 0.115, 0.155), subsurf=2, disp_strength=0.009, mat=mat_body))
    parts.append(add_part("cube", "ChestCrest", (0.0, -0.105, 1.35), (0.085, 0.025, 0.07), subsurf=2, disp_strength=0.004, mat=mat_trim))
    # Neck & head (visor points -Y = glTF +Z front)
    parts.append(add_part("cyl", "Neck", (0.0, 0.0, 1.50), (0.055, 0.055, 0.065), subsurf=1, disp_strength=0.002, mat=mat_body, segs=18))
    parts.append(add_part("sphere", "Head", (0.0, -0.005, 1.66), (0.105, 0.115, 0.132), subsurf=1, disp_strength=0.005, mat=mat_body, segs=24, rings=16))
    parts.append(add_part("cube", "Visor", (0.0, -0.105, 1.67), (0.075, 0.022, 0.028), subsurf=1, disp_strength=0.002, mat=mat_trim))
    parts.append(add_part("cube", "HelmRidge", (0.0, 0.01, 1.79), (0.022, 0.10, 0.032), subsurf=1, disp_strength=0.002, mat=mat_trim))

    # Left & Right arms (A-pose ~38 degrees downward outward so arm gaps are crisp)
    for side, sx in (("L", 1.0), ("R", -1.0)):
        parts.append(add_part("sphere", f"Pauldron_{side}", (sx * 0.23, 0.0, 1.42), (0.095, 0.085, 0.08), subsurf=1, disp_strength=0.006, mat=mat_trim, segs=20, rings=12))
        parts.append(add_part("cyl", f"UpperArm_{side}", (sx * 0.34, 0.0, 1.31), (0.052, 0.052, 0.145), rot=(0.0, sx * 0.68, 0.0), subsurf=1, disp_strength=0.004, mat=mat_body, segs=18))
        parts.append(add_part("sphere", f"Elbow_{side}", (sx * 0.43, 0.0, 1.21), (0.048, 0.048, 0.048), subsurf=1, disp_strength=0.003, mat=mat_trim, segs=16, rings=10))
        parts.append(add_part("cyl", f"Forearm_{side}", (sx * 0.53, -0.01, 1.11), (0.045, 0.045, 0.135), rot=(0.0, sx * 0.72, 0.0), subsurf=1, disp_strength=0.004, mat=mat_body, segs=18))
        parts.append(add_part("sphere", f"Hand_{side}", (sx * 0.63, -0.015, 1.01), (0.046, 0.036, 0.055), subsurf=1, disp_strength=0.003, mat=mat_trim, segs=16, rings=10))

        # Legs with crisp separation
        parts.append(add_part("cyl", f"Thigh_{side}", (sx * 0.115, 0.0, 0.65), (0.078, 0.078, 0.215), rot=(0.0, sx * 0.04, 0.0), subsurf=1, disp_strength=0.005, mat=mat_body, segs=20))
        parts.append(add_part("sphere", f"Knee_{side}", (sx * 0.12, -0.018, 0.44), (0.062, 0.058, 0.058), subsurf=1, disp_strength=0.003, mat=mat_trim, segs=16, rings=10))
        parts.append(add_part("cyl", f"Shin_{side}", (sx * 0.125, 0.0, 0.24), (0.062, 0.062, 0.185), rot=(0.0, sx * 0.02, 0.0), subsurf=1, disp_strength=0.005, mat=mat_body, segs=20))
        parts.append(add_part("cube", f"Boot_{side}", (sx * 0.125, -0.055, 0.055), (0.066, 0.125, 0.055), subsurf=2, disp_strength=0.004, mat=mat_trim))
else:
    # Detailed stylized relic crate / pedestal game prop
    parts.append(add_part("cube", "CrateCore", (0.0, 0.0, 0.42), (0.36, 0.36, 0.38), subsurf=2, disp_strength=0.012, mat=mat_body))
    parts.append(add_part("cube", "BasePlinth", (0.0, 0.0, 0.06), (0.42, 0.42, 0.06), subsurf=2, disp_strength=0.006, mat=mat_trim))
    parts.append(add_part("cube", "LidCap", (0.0, 0.0, 0.80), (0.40, 0.40, 0.06), subsurf=2, disp_strength=0.008, mat=mat_trim))
    parts.append(add_part("sphere", "RelicOrb", (0.0, 0.0, 0.96), (0.14, 0.14, 0.14), subsurf=2, disp_strength=0.010, mat=mat_trim, segs=24, rings=16))
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            parts.append(add_part("cube", f"Corner_{sx}_{sy}", (sx * 0.34, sy * 0.34, 0.42), (0.065, 0.065, 0.38), subsurf=2, disp_strength=0.005, mat=mat_trim))
            parts.append(add_part("sphere", f"Rivet_{sx}_{sy}", (sx * 0.36, sy * 0.36, 0.81), (0.04, 0.04, 0.03), subsurf=1, disp_strength=0.002, mat=mat_body, segs=16, rings=10))
    for sx in (-1.0, 1.0):
        parts.append(add_part("cube", f"SideBandX_{sx}", (sx * 0.37, 0.0, 0.42), (0.028, 0.24, 0.24), subsurf=2, disp_strength=0.007, mat=mat_trim))
        parts.append(add_part("cube", f"SideBandY_{sx}", (0.0, sx * 0.37, 0.42), (0.24, 0.028, 0.24), subsurf=2, disp_strength=0.007, mat=mat_trim))

# Join all parts into one clean mesh object with single Smart UV unwrap
bpy.ops.object.select_all(action="DESELECT")
for obj in parts:
    obj.select_set(True)
bpy.context.view_layer.objects.active = parts[0]
bpy.ops.object.join()
joined = bpy.context.active_object
joined.name = "MockHighPoly"

# Ensure UV map exists on joined mesh so glTF exports embedded PBR textures cleanly
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.01)
bpy.ops.object.mode_set(mode="OBJECT")

# Smooth shading
bpy.ops.object.shade_smooth()

# Guarantee triangle count lands comfortably in ~25k-45k range
joined.data.calc_loop_triangles()
tri_count = len(joined.data.loop_triangles)
if tri_count < 25000:
    sub = joined.modifiers.new("DetailSub", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1
    bpy.ops.object.modifier_apply(modifier=sub.name)
    joined.data.calc_loop_triangles()
    tri_count = len(joined.data.loop_triangles)

if tri_count > 45000:
    dec = joined.modifiers.new("CapTris", "DECIMATE")
    dec.ratio = 38000.0 / float(tri_count)
    bpy.ops.object.modifier_apply(modifier=dec.name)
    joined.data.calc_loop_triangles()
    tri_count = len(joined.data.loop_triangles)

bpy.ops.export_scene.gltf(
    filepath=out_glb,
    export_format="GLB",
    export_yup=True,
    export_apply=True,
    export_texcoords=True,
    export_normals=True,
    export_materials="EXPORT",
    export_image_format="AUTO",
)

meta = {
    "backend": "mock",
    "archetype": archetype,
    "triangle_count": tri_count,
    "vertex_count": len(joined.data.vertices),
    "fg_aspect_h_over_w": round(fg_aspect, 4),
    "dominant_colors": {
        "primary": [round(float(x), 4) for x in primary],
        "secondary": [round(float(x), 4) for x in secondary],
        "trim": [round(float(x), 4) for x in trim],
    },
    "seed": seed,
}
with open(meta_json, "w", encoding="utf-8") as fh:
    json.dump(meta, fh, indent=2)
"""


def run(
    input_png: Path,
    out_dir: Path,
    height: float = 1.0,
    seed: int = 42,
    archetype: str = "auto",
    substage: str = "all",
) -> dict[str, Any]:
    """Generate a high-poly (~25k–40k tri) PBR mock GLB using headless Blender."""
    blender = find_blender()
    if not blender:
        raise RuntimeError(
            "Blender binary not found for mock backend. "
            "Install Blender at /opt/homebrew/bin/blender or set THREEDIZER_BLENDER."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    target_glb = out_dir / ("shape_raw.glb" if substage == "shape" else "high_raw.glb")

    with tempfile.TemporaryDirectory(prefix="3dizer_mock_") as tmp:
        meta_path = Path(tmp) / "mock_meta.json"
        cmd = [
            blender,
            "--background",
            "--python-expr",
            _BLENDER_MOCK_SCRIPT,
            "--",
            str(input_png),
            str(target_glb),
            str(height),
            str(seed),
            archetype,
            str(meta_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not target_glb.is_file() or not meta_path.is_file():
            raise RuntimeError(
                f"Blender procedural mock failed (rc={proc.returncode}):\n"
                f"STDOUT: {proc.stdout[-1200:]}\nSTDERR: {proc.stderr[-1500:]}"
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    if substage == "shape":
        meta["shape_raw_glb"] = str(target_glb)
    else:
        meta["high_raw_glb"] = str(target_glb)
    meta["substage"] = substage
    return meta
