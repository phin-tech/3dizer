"""Canonicalize a generated GLB into Godot 4 coordinates.

Godot 4 / glTF 2.0 contract:
  - +Y up, +Z front (Blender internal: +Z up, -Y front with export_yup=True)
  - Bottom-center origin at (0, 0, 0): min_y == 0.0, center_x == 0.0, center_z == 0.0
  - Scaled uniformly so total height equals target_height meters.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.backends import find_blender, read_glb_magic_info

_BLENDER_CANONICALIZE_SCRIPT = r"""
import json
import sys
import bpy
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:]
in_glb, out_glb, target_h_str, stats_json = argv[0], argv[1], argv[2], argv[3]
target_h = float(target_h_str)

# Start from empty scene
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=in_glb)

meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
if not meshes:
    raise RuntimeError(f"No mesh objects found in {in_glb}")

bpy.context.view_layer.update()

# Gather world-space bounding box (in Blender coordinates: +Z up, -Y front)
min_v = Vector((float("inf"), float("inf"), float("inf")))
max_v = Vector((float("-inf"), float("-inf"), float("-inf")))
for obj in meshes:
    mw = obj.matrix_world
    for v in obj.data.vertices:
        wv = mw @ v.co
        if wv.x < min_v.x: min_v.x = wv.x
        if wv.y < min_v.y: min_v.y = wv.y
        if wv.z < min_v.z: min_v.z = wv.z
        if wv.x > max_v.x: max_v.x = wv.x
        if wv.y > max_v.y: max_v.y = wv.y
        if wv.z > max_v.z: max_v.z = wv.z

raw_height = max_v.z - min_v.z
if raw_height <= 1e-6:
    raise RuntimeError(f"Mesh height is near zero ({raw_height}) in {in_glb}")

scale_factor = target_h / raw_height
cx = (min_v.x + max_v.x) * 0.5
cy = (min_v.y + max_v.y) * 0.5
min_z = min_v.z

# Create transform matrix that scales around origin, then centers X/Y and floors min_Z=0
offset = Vector((-cx * scale_factor, -cy * scale_factor, -min_z * scale_factor))
xform = Matrix.Translation(offset) @ Matrix.Scale(scale_factor, 4)

# Make mesh datablocks single-user and bake full world transform directly into vertices
seen_data = set()
for obj in meshes:
    if obj.data.name in seen_data or obj.data.users > 1:
        obj.data = obj.data.copy()
    seen_data.add(obj.data.name)

# Compute final world matrices before unparenting
new_world = {obj: xform @ obj.matrix_world for obj in meshes}
for obj in meshes:
    obj.parent = None
    obj.matrix_world = Matrix.Identity(4)
    obj.data.transform(new_world[obj])
    obj.data.update()

# Remove non-mesh helper empties created during import
for obj in list(bpy.context.scene.objects):
    if obj.type != "MESH":
        bpy.data.objects.remove(obj, do_unlink=True)

bpy.context.view_layer.update()

# Recompute exact final bounds in Blender space and convert to glTF (+Y up, +Z = -Blender Y)
fmin = Vector((float("inf"), float("inf"), float("inf")))
fmax = Vector((float("-inf"), float("-inf"), float("-inf")))
total_verts = 0
total_tris = 0
mat_names = set()
for obj in meshes:
    total_verts += len(obj.data.vertices)
    obj.data.calc_loop_triangles()
    total_tris += len(obj.data.loop_triangles)
    for slot in obj.material_slots:
        if slot.material:
            mat_names.add(slot.material.name)
    mw = obj.matrix_world
    for v in obj.data.vertices:
        wv = mw @ v.co
        if wv.x < fmin.x: fmin.x = wv.x
        if wv.y < fmin.y: fmin.y = wv.y
        if wv.z < fmin.z: fmin.z = wv.z
        if wv.x > fmax.x: fmax.x = wv.x
        if wv.y > fmax.y: fmax.y = wv.y
        if wv.z > fmax.z: fmax.z = wv.z

bpy.ops.export_scene.gltf(
    filepath=out_glb,
    export_format="GLB",
    export_yup=True,
    export_apply=True,
    export_texcoords=True,
    export_normals=True,
    export_materials="EXPORT",
)

# glTF mapping: X = Blender X, Y = Blender Z, Z = -Blender Y
gltf_min = [round(fmin.x, 6), round(fmin.z, 6), round(-fmax.y, 6)]
gltf_max = [round(fmax.x, 6), round(fmax.z, 6), round(-fmin.y, 6)]
stats = {
    "target_height": target_h,
    "raw_height": round(raw_height, 6),
    "scale_factor": round(scale_factor, 6),
    "mesh_count": len(meshes),
    "vertex_count": total_verts,
    "triangle_count": total_tris,
    "material_count": len(mat_names),
    "materials": sorted(mat_names),
    "gltf_bounds": {
        "min": gltf_min,
        "max": gltf_max,
        "center": [
            round((gltf_min[0] + gltf_max[0]) * 0.5, 6),
            round((gltf_min[1] + gltf_max[1]) * 0.5, 6),
            round((gltf_min[2] + gltf_max[2]) * 0.5, 6),
        ],
        "size": [
            round(gltf_max[0] - gltf_min[0], 6),
            round(gltf_max[1] - gltf_min[1], 6),
            round(gltf_max[2] - gltf_min[2], 6),
        ],
    },
}
with open(stats_json, "w", encoding="utf-8") as fh:
    json.dump(stats, fh, indent=2)
"""

_BLENDER_INSPECT_SCRIPT = r"""
import json
import sys
import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
in_glb, stats_json = argv[0], argv[1]

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=in_glb)

meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
if not meshes:
    raise RuntimeError(f"No mesh objects found in {in_glb}")

bpy.context.view_layer.update()

fmin = Vector((float("inf"), float("inf"), float("inf")))
fmax = Vector((float("-inf"), float("-inf"), float("-inf")))
total_verts = 0
total_tris = 0
for obj in meshes:
    total_verts += len(obj.data.vertices)
    obj.data.calc_loop_triangles()
    total_tris += len(obj.data.loop_triangles)
    mw = obj.matrix_world
    for v in obj.data.vertices:
        wv = mw @ v.co
        if wv.x < fmin.x: fmin.x = wv.x
        if wv.y < fmin.y: fmin.y = wv.y
        if wv.z < fmin.z: fmin.z = wv.z
        if wv.x > fmax.x: fmax.x = wv.x
        if wv.y > fmax.y: fmax.y = wv.y
        if wv.z > fmax.z: fmax.z = wv.z

# Blender -> glTF (+Y up, +Z forward)
gltf_min = [fmin.x, fmin.z, -fmax.y]
gltf_max = [fmax.x, fmax.z, -fmin.y]
stats = {
    "mesh_count": len(meshes),
    "vertex_count": total_verts,
    "triangle_count": total_tris,
    "gltf_min": [round(v, 6) for v in gltf_min],
    "gltf_max": [round(v, 6) for v in gltf_max],
    "gltf_center": [round((gltf_min[i] + gltf_max[i]) * 0.5, 6) for i in range(3)],
    "gltf_size": [round(gltf_max[i] - gltf_min[i], 6) for i in range(3)],
}
with open(stats_json, "w", encoding="utf-8") as fh:
    json.dump(stats, fh, indent=2)
"""


def inspect_glb_bounds(glb_path: Path) -> dict[str, Any]:
    """Import a GLB via headless Blender and return exact glTF-space bounds."""
    blender = find_blender()
    if not blender:
        raise RuntimeError("Blender binary not found for GLB inspection.")
    import tempfile

    with tempfile.TemporaryDirectory(prefix="3dizer_inspect_") as tmp:
        stats_path = Path(tmp) / "stats.json"
        cmd = [
            blender,
            "--background",
            "--python-expr",
            _BLENDER_INSPECT_SCRIPT,
            "--",
            str(glb_path),
            str(stats_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not stats_path.is_file():
            raise RuntimeError(
                f"Blender GLB inspection failed (rc={proc.returncode}):\n"
                f"{proc.stderr[-1500:]}"
            )
        return json.loads(stats_path.read_text(encoding="utf-8"))


def canonicalize_glb(
    input_glb: Path,
    output_glb: Path,
    target_height: float = 1.0,
    meta_path: Path | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Canonicalize input_glb -> output_glb centered at X=0, Z=0, min_y=0, height=target_height."""
    if not input_glb.is_file():
        raise FileNotFoundError(f"Input GLB not found: {input_glb}")

    output_glb.parent.mkdir(parents=True, exist_ok=True)
    blender = find_blender()
    if not blender:
        raise RuntimeError(
            "Blender binary not found for canonicalization. "
            "Install Blender at /opt/homebrew/bin/blender or set THREEDIZER_BLENDER."
        )

    import tempfile

    with tempfile.TemporaryDirectory(prefix="3dizer_canon_") as tmp:
        stats_path = Path(tmp) / "stats.json"
        cmd = [
            blender,
            "--background",
            "--python-expr",
            _BLENDER_CANONICALIZE_SCRIPT,
            "--",
            str(input_glb),
            str(output_glb),
            str(target_height),
            str(stats_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not output_glb.is_file() or not stats_path.is_file():
            raise RuntimeError(
                f"Blender canonicalization failed (rc={proc.returncode}):\n"
                f"STDOUT: {proc.stdout[-1000:]}\nSTDERR: {proc.stderr[-1500:]}"
            )
        stats = json.loads(stats_path.read_text(encoding="utf-8"))

    glb_info = read_glb_magic_info(output_glb)
    result: dict[str, Any] = {
        "input_glb": str(input_glb),
        "output_glb": str(output_glb),
        "glb_header": glb_info,
        "canonicalization": stats,
    }
    if extra_meta:
        result.update(extra_meta)

    if meta_path is not None:
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Canonicalize a GLB to Godot 4 (+Y up, +Z front, floor-centered)."
    )
    parser.add_argument("--input", required=True, help="Input GLB path.")
    parser.add_argument("--output", required=True, help="Output canonicalized GLB path.")
    parser.add_argument(
        "--height",
        type=float,
        default=1.0,
        help="Target height in meters (default: 1.0).",
    )
    parser.add_argument(
        "--meta",
        default=None,
        help="Optional output path for gen_meta.json.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    meta_path = Path(args.meta).expanduser().resolve() if args.meta else None
    result = canonicalize_glb(
        input_glb=Path(args.input).expanduser().resolve(),
        output_glb=Path(args.output).expanduser().resolve(),
        target_height=args.height,
        meta_path=meta_path,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
