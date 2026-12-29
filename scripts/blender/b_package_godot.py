"""Headless Blender 5.3+ worker for Stage 5: Godot 4 collision suffixes, export, and linter."""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector

# Verbatim Godot 4 SkeletonProfileHumanoid bone names.
GODOT_HUMANOID_BONES = frozenset(
    {
        "Root",
        "Hips",
        "Spine",
        "Chest",
        "UpperChest",
        "Neck",
        "Head",
        "LeftEye",
        "RightEye",
        "Jaw",
        "LeftShoulder",
        "LeftUpperArm",
        "LeftLowerArm",
        "LeftHand",
        "RightShoulder",
        "RightUpperArm",
        "RightLowerArm",
        "RightHand",
        "LeftUpperLeg",
        "LeftLowerLeg",
        "LeftFoot",
        "LeftToes",
        "RightUpperLeg",
        "RightLowerLeg",
        "RightFoot",
        "RightToes",
        "LeftThumbMetacarpal",
        "LeftThumbProximal",
        "LeftThumbDistal",
        "LeftIndexProximal",
        "LeftIndexIntermediate",
        "LeftIndexDistal",
        "LeftMiddleProximal",
        "LeftMiddleIntermediate",
        "LeftMiddleDistal",
        "LeftRingProximal",
        "LeftRingIntermediate",
        "LeftRingDistal",
        "LeftLittleProximal",
        "LeftLittleIntermediate",
        "LeftLittleDistal",
        "RightThumbMetacarpal",
        "RightThumbProximal",
        "RightThumbDistal",
        "RightIndexProximal",
        "RightIndexIntermediate",
        "RightIndexDistal",
        "RightMiddleProximal",
        "RightMiddleIntermediate",
        "RightMiddleDistal",
        "RightRingProximal",
        "RightRingIntermediate",
        "RightRingDistal",
        "RightLittleProximal",
        "RightLittleIntermediate",
        "RightLittleDistal",
    }
)


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Blender Godot 4 packager and linter")
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--asset-name", required=True)
    parser.add_argument("--collision", choices=("none", "convex", "trimesh"), default="none")
    parser.add_argument("--rig-mode", choices=("none", "humanoid", "quadruped", "auto"), default="none")
    parser.add_argument("--target-faces", type=int, default=5000)
    return parser.parse_args(argv)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def ensure_object_mode() -> None:
    obj = bpy.context.view_layer.objects.active
    if obj is not None and obj.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")


def select_only(objs: list[bpy.types.Object], active: bpy.types.Object | None = None) -> None:
    ensure_object_mode()
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objs:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = active if active is not None else (objs[0] if objs else None)


def is_collision_name(name: str) -> bool:
    return name.endswith("-convcolonly") or name.endswith("-colonly")


def is_gltf_helper_mesh(obj: bpy.types.Object) -> bool:
    if any(col.name == "glTF_not_exported" for col in obj.users_collection):
        return True
    for arm in bpy.data.objects:
        if arm.type == "ARMATURE" and arm.pose:
            for pb in arm.pose.bones:
                if pb.custom_shape == obj:
                    return True
    return False


def mesh_tri_count(mesh: bpy.types.Mesh) -> int:
    return sum(max(0, len(p.vertices) - 2) for p in mesh.polygons)


def _strip_mesh_attributes(obj: bpy.types.Object) -> None:
    for mod in list(obj.modifiers):
        obj.modifiers.remove(mod)
    obj.vertex_groups.clear()
    mesh = obj.data
    mesh.materials.clear()
    while mesh.uv_layers:
        mesh.uv_layers.remove(mesh.uv_layers[0])
    color_attrs = getattr(mesh, "color_attributes", None)
    if color_attrs is not None:
        while len(color_attrs) > 0:
            color_attrs.remove(color_attrs[0])


def generate_collision_mesh(
    visual_meshes: list[bpy.types.Object],
    asset_name: str,
    collision_mode: str,
) -> bpy.types.Object | None:
    if collision_mode == "none":
        return None

    copies: list[bpy.types.Object] = []
    scene_col = bpy.context.scene.collection
    for src in visual_meshes:
        dup = src.copy()
        dup.data = src.data.copy()
        scene_col.objects.link(dup)
        if dup.parent is not None:
            select_only([dup])
            bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
        _strip_mesh_attributes(dup)
        copies.append(dup)

    if len(copies) > 1:
        select_only(copies, active=copies[0])
        bpy.ops.object.join()
    col_obj = copies[0]

    select_only([col_obj], active=col_obj)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)

    if collision_mode == "convex":
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.convex_hull(delete_unused=True)
        bpy.ops.object.mode_set(mode="OBJECT")

        cur_faces = len(col_obj.data.polygons)
        if cur_faces > 64:
            # First dissolve near-coplanar faces, then collapse decimate if still > 64.
            planar = col_obj.modifiers.new(name="HullPlanar", type="DECIMATE")
            planar.decimate_type = "DISSOLVE"
            planar.angle_limit = 0.174533  # ~10 deg
            select_only([col_obj])
            bpy.ops.object.modifier_apply(modifier=planar.name)

        cur_faces = len(col_obj.data.polygons)
        if cur_faces > 64:
            dec = col_obj.modifiers.new(name="HullCollapse", type="DECIMATE")
            dec.decimate_type = "COLLAPSE"
            dec.ratio = max(0.05, 60.0 / float(cur_faces))
            select_only([col_obj])
            bpy.ops.object.modifier_apply(modifier=dec.name)

        # Ensure final proxy stays strictly convex after decimation.
        if len(col_obj.data.polygons) > 64:
            bm = bmesh.new()
            bm.from_mesh(col_obj.data)
            bmesh.ops.dissolve_limit(bm, angle_limit=0.35, verts=bm.verts, edges=bm.edges)
            bm.to_mesh(col_obj.data)
            bm.free()
        else:
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.mesh.convex_hull(delete_unused=True)
            bpy.ops.object.mode_set(mode="OBJECT")

        col_name = f"{asset_name}-convcolonly"
    else:
        total_faces = max(1, sum(len(m.data.polygons) for m in visual_meshes))
        target_tris = min(500, max(16, int(total_faces * 0.15)))
        cur_tris = max(1, mesh_tri_count(col_obj.data))
        if cur_tris > target_tris:
            dec = col_obj.modifiers.new(name="TrimeshDecimate", type="DECIMATE")
            dec.decimate_type = "COLLAPSE"
            dec.ratio = max(0.01, float(target_tris) / float(cur_tris))
            dec.use_collapse_triangulate = True
            select_only([col_obj])
            bpy.ops.object.modifier_apply(modifier=dec.name)
        col_name = f"{asset_name}-colonly"

    col_obj.name = col_name
    col_obj.data.name = col_name
    return col_obj


def parse_glb_json(glb_path: Path) -> dict:
    raw = glb_path.read_bytes()
    if len(raw) < 20:
        raise ValueError(f"GLB file too small: {glb_path}")
    magic, _version, _length = struct.unpack_from("<III", raw, 0)
    if magic != 0x46546C67:
        raise ValueError(f"Invalid GLB magic in {glb_path}")
    chunk_len, chunk_type = struct.unpack_from("<II", raw, 12)
    if chunk_type != 0x4E4F534A:
        raise ValueError(f"First GLB chunk is not JSON in {glb_path}")
    return json.loads(raw[20 : 20 + chunk_len].decode("utf-8"))


def compute_lint_report(
    visual_meshes: list[bpy.types.Object],
    armatures: list[bpy.types.Object],
    collision_obj: bpy.types.Object | None,
    target_faces: int,
    asset_name: str,
    collision_mode: str,
) -> dict:
    warnings: list[str] = []
    errors: list[str] = []

    total_tris = 0
    total_faces = 0
    quad_faces = 0
    total_verts = 0
    non_manifold_edges = 0
    degenerate_faces = 0
    material_names: set[str] = set()

    all_corners: list[Vector] = []

    for obj in visual_meshes:
        mesh = obj.data
        total_tris += mesh_tri_count(mesh)
        total_faces += len(mesh.polygons)
        quad_faces += sum(1 for p in mesh.polygons if len(p.vertices) == 4)
        total_verts += len(mesh.vertices)
        for slot in obj.material_slots:
            if slot.material is not None:
                material_names.add(slot.material.name)

        bm = bmesh.new()
        bm.from_mesh(mesh)
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        degenerate_faces += sum(1 for f in bm.faces if f.calc_area() < 1e-10)
        # Weld split UV/normal seam vertices on this temp bmesh so only true geometric
        # non-manifold edges (holes, T-junctions) are counted after glTF round-trip.
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-5)
        bm.edges.ensure_lookup_table()
        non_manifold_edges += sum(1 for e in bm.edges if not e.is_manifold)
        bm.free()

        for c in obj.bound_box:
            all_corners.append(obj.matrix_world @ Vector(c))

    if not all_corners:
        errors.append("No visual mesh vertices found.")
        dims = {"width_x": 0.0, "height_y": 0.0, "depth_z": 0.0}
        floor_offset_y = 0.0
    else:
        min_x = min(c.x for c in all_corners)
        max_x = max(c.x for c in all_corners)
        min_y = min(c.y for c in all_corners)
        max_y = max(c.y for c in all_corners)
        min_z = min(c.z for c in all_corners)
        max_z = max(c.z for c in all_corners)
        # Blender +Z up -> glTF +Y up; Blender -Y front -> glTF +Z front.
        dims = {
            "width_x": round(float(max_x - min_x), 4),
            "height_y": round(float(max_z - min_z), 4),
            "depth_z": round(float(max_y - min_y), 4),
        }
        floor_offset_y = round(float(min_z), 5)

    if abs(floor_offset_y) >= 0.01:
        warnings.append(f"Asset floor offset |min_y|={abs(floor_offset_y):.4f}m >= 0.01m.")

    material_count = len(material_names)
    if material_count == 0:
        warnings.append("No materials assigned to visual mesh.")
    elif material_count > 1:
        warnings.append(f"Multiple materials ({material_count}); prefer 1 material for 1 draw call.")

    if non_manifold_edges > 0:
        warnings.append(f"Mesh has {non_manifold_edges} non-manifold edge(s).")
    if degenerate_faces > 0:
        warnings.append(f"Mesh has {degenerate_faces} degenerate face(s).")

    quad_ratio = round(quad_faces / float(total_faces), 4) if total_faces > 0 else 0.0

    report: dict = {
        "asset_name": asset_name,
        "collision_mode": collision_mode,
        "collision_node": collision_obj.name if collision_obj is not None else None,
        "triangles": total_tris,
        "faces": total_faces,
        "quad_ratio": quad_ratio,
        "vertices": total_verts,
        "target_faces": target_faces,
        "material_count": material_count,
        "embedded_image_count": 0,
        "dimensions_m": dims,
        "floor_offset_y": floor_offset_y,
        "non_manifold_edges": non_manifold_edges,
        "degenerate_faces": degenerate_faces,
        "has_skeleton": len(armatures) > 0,
        "warnings": warnings,
        "errors": errors,
    }

    if armatures:
        arm = armatures[0]
        if len(armatures) > 1:
            warnings.append(f"Multiple armatures ({len(armatures)}); Godot prefers a single Skeleton3D.")
        bones = arm.data.bones
        bone_names = {b.name for b in bones}
        root_bones = [b.name for b in bones if b.parent is None]
        if len(root_bones) != 1:
            warnings.append(f"Skeleton has {len(root_bones)} root bone(s) (expected 1).")

        max_influences = 0
        unweighted = 0
        unnormalized = 0
        for obj in visual_meshes:
            bone_vg_indices = {
                vg.index for vg in obj.vertex_groups if vg.name in bone_names
            }
            for v in obj.data.vertices:
                weights = [g.weight for g in v.groups if g.group in bone_vg_indices and g.weight > 1e-6]
                inf_count = len(weights)
                if inf_count > max_influences:
                    max_influences = inf_count
                if inf_count == 0:
                    unweighted += 1
                else:
                    wsum = sum(weights)
                    if abs(wsum - 1.0) > 0.01:
                        unnormalized += 1

        if max_influences > 4:
            errors.append(f"Vertex bone influences ({max_influences}) exceed GPU limit of 4.")
        if unweighted > 0:
            warnings.append(f"{unweighted} vertex/vertices have zero bone weights.")
        if unnormalized > 0:
            warnings.append(f"{unnormalized} vertex/vertices have unnormalized bone weight sums.")

        anim_names: set[str] = set()
        for act in bpy.data.actions:
            anim_names.add(act.name)
        if arm.animation_data and arm.animation_data.nla_tracks:
            for track in arm.animation_data.nla_tracks:
                for strip in track.strips:
                    anim_names.add(strip.name)
        sorted_anims = sorted(anim_names)
        loop_anims = [a for a in sorted_anims if a.endswith("-loop")]
        mapped_humanoid = len(bone_names & GODOT_HUMANOID_BONES)

        report.update(
            {
                "bone_count": len(bones),
                "root_bone_count": len(root_bones),
                "max_influences_per_vertex": max_influences,
                "unweighted_vertices": unweighted,
                "unnormalized_vertices": unnormalized,
                "animations": sorted_anims,
                "loop_animations": loop_anims,
                "godot_humanoid_mapped_bones": mapped_humanoid,
            }
        )

    report["godot_ready"] = len(errors) == 0
    return report


def main() -> int:
    args = parse_args()
    input_path = Path(args.input).resolve()
    out_dir = Path(args.out_dir).resolve()
    dest_glb = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    dest_glb.parent.mkdir(parents=True, exist_ok=True)

    clear_scene()
    bpy.ops.import_scene.gltf(filepath=str(input_path))

    all_meshes = [o for o in bpy.context.scene.objects if o.type == "MESH" and not is_gltf_helper_mesh(o)]
    visual_meshes = [o for o in all_meshes if not is_collision_name(o.name)]
    armatures = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]

    if not visual_meshes:
        raise RuntimeError(f"No visual mesh objects found in {input_path}")

    # Rename primary visual mesh cleanly to <asset_name>.
    visual_meshes.sort(key=lambda o: len(o.data.polygons), reverse=True)
    primary = visual_meshes[0]
    primary.name = args.asset_name
    primary.data.name = args.asset_name
    for idx, extra in enumerate(visual_meshes[1:], start=1):
        extra.name = f"{args.asset_name}_part_{idx}"
        extra.data.name = extra.name

    collision_obj = generate_collision_mesh(visual_meshes, args.asset_name, args.collision)

    report = compute_lint_report(
        visual_meshes=visual_meshes,
        armatures=armatures,
        collision_obj=collision_obj,
        target_faces=args.target_faces,
        asset_name=args.asset_name,
        collision_mode=args.collision,
    )

    final_glb = out_dir / "final.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(final_glb),
        export_format="GLB",
        export_yup=True,
        export_tangents=True,
        export_materials="EXPORT",
        export_image_format="AUTO",
        export_skins=True,
        export_all_influences=False,
        export_influence_nb=4,
        export_def_bones=True,
        export_leaf_bone=False,
        export_animations=True,
        export_animation_mode="ACTIONS",
        export_merge_animation="ACTION",
        export_anim_slide_to_zero=True,
        export_rest_position_armature=True,
    )

    # Supplement report with ground-truth glTF JSON metadata from final.glb.
    gltf = parse_glb_json(final_glb)
    images = gltf.get("images", [])
    mats = gltf.get("materials", [])
    nodes = gltf.get("nodes", [])
    gltf_anims = [a.get("name", "") for a in gltf.get("animations", []) if isinstance(a, dict)]
    report["embedded_image_count"] = len(images)
    report["gltf_material_count"] = len(mats)
    report["gltf_texture_count"] = len(gltf.get("textures", []))
    report["gltf_animations"] = gltf_anims
    if armatures and gltf_anims:
        report["animations"] = gltf_anims
        report["loop_animations"] = [a for a in gltf_anims if a.endswith("-loop")]
    report["gltf_collision_nodes"] = [
        n.get("name") for n in nodes if isinstance(n.get("name"), str) and is_collision_name(n["name"])
    ]

    orm_shared = False
    if mats:
        m0 = mats[0]
        mr_tex = m0.get("pbrMetallicRoughness", {}).get("metallicRoughnessTexture", {})
        occ_tex = m0.get("occlusionTexture", {})
        if mr_tex and occ_tex and mr_tex.get("index") == occ_tex.get("index"):
            orm_shared = True
    report["orm_shared"] = orm_shared

    if len(images) < 3:
        report["warnings"].append(f"Expected 3 embedded PBR images, found {len(images)}.")

    report["godot_ready"] = len(report["errors"]) == 0
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if final_glb.resolve() != dest_glb.resolve():
        shutil.copy2(final_glb, dest_glb)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
