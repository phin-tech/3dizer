"""Headless Blender 5.x post-processor for external rigged .glb/.fbx files (UniRig, Mixamo, etc.).

Performs:
  1. Remap recognizable bipedal bone names to Godot 4 SkeletonProfileHumanoid names.
  2. Guarantee a single root bone ('Root' created if multiple roots or missing for humanoid).
  3. Clean weights (<0.005), strictly clamp <=4 influences/vertex, normalize sums to 1.0.
  4. Optionally append the 48-frame seamless 'rig_test-loop' sanity animation.
  5. Export clean Godot-ready .glb and rig_meta.json.

Usage:
    blender --background --python scripts/blender/b_postprocess_rig.py -- \
        --input raw_rigged.glb --output rigged.glb \
        --rig-spec assets/rigs/godot_humanoid.json --meta-out rig_meta.json \
        [--rig-type humanoid|quadruped|auto] [--test-anim] [--remap-humanoid]
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import bpy
import numpy as np
from mathutils import Euler, Vector


def _parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []

    parser = argparse.ArgumentParser(description="Post-process external rigged mesh")
    parser.add_argument("--input", required=True, help="Input rigged .glb/.gltf/.fbx")
    parser.add_argument("--output", required=True, help="Output rigged .glb")
    parser.add_argument("--rig-spec", required=True, help="Path to godot_humanoid.json")
    parser.add_argument("--meta-out", required=True, help="Output rig_meta.json")
    parser.add_argument("--rig-type", choices=["humanoid", "quadruped", "auto"], default="auto")
    parser.add_argument("--remap-humanoid", action="store_true", help="Force humanoid alias remapping")
    parser.add_argument("--test-anim", action="store_true", help="Append rig_test-loop animation")
    return parser.parse_args(argv)


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _import_asset(filepath: str) -> None:
    ext = Path(filepath).suffix.lower()
    if ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=filepath)
    elif ext in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(filepath=filepath)
    else:
        raise ValueError(f"Unsupported input format: {ext}")


def _build_alias_lookup(spec: dict[str, Any]) -> tuple[dict[str, str], dict[str, str]]:
    aliases = spec.get("bone_aliases", {})
    exact = dict(aliases)
    lower = {k.lower(): v for k, v in aliases.items()}
    for cname in spec.get("core_bone_names", []):
        exact.setdefault(cname, cname)
        lower.setdefault(cname.lower(), cname)
    return exact, lower


def _resolve_alias(name: str, exact: dict[str, str], lower: dict[str, str]) -> str | None:
    if name in exact:
        return exact[name]
    low = name.lower()
    if low in lower:
        return lower[low]

    # Strip common rig namespaces (e.g. mixamorig1:, Character1_, Armature|).
    stripped = re.sub(r"^(mixamorig\d*:|character\d*_+|armature\|)", "", name, flags=re.IGNORECASE)
    if stripped != name:
        if stripped in exact:
            return exact[stripped]
        if stripped.lower() in lower:
            return lower[stripped.lower()]
    return None


def _remap_bone_names(
    arm_obj: bpy.types.Object,
    spec: dict[str, Any],
) -> dict[str, str]:
    """Rename bones in-place; Blender automatically updates linked vertex group names."""
    exact, lower = _build_alias_lookup(spec)
    existing = {b.name for b in arm_obj.data.bones}
    renames: dict[str, str] = {}
    used_targets = set(existing)

    # First pass: determine non-colliding renames.
    for bone in list(arm_obj.data.bones):
        target = _resolve_alias(bone.name, exact, lower)
        if not target or target == bone.name:
            continue
        if target in used_targets:
            continue
        renames[bone.name] = target
        used_targets.discard(bone.name)
        used_targets.add(target)

    # Apply renames via edit mode for deterministic bone+vgroup updates.
    if renames:
        bpy.ops.object.select_all(action="DESELECT")
        arm_obj.select_set(True)
        bpy.context.view_layer.objects.active = arm_obj
        for old_name, new_name in renames.items():
            bone = arm_obj.data.bones.get(old_name)
            if bone is not None:
                bone.name = new_name

    return renames


def _ensure_single_root(arm_obj: bpy.types.Object, require_named_root: bool) -> bool:
    """Guarantee exactly one root bone; add 'Root' at (0,0,0) if needed."""
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    edit_bones = arm_obj.data.edit_bones
    roots = [eb for eb in edit_bones if eb.parent is None]
    created_root = False

    needs_root = len(roots) > 1 or (require_named_root and len(roots) == 1 and roots[0].name != "Root")
    if needs_root:
        if "Root" in edit_bones:
            root_eb = edit_bones["Root"]
        else:
            root_eb = edit_bones.new("Root")
            root_eb.head = Vector((0.0, 0.0, 0.0))
            root_eb.tail = Vector((0.0, 0.0, 0.1))
            root_eb.use_deform = True
            root_eb.use_connect = False
            created_root = True
        for eb in roots:
            if eb.name != "Root":
                eb.parent = root_eb
                eb.use_connect = False

    bpy.ops.object.mode_set(mode="OBJECT")
    return created_root


def _seg_dist_sq(p: Vector, a: Vector, b: Vector) -> float:
    ab = b - a
    denom = ab.length_squared
    if denom < 1e-12:
        return (p - a).length_squared
    t = max(0.0, min(1.0, (p - a).dot(ab) / denom))
    return (p - (a + ab * t)).length_squared


def _clamp_and_normalize_mesh(mesh_obj: bpy.types.Object, arm_obj: bpy.types.Object) -> dict[str, Any]:
    bpy.ops.object.select_all(action="DESELECT")
    mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = mesh_obj

    if len(mesh_obj.vertex_groups) > 0:
        bpy.ops.object.vertex_group_clean(group_select_mode="ALL", limit=0.005)
        bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=4)
        bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)

    deform_bones = [b for b in arm_obj.data.bones if b.use_deform and b.name != "Root"]
    if not deform_bones:
        deform_bones = list(arm_obj.data.bones)
    deform_names = {b.name for b in arm_obj.data.bones if b.use_deform}
    deform_indices = {vg.index for vg in mesh_obj.vertex_groups if vg.name in deform_names}
    vg_by_idx = {vg.index: vg for vg in mesh_obj.vertex_groups}

    arm_mat = arm_obj.matrix_world
    mesh_mat = mesh_obj.matrix_world

    max_inf = 0
    unweighted = 0
    max_sum_err = 0.0
    for v in mesh_obj.data.vertices:
        entries = [(g.group, float(g.weight)) for g in v.groups if g.group in deform_indices and g.weight > 1e-6]
        if not entries:
            wp = mesh_mat @ v.co
            best = min(deform_bones, key=lambda b: _seg_dist_sq(wp, arm_mat @ b.head_local, arm_mat @ b.tail_local))
            vg = mesh_obj.vertex_groups.get(best.name) or mesh_obj.vertex_groups.new(name=best.name)
            vg.add([v.index], 1.0, "REPLACE")
            deform_indices.add(vg.index)
            vg_by_idx[vg.index] = vg
            entries = [(vg.index, 1.0)]
        elif len(entries) > 4:
            entries.sort(key=lambda item: item[1], reverse=True)
            keep = entries[:4]
            total = sum(w for _, w in keep)
            for gi, _ in entries[4:]:
                vg_by_idx[gi].remove([v.index])
            for gi, w in keep:
                vg_by_idx[gi].add([v.index], w / total, "REPLACE")
            entries = [(gi, w / total) for gi, w in keep]

        total = sum(w for _, w in entries)
        if total < 1e-4:
            unweighted += 1
        max_inf = max(max_inf, len(entries))
        max_sum_err = max(max_sum_err, abs(total - 1.0))

    return {
        "mesh": mesh_obj.name,
        "vertex_count": len(mesh_obj.data.vertices),
        "unweighted_vertices": unweighted,
        "max_influences": max_inf,
        "max_weight_sum_error": round(max_sum_err, 6),
    }


def _create_test_animation(arm_obj: bpy.types.Object) -> str:
    """Create 48-frame seamless looping rig_test-loop action (Blender 5.x safe)."""
    scene = bpy.context.scene
    scene.render.fps = 24
    scene.frame_start = 1
    scene.frame_end = 48

    arm_obj.animation_data_create()
    act = bpy.data.actions.new(name="rig_test-loop")
    act.use_fake_user = True
    arm_obj.animation_data.action = act

    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="POSE")

    pbones = arm_obj.pose.bones
    for pb in pbones:
        pb.rotation_mode = "QUATERNION"

    def _key(name: str, deg: tuple[float, float, float], frame: int) -> None:
        pb = pbones.get(name)
        if pb is None:
            return
        pb.rotation_quaternion = Euler(tuple(math.radians(a) for a in deg), "XYZ").to_quaternion()
        pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)

    if "LeftUpperArm" in pbones or "Spine" in pbones:
        for bname in ("Spine", "Chest", "Head", "LeftUpperArm", "RightUpperArm", "LeftUpperLeg", "RightUpperLeg"):
            _key(bname, (0, 0, 0), 1)
            _key(bname, (0, 0, 0), 24)
            _key(bname, (0, 0, 0), 48)
        _key("LeftUpperArm", (0, 0, 25), 12)
        _key("RightUpperArm", (0, 0, -25), 12)
        _key("Head", (12, 0, 0), 12)
        _key("Spine", (0, 14, 0), 36)
        _key("Head", (0, -18, 0), 36)
    else:
        # Generic non-humanoid fallback: rock first few non-root bones.
        candidates = [b.name for b in arm_obj.data.bones if b.parent is not None][:4]
        for i, bname in enumerate(candidates):
            sign = 1.0 if i % 2 == 0 else -1.0
            _key(bname, (0, 0, 0), 1)
            _key(bname, (12 * sign, 0, 0), 12)
            _key(bname, (0, 0, 0), 24)
            _key(bname, (-12 * sign, 0, 0), 36)
            _key(bname, (0, 0, 0), 48)

    bpy.ops.object.mode_set(mode="OBJECT")
    return act.name


def _export_glb(output_path: str, with_anim: bool) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = {
        "filepath": output_path,
        "export_format": "GLB",
        "export_yup": True,
        "export_apply": False,
        "export_skins": True,
        "export_all_influences": False,
        "export_influence_nb": 4,
        "export_def_bones": True,
        "export_leaf_bone": False,
        "export_materials": "EXPORT",
        "export_animations": with_anim,
    }
    if with_anim:
        kwargs["export_animation_mode"] = "ACTIONS"
        kwargs["export_merge_animation"] = "ACTION"
        kwargs["export_anim_slide_to_zero"] = True
        kwargs["export_rest_position_armature"] = True
        kwargs["export_optimize_animation_size"] = False
    bpy.ops.export_scene.gltf(**kwargs)


def main() -> None:
    args = _parse_args()
    spec = json.loads(Path(args.rig_spec).read_text(encoding="utf-8"))

    _clear_scene()
    _import_asset(args.input)

    armatures = [obj for obj in bpy.context.scene.objects if obj.type == "ARMATURE"]
    custom_shapes = {
        pb.custom_shape
        for arm in armatures
        if arm.pose
        for pb in arm.pose.bones
        if pb.custom_shape is not None
    }
    meshes = [
        obj
        for obj in bpy.context.scene.objects
        if obj.type == "MESH"
        and len(obj.data.vertices) > 0
        and obj not in custom_shapes
        and not any(col.name == "glTF_not_exported" for col in obj.users_collection)
    ]
    if not armatures:
        raise RuntimeError(f"No armature found in {args.input}")
    if not meshes:
        raise RuntimeError(f"No mesh found in {args.input}")

    arm_obj = armatures[0]

    # Mark all existing bones as deform so export_def_bones preserves skin joints.
    for b in arm_obj.data.bones:
        b.use_deform = True

    renames: dict[str, str] = {}
    if args.remap_humanoid or args.rig_type in {"humanoid", "auto"}:
        renames = _remap_bone_names(arm_obj, spec)

    core_names = spec.get("core_bone_names", [])
    bone_names_after_remap = {b.name for b in arm_obj.data.bones}
    matched_core = [n for n in core_names if n in bone_names_after_remap]
    is_humanoid_like = args.remap_humanoid or args.rig_type == "humanoid" or len(matched_core) >= 8

    created_root = _ensure_single_root(arm_obj, require_named_root=is_humanoid_like)

    per_mesh_stats = [_clamp_and_normalize_mesh(m, arm_obj) for m in meshes]

    anim_names: list[str] = []
    if args.test_anim:
        anim_names.append(_create_test_animation(arm_obj))

    _export_glb(args.output, with_anim=bool(anim_names))

    bone_names = [b.name for b in arm_obj.data.bones]
    roots = [b.name for b in arm_obj.data.bones if b.parent is None]
    matched_core = [n for n in core_names if n in bone_names]
    coverage = (len(matched_core) / len(core_names)) if core_names else 0.0

    meta = {
        "rigger": "postprocess",
        "rig_type": args.rig_type,
        "bone_count": len(bone_names),
        "bones": bone_names,
        "root_bones": roots,
        "created_root": created_root,
        "renamed_bones": renames,
        "core_bone_coverage": round(coverage, 4),
        "animations": anim_names,
        "vertex_count": sum(s["vertex_count"] for s in per_mesh_stats),
        "unweighted_vertices": sum(s["unweighted_vertices"] for s in per_mesh_stats),
        "max_influences": max((s["max_influences"] for s in per_mesh_stats), default=0),
        "max_weight_sum_error": max((s["max_weight_sum_error"] for s in per_mesh_stats), default=0.0),
        "meshes": per_mesh_stats,
    }
    Path(args.meta_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.meta_out).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[b_postprocess_rig] Processed {args.output}: {len(bone_names)} bones, "
          f"renamed={len(renames)}, roots={roots}, max_inf={meta['max_influences']}, "
          f"unweighted={meta['unweighted_vertices']}, anims={anim_names}")


if __name__ == "__main__":
    main()
