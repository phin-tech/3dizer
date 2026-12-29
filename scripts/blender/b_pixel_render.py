"""Headless Blender 5.3+ orthographic G-buffer renderer + pixel-art sheet exporter.

Runs inside Blender's bundled Python (which includes ``numpy``) so Stage 6 needs
zero extra host Python dependencies. Invokes ``lib.pixel.{palettes,stylize,godot_export}``
directly after rendering 1-sample 0-bounce Raw ``OPEN_EXR`` G-buffer passes:
  1. Albedo    (unlit base color, RGBA)
  2. CamNormal (camera-space shading normal, +X right / +Y up / +Z out of screen)
  3. DepthMR   (R = View Z Depth, G = Metallic, B = Roughness, A = Alpha)
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import bpy
import numpy as np
from mathutils import Vector

# Ensure repo root and sibling blender scripts are importable.
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import b_pixel_anims  # noqa: E402
from lib.pixel import godot_export, palettes, stylize  # noqa: E402


VIEW_PRESETS: dict[str, tuple[float, int]] = {
    "side": (0.0, 2),
    "iso": (26.565, 8),
    "topdown": (35.0, 4),
    "tactics": (50.0, 4),
    "custom": (35.0, 4),
}

# Camera yaw (degrees) around Blender +Z up (character front = Blender -Y / glTF +Z).
# Verified via cross product: yaw=-90 puts camera at -X looking +X so screen +X is -Y (front = EAST).
DIR_YAW_DEG: dict[str, float] = {
    "s": 0.0,
    "se": -45.0,
    "e": -90.0,
    "ne": -135.0,
    "n": 180.0,
    "nw": 135.0,
    "w": 90.0,
    "sw": 45.0,
}

AUTO_INFLATE_RATIO: dict[int, float] = {
    32: 0.016,
    48: 0.013,
    64: 0.009,
    96: 0.004,
    128: 0.0,
}


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []

    p = argparse.ArgumentParser(description="Blender Stage 6 orthographic G-buffer pixel renderer")
    p.add_argument("--input", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--asset-name", default=None)
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--view", choices=tuple(VIEW_PRESETS.keys()), default="topdown")
    p.add_argument("--pitch", type=float, default=None)
    p.add_argument("--dirs", type=int, choices=(1, 2, 4, 8), default=None)
    p.add_argument("--anims", default=None)
    p.add_argument("--fps", type=float, default=10.0)
    p.add_argument("--palette", default="dead-cells-32")
    p.add_argument("--outline", choices=("selective", "black", "none"), default="selective")
    p.add_argument("--dither", choices=("none", "bayer2", "bayer4"), default="none")
    p.add_argument("--bands", type=int, default=3)
    p.add_argument("--inflate", type=float, default=-1.0)
    p.add_argument("--anim-glb", default=None)
    return p.parse_args(argv)


def _select_dirs(view: str, dirs_count: int) -> list[str]:
    if dirs_count == 1:
        return ["e"] if view == "side" else ["s"]
    if dirs_count == 2:
        return ["e", "w"]
    if dirs_count == 4:
        return ["s", "e", "n", "w"]
    return ["s", "se", "e", "ne", "n", "nw", "w", "sw"]


def _is_collision_name(name: str) -> bool:
    return name.endswith("-convcolonly") or name.endswith("-colonly")


def _is_gltf_helper_mesh(obj: bpy.types.Object) -> bool:
    if any(col.name == "glTF_not_exported" for col in obj.users_collection):
        return True
    for arm in bpy.data.objects:
        if arm.type == "ARMATURE" and arm.pose:
            for pb in arm.pose.bones:
                if pb.custom_shape == obj:
                    return True
    return False


def _configure_cycles_gbuffer(scene: bpy.types.Scene, size: int) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 1
    scene.cycles.max_bounces = 0
    scene.cycles.diffuse_bounces = 0
    scene.cycles.glossy_bounces = 0
    scene.cycles.transmission_bounces = 0
    scene.cycles.volume_bounces = 0
    scene.cycles.transparent_max_bounces = 0
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.filter_width = 0.01

    scene.render.resolution_x = size
    scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "16"

    scene.view_settings.view_transform = "Raw"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0


def _camera_basis(yaw_deg: float, pitch_deg: float) -> tuple[Vector, Vector, Vector]:
    """Return orthonormal ``(right, up, back_to_cam)`` world-space camera basis vectors."""
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    back = Vector((
        math.sin(yaw) * math.cos(pitch),
        -math.cos(yaw) * math.cos(pitch),
        math.sin(pitch),
    )).normalized()
    forward = -back
    world_up = Vector((0.0, 0.0, 1.0))
    if abs(forward.dot(world_up)) > 0.999:
        world_up = Vector((0.0, 1.0, 0.0))
    right = forward.cross(world_up).normalized()
    up = right.cross(forward).normalized()
    return right, up, back


def _position_camera(
    cam: bpy.types.Object,
    target: Vector,
    dist: float,
    yaw_deg: float,
    pitch_deg: float,
) -> None:
    _right, _up, back = _camera_basis(yaw_deg, pitch_deg)
    cam.location = target + back * dist
    direction = target - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _world_verts_evaluated(
    depsgraph: bpy.types.Depsgraph,
    visual_meshes: list[bpy.types.Object],
) -> np.ndarray:
    chunks: list[np.ndarray] = []
    for obj in visual_meshes:
        eval_obj = obj.evaluated_get(depsgraph)
        me = eval_obj.to_mesh()
        try:
            n = len(me.vertices)
            if n == 0:
                continue
            buf = np.empty(n * 3, dtype=np.float64)
            me.vertices.foreach_get("co", buf)
            pts = buf.reshape((n, 3))
            mat = np.array(eval_obj.matrix_world, dtype=np.float64)
            chunks.append(pts @ mat[:3, :3].T + mat[:3, 3])
        finally:
            eval_obj.to_mesh_clear()
    if not chunks:
        return np.zeros((1, 3), dtype=np.float64)
    return np.vstack(chunks)


def _compute_union_frustum(
    scene: bpy.types.Scene,
    arm_obj: bpy.types.Object | None,
    visual_meshes: list[bpy.types.Object],
    clips: list[dict[str, Any]],
    dir_names: list[str],
    pitch_deg: float,
    size: int,
) -> tuple[Vector, float, tuple[int, int], float]:
    """Evaluate all poses & angles and return ``(center, ortho_scale, pivot_px, max_span)``."""
    bases = [_camera_basis(DIR_YAW_DEG[d], pitch_deg) for d in dir_names]
    basis_mats = [(np.array(r, dtype=np.float64), np.array(u, dtype=np.float64)) for r, u, _b in bases]

    u_min = math.inf
    u_max = -math.inf
    v_min = math.inf
    v_max = -math.inf
    z_min = math.inf
    z_max = -math.inf
    radius_max = 0.2

    def _accumulate(pts: np.ndarray) -> None:
        nonlocal u_min, u_max, v_min, v_max, z_min, z_max, radius_max
        z_min = min(z_min, float(np.min(pts[:, 2])))
        z_max = max(z_max, float(np.max(pts[:, 2])))
        r_cur = float(np.max(np.linalg.norm(pts, axis=1)))
        radius_max = max(radius_max, r_cur)
        for r_vec, up_vec in basis_mats:
            xs = pts @ r_vec
            ys = pts @ up_vec
            u_min = min(u_min, float(np.min(xs)))
            u_max = max(u_max, float(np.max(xs)))
            v_min = min(v_min, float(np.min(ys)))
            v_max = max(v_max, float(np.max(ys)))

    if arm_obj is not None and clips:
        for clip in clips:
            act = clip["action"]
            if act is not None:
                arm_obj.animation_data_create()
                arm_obj.animation_data.action = act
            for f in range(clip["frame_start"], clip["frame_end"] + 1):
                scene.frame_set(f)
                bpy.context.view_layer.update()
                dg = bpy.context.evaluated_depsgraph_get()
                _accumulate(_world_verts_evaluated(dg, visual_meshes))
    else:
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        _accumulate(_world_verts_evaluated(dg, visual_meshes))

    if not math.isfinite(u_min):
        u_min, u_max, v_min, v_max, z_min, z_max = -0.5, 0.5, 0.0, 1.0, 0.0, 1.0

    # Symmetrize horizontal camera bounds around floor origin (0,0,0) so sprites never shift sideways across dirs.
    half_u = max(abs(u_min), abs(u_max), 0.05)
    span_u = 2.0 * half_u
    span_v = max(v_max - v_min, 0.05)
    span = max(span_u, span_v)

    margin_px = 3.0
    usable_frac = max((size - 2.0 * margin_px) / float(size), 0.5)
    ortho_scale = span / usable_frac

    # Center camera vertically on the projected union midpoint (u=0 horizontally).
    mid_v = 0.5 * (v_min + v_max)
    world_target_z = mid_v / max(math.cos(math.radians(pitch_deg)), 0.15)
    # Wait: exact camera-up projection of (0, 0, z0) is z0 * cos(pitch).
    # Verify exact pixel coordinate of floor origin (0, 0, 0) in camera frame!
    cam_target = Vector((0.0, 0.0, world_target_z))
    origin_v_offset = -cam_target.z * math.cos(math.radians(pitch_deg))
    pivot_x = int(round(size * 0.5))
    # Screen Y=0 is TOP of image; +up moves toward smaller Y.
    pivot_y = int(round((0.5 - (origin_v_offset / ortho_scale)) * size))
    pivot_y = max(0, min(size - 1, pivot_y))

    return cam_target, ortho_scale, (pivot_x, pivot_y), max(radius_max * 2.0, span, z_max - z_min)


def _find_upstream_image_or_value(sock: bpy.types.NodeSocket) -> tuple[bpy.types.Image | None, Any, bpy.types.Node | None]:
    """Trace one hop into a Principled BSDF input socket to extract texture or constant."""
    if not sock.is_linked:
        return None, sock.default_value, None
    link = sock.links[0]
    node = link.from_node
    if node.type == "TEX_IMAGE" and getattr(node, "image", None) is not None:
        return node.image, None, node
    if node.type == "NORMAL_MAP":
        return None, None, node
    # Unwrap common glTF color/ORM separator nodes (e.g. Separate Color, Mix).
    if node.type == "SEPARATE_COLOR":
        col_in = node.inputs.get("Color")
        if col_in and col_in.is_linked and col_in.links[0].from_node.type == "TEX_IMAGE":
            img_node = col_in.links[0].from_node
            return img_node.image, None, node
    return None, sock.default_value, node


def _build_gbuffer_materials(orig_mat: bpy.types.Material | None) -> dict[str, bpy.types.Material]:
    """Create 3 deterministic Emission materials (albedo, cam_normal, depth_mr) from ``orig_mat``."""
    base_name = orig_mat.name if orig_mat else "_Default"
    base_color = (0.78, 0.78, 0.80, 1.0)
    base_img: bpy.types.Image | None = None
    metallic_val = 0.0
    roughness_val = 0.72
    mr_img: bpy.types.Image | None = None
    normal_img: bpy.types.Image | None = None
    normal_strength = 1.0
    alpha_val = 1.0
    alpha_img: bpy.types.Image | None = None

    if orig_mat is not None and orig_mat.use_nodes and orig_mat.node_tree:
        nt = orig_mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is not None:
            bc_in = bsdf.inputs.get("Base Color")
            if bc_in is not None:
                img, val, _ = _find_upstream_image_or_value(bc_in)
                if img is not None:
                    base_img = img
                elif val is not None:
                    base_color = tuple(float(c) for c in val)
            met_in = bsdf.inputs.get("Metallic")
            if met_in is not None:
                img, val, _ = _find_upstream_image_or_value(met_in)
                if img is not None:
                    mr_img = img
                elif val is not None:
                    metallic_val = float(val)
            rgh_in = bsdf.inputs.get("Roughness")
            if rgh_in is not None:
                img, val, _ = _find_upstream_image_or_value(rgh_in)
                if img is not None:
                    mr_img = mr_img or img
                elif val is not None:
                    roughness_val = float(val)
            alp_in = bsdf.inputs.get("Alpha")
            if alp_in is not None:
                img, val, _ = _find_upstream_image_or_value(alp_in)
                if img is not None:
                    alpha_img = img
                elif val is not None:
                    alpha_val = float(val)
            nrm_in = bsdf.inputs.get("Normal")
            if nrm_in is not None and nrm_in.is_linked:
                nrm_node = nrm_in.links[0].from_node
                if nrm_node.type == "NORMAL_MAP":
                    normal_strength = float(nrm_node.inputs["Strength"].default_value)
                    c_in = nrm_node.inputs.get("Color")
                    if c_in and c_in.is_linked and c_in.links[0].from_node.type == "TEX_IMAGE":
                        normal_img = c_in.links[0].from_node.image
                elif nrm_node.type == "TEX_IMAGE":
                    normal_img = nrm_node.image

    def _new_emit_mat(suffix: str) -> tuple[bpy.types.Material, bpy.types.NodeTree, bpy.types.Node, bpy.types.Node]:
        m = bpy.data.materials.new(name=f"_GBuf_{base_name}_{suffix}")
        m.use_nodes = True
        mnt = m.node_tree
        mnt.nodes.clear()
        out = mnt.nodes.new("ShaderNodeOutputMaterial")
        emit = mnt.nodes.new("ShaderNodeEmission")
        emit.inputs["Strength"].default_value = 1.0
        mnt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
        return m, mnt, emit, out

    # 1. Albedo pass (linear RGB from Principled Base Color; convert linear->sRGB in numpy).
    mat_alb, nt_alb, emit_alb, _ = _new_emit_mat("alb")
    if base_img is not None:
        tex = nt_alb.nodes.new("ShaderNodeTexImage")
        tex.image = base_img
        tex.interpolation = "Closest"
        nt_alb.links.new(tex.outputs["Color"], emit_alb.inputs["Color"])
    else:
        emit_alb.inputs["Color"].default_value = base_color

    # 2. Camera-space Normal pass (+X right, +Y up, +Z out of screen).
    # Verified in Blender 5.3.1: VectorTransform(WORLD -> CAMERA) maps front normal to -Z,
    # so we multiply Z by -0.5 and add 0.5 to encode (+X, +Y, +Z_out) into [0, 1].
    mat_nrm, nt_nrm, emit_nrm, _ = _new_emit_mat("nrm")
    geom = nt_nrm.nodes.new("ShaderNodeNewGeometry")
    nrm_out_sock = geom.outputs["Normal"]
    if normal_img is not None:
        ntex = nt_nrm.nodes.new("ShaderNodeTexImage")
        ntex.image = normal_img
        ntex.interpolation = "Closest"
        nmap = nt_nrm.nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = normal_strength
        nt_nrm.links.new(ntex.outputs["Color"], nmap.inputs["Color"])
        nrm_out_sock = nmap.outputs["Normal"]

    vt = nt_nrm.nodes.new("ShaderNodeVectorTransform")
    vt.vector_type = "NORMAL"
    vt.convert_from = "WORLD"
    vt.convert_to = "CAMERA"
    nt_nrm.links.new(nrm_out_sock, vt.inputs["Vector"])

    vm = nt_nrm.nodes.new("ShaderNodeVectorMath")
    vm.operation = "MULTIPLY_ADD"
    vm.inputs[1].default_value = (0.5, 0.5, -0.5)
    vm.inputs[2].default_value = (0.5, 0.5, 0.5)
    nt_nrm.links.new(vt.outputs["Vector"], vm.inputs[0])
    nt_nrm.links.new(vm.outputs["Vector"], emit_nrm.inputs["Color"])

    # 3. Depth + Metallic + Roughness pass (R=View Z Depth, G=Metallic, B=Roughness).
    mat_dmr, nt_dmr, emit_dmr, _ = _new_emit_mat("dmr")
    cam_data = nt_dmr.nodes.new("ShaderNodeCameraData")
    comb = nt_dmr.nodes.new("ShaderNodeCombineColor")
    nt_dmr.links.new(cam_data.outputs["View Z Depth"], comb.inputs["Red"])
    if mr_img is not None:
        mrtex = nt_dmr.nodes.new("ShaderNodeTexImage")
        mrtex.image = mr_img
        mrtex.interpolation = "Closest"
        sep = nt_dmr.nodes.new("ShaderNodeSeparateColor")
        nt_dmr.links.new(mrtex.outputs["Color"], sep.inputs["Color"])
        # glTF ORM packing: G = Roughness, B = Metallic
        nt_dmr.links.new(sep.outputs["Blue"], comb.inputs["Green"])
        nt_dmr.links.new(sep.outputs["Green"], comb.inputs["Blue"])
    else:
        comb.inputs["Green"].default_value = metallic_val
        comb.inputs["Blue"].default_value = roughness_val
    nt_dmr.links.new(comb.outputs["Color"], emit_dmr.inputs["Color"])

    return {"albedo": mat_alb, "normal": mat_nrm, "dmr": mat_dmr}


def _linear_to_srgb(rgb: np.ndarray) -> np.ndarray:
    x = np.clip(rgb, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def _render_exr_array(scene: bpy.types.Scene, tmp_path: Path, size: int) -> np.ndarray:
    scene.render.filepath = str(tmp_path)
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(str(tmp_path), check_existing=False)
    try:
        buf = np.empty(size * size * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
    finally:
        bpy.data.images.remove(img, do_unlink=True)
    # Blender row 0 is bottom-to-top; flip vertically to top-to-bottom (H, W, 4).
    return buf.reshape((size, size, 4))[::-1].copy()


def _apply_pass_materials(
    mesh_slots: list[tuple[bpy.types.Object, list[bpy.types.Material | None]]],
    mat_map: dict[bpy.types.Material | None, dict[str, bpy.types.Material]],
    pass_key: str,
) -> None:
    for obj, orig_mats in mesh_slots:
        if not orig_mats:
            obj.data.materials.clear()
            obj.data.materials.append(mat_map[None][pass_key])
            continue
        for idx, om in enumerate(orig_mats):
            obj.data.materials[idx] = mat_map[om][pass_key]


def _restore_materials(
    mesh_slots: list[tuple[bpy.types.Object, list[bpy.types.Material | None]]],
) -> None:
    for obj, orig_mats in mesh_slots:
        obj.data.materials.clear()
        for om in orig_mats:
            obj.data.materials.append(om)


def main() -> int:
    t0 = time.monotonic()
    args = parse_args()
    input_path = Path(args.input).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    asset_name = (args.asset_name or input_path.stem).strip() or "asset"
    size = max(16, int(args.size))
    default_pitch, default_dirs = VIEW_PRESETS[args.view]
    pitch_deg = default_pitch if args.pitch is None else float(max(0.0, min(75.0, args.pitch)))
    dirs_count = default_dirs if args.dirs is None else int(args.dirs)
    dir_names = _select_dirs(args.view, dirs_count)
    requested_anims = [s.strip() for s in args.anims.split(",") if s.strip()] if args.anims else None

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    _configure_cycles_gbuffer(scene, size)

    bpy.ops.import_scene.gltf(filepath=str(input_path))

    # Strip collision hulls and glTF bone-widget helper meshes before computing bounds or rendering.
    for obj in list(bpy.context.scene.objects):
        if obj.type == "MESH" and (_is_collision_name(obj.name) or _is_gltf_helper_mesh(obj)):
            bpy.data.objects.remove(obj, do_unlink=True)

    visual_meshes = [o for o in bpy.context.scene.objects if o.type == "MESH" and len(o.data.vertices) > 0]
    if not visual_meshes:
        raise RuntimeError(f"No visual mesh objects found in {input_path}")

    armatures = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    arm_obj = armatures[0] if armatures else None

    # Measure rest height for procedural animations & limb inflation.
    bpy.context.view_layer.update()
    dg0 = bpy.context.evaluated_depsgraph_get()
    rest_verts = _world_verts_evaluated(dg0, visual_meshes)
    char_height = max(float(np.max(rest_verts[:, 2]) - np.min(rest_verts[:, 2])), 0.05)

    # Pass 1: Silhouette pre-inflation along smooth normals to prevent sub-pixel limb flicker.
    inflate_m = 0.0
    if args.inflate is None or args.inflate < 0.0:
        ratio = AUTO_INFLATE_RATIO.get(size, 0.012 if size < 64 else (0.006 if size < 96 else 0.0))
        inflate_m = ratio * char_height
    elif args.inflate > 0.0:
        inflate_m = float(args.inflate)

    if inflate_m > 0.0:
        for obj in visual_meshes:
            mod = obj.modifiers.new(name="_PixelInflate", type="DISPLACE")
            mod.strength = inflate_m
            mod.mid_level = 0.0
            mod.direction = "NORMAL"

    # Build clip list (external library, procedural starter kit, or static single-frame prop).
    if arm_obj is not None:
        if args.anim_glb:
            anim_path = Path(args.anim_glb).expanduser().resolve()
            if not anim_path.is_file():
                raise FileNotFoundError(f"External animation file not found: {anim_path}")
            clips = b_pixel_anims.import_external_clips(
                arm_obj, anim_path, _REPO_ROOT, fps=float(args.fps), filter_names=requested_anims
            )
            if not clips:
                raise RuntimeError(f"No matching animation clips found in {anim_path}")
        else:
            clips = b_pixel_anims.build_procedural_clips(arm_obj, requested_anims, char_height)
    else:
        clips = [{"name": "idle", "action": None, "frame_start": 1, "frame_end": 1, "loop": True}]

    # Pass 2: Locked union frustum & floor pivot across ALL clips, frames, and directions.
    cam_target, ortho_scale, pivot_px, max_span = _compute_union_frustum(
        scene, arm_obj, visual_meshes, clips, dir_names, pitch_deg, size
    )
    cam_dist = max(max_span * 4.0, 5.0)
    cam_data = bpy.data.cameras.new("PixelOrthoCam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = ortho_scale
    cam_data.clip_start = 0.05
    cam_data.clip_end = cam_dist * 4.0
    cam_obj = bpy.data.objects.new("PixelOrthoCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    # Pre-build G-buffer Emission override materials for every unique material slot.
    mesh_slots: list[tuple[bpy.types.Object, list[bpy.types.Material | None]]] = []
    mat_map: dict[bpy.types.Material | None, dict[str, bpy.types.Material]] = {}
    for obj in visual_meshes:
        orig_mats = [s.material for s in obj.material_slots]
        mesh_slots.append((obj, orig_mats))
        if not orig_mats:
            if None not in mat_map:
                mat_map[None] = _build_gbuffer_materials(None)
        else:
            for om in orig_mats:
                if om not in mat_map:
                    mat_map[om] = _build_gbuffer_materials(om)

    # Pass 3: Render all (clip, direction, frame) G-buffers into memory.
    tmp_dir = Path(tempfile.mkdtemp(prefix="3dizer_pixel_"))
    exr_path = tmp_dir / "pass.exr"
    raw_rows: list[dict[str, Any]] = []
    max_frames = max((c["frame_end"] - c["frame_start"] + 1) for c in clips)

    try:
        for clip in clips:
            if arm_obj is not None and clip["action"] is not None:
                arm_obj.animation_data_create()
                arm_obj.animation_data.action = clip["action"]
            frame_indices = list(range(clip["frame_start"], clip["frame_end"] + 1))

            for d_name in dir_names:
                yaw_deg = DIR_YAW_DEG[d_name]
                _position_camera(cam_obj, cam_target, cam_dist, yaw_deg, pitch_deg)
                frames_data: list[dict[str, np.ndarray]] = []
                for f in frame_indices:
                    scene.frame_set(f)
                    bpy.context.view_layer.update()

                    _apply_pass_materials(mesh_slots, mat_map, "albedo")
                    alb_lin = _render_exr_array(scene, exr_path, size)
                    alb_srgb = _linear_to_srgb(alb_lin[..., :3]).astype(np.float32)
                    alpha = alb_lin[..., 3].astype(np.float32)

                    _apply_pass_materials(mesh_slots, mat_map, "normal")
                    nrm_enc = _render_exr_array(scene, exr_path, size)
                    cam_n = (nrm_enc[..., :3] * 2.0 - 1.0).astype(np.float32)
                    # Re-normalize non-background normals cleanly against 16-bit EXR quantization.
                    n_len = np.linalg.norm(cam_n, axis=-1, keepdims=True)
                    cam_n = np.where(n_len > 1e-4, cam_n / np.maximum(n_len, 1e-4), np.array([0.0, 0.0, 1.0], dtype=np.float32))

                    _apply_pass_materials(mesh_slots, mat_map, "dmr")
                    dmr = _render_exr_array(scene, exr_path, size)
                    depth = dmr[..., 0].astype(np.float32)
                    metallic = np.clip(dmr[..., 1], 0.0, 1.0).astype(np.float32)
                    roughness = np.clip(dmr[..., 2], 0.0, 1.0).astype(np.float32)

                    frames_data.append({
                        "albedo": alb_srgb,
                        "alpha": alpha,
                        "cam_normal": cam_n,
                        "depth": depth,
                        "metallic": metallic,
                        "roughness": roughness,
                    })

                raw_rows.append({
                    "name": f"{clip['name']}_{d_name}",
                    "anim": clip["name"],
                    "dir": d_name,
                    "loop": bool(clip["loop"]),
                    "frames": frames_data,
                })
    finally:
        _restore_materials(mesh_slots)
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # Pass 4–6: Resolve or fit locked OKLab palette once across the whole sheet.
    pal_spec = str(args.palette).strip()
    if palettes.is_auto_palette(pal_spec):
        n_colors = palettes.parse_auto_palette_size(pal_spec) or 24
        first_albedos = [row["frames"][0]["albedo"] for row in raw_rows if row["frames"]]
        first_alphas = [row["frames"][0]["alpha"] for row in raw_rows if row["frames"]]
        palette_u8 = palettes.fit_auto_palette_oklab(first_albedos, first_alphas, n_colors=n_colors)
        palette_rgb = [(int(c[0]), int(c[1]), int(c[2])) for c in palette_u8]
    else:
        palette_rgb = palettes.load_palette_rgb(pal_spec)
        palette_u8 = np.asarray(palette_rgb, dtype=np.uint8)

    # Stylize every frame and pack into (rows = clip * dir, cols = max_frames) atlases.
    n_rows = len(raw_rows)
    atlas_h = n_rows * size
    atlas_w = max_frames * size

    diffuse_atlas = np.zeros((atlas_h, atlas_w, 4), dtype=np.uint8)
    normal_atlas = np.zeros((atlas_h, atlas_w, 4), dtype=np.uint8)
    normal_atlas[..., :3] = np.array([128, 128, 255], dtype=np.uint8)
    specular_atlas = np.zeros((atlas_h, atlas_w, 4), dtype=np.uint8)

    fps_int = max(1, int(round(float(args.fps))))
    clips_meta: list[dict[str, Any]] = []
    for row_idx, row in enumerate(raw_rows):
        y0 = row_idx * size
        frame_rects: list[dict[str, int]] = []
        for col_idx, fd in enumerate(row["frames"]):
            x0 = col_idx * size
            styled = stylize.stylize_frame(
                albedo_srgb=fd["albedo"],
                alpha=fd["alpha"],
                cam_normal=fd["cam_normal"],
                view_depth=fd["depth"],
                metallic=fd["metallic"],
                roughness=fd["roughness"],
                palette_u8=palette_u8,
                bands=int(args.bands),
                dither=args.dither,
                outline=args.outline,
            )
            diffuse_atlas[y0 : y0 + size, x0 : x0 + size] = styled["diffuse"]
            normal_atlas[y0 : y0 + size, x0 : x0 + size] = styled["normal"]
            specular_atlas[y0 : y0 + size, x0 : x0 + size] = styled["specular"]
            frame_rects.append({"x": x0, "y": y0, "w": size, "h": size})

        clips_meta.append({
            "name": row["name"],
            "anim": row["anim"],
            "dir": row["dir"],
            "row": row_idx,
            "fps": fps_int,
            "loop": row["loop"],
            "frames": frame_rects,
        })

    # Pass 7: Export PNG atlases, Godot 4 .tres + .tscn, Aseprite JSON, palette.hex, bundle.zip, pixel_meta.json.
    godot_export.export_pixel_package(
        out_dir=out_dir,
        asset_name=asset_name,
        cell_w=size,
        cell_h=size,
        atlas_diffuse_bytes=diffuse_atlas.tobytes(),
        atlas_normal_bytes=normal_atlas.tobytes(),
        atlas_specular_bytes=specular_atlas.tobytes(),
        atlas_w=atlas_w,
        atlas_h=atlas_h,
        clips=clips_meta,
        pivot_px=pivot_px,
        view=args.view,
        pitch_deg=round(pitch_deg, 3),
        dirs_count=len(dir_names),
        directions=dir_names,
        fps=fps_int,
        palette_name=pal_spec,
        palette_rgb=palette_rgb,
        outline=args.outline,
        dither=args.dither,
        ortho_scale=round(ortho_scale, 5),
    )
    elapsed = time.monotonic() - t0
    print(
        f"[b_pixel_render] {asset_name}: {size}px pitch={pitch_deg:.1f}deg "
        f"dirs={len(dir_names)} clips={len(clips_meta)} atlas={atlas_w}x{atlas_h} "
        f"palette={pal_spec} ({elapsed:.2f}s) -> {out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
