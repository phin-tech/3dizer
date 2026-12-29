"""Headless Blender 5.3+ worker to render a 1024x1024 2x2 contact sheet preview.png."""

from __future__ import annotations

import argparse
import math
import shutil
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Render 2x2 Godot asset contact sheet")
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--panel-size", type=int, default=512)
    parser.add_argument("--samples", type=int, default=16)
    return parser.parse_args(argv)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def configure_cycles(scene: bpy.types.Scene, panel_size: int, samples: int) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2

    scene.render.resolution_x = panel_size
    scene.render.resolution_y = panel_size
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = False

    # Clean neutral studio background.
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    nt = world.node_tree
    bg = next((n for n in nt.nodes if n.type == "BACKGROUND"), None)
    if bg is not None:
        bg.inputs["Color"].default_value = (0.11, 0.13, 0.16, 1.0)
        bg.inputs["Strength"].default_value = 0.8

    # Try GPU, cleanly fall back to CPU.
    scene.cycles.device = "CPU"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
    except KeyError:
        return
    candidates = ("METAL",) if sys.platform == "darwin" else ("OPTIX", "CUDA", "HIP", "ONEAPI")
    for cand in candidates:
        try:
            prefs.compute_device_type = cand
            prefs.get_devices()
        except Exception:
            continue
        gpus = [d for d in prefs.devices if d.type != "CPU"]
        if gpus:
            for d in prefs.devices:
                d.use = d.type != "CPU"
            scene.cycles.device = "GPU"
            return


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


def compute_bounds(meshes: list[bpy.types.Object]) -> tuple[Vector, float, float]:
    corners: list[Vector] = []
    for obj in meshes:
        for c in obj.bound_box:
            corners.append(obj.matrix_world @ Vector(c))
    bmin = Vector((min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners)))
    bmax = Vector((max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners)))
    center = (bmin + bmax) * 0.5
    size = bmax - bmin
    radius = max(size.length * 0.5, 0.01)
    return center, radius, max(size.length, 0.01)


def aim_object_at(obj: bpy.types.Object, target: Vector) -> None:
    direction = target - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def setup_studio_lights(scene: bpy.types.Scene, center: Vector, radius: float) -> None:
    def _add_area(name: str, offset: Vector, energy_scale: float, color: tuple[float, float, float], size_scale: float) -> None:
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = energy_scale * (radius * radius)
        ldata.color = color
        ldata.size = radius * size_scale
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        lobj.location = center + offset * radius
        aim_object_at(lobj, center)
        scene.collection.objects.link(lobj)

    # Key (front-right above), Fill (front-left), Rim (back above)
    _add_area("KeyLight", Vector((2.2, -2.5, 2.4)), 140.0, (1.0, 0.97, 0.92), 1.8)
    _add_area("FillLight", Vector((-2.6, -2.0, 1.0)), 65.0, (0.85, 0.92, 1.0), 2.5)
    _add_area("RimLight", Vector((0.4, 2.8, 2.2)), 110.0, (0.95, 0.98, 1.0), 1.6)


def make_camera(scene: bpy.types.Scene, center: Vector, radius: float) -> bpy.types.Object:
    cdata = bpy.data.cameras.new("PreviewCamera")
    cdata.lens = 50.0
    cdata.clip_start = max(0.001, radius * 0.01)
    cdata.clip_end = radius * 50.0
    cobj = bpy.data.objects.new("PreviewCamera", cdata)
    scene.collection.objects.link(cobj)
    scene.camera = cobj
    return cobj


def position_camera(cam: bpy.types.Object, center: Vector, radius: float, yaw_deg: float, pitch_deg: float) -> None:
    fov = cam.data.angle
    dist = (radius / math.sin(fov * 0.5)) * 1.10
    # glTF +Z front maps to Blender -Y. yaw=0 => camera at (0, -dist, 0).
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    offset = Vector(
        (
            math.sin(yaw) * math.cos(pitch) * dist,
            -math.cos(yaw) * math.cos(pitch) * dist,
            math.sin(pitch) * dist,
        )
    )
    cam.location = center + offset
    aim_object_at(cam, center)


def make_emissive_material(name: str, color: tuple[float, float, float], strength: float = 1.0) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (*color, 1.0)
    emit.inputs["Strength"].default_value = strength
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_clay_material() -> bpy.types.Material:
    mat = bpy.data.materials.new(name="_PreviewClay")
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (0.72, 0.74, 0.76, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.72
    bsdf.inputs["Metallic"].default_value = 0.0
    return mat


def build_wireframe_overlays(
    scene: bpy.types.Scene,
    visual_meshes: list[bpy.types.Object],
    bbox_diag: float,
) -> list[bpy.types.Object]:
    wire_mat = make_emissive_material("_PreviewWire", (0.10, 0.12, 0.15), strength=0.9)
    thickness = max(bbox_diag * 0.0022, 0.0004)
    overlays: list[bpy.types.Object] = []
    for src in visual_meshes:
        dup = src.copy()
        dup.data = src.data.copy()
        dup.data.materials.clear()
        dup.data.materials.append(wire_mat)
        dup.hide_render = True
        mod = dup.modifiers.new(name="WireOverlay", type="WIREFRAME")
        mod.thickness = thickness
        mod.use_replace = True
        mod.use_even_offset = False
        scene.collection.objects.link(dup)
        overlays.append(dup)
    return overlays


def build_bone_markers(
    scene: bpy.types.Scene,
    armatures: list[bpy.types.Object],
    bbox_diag: float,
) -> list[bpy.types.Object]:
    if not armatures:
        return []
    bone_mat = make_emissive_material("_PreviewBones", (1.0, 0.55, 0.08), strength=2.5)
    markers: list[bpy.types.Object] = []
    for arm in armatures:
        for bone in arm.data.bones:
            head = arm.matrix_world @ bone.head_local
            tail = arm.matrix_world @ bone.tail_local
            vec = tail - head
            length = vec.length
            if length < 1e-5:
                continue
            mid = (head + tail) * 0.5
            width = max(min(length * 0.16, bbox_diag * 0.018), bbox_diag * 0.005)
            bpy.ops.mesh.primitive_cone_add(
                vertices=4,
                radius1=width,
                radius2=0.0,
                depth=length,
                location=mid,
            )
            marker = bpy.context.active_object
            marker.name = f"_BoneMarker_{bone.name}"
            marker.rotation_euler = vec.to_track_quat("Z", "Y").to_euler()
            marker.data.materials.clear()
            marker.data.materials.append(bone_mat)
            marker.hide_render = True
            markers.append(marker)
    return markers


def load_png_rgba(path: Path) -> np.ndarray:
    img = bpy.data.images.load(str(path), check_existing=False)
    w, h = img.size[0], img.size[1]
    buf = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    bpy.data.images.remove(img, do_unlink=True)
    return buf.reshape((h, w, 4))


def render_panel(scene: bpy.types.Scene, out_path: Path) -> np.ndarray:
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    return load_png_rgba(out_path)


def main() -> int:
    args = parse_args()
    input_path = Path(args.input).resolve()
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    p = args.panel_size

    clear_scene()
    scene = bpy.context.scene
    configure_cycles(scene, p, args.samples)

    bpy.ops.import_scene.gltf(filepath=str(input_path))

    # Delete collision proxy hulls and glTF bone-widget helper meshes so they never obstruct preview cameras.
    for obj in list(bpy.context.scene.objects):
        if obj.type == "MESH" and (is_collision_name(obj.name) or is_gltf_helper_mesh(obj)):
            bpy.data.objects.remove(obj, do_unlink=True)

    visual_meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    armatures = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    if not visual_meshes:
        raise RuntimeError(f"No visual mesh objects found in {input_path}")

    center, radius, bbox_diag = compute_bounds(visual_meshes)
    setup_studio_lights(scene, center, radius)
    cam = make_camera(scene, center, radius)

    wire_overlays = build_wireframe_overlays(scene, visual_meshes, bbox_diag)
    bone_markers = build_bone_markers(scene, armatures, bbox_diag)
    clay_mat = make_clay_material()

    tmp_dir = Path(tempfile.mkdtemp(prefix="3dizer_preview_"))
    try:
        # Panel 1 (Top-Left): Front (+Z glTF -> -Y Blender)
        position_camera(cam, center, radius, yaw_deg=0.0, pitch_deg=6.0)
        p_front = render_panel(scene, tmp_dir / "front.png")

        # Panel 2 (Top-Right): 3/4 Hero
        position_camera(cam, center, radius, yaw_deg=35.0, pitch_deg=20.0)
        p_three_quarter = render_panel(scene, tmp_dir / "hero.png")

        # Panel 3 (Bottom-Left): Back (-Z glTF -> +Y Blender)
        position_camera(cam, center, radius, yaw_deg=180.0, pitch_deg=8.0)
        p_back = render_panel(scene, tmp_dir / "back.png")

        # Panel 4 (Bottom-Right): Clay + Wireframe + Bone Markers
        saved_mats: list[tuple[bpy.types.Object, list[bpy.types.Material | None]]] = []
        for obj in visual_meshes:
            saved_mats.append((obj, [s.material for s in obj.material_slots]))
            obj.data.materials.clear()
            obj.data.materials.append(clay_mat)
        for ov in wire_overlays:
            ov.hide_render = False
        for bm_obj in bone_markers:
            bm_obj.hide_render = False

        position_camera(cam, center, radius, yaw_deg=35.0, pitch_deg=20.0)
        p_wire = render_panel(scene, tmp_dir / "wire.png")

        # Restore (cleanliness)
        for obj, mats in saved_mats:
            obj.data.materials.clear()
            for m in mats:
                obj.data.materials.append(m)

        # Composite 2x2 sheet (Blender image rows are bottom-to-top!).
        sheet = np.empty((p * 2, p * 2, 4), dtype=np.float32)
        sheet[p : p * 2, 0:p, :] = p_front          # Top-Left
        sheet[p : p * 2, p : p * 2, :] = p_three_quarter  # Top-Right
        sheet[0:p, 0:p, :] = p_back                 # Bottom-Left
        sheet[0:p, p : p * 2, :] = p_wire           # Bottom-Right

        # Subtle 2px divider cross between panels.
        divider = np.array([0.22, 0.25, 0.30, 1.0], dtype=np.float32)
        sheet[p - 1 : p + 1, :, :] = divider
        sheet[:, p - 1 : p + 1, :] = divider

        out_img = bpy.data.images.new("PreviewSheet", width=p * 2, height=p * 2, alpha=True, float_buffer=False)
        out_img.colorspace_settings.name = "sRGB"
        out_img.pixels.foreach_set(sheet.ravel())
        out_img.filepath_raw = str(out_path)
        out_img.file_format = "PNG"
        out_img.save()
        bpy.data.images.remove(out_img, do_unlink=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
