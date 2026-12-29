"""Headless Blender 5.3+ worker for Stage 3: cleanup, retopo, UV0, Cycles PBR/ORM bake."""

from __future__ import annotations

import argparse
import collections
import json
import math
import sys
import time
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Blender retopo + UV0 + Cycles ORM bake")
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--faces", type=int, default=5000)
    parser.add_argument("--tex-size", type=int, default=2048)
    parser.add_argument("--topology", choices=("auto", "quads", "tris"), default="auto")
    parser.add_argument("--rig-mode", choices=("none", "humanoid", "quadruped", "auto"), default="none")
    parser.add_argument("--normal-format", choices=("opengl", "directx"), default="opengl")
    parser.add_argument("--cage-extrusion", type=float, default=0.0)
    parser.add_argument("--symmetry", action="store_true")
    return parser.parse_args(argv)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def configure_cycles(scene: bpy.types.Scene) -> tuple[str, str]:
    scene.render.engine = "CYCLES"
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.samples = 16
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2

    device_mode = "CPU"
    backend = "CPU"

    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
    except KeyError:
        scene.cycles.device = "CPU"
        return device_mode, backend

    if sys.platform == "darwin":
        candidates = ("METAL",)
    else:
        candidates = ("OPTIX", "CUDA", "HIP", "ONEAPI")

    for candidate in candidates:
        try:
            prefs.compute_device_type = candidate
            prefs.get_devices()
        except Exception:
            continue

        gpu_devices = [d for d in prefs.devices if d.type != "CPU"]
        if gpu_devices:
            for d in prefs.devices:
                d.use = d.type != "CPU"
            scene.cycles.device = "GPU"
            device_mode = "GPU"
            backend = candidate
            return device_mode, backend

    scene.cycles.device = "CPU"
    return device_mode, backend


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


def world_bbox(obj: bpy.types.Object) -> tuple[Vector, Vector, Vector, float]:
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    bmin = Vector((min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners)))
    bmax = Vector((max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners)))
    size = bmax - bmin
    return bmin, bmax, size, float(size.length)


def import_and_join_highpoly(input_path: Path) -> bpy.types.Object:
    bpy.ops.import_scene.gltf(filepath=str(input_path))
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"No mesh objects found in {input_path}")

    # Clear parents while keeping world transforms and make mesh data single-user.
    for obj in meshes:
        if obj.data.users > 1:
            obj.data = obj.data.copy()
        if obj.parent is not None:
            select_only([obj])
            bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")

    # Join all meshes into one HighPoly object while preserving materials/UVs/color attributes.
    if len(meshes) > 1:
        select_only(meshes, active=meshes[0])
        bpy.ops.object.join()
    high = bpy.context.view_layer.objects.active
    high.name = "HighPoly"
    high.data.name = "HighPoly"

    # Remove non-mesh helper objects left from glTF import.
    for obj in list(bpy.context.scene.objects):
        if obj is not high:
            bpy.data.objects.remove(obj, do_unlink=True)

    # Apply rotation and scale so bbox/remesh/bake distances are in world meters.
    select_only([high])
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    return high


def _bbox_volume(coords: list[Vector]) -> float:
    if not coords:
        return 0.0
    xs = [c.x for c in coords]
    ys = [c.y for c in coords]
    zs = [c.z for c in coords]
    return max(0.0, (max(xs) - min(xs)) * (max(ys) - min(ys)) * (max(zs) - min(zs)))


def clean_highpoly(high: bpy.types.Object) -> dict[str, int]:
    bm = bmesh.new()
    bm.from_mesh(high.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    # Remove loose vertices and edges that aren't part of any face.
    loose_edges = [e for e in bm.edges if not e.link_faces]
    for e in loose_edges:
        bm.edges.remove(e)
    loose_verts = [v for v in bm.verts if not v.link_faces]
    for v in loose_verts:
        bm.verts.remove(v)

    removed_dust_faces = 0
    bm.faces.ensure_lookup_table()
    if len(bm.faces) > 0:
        # Find connected face islands via BFS.
        visited: set[int] = set()
        islands: list[list[bmesh.types.BMFace]] = []
        for f in bm.faces:
            if f.index in visited:
                continue
            comp: list[bmesh.types.BMFace] = []
            q: collections.deque[bmesh.types.BMFace] = collections.deque([f])
            visited.add(f.index)
            while q:
                cur = q.popleft()
                comp.append(cur)
                for edge in cur.edges:
                    for nf in edge.link_faces:
                        if nf.index not in visited:
                            visited.add(nf.index)
                            q.append(nf)
            islands.append(comp)

        if len(islands) > 1:
            total_faces = len(bm.faces)
            all_coords = [v.co for v in bm.verts]
            total_vol = _bbox_volume(all_coords)
            largest_idx = max(range(len(islands)), key=lambda i: len(islands[i]))
            faces_to_delete: list[bmesh.types.BMFace] = []
            for idx, comp in enumerate(islands):
                if idx == largest_idx:
                    continue
                comp_verts = {v for f in comp for v in f.verts}
                comp_vol = _bbox_volume([v.co for v in comp_verts])
                is_tiny_faces = len(comp) < (0.005 * total_faces)
                is_tiny_vol = (total_vol > 1e-12) and (comp_vol < (0.005 * total_vol))
                if is_tiny_faces and is_tiny_vol:
                    faces_to_delete.extend(comp)
            if faces_to_delete:
                removed_dust_faces = len(faces_to_delete)
                bmesh.ops.delete(bm, geom=faces_to_delete, context="FACES")

        # Merge near-coincident vertices.
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-5)

        # Clean up any newly orphaned verts/edges.
        bm.edges.ensure_lookup_table()
        for e in [e for e in bm.edges if not e.link_faces]:
            bm.edges.remove(e)
        bm.verts.ensure_lookup_table()
        for v in [v for v in bm.verts if not v.link_faces]:
            bm.verts.remove(v)

        # Recalculate outward normals only when mesh is mostly closed.
        bm.edges.ensure_lookup_table()
        total_edges = len(bm.edges)
        non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
        if total_edges > 0 and (non_manifold / total_edges) < 0.15:
            bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))

    bm.to_mesh(high.data)
    bm.free()
    high.data.update()

    select_only([high])
    bpy.ops.object.shade_smooth()
    return {
        "removed_loose_verts": len(loose_verts),
        "removed_loose_edges": len(loose_edges),
        "removed_dust_faces": removed_dust_faces,
    }


def mesh_tri_count(mesh: bpy.types.Mesh) -> int:
    return sum(max(0, len(p.vertices) - 2) for p in mesh.polygons)


def _apply_all_modifiers(obj: bpy.types.Object) -> None:
    select_only([obj])
    for mod in list(obj.modifiers):
        bpy.ops.object.modifier_apply(modifier=mod.name)


def retopologize_quads(
    low: bpy.types.Object,
    high_backup_mesh: bpy.types.Mesh,
    target_faces: int,
    bbox_diag: float,
    symmetry: bool,
) -> str:
    def _try_quadriflow(obj: bpy.types.Object) -> bool:
        select_only([obj])
        try:
            res = bpy.ops.object.quadriflow_remesh(
                use_mesh_symmetry=symmetry,
                use_preserve_sharp=True,
                use_preserve_boundary=True,
                smooth_normals=True,
                mode="FACES",
                target_faces=target_faces,
            )
        except RuntimeError:
            return False
        poly_count = len(obj.data.polygons)
        max_acceptable = max(int(target_faces * 3.0), target_faces + 250)
        return ("FINISHED" in res) and (0 < poly_count <= max_acceptable)

    # Attempt 1: direct QuadriFlow.
    if _try_quadriflow(low):
        select_only([low])
        bpy.ops.object.shade_smooth()
        return "quadriflow"

    # Attempt 2: fine Voxel remesh pre-seal + QuadriFlow.
    low.data = high_backup_mesh.copy()
    low.data.materials.clear()
    voxel_size = max(bbox_diag / 120.0, 1e-4)
    mod = low.modifiers.new(name="PreVoxel", type="REMESH")
    mod.mode = "VOXEL"
    mod.voxel_size = voxel_size
    mod.use_smooth_shade = True
    _apply_all_modifiers(low)

    if len(low.data.polygons) > 0 and _try_quadriflow(low):
        select_only([low])
        bpy.ops.object.shade_smooth()
        return "voxel_quadriflow"

    # Attempt 3: guaranteed fallback — Collapse Decimate + Tris-to-Quads.
    low.data = high_backup_mesh.copy()
    low.data.materials.clear()
    cur_tris = max(1, mesh_tri_count(low.data))
    # Aim slightly above target_faces in tris so tris_to_quads lands near target_faces.
    dec_target_tris = int(target_faces * 1.65)
    ratio = min(1.0, max(0.002, dec_target_tris / float(cur_tris)))
    if ratio < 0.999:
        dec = low.modifiers.new(name="FallbackDecimate", type="DECIMATE")
        dec.decimate_type = "COLLAPSE"
        dec.ratio = ratio
        dec.use_collapse_triangulate = True
        _apply_all_modifiers(low)

    select_only([low])
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.tris_convert_to_quads(face_threshold=0.698132, shape_threshold=0.698132)
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.shade_smooth()
    return "decimate_tris_to_quads_fallback"


def retopologize_tris(low: bpy.types.Object, target_faces: int) -> str:
    cur_tris = max(1, mesh_tri_count(low.data))
    ratio = min(1.0, max(0.002, float(target_faces) / float(cur_tris)))
    if ratio < 0.999:
        dec = low.modifiers.new(name="PropDecimate", type="DECIMATE")
        dec.decimate_type = "COLLAPSE"
        dec.ratio = ratio
        dec.use_collapse_triangulate = True
        _apply_all_modifiers(low)

    select_only([low])
    bpy.ops.object.shade_smooth()

    # Weighted Normal keeps crisp prop silhouettes without deprecated use_auto_smooth.
    try:
        wn = low.modifiers.new(name="WeightedNormal", type="WEIGHTED_NORMAL")
        wn.keep_sharp = True
        wn.weight = 50
        _apply_all_modifiers(low)
    except RuntimeError:
        pass
    return "decimate_tris"


def unwrap_single_atlas_uv0(low: bpy.types.Object, tex_size: int) -> dict[str, float]:
    mesh = low.data
    while mesh.uv_layers:
        mesh.uv_layers.remove(mesh.uv_layers[0])
    uv_layer = mesh.uv_layers.new(name="UVMap")
    mesh.uv_layers.active = uv_layer
    uv_layer.active_render = True

    island_margin = max(0.004, 12.0 / float(tex_size))

    select_only([low])
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(
        angle_limit=1.1519,
        island_margin=island_margin,
        area_weight=0.0,
        correct_aspect=True,
        scale_to_bounds=False,
    )
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.pack_islands(
        rotate=True,
        scale=True,
        margin=island_margin,
    )
    bpy.ops.object.mode_set(mode="OBJECT")

    # Re-fetch active UV layer after Edit -> Object mode transition (RNA refs invalidate).
    uv_layer = mesh.uv_layers.active
    n_loops = len(uv_layer.data) if uv_layer is not None else 0
    if n_loops == 0:
        return {"uv_loops": 0, "uv_min_u": 0.0, "uv_max_u": 0.0, "uv_min_v": 0.0, "uv_max_v": 0.0, "island_margin": island_margin}
    uv_flat = np.empty(n_loops * 2, dtype=np.float32)
    uv_layer.data.foreach_get("uv", uv_flat)
    uvs = uv_flat.reshape((-1, 2))
    return {
        "uv_loops": int(n_loops),
        "uv_min_u": float(uvs[:, 0].min()),
        "uv_max_u": float(uvs[:, 0].max()),
        "uv_min_v": float(uvs[:, 1].min()),
        "uv_max_v": float(uvs[:, 1].max()),
        "island_margin": float(island_margin),
    }


def _ensure_material_node_tree(mat: bpy.types.Material) -> bpy.types.NodeTree:
    if mat.node_tree is None:
        mat.use_nodes = True
    return mat.node_tree


def _find_output_and_bsdf(nt: bpy.types.NodeTree) -> tuple[bpy.types.Node, bpy.types.Node]:
    out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
    if out is None:
        out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
    if out is None:
        out = nt.nodes.new("ShaderNodeOutputMaterial")

    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        # Try following Surface link.
        if out.inputs["Surface"].is_linked:
            src_node = out.inputs["Surface"].links[0].from_node
            if src_node.type == "BSDF_PRINCIPLED":
                bsdf = src_node
        if bsdf is None:
            bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
            nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return out, bsdf


def prepare_highpoly_materials(high: bpy.types.Object) -> list[bpy.types.Material]:
    if len(high.data.materials) == 0:
        mat = bpy.data.materials.new(name="HighPolyDefault")
        _ensure_material_node_tree(mat)
        high.data.materials.append(mat)

    color_attr_name: str | None = None
    color_attrs = getattr(high.data, "color_attributes", None)
    if color_attrs and len(color_attrs) > 0:
        active_ca = color_attrs.active_color or color_attrs[0]
        color_attr_name = active_ca.name

    mats: list[bpy.types.Material] = []
    seen: set[str] = set()
    for slot in high.material_slots:
        mat = slot.material
        if mat is None:
            mat = bpy.data.materials.new(name="HighPolySlotDefault")
            slot.material = mat
        if mat.name in seen:
            continue
        seen.add(mat.name)
        nt = _ensure_material_node_tree(mat)
        _out, bsdf = _find_output_and_bsdf(nt)
        if color_attr_name and not bsdf.inputs["Base Color"].is_linked:
            vcol = nt.nodes.new("ShaderNodeVertexColor")
            vcol.layer_name = color_attr_name
            nt.links.new(vcol.outputs["Color"], bsdf.inputs["Base Color"])
        mats.append(mat)
    return mats


def _reroute_input_to_emission(
    mats: list[bpy.types.Material],
    socket_name: str,
    scalar_mode: bool = False,
) -> list[tuple[bpy.types.NodeTree, bpy.types.Node, bpy.types.Node, bpy.types.NodeSocket | None]]:
    """Temporarily route a Principled BSDF input socket to Emission -> Material Output Surface."""
    restore: list[tuple[bpy.types.NodeTree, bpy.types.Node, bpy.types.Node, bpy.types.NodeSocket | None]] = []
    for mat in mats:
        nt = _ensure_material_node_tree(mat)
        out, bsdf = _find_output_and_bsdf(nt)
        surface_in = out.inputs["Surface"]
        prev_from = surface_in.links[0].from_socket if surface_in.is_linked else None

        emit = nt.nodes.new("ShaderNodeEmission")
        emit.inputs["Strength"].default_value = 1.0

        bsdf_in = bsdf.inputs[socket_name]
        if bsdf_in.is_linked:
            src = bsdf_in.links[0].from_socket
            nt.links.new(src, emit.inputs["Color"])
        elif scalar_mode:
            val = float(bsdf_in.default_value)
            emit.inputs["Color"].default_value = (val, val, val, 1.0)
        else:
            dv = bsdf_in.default_value
            emit.inputs["Color"].default_value = (float(dv[0]), float(dv[1]), float(dv[2]), 1.0)

        for link in list(surface_in.links):
            nt.links.remove(link)
        nt.links.new(emit.outputs["Emission"], surface_in)
        restore.append((nt, out, emit, prev_from))
    return restore


def _restore_emission_reroute(
    restore: list[tuple[bpy.types.NodeTree, bpy.types.Node, bpy.types.Node, bpy.types.NodeSocket | None]]
) -> None:
    for nt, out, emit, prev_from in restore:
        surface_in = out.inputs["Surface"]
        for link in list(surface_in.links):
            nt.links.remove(link)
        if prev_from is not None:
            nt.links.new(prev_from, surface_in)
        nt.nodes.remove(emit)


def _create_bake_image(
    name: str,
    tex_size: int,
    colorspace: str,
    float_buffer: bool,
    fill_rgba: tuple[float, float, float, float],
) -> bpy.types.Image:
    img = bpy.data.images.new(
        name=name,
        width=tex_size,
        height=tex_size,
        alpha=False,
        float_buffer=float_buffer,
    )
    img.colorspace_settings.name = colorspace
    if fill_rgba != (0.0, 0.0, 0.0, 1.0):
        arr = np.empty((tex_size * tex_size, 4), dtype=np.float32)
        arr[:, 0] = fill_rgba[0]
        arr[:, 1] = fill_rgba[1]
        arr[:, 2] = fill_rgba[2]
        arr[:, 3] = fill_rgba[3]
        img.pixels.foreach_set(arr.ravel())
    return img


def _save_image_png(img: bpy.types.Image, out_path: Path, force_8bit: bool = True) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if force_8bit and img.is_float:
        w, h = img.size[0], img.size[1]
        tmp = bpy.data.images.new(
            name=f"_save8_{img.name}",
            width=w,
            height=h,
            alpha=False,
            float_buffer=False,
        )
        tmp.colorspace_settings.name = img.colorspace_settings.name
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        tmp.pixels.foreach_set(np.clip(buf, 0.0, 1.0))
        tmp.filepath_raw = str(out_path)
        tmp.file_format = "PNG"
        tmp.save()
        bpy.data.images.remove(tmp, do_unlink=True)
        return
    img.filepath_raw = str(out_path)
    img.file_format = "PNG"
    img.save()


def _image_to_numpy(img: bpy.types.Image) -> np.ndarray:
    w, h = img.size[0], img.size[1]
    buf = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    return buf.reshape((h, w, 4))


def bake_pbr_channels(
    scene: bpy.types.Scene,
    high: bpy.types.Object,
    low: bpy.types.Object,
    high_mats: list[bpy.types.Material],
    textures_dir: Path,
    tex_size: int,
    cage_extrusion: float,
    normal_format: str,
) -> dict[str, float]:
    timings: dict[str, float] = {}
    bake_margin = max(4, tex_size // 128)

    bake_settings = scene.render.bake
    bake_settings.use_selected_to_active = True
    bake_settings.cage_extrusion = cage_extrusion
    bake_settings.max_ray_distance = cage_extrusion * 4.0
    bake_settings.margin = bake_margin
    bake_settings.margin_type = "EXTEND"
    bake_settings.use_clear = True

    # Setup temporary target material on LowPoly.
    target_mat = bpy.data.materials.new(name="_BakeTarget")
    target_nt = _ensure_material_node_tree(target_mat)
    target_nt.nodes.clear()
    tex_node = target_nt.nodes.new("ShaderNodeTexImage")
    target_nt.nodes.active = tex_node
    tex_node.select = True
    low.data.materials.clear()
    low.data.materials.append(target_mat)

    def _run_bake(img: bpy.types.Image, bake_type: str, samples: int, normal_space: str = "TANGENT") -> float:
        tex_node.image = img
        for n in target_nt.nodes:
            n.select = (n == tex_node)
        tex_node.select = True
        target_nt.nodes.active = tex_node
        scene.cycles.samples = samples
        select_only([high, low], active=low)
        t0 = time.monotonic()
        if bake_type == "NORMAL":
            bpy.ops.object.bake(
                type="NORMAL",
                normal_space=normal_space,
                margin=bake_margin,
                use_selected_to_active=True,
                cage_extrusion=cage_extrusion,
                max_ray_distance=cage_extrusion * 4.0,
                use_clear=True,
            )
        else:
            bpy.ops.object.bake(
                type=bake_type,
                margin=bake_margin,
                use_selected_to_active=True,
                cage_extrusion=cage_extrusion,
                max_ray_distance=cage_extrusion * 4.0,
                use_clear=True,
            )
        return time.monotonic() - t0

    # 1. BaseColor (sRGB) via unlit Emission route (preserves metallic albedos!).
    bc_img = _create_bake_image("bake_basecolor", tex_size, "sRGB", False, (0.0, 0.0, 0.0, 1.0))
    restore = _reroute_input_to_emission(high_mats, "Base Color", scalar_mode=False)
    try:
        timings["basecolor_s"] = round(_run_bake(bc_img, "EMIT", samples=4), 3)
    finally:
        _restore_emission_reroute(restore)
    _save_image_png(bc_img, textures_dir / "basecolor.png")

    # 2. Roughness (Non-Color) -> ORM.G
    rough_img = _create_bake_image("bake_roughness", tex_size, "Non-Color", True, (0.5, 0.5, 0.5, 1.0))
    timings["roughness_s"] = round(_run_bake(rough_img, "ROUGHNESS", samples=4), 3)
    rough_ch = np.clip(_image_to_numpy(rough_img)[..., 0], 0.0, 1.0)

    # 3. Metallic (Non-Color) -> ORM.B via Emission route
    metal_img = _create_bake_image("bake_metallic", tex_size, "Non-Color", True, (0.0, 0.0, 0.0, 1.0))
    restore = _reroute_input_to_emission(high_mats, "Metallic", scalar_mode=True)
    try:
        timings["metallic_s"] = round(_run_bake(metal_img, "EMIT", samples=4), 3)
    finally:
        _restore_emission_reroute(restore)
    metal_ch = np.clip(_image_to_numpy(metal_img)[..., 0], 0.0, 1.0)

    # 4. Ambient Occlusion (Non-Color) -> ORM.R
    ao_img = _create_bake_image("bake_ao", tex_size, "Non-Color", True, (1.0, 1.0, 1.0, 1.0))
    timings["ao_s"] = round(_run_bake(ao_img, "AO", samples=24), 3)
    ao_ch = np.clip(_image_to_numpy(ao_img)[..., 0], 0.0, 1.0)

    # 5. Tangent-Space Normal (Non-Color)
    normal_img = _create_bake_image("bake_normal", tex_size, "Non-Color", True, (0.5, 0.5, 1.0, 1.0))
    timings["normal_s"] = round(_run_bake(normal_img, "NORMAL", samples=8, normal_space="TANGENT"), 3)
    if normal_format == "directx":
        n_arr = _image_to_numpy(normal_img)
        n_arr[..., 1] = np.clip(1.0 - n_arr[..., 1], 0.0, 1.0)
        normal_img.pixels.foreach_set(n_arr.ravel())
    _save_image_png(normal_img, textures_dir / "normal.png")

    # 6. Pack ORM (R=AO, G=Roughness, B=Metallic)
    t_pack = time.monotonic()
    orm_arr = np.empty((tex_size, tex_size, 4), dtype=np.float32)
    orm_arr[..., 0] = ao_ch
    orm_arr[..., 1] = rough_ch
    orm_arr[..., 2] = metal_ch
    orm_arr[..., 3] = 1.0
    orm_img = _create_bake_image("bake_orm", tex_size, "Non-Color", False, (1.0, 0.5, 0.0, 1.0))
    orm_img.pixels.foreach_set(orm_arr.ravel())
    _save_image_png(orm_img, textures_dir / "orm.png")
    timings["orm_pack_s"] = round(time.monotonic() - t_pack, 3)

    # Cleanup temporary baking material and in-memory images.
    low.data.materials.clear()
    bpy.data.materials.remove(target_mat, do_unlink=True)
    for img in (bc_img, rough_img, metal_img, ao_img, normal_img, orm_img):
        bpy.data.images.remove(img, do_unlink=True)

    return timings


def build_asset_pbr_material(low: bpy.types.Object, textures_dir: Path) -> bpy.types.Material:
    mat = bpy.data.materials.new(name="AssetPBR")
    nt = _ensure_material_node_tree(mat)
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (600, 0)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (250, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # BaseColor (sRGB)
    bc_path = textures_dir / "basecolor.png"
    bc_img = bpy.data.images.load(str(bc_path), check_existing=False)
    bc_img.name = "basecolor"
    bc_img.colorspace_settings.name = "sRGB"
    bc_node = nt.nodes.new("ShaderNodeTexImage")
    bc_node.image = bc_img
    bc_node.location = (-400, 260)
    nt.links.new(bc_node.outputs["Color"], bsdf.inputs["Base Color"])

    # Normal (Non-Color)
    nm_path = textures_dir / "normal.png"
    nm_img = bpy.data.images.load(str(nm_path), check_existing=False)
    nm_img.name = "normal"
    nm_img.colorspace_settings.name = "Non-Color"
    nm_node = nt.nodes.new("ShaderNodeTexImage")
    nm_node.image = nm_img
    nm_node.location = (-400, -320)
    nm_map = nt.nodes.new("ShaderNodeNormalMap")
    nm_map.space = "TANGENT"
    nm_map.location = (-80, -320)
    nt.links.new(nm_node.outputs["Color"], nm_map.inputs["Color"])
    nt.links.new(nm_map.outputs["Normal"], bsdf.inputs["Normal"])

    # Packed ORM (R=AO, G=Roughness, B=Metallic)
    orm_path = textures_dir / "orm.png"
    orm_img = bpy.data.images.load(str(orm_path), check_existing=False)
    orm_img.name = "orm"
    orm_img.colorspace_settings.name = "Non-Color"
    orm_node = nt.nodes.new("ShaderNodeTexImage")
    orm_node.image = orm_img
    orm_node.location = (-400, -40)

    sep = nt.nodes.new("ShaderNodeSeparateColor")
    sep.mode = "RGB"
    sep.location = (-80, -40)
    nt.links.new(orm_node.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

    ng = bpy.data.node_groups.get("glTF Material Output")
    if ng is None:
        ng = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
    if not any(
        item.item_type == "SOCKET" and item.in_out == "INPUT" and item.name == "Occlusion"
        for item in ng.interface.items_tree
    ):
        ng.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")

    gltf_out = nt.nodes.new("ShaderNodeGroup")
    gltf_out.node_tree = ng
    gltf_out.location = (250, -300)
    nt.links.new(sep.outputs["Red"], gltf_out.inputs["Occlusion"])

    low.data.materials.clear()
    low.data.materials.append(mat)
    return mat


def main() -> int:
    t_total = time.monotonic()
    args = parse_args()
    input_path = Path(args.input).resolve()
    out_dir = Path(args.out_dir).resolve()
    textures_dir = out_dir / "textures"
    textures_dir.mkdir(parents=True, exist_ok=True)

    clear_scene()
    scene = bpy.context.scene
    cycles_device, cycles_backend = configure_cycles(scene)

    high = import_and_join_highpoly(input_path)
    cleanup_stats = clean_highpoly(high)
    high_faces = len(high.data.polygons)
    high_tris = mesh_tri_count(high.data)
    high_verts = len(high.data.vertices)
    _bmin, _bmax, _size, bbox_diag = world_bbox(high)
    if bbox_diag <= 1e-6:
        raise RuntimeError("Imported mesh has zero bounding-box diagonal.")

    # Duplicate HighPoly -> LowPoly and keep a clean backup mesh in case Voxel/fallback runs.
    high_backup_mesh = high.data.copy()
    low = high.copy()
    low.data = high.data.copy()
    low.name = "LowPoly"
    low.data.name = "LowPoly"
    low.data.materials.clear()
    scene.collection.objects.link(low)

    # Resolve topology mode.
    if args.topology == "auto":
        resolved_mode = "quads" if args.rig_mode != "none" else "tris"
    else:
        resolved_mode = args.topology

    t_retopo = time.monotonic()
    if resolved_mode == "quads":
        topology_used = retopologize_quads(low, high_backup_mesh, args.faces, bbox_diag, args.symmetry)
    else:
        topology_used = retopologize_tris(low, args.faces)
    retopo_s = round(time.monotonic() - t_retopo, 3)

    bpy.data.meshes.remove(high_backup_mesh, do_unlink=True)

    t_uv = time.monotonic()
    uv_stats = unwrap_single_atlas_uv0(low, args.tex_size)
    uv_s = round(time.monotonic() - t_uv, 3)

    high_mats = prepare_highpoly_materials(high)
    cage_extrusion = args.cage_extrusion if args.cage_extrusion > 0.0 else 0.03 * bbox_diag

    bake_timings = bake_pbr_channels(
        scene=scene,
        high=high,
        low=low,
        high_mats=high_mats,
        textures_dir=textures_dir,
        tex_size=args.tex_size,
        cage_extrusion=cage_extrusion,
        normal_format=args.normal_format,
    )

    build_asset_pbr_material(low, textures_dir)

    # Delete HighPoly and export LowPoly cleanly.
    bpy.data.objects.remove(high, do_unlink=True)
    low.name = "Asset"
    low.data.name = "Asset"
    select_only([low], active=low)

    low_glb = out_dir / "low.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(low_glb),
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_tangents=True,
        export_materials="EXPORT",
        export_image_format="AUTO",
    )

    low_faces = len(low.data.polygons)
    low_tris = mesh_tri_count(low.data)
    low_verts = len(low.data.vertices)
    quad_faces = sum(1 for p in low.data.polygons if len(p.vertices) == 4)
    quad_ratio = round(quad_faces / float(low_faces), 4) if low_faces > 0 else 0.0

    meta = {
        "input": str(input_path),
        "output_glb": str(low_glb),
        "cycles_device": cycles_device,
        "cycles_backend": cycles_backend,
        "topology_requested": args.topology,
        "topology_resolved": resolved_mode,
        "topology_used": topology_used,
        "rig_mode": args.rig_mode,
        "target_faces": args.faces,
        "tex_size": args.tex_size,
        "normal_format": args.normal_format,
        "cage_extrusion": round(float(cage_extrusion), 6),
        "bbox_diag": round(float(bbox_diag), 6),
        "cleanup": cleanup_stats,
        "high_faces": high_faces,
        "high_tris": high_tris,
        "high_verts": high_verts,
        "low_faces": low_faces,
        "low_tris": low_tris,
        "low_verts": low_verts,
        "quad_ratio": quad_ratio,
        "uv_stats": uv_stats,
        "textures": {
            "basecolor": str(textures_dir / "basecolor.png"),
            "normal": str(textures_dir / "normal.png"),
            "orm": str(textures_dir / "orm.png"),
        },
        "timings_s": {
            "retopo_s": retopo_s,
            "uv_unwrap_s": uv_s,
            **bake_timings,
            "total_s": round(time.monotonic() - t_total, 3),
        },
    }
    (out_dir / "bake_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
