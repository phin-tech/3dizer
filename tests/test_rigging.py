"""Unit & integration tests for Stage 4 rigging (Blender 5.3.1 + glTF validation)."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
STAGE_04 = REPO_ROOT / "scripts" / "04_rig.py"
B_POSTPROCESS = REPO_ROOT / "scripts" / "blender" / "b_postprocess_rig.py"
HUMANOID_SPEC = REPO_ROOT / "assets" / "rigs" / "godot_humanoid.json"
BLENDER_BIN = os.environ.get("BLENDER_BIN", "/opt/homebrew/bin/blender")
PYTHON_BIN = "/opt/homebrew/bin/python3"

CORE_HUMANOID_BONES = [
    "Root",
    "Hips",
    "Spine",
    "Chest",
    "UpperChest",
    "Neck",
    "Head",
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
]

CORE_QUADRUPED_BONES = [
    "Root",
    "Hips",
    "Spine",
    "Chest",
    "Neck",
    "Head",
    "Tail1",
    "Tail2",
    "FrontLeftUpperLeg",
    "FrontLeftLowerLeg",
    "FrontLeftFoot",
    "FrontRightUpperLeg",
    "FrontRightLowerLeg",
    "FrontRightFoot",
    "BackLeftUpperLeg",
    "BackLeftLowerLeg",
    "BackLeftFoot",
    "BackRightUpperLeg",
    "BackRightLowerLeg",
    "BackRightFoot",
]


def read_glb_json(glb_path: Path) -> dict:
    """Parse the JSON chunk from a binary glTF 2.0 (.glb) file."""
    data = glb_path.read_bytes()
    magic, version, total_len = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF":
        raise AssertionError(f"Invalid GLB magic: {magic!r}")
    if version != 2:
        raise AssertionError(f"Unexpected glTF version: {version}")
    if total_len != len(data):
        raise AssertionError(f"GLB length mismatch: header={total_len}, actual={len(data)}")

    chunk_len, chunk_type = struct.unpack_from("<I4s", data, 12)
    if chunk_type != b"JSON":
        raise AssertionError(f"First GLB chunk is not JSON: {chunk_type!r}")
    json_bytes = data[20 : 20 + chunk_len]
    return json.loads(json_bytes.decode("utf-8"))


def _get_skin_joint_names(gltf: dict) -> list[str]:
    nodes = gltf.get("nodes", [])
    skins = gltf.get("skins", [])
    if not skins:
        return []
    return [nodes[idx].get("name", "") for idx in skins[0].get("joints", [])]


def _get_node_world_translations(gltf: dict) -> dict[str, tuple[float, float, float]]:
    """Compute approximate world translations for nodes (assuming unit scale, identity rotations where absent)."""
    nodes = gltf.get("nodes", [])
    parent_of: dict[int, int] = {}
    for i, node in enumerate(nodes):
        for ch in node.get("children", []):
            parent_of[ch] = i

    cache: dict[int, tuple[float, float, float]] = {}

    def _pos(idx: int) -> tuple[float, float, float]:
        if idx in cache:
            return cache[idx]
        t = nodes[idx].get("translation", [0.0, 0.0, 0.0])
        if idx in parent_of:
            pt = _pos(parent_of[idx])
            res = (pt[0] + t[0], pt[1] + t[1], pt[2] + t[2])
        else:
            res = (t[0], t[1], t[2])
        cache[idx] = res
        return res

    return {nodes[i].get("name", f"node_{i}"): _pos(i) for i in range(len(nodes))}


def _run_blender_fixture(script_body: str, out_glb: Path) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(script_body)
        script_path = Path(tf.name)
    try:
        res = subprocess.run(
            [
                BLENDER_BIN,
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                str(script_path),
                "--",
                str(out_glb),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise AssertionError(
                f"Blender fixture script failed (exit {res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )
    finally:
        script_path.unlink(missing_ok=True)


HUMANOID_FIXTURE_SCRIPT = r"""
import math
import sys
import bpy
from mathutils import Euler, Vector

out_path = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)

mat = bpy.data.materials.new(name="HeroMat")
mat.use_nodes = True
bsdf = mat.node_tree.nodes.get("Principled BSDF")
bsdf.inputs["Base Color"].default_value = (0.25, 0.55, 0.85, 1.0)
bsdf.inputs["Roughness"].default_value = 0.6

parts = []

def add_box(name, loc, scale, rot_deg=(0, 0, 0)):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    obj.rotation_euler = Euler([math.radians(a) for a in rot_deg], 'XYZ')
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    parts.append(obj)
    return obj

# Canonical humanoid facing Blender -Y (glTF +Z), height ~1.80 m, A-pose arms angled 40 deg down.
# Feet & toes pointing -Y.
add_box("Torso", (0.0, 0.0, 1.15), (0.34, 0.22, 0.56))
add_box("Pelvis", (0.0, 0.0, 0.86), (0.32, 0.20, 0.16))
add_box("Neck", (0.0, 0.0, 1.49), (0.11, 0.11, 0.12))
add_box("Head", (0.0, 0.0, 1.66), (0.20, 0.22, 0.26))

# Left (+X) and Right (-X) legs.
for side in (1.0, -1.0):
    add_box(f"UpperLeg_{side}", (side * 0.10, 0.0, 0.62), (0.12, 0.12, 0.38))
    add_box(f"LowerLeg_{side}", (side * 0.10, 0.0, 0.26), (0.10, 0.10, 0.36))
    add_box(f"Foot_{side}", (side * 0.10, -0.06, 0.045), (0.10, 0.24, 0.09))

# A-pose arms angled 40 degrees below horizontal.
arm_angle_rad = math.radians(40.0)
arm_len = 0.62
shoulder_x = 0.19
shoulder_z = 1.38
for side in (1.0, -1.0):
    cx = side * (shoulder_x + 0.5 * arm_len * math.cos(arm_angle_rad))
    cz = shoulder_z - 0.5 * arm_len * math.sin(arm_angle_rad)
    rot_y = side * 40.0  # +40 deg tilts +X arm downward (-Z), -40 deg tilts -X arm downward
    add_box(f"Arm_{side}", (cx, 0.0, cz), (arm_len, 0.095, 0.095), rot_deg=(0.0, rot_y, 0.0))

# Join all boxes into one multi-part mesh (great stress test for bone-heat fallback too!).
bpy.ops.object.select_all(action='DESELECT')
for p in parts:
    p.select_set(True)
bpy.context.view_layer.objects.active = parts[0]
bpy.ops.object.join()
hero = bpy.context.active_object
hero.name = "HeroMesh"
hero.data.materials.append(mat)

# Shift so floor is at z = 0.
min_z = min((hero.matrix_world @ v.co).z for v in hero.data.vertices)
hero.location.z -= min_z
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

bpy.ops.export_scene.gltf(filepath=out_path, export_format='GLB', export_yup=True)
"""

QUADRUPED_FIXTURE_SCRIPT = r"""
import sys
import bpy

out_path = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)

mat = bpy.data.materials.new(name="BeastMat")
mat.use_nodes = True
bsdf = mat.node_tree.nodes.get("Principled BSDF")
bsdf.inputs["Base Color"].default_value = (0.55, 0.35, 0.22, 1.0)

parts = []
def add_box(name, loc, scale):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    parts.append(obj)
    return obj

# Quadruped facing -Y (glTF +Z), tail toward +Y.
add_box("Body", (0.0, 0.0, 0.58), (0.36, 0.85, 0.32))
add_box("Neck", (0.0, -0.48, 0.72), (0.18, 0.22, 0.24))
add_box("Head", (0.0, -0.66, 0.82), (0.20, 0.28, 0.20))
add_box("Tail", (0.0, 0.58, 0.64), (0.08, 0.42, 0.08))

for sx in (1.0, -1.0):
    for sy in (-1.0, 1.0):
        add_box(f"Leg_{sx}_{sy}", (sx * 0.14, sy * 0.32, 0.24), (0.09, 0.09, 0.48))

bpy.ops.object.select_all(action='DESELECT')
for p in parts:
    p.select_set(True)
bpy.context.view_layer.objects.active = parts[0]
bpy.ops.object.join()
beast = bpy.context.active_object
beast.name = "BeastMesh"
beast.data.materials.append(mat)

min_z = min((beast.matrix_world @ v.co).z for v in beast.data.vertices)
beast.location.z -= min_z
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

bpy.ops.export_scene.gltf(filepath=out_path, export_format='GLB', export_yup=True)
"""

MIXAMO_OVERWEIGHT_FIXTURE_SCRIPT = r"""
import sys
import bpy
from mathutils import Vector

out_path = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)

# Simple cylinder-like mesh with 6 Mixamo-named bones and ALL 6 weights assigned per vertex.
bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=0.4, location=(0.0, 0.0, 1.0))
mesh_obj = bpy.context.active_object
mesh_obj.name = "MixamoMesh"

arm_data = bpy.data.armatures.new("Armature")
arm_obj = bpy.data.objects.new("Armature", arm_data)
bpy.context.scene.collection.objects.link(arm_obj)
bpy.ops.object.select_all(action='DESELECT')
arm_obj.select_set(True)
bpy.context.view_layer.objects.active = arm_obj
bpy.ops.object.mode_set(mode='EDIT')

bone_specs = [
    ("mixamorig:Hips", None, (0.0, 0.0, 0.9), (0.0, 0.0, 1.05)),
    ("mixamorig:Spine", "mixamorig:Hips", (0.0, 0.0, 1.05), (0.0, 0.0, 1.25)),
    ("mixamorig:LeftArm", "mixamorig:Spine", (0.15, 0.0, 1.2), (0.35, 0.0, 1.2)),
    ("mixamorig:LeftForeArm", "mixamorig:LeftArm", (0.35, 0.0, 1.2), (0.55, 0.0, 1.2)),
    ("mixamorig:LeftUpLeg", "mixamorig:Hips", (0.1, 0.0, 0.9), (0.1, 0.0, 0.5)),
    ("mixamorig:LeftLeg", "mixamorig:LeftUpLeg", (0.1, 0.0, 0.5), (0.1, 0.0, 0.1)),
]
ebs = arm_data.edit_bones
for name, parent, h, t in bone_specs:
    eb = ebs.new(name)
    eb.head = Vector(h)
    eb.tail = Vector(t)
    eb.use_deform = True
    if parent:
        eb.parent = ebs[parent]

bpy.ops.object.mode_set(mode='OBJECT')

mesh_obj.parent = arm_obj
mod = mesh_obj.modifiers.new("Armature", type='ARMATURE')
mod.object = arm_obj

raw_weights = [0.30, 0.25, 0.20, 0.12, 0.08, 0.05]
for (name, _, _, _), w in zip(bone_specs, raw_weights):
    vg = mesh_obj.vertex_groups.new(name=name)
    vg.add([v.index for v in mesh_obj.data.vertices], w, 'REPLACE')

bpy.ops.export_scene.gltf(
    filepath=out_path,
    export_format='GLB',
    export_yup=True,
    export_skins=True,
    export_all_influences=True,
    export_def_bones=True,
    export_leaf_bone=False,
)
"""


@unittest.skipUnless(Path(BLENDER_BIN).is_file(), f"Blender not found at {BLENDER_BIN}")
class TestStage4Rigging(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_humanoid_apose_rig_and_anim(self) -> None:
        low_glb = self.tmp / "hero_apose.glb"
        _run_blender_fixture(HUMANOID_FIXTURE_SCRIPT, low_glb)

        out_dir = self.tmp / "04_rig_humanoid"
        res = subprocess.run(
            [
                PYTHON_BIN,
                str(STAGE_04),
                "--input",
                str(low_glb),
                "--out-dir",
                str(out_dir),
                "--rig",
                "humanoid",
                "--test-anim",
                "--blender-bin",
                BLENDER_BIN,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")

        rigged_glb = out_dir / "rigged.glb"
        meta = json.loads((out_dir / "rig_meta.json").read_text(encoding="utf-8"))
        landmarks = json.loads((out_dir / "landmarks.json").read_text(encoding="utf-8"))
        self.assertTrue(rigged_glb.is_file())

        gltf = read_glb_json(rigged_glb)

        # 1. Exact SkeletonProfileHumanoid bones present, zero *_end leaf bones.
        skins = gltf.get("skins", [])
        self.assertTrue(skins, "Expected skins array in rigged.glb")
        joint_names = _get_skin_joint_names(gltf)
        for bone_name in CORE_HUMANOID_BONES:
            self.assertIn(bone_name, joint_names, f"Missing Godot humanoid bone: {bone_name}")
        end_bones = [n for n in joint_names if n.endswith("_end")]
        self.assertEqual(end_bones, [], f"Unexpected leaf bones exported: {end_bones}")

        # 2. GPU skinning invariants: JOINTS_0/WEIGHTS_0 present, NO JOINTS_1/WEIGHTS_1.
        prim = gltf["meshes"][0]["primitives"][0]
        attrs = prim["attributes"]
        self.assertIn("JOINTS_0", attrs)
        self.assertIn("WEIGHTS_0", attrs)
        self.assertNotIn("JOINTS_1", attrs, "Exceeded 4 bone influences per vertex!")
        self.assertNotIn("WEIGHTS_1", attrs, "Exceeded 4 bone influences per vertex!")

        self.assertEqual(meta["unweighted_vertices"], 0)
        self.assertLessEqual(meta["max_influences"], 4)
        self.assertEqual(meta["core_bone_coverage"], 1.0)

        # 3. Verify A-pose arm tracking (monotonic outward + downward along Blender +X/-Z).
        lm_bones = landmarks["bones"]
        l_ua = lm_bones["LeftUpperArm"]["head"]
        l_la = lm_bones["LeftLowerArm"]["head"]
        l_hh = lm_bones["LeftHand"]["head"]
        self.assertLess(l_ua[0], l_la[0], f"LeftLowerArm X should be outward from LeftUpperArm: {l_ua} vs {l_la}")
        self.assertLess(l_la[0], l_hh[0], f"LeftHand X should be outward from LeftLowerArm: {l_la} vs {l_hh}")
        self.assertGreater(l_ua[2], l_la[2], f"LeftLowerArm Z should slope below LeftUpperArm: {l_ua} vs {l_la}")
        self.assertGreater(l_la[2], l_hh[2], f"LeftHand Z should slope below LeftLowerArm: {l_la} vs {l_hh}")
        self.assertLess(
            l_hh[2],
            l_ua[2] - 0.10,
            f"Expected A-pose left arm to slope downward, got {l_ua} -> {l_hh}",
        )
        self.assertGreater(l_ua[0], 0.0, "Expected LeftUpperArm on +X side in Blender")
        self.assertLess(
            lm_bones["RightUpperArm"]["head"][0],
            0.0,
            "Expected RightUpperArm on -X side in Blender",
        )
        self.assertAlmostEqual(lm_bones["LeftUpperLeg"]["head"][0], lm_bones["LeftLowerLeg"]["head"][0], delta=0.05)

        # 4. Animation rig_test-loop present.
        anim_names = [a.get("name") for a in gltf.get("animations", [])]
        self.assertIn("rig_test-loop", anim_names, f"Missing rig_test-loop in {anim_names}")

        # 5. Material preserved.
        materials = gltf.get("materials", [])
        self.assertTrue(materials, "Expected PBR material to be preserved")
        self.assertEqual(materials[0].get("name"), "HeroMat")

    def test_quadruped_rig_and_anim(self) -> None:
        low_glb = self.tmp / "beast.glb"
        _run_blender_fixture(QUADRUPED_FIXTURE_SCRIPT, low_glb)

        out_dir = self.tmp / "04_rig_quadruped"
        res = subprocess.run(
            [
                PYTHON_BIN,
                str(STAGE_04),
                "--input",
                str(low_glb),
                "--out-dir",
                str(out_dir),
                "--rig",
                "quadruped",
                "--test-anim",
                "--blender-bin",
                BLENDER_BIN,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")

        gltf = read_glb_json(out_dir / "rigged.glb")
        meta = json.loads((out_dir / "rig_meta.json").read_text(encoding="utf-8"))

        joint_names = _get_skin_joint_names(gltf)
        for bone_name in CORE_QUADRUPED_BONES:
            self.assertIn(bone_name, joint_names, f"Missing quadruped bone: {bone_name}")
        self.assertEqual([n for n in joint_names if n.endswith("_end")], [])

        attrs = gltf["meshes"][0]["primitives"][0]["attributes"]
        self.assertIn("JOINTS_0", attrs)
        self.assertIn("WEIGHTS_0", attrs)
        self.assertNotIn("JOINTS_1", attrs)
        self.assertEqual(meta["unweighted_vertices"], 0)
        self.assertLessEqual(meta["max_influences"], 4)

        anim_names = [a.get("name") for a in gltf.get("animations", [])]
        self.assertIn("rig_test-loop", anim_names, f"Missing rig_test-loop in {anim_names}")
        self.assertEqual(gltf["materials"][0].get("name"), "BeastMat")

    def test_postprocess_remap_and_weight_clamp(self) -> None:
        raw_glb = self.tmp / "mixamo_6w.glb"
        _run_blender_fixture(MIXAMO_OVERWEIGHT_FIXTURE_SCRIPT, raw_glb)

        # Sanity-check fixture really starts with >4 influences (JOINTS_1 present).
        raw_gltf = read_glb_json(raw_glb)
        self.assertIn("JOINTS_1", raw_gltf["meshes"][0]["primitives"][0]["attributes"])

        out_glb = self.tmp / "postprocessed.glb"
        meta_out = self.tmp / "pp_meta.json"
        res = subprocess.run(
            [
                BLENDER_BIN,
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                str(B_POSTPROCESS),
                "--",
                "--input",
                str(raw_glb),
                "--output",
                str(out_glb),
                "--rig-spec",
                str(HUMANOID_SPEC),
                "--meta-out",
                str(meta_out),
                "--remap-humanoid",
                "--test-anim",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")

        gltf = read_glb_json(out_glb)
        meta = json.loads(meta_out.read_text(encoding="utf-8"))

        joint_names = _get_skin_joint_names(gltf)
        for expected in ("Root", "Hips", "Spine", "LeftUpperArm", "LeftLowerArm", "LeftUpperLeg", "LeftLowerLeg"):
            self.assertIn(expected, joint_names, f"Expected remapped bone {expected} in {joint_names}")
        self.assertNotIn("mixamorig:Hips", joint_names)
        self.assertNotIn("mixamorig:LeftForeArm", joint_names)

        attrs = gltf["meshes"][0]["primitives"][0]["attributes"]
        self.assertIn("JOINTS_0", attrs)
        self.assertIn("WEIGHTS_0", attrs)
        self.assertNotIn("JOINTS_1", attrs, "Postprocessor failed to clamp <=4 influences!")
        self.assertEqual(meta["unweighted_vertices"], 0)
        self.assertLessEqual(meta["max_influences"], 4)
        self.assertEqual(meta["root_bones"], ["Root"])
        self.assertIn("rig_test-loop", [a.get("name") for a in gltf.get("animations", [])])

    def test_humanoid_fingers_and_landmark_override(self) -> None:
        low_glb = self.tmp / "hero_apose.glb"
        _run_blender_fixture(HUMANOID_FIXTURE_SCRIPT, low_glb)

        override_path = self.tmp / "override.json"
        override_path.write_text(json.dumps({"Head": {"head": [0.0, 0.01, 1.56], "tail": [0.0, 0.01, 1.77]}}), encoding="utf-8")

        out_dir = self.tmp / "04_rig_fingers"
        res = subprocess.run(
            [
                PYTHON_BIN,
                str(STAGE_04),
                "--input",
                str(low_glb),
                "--out-dir",
                str(out_dir),
                "--rig",
                "humanoid",
                "--fingers",
                "--landmarks",
                str(override_path),
                "--blender-bin",
                BLENDER_BIN,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")

        gltf = read_glb_json(out_dir / "rigged.glb")
        joint_names = _get_skin_joint_names(gltf)
        self.assertIn("LeftThumbMetacarpal", joint_names)
        self.assertIn("RightLittleDistal", joint_names)

        landmarks = json.loads((out_dir / "landmarks.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(landmarks["bones"]["Head"]["tail"][2], 1.77, places=4)


if __name__ == "__main__":
    unittest.main()
