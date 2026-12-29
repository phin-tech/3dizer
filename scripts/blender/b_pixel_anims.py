"""Procedural pose-to-pose starter animations & external clip retargeter for Stage 6.

Designed for Blender 5.x (NO ``action.fcurves`` usage; uses ``rotation_quaternion``
and ``location`` keyframes directly on pose bones). All bone rotations are specified
in character/armature space (``+X`` left, ``-Y`` front, ``+Z`` up) and conjugated
through each bone's ``matrix_local`` so limbs swing identically regardless of bone
roll or A-pose/T-pose rest geometry.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import bpy
from mathutils import Euler, Matrix, Quaternion, Vector


DEFAULT_HUMANOID_CLIPS: tuple[str, ...] = ("idle", "walk", "run", "jump", "slash", "hurt")
DEFAULT_QUADRUPED_CLIPS: tuple[str, ...] = ("idle", "walk", "run", "bite", "hurt")


def _detect_rig_type(arm_obj: bpy.types.Object) -> str:
    names = {b.name for b in arm_obj.data.bones}
    if {"FrontLeftUpperLeg", "BackRightUpperLeg"}.issubset(names):
        return "quadruped"
    if {"LeftUpperArm", "RightUpperArm", "LeftUpperLeg", "RightUpperLeg"}.issubset(names):
        return "humanoid"
    if {"LeftUpperLeg", "RightUpperLeg"}.issubset(names):
        return "humanoid"
    return "generic"


def _arm_rest_drop_deg(arm_obj: bpy.types.Object, bone_name: str, target_down_deg: float = 62.0) -> float:
    """Compute how many degrees downward to rotate an arm bone so it hangs naturally."""
    bone = arm_obj.data.bones.get(bone_name)
    if bone is None:
        return 0.0
    vec = bone.tail_local - bone.head_local
    horiz = math.hypot(vec.x, vec.y)
    cur_down = math.degrees(math.atan2(-vec.z, horiz))
    return max(0.0, target_down_deg - cur_down)


def _char_to_local_quat(bone: bpy.types.Bone, char_rot_3x3: Matrix) -> Quaternion:
    """Convert a 3x3 rotation in armature/character space into a bone's local delta quat."""
    rest = bone.matrix_local.to_3x3()
    try:
        rest_inv = rest.inverted()
    except ValueError:
        return Quaternion((1.0, 0.0, 0.0, 0.0))
    return (rest_inv @ char_rot_3x3 @ rest).to_quaternion()


def _char_to_local_vec(bone: bpy.types.Bone, char_vec: Vector) -> Vector:
    """Convert a translation vector in armature/character space into a bone's local space."""
    rest = bone.matrix_local.to_3x3()
    try:
        return rest.inverted() @ char_vec
    except ValueError:
        return char_vec.copy()


def _rot_xyz(rx_deg: float = 0.0, ry_deg: float = 0.0, rz_deg: float = 0.0) -> Matrix:
    """Armature-space rotation matrix (degrees).

    In Blender character space (+X left, -Y front, +Z up):
    - ``rx > 0`` pitches upward vectors (+Z spine/head) forward toward -Y,
      and pitches downward vectors (-Z legs/hanging arms) backward toward +Y.
      So to swing a leg/arm FORWARD toward -Y, pass ``rx < 0``.
    - ``ry > 0`` rolls LeftUpperArm (+X) downward toward -Z.
      So to roll RightUpperArm (-X) downward toward -Z, pass ``ry < 0``.
    - ``rz > 0`` turns front (-Y) toward character's left (+X).
    """
    return Euler((math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)), "XYZ").to_matrix()


def _init_action(arm_obj: bpy.types.Object, name: str) -> bpy.types.Action:
    existing = bpy.data.actions.get(name)
    if existing is not None:
        bpy.data.actions.remove(existing, do_unlink=True)
    arm_obj.animation_data_create()
    act = bpy.data.actions.new(name=name)
    act.use_fake_user = True
    arm_obj.animation_data.action = act
    return act


def _reset_pose(arm_obj: bpy.types.Object) -> None:
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
        pb.location = Vector((0.0, 0.0, 0.0))
        pb.scale = Vector((1.0, 1.0, 1.0))


def _set_rot(
    arm_obj: bpy.types.Object,
    bone_name: str,
    char_rot: Matrix,
    frame: int,
) -> None:
    pb = arm_obj.pose.bones.get(bone_name)
    if pb is None:
        return
    pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = _char_to_local_quat(pb.bone, char_rot)
    pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)


def _set_hips_loc(
    arm_obj: bpy.types.Object,
    dx: float,
    dy: float,
    dz: float,
    frame: int,
) -> None:
    pb = arm_obj.pose.bones.get("Hips")
    if pb is None:
        return
    pb.location = _char_to_local_vec(pb.bone, Vector((dx, dy, dz)))
    pb.keyframe_insert(data_path="location", frame=frame)


def _arm_rot(swing_fwd_deg: float, drop_deg: float, side: float, flare_deg: float = 0.0) -> Matrix:
    """Rotate Left (side=+1) or Right (side=-1) arm: drop from rest, then swing forward (-Y)."""
    # side=+1 (left, +X): positive ry drops toward -Z; flare outward reduces drop.
    # side=-1 (right, -X): negative ry drops toward -Z; flare outward reduces drop.
    net_drop = side * (drop_deg - flare_deg)
    return _rot_xyz(rx_deg=-swing_fwd_deg) @ _rot_xyz(ry_deg=net_drop)


def _build_humanoid_clip(
    arm_obj: bpy.types.Object,
    clip_name: str,
    char_height: float,
) -> dict[str, Any]:
    """Synthesize one snappy pose-to-pose humanoid clip onto ``arm_obj``."""
    _reset_pose(arm_obj)
    act = _init_action(arm_obj, clip_name)
    l_drop = _arm_rest_drop_deg(arm_obj, "LeftUpperArm", target_down_deg=64.0)
    r_drop = _arm_rest_drop_deg(arm_obj, "RightUpperArm", target_down_deg=64.0)
    h = max(char_height, 0.2)

    if clip_name == "idle":
        n_frames = 6
        loop = True
        for f in range(1, n_frames + 1):
            phase = 2.0 * math.pi * (f - 1) / float(n_frames)
            breath = math.sin(phase)
            sway = math.cos(phase)
            _set_hips_loc(arm_obj, 0.0, 0.0, 0.008 * h * breath, f)
            _set_rot(arm_obj, "Hips", _rot_xyz(rx_deg=1.5 * breath, rz_deg=1.5 * sway), f)
            _set_rot(arm_obj, "Spine", _rot_xyz(rx_deg=2.0 + 2.5 * breath), f)
            _set_rot(arm_obj, "Chest", _rot_xyz(rx_deg=-1.5 * breath, rz_deg=-1.5 * sway), f)
            _set_rot(arm_obj, "Head", _rot_xyz(rx_deg=-2.5 * breath, rz_deg=2.0 * sway), f)
            _set_rot(arm_obj, "LeftUpperArm", _arm_rot(4.0 + 3.0 * breath, l_drop, +1.0, flare_deg=4.0 + 2.0 * breath), f)
            _set_rot(arm_obj, "LeftLowerArm", _rot_xyz(rx_deg=-14.0 - 4.0 * breath), f)
            _set_rot(arm_obj, "RightUpperArm", _arm_rot(4.0 - 3.0 * breath, r_drop, -1.0, flare_deg=4.0 + 2.0 * breath), f)
            _set_rot(arm_obj, "RightLowerArm", _rot_xyz(rx_deg=-16.0 - 4.0 * breath), f)
            _set_rot(arm_obj, "LeftUpperLeg", _rot_xyz(rx_deg=-3.0), f)
            _set_rot(arm_obj, "LeftLowerLeg", _rot_xyz(rx_deg=6.0), f)
            _set_rot(arm_obj, "RightUpperLeg", _rot_xyz(rx_deg=2.0), f)
            _set_rot(arm_obj, "RightLowerLeg", _rot_xyz(rx_deg=4.0), f)

    elif clip_name == "walk":
        n_frames = 8
        loop = True
        for f in range(1, n_frames + 1):
            phase = 2.0 * math.pi * (f - 1) / float(n_frames)
            stride = math.sin(phase)
            bob = abs(math.cos(phase))  # peaks at passing poses (0, pi)
            l_leg = 28.0 * stride
            r_leg = -28.0 * stride
            l_knee = max(4.0, 32.0 * max(0.0, -stride) + 12.0 * max(0.0, math.cos(phase)))
            r_knee = max(4.0, 32.0 * max(0.0, stride) + 12.0 * max(0.0, -math.cos(phase)))
            _set_hips_loc(arm_obj, 0.0, 0.0, (0.022 * bob - 0.014) * h, f)
            _set_rot(arm_obj, "Hips", _rot_xyz(rx_deg=4.0, ry_deg=3.0 * stride, rz_deg=-6.0 * stride), f)
            _set_rot(arm_obj, "Spine", _rot_xyz(rx_deg=3.0, rz_deg=5.0 * stride), f)
            _set_rot(arm_obj, "Chest", _rot_xyz(rx_deg=2.0, rz_deg=6.0 * stride), f)
            _set_rot(arm_obj, "Head", _rot_xyz(rx_deg=-3.0, rz_deg=-4.0 * stride), f)
            _set_rot(arm_obj, "LeftUpperLeg", _rot_xyz(rx_deg=-l_leg), f)
            _set_rot(arm_obj, "LeftLowerLeg", _rot_xyz(rx_deg=l_knee), f)
            _set_rot(arm_obj, "LeftFoot", _rot_xyz(rx_deg=-0.35 * l_knee), f)
            _set_rot(arm_obj, "RightUpperLeg", _rot_xyz(rx_deg=-r_leg), f)
            _set_rot(arm_obj, "RightLowerLeg", _rot_xyz(rx_deg=r_knee), f)
            _set_rot(arm_obj, "RightFoot", _rot_xyz(rx_deg=-0.35 * r_knee), f)
            _set_rot(arm_obj, "LeftUpperArm", _arm_rot(-24.0 * stride, l_drop, +1.0, flare_deg=6.0), f)
            _set_rot(arm_obj, "LeftLowerArm", _rot_xyz(rx_deg=-18.0 - 12.0 * max(0.0, -stride)), f)
            _set_rot(arm_obj, "RightUpperArm", _arm_rot(24.0 * stride, r_drop, -1.0, flare_deg=6.0), f)
            _set_rot(arm_obj, "RightLowerArm", _rot_xyz(rx_deg=-18.0 - 12.0 * max(0.0, stride)), f)

    elif clip_name == "run":
        n_frames = 8
        loop = True
        for f in range(1, n_frames + 1):
            phase = 2.0 * math.pi * (f - 1) / float(n_frames)
            stride = math.sin(phase)
            bounce = -math.cos(2.0 * phase)  # energetic double bounce
            l_leg = 44.0 * stride + 6.0
            r_leg = -44.0 * stride + 6.0
            l_knee = max(10.0, 56.0 * max(0.0, -stride) + 26.0 * max(0.0, stride))
            r_knee = max(10.0, 56.0 * max(0.0, stride) + 26.0 * max(0.0, -stride))
            _set_hips_loc(arm_obj, 0.0, 0.0, (0.042 * bounce - 0.015) * h, f)
            _set_rot(arm_obj, "Hips", _rot_xyz(rx_deg=10.0, ry_deg=4.0 * stride, rz_deg=-10.0 * stride), f)
            _set_rot(arm_obj, "Spine", _rot_xyz(rx_deg=8.0, rz_deg=8.0 * stride), f)
            _set_rot(arm_obj, "Chest", _rot_xyz(rx_deg=6.0, rz_deg=9.0 * stride), f)
            _set_rot(arm_obj, "Head", _rot_xyz(rx_deg=-10.0, rz_deg=-6.0 * stride), f)
            _set_rot(arm_obj, "LeftUpperLeg", _rot_xyz(rx_deg=-l_leg), f)
            _set_rot(arm_obj, "LeftLowerLeg", _rot_xyz(rx_deg=l_knee), f)
            _set_rot(arm_obj, "LeftFoot", _rot_xyz(rx_deg=-12.0), f)
            _set_rot(arm_obj, "RightUpperLeg", _rot_xyz(rx_deg=-r_leg), f)
            _set_rot(arm_obj, "RightLowerLeg", _rot_xyz(rx_deg=r_knee), f)
            _set_rot(arm_obj, "RightFoot", _rot_xyz(rx_deg=-12.0), f)
            _set_rot(arm_obj, "LeftUpperArm", _arm_rot(-44.0 * stride, l_drop, +1.0, flare_deg=10.0), f)
            _set_rot(arm_obj, "LeftLowerArm", _rot_xyz(rx_deg=-62.0), f)
            _set_rot(arm_obj, "RightUpperArm", _arm_rot(44.0 * stride, r_drop, -1.0, flare_deg=10.0), f)
            _set_rot(arm_obj, "RightLowerArm", _rot_xyz(rx_deg=-62.0), f)

    elif clip_name == "jump":
        n_frames = 4
        loop = False
        poses = [
            # (hips_dz, torso_rx, l_leg, r_leg, l_knee, r_knee, arm_fwd, arm_flare, elbow)
            (-0.085, 18.0, 28.0, 28.0, 52.0, 52.0, -25.0, 12.0, -35.0),  # 1: crouch anticipation
            (0.115, -6.0, 18.0, -14.0, 22.0, 38.0, 120.0, 26.0, -22.0),  # 2: upward launch
            (0.145, 4.0, 38.0, 22.0, 68.0, 48.0, 92.0, 32.0, -34.0),     # 3: apex tuck
            (-0.035, 12.0, 20.0, 20.0, 36.0, 36.0, 25.0, 18.0, -25.0),   # 4: landing ready
        ]
        for idx, (dz, trx, ll, rl, lk, rk, af, afl, elb) in enumerate(poses, start=1):
            _set_hips_loc(arm_obj, 0.0, 0.0, dz * h, idx)
            _set_rot(arm_obj, "Spine", _rot_xyz(rx_deg=trx), idx)
            _set_rot(arm_obj, "Chest", _rot_xyz(rx_deg=0.4 * trx), idx)
            _set_rot(arm_obj, "Head", _rot_xyz(rx_deg=-0.6 * trx), idx)
            _set_rot(arm_obj, "LeftUpperLeg", _rot_xyz(rx_deg=-ll), idx)
            _set_rot(arm_obj, "RightUpperLeg", _rot_xyz(rx_deg=-rl), idx)
            _set_rot(arm_obj, "LeftLowerLeg", _rot_xyz(rx_deg=lk), idx)
            _set_rot(arm_obj, "RightLowerLeg", _rot_xyz(rx_deg=rk), idx)
            _set_rot(arm_obj, "LeftUpperArm", _arm_rot(af, l_drop, +1.0, flare_deg=afl), idx)
            _set_rot(arm_obj, "RightUpperArm", _arm_rot(af, r_drop, -1.0, flare_deg=afl), idx)
            _set_rot(arm_obj, "LeftLowerArm", _rot_xyz(rx_deg=elb), idx)
            _set_rot(arm_obj, "RightLowerArm", _rot_xyz(rx_deg=elb), idx)

    elif clip_name == "slash":
        n_frames = 6
        loop = False
        poses = [
            # (dz, spine_rx, twist_rz, r_fwd, r_flare, r_elb, l_fwd, l_flare, l_leg, r_leg)
            (-0.025, 6.0, -22.0, 118.0, 38.0, -32.0, -18.0, 20.0, 14.0, -12.0),   # 1: coil wind-up
            (-0.032, 8.0, -32.0, 138.0, 44.0, -48.0, -24.0, 24.0, 18.0, -16.0),   # 2: peak wind-up
            (-0.012, 16.0, 24.0, 52.0, -18.0, -12.0, -35.0, 18.0, 28.0, -24.0),   # 3: fast diagonal slash
            (-0.018, 18.0, 34.0, -18.0, -24.0, -18.0, -42.0, 18.0, 30.0, -24.0),  # 4: follow-through
            (-0.012, 10.0, 18.0, -8.0, -6.0, -22.0, -16.0, 12.0, 16.0, -12.0),    # 5: settle
            (0.0, 2.0, 0.0, 6.0, 4.0, -16.0, 4.0, 4.0, -2.0, 2.0),                # 6: recover
        ]
        for idx, (dz, srx, trz, rf, rfl, relb, lf, lfl, ll, rl) in enumerate(poses, start=1):
            _set_hips_loc(arm_obj, 0.0, -0.04 * h if idx in (3, 4) else 0.0, dz * h, idx)
            _set_rot(arm_obj, "Hips", _rot_xyz(rx_deg=0.3 * srx, rz_deg=0.35 * trz), idx)
            _set_rot(arm_obj, "Spine", _rot_xyz(rx_deg=0.6 * srx, rz_deg=0.45 * trz), idx)
            _set_rot(arm_obj, "Chest", _rot_xyz(rx_deg=0.5 * srx, rz_deg=0.65 * trz), idx)
            _set_rot(arm_obj, "Head", _rot_xyz(rx_deg=-0.4 * srx, rz_deg=-0.5 * trz), idx)
            _set_rot(arm_obj, "RightUpperArm", _arm_rot(rf, r_drop, -1.0, flare_deg=rfl), idx)
            _set_rot(arm_obj, "RightLowerArm", _rot_xyz(rx_deg=relb), idx)
            _set_rot(arm_obj, "LeftUpperArm", _arm_rot(lf, l_drop, +1.0, flare_deg=lfl), idx)
            _set_rot(arm_obj, "LeftLowerArm", _rot_xyz(rx_deg=-26.0), idx)
            _set_rot(arm_obj, "LeftUpperLeg", _rot_xyz(rx_deg=-ll), idx)
            _set_rot(arm_obj, "LeftLowerLeg", _rot_xyz(rx_deg=max(4.0, 1.3 * abs(ll))), idx)
            _set_rot(arm_obj, "RightUpperLeg", _rot_xyz(rx_deg=-rl), idx)
            _set_rot(arm_obj, "RightLowerLeg", _rot_xyz(rx_deg=max(4.0, 0.8 * abs(rl))), idx)

    elif clip_name == "hurt":
        n_frames = 3
        loop = False
        poses = [
            # (dy_back, dz, torso_rx_back, head_rx_back, arm_flare, arm_fwd)
            (0.055, -0.025, -24.0, -26.0, 42.0, -22.0),  # 1: sharp recoil
            (0.032, -0.015, -14.0, -14.0, 26.0, -10.0),  # 2: hold/recover
            (0.0, 0.0, 2.0, 0.0, 6.0, 4.0),              # 3: back to stance
        ]
        for idx, (dy, dz, trx, hrx, afl, af) in enumerate(poses, start=1):
            _set_hips_loc(arm_obj, 0.0, dy * h, dz * h, idx)
            _set_rot(arm_obj, "Spine", _rot_xyz(rx_deg=0.6 * trx), idx)
            _set_rot(arm_obj, "Chest", _rot_xyz(rx_deg=0.7 * trx), idx)
            _set_rot(arm_obj, "Head", _rot_xyz(rx_deg=hrx, rz_deg=10.0 if idx == 1 else 0.0), idx)
            _set_rot(arm_obj, "LeftUpperArm", _arm_rot(af, l_drop, +1.0, flare_deg=afl), idx)
            _set_rot(arm_obj, "RightUpperArm", _arm_rot(af, r_drop, -1.0, flare_deg=afl), idx)
            _set_rot(arm_obj, "LeftLowerArm", _rot_xyz(rx_deg=-28.0), idx)
            _set_rot(arm_obj, "RightLowerArm", _rot_xyz(rx_deg=-28.0), idx)
            _set_rot(arm_obj, "LeftUpperLeg", _rot_xyz(rx_deg=-10.0 if idx == 1 else 0.0), idx)
            _set_rot(arm_obj, "RightUpperLeg", _rot_xyz(rx_deg=14.0 if idx == 1 else 0.0), idx)
    else:
        raise ValueError(f"Unknown humanoid clip: {clip_name}")

    return {"name": clip_name, "action": act, "frame_start": 1, "frame_end": n_frames, "loop": loop}


def _build_quadruped_clip(
    arm_obj: bpy.types.Object,
    clip_name: str,
    char_height: float,
) -> dict[str, Any]:
    """Synthesize one snappy pose-to-pose quadruped clip onto ``arm_obj``."""
    _reset_pose(arm_obj)
    act = _init_action(arm_obj, clip_name)
    h = max(char_height, 0.2)

    if clip_name == "idle":
        n_frames = 6
        loop = True
        for f in range(1, n_frames + 1):
            phase = 2.0 * math.pi * (f - 1) / float(n_frames)
            b = math.sin(phase)
            _set_hips_loc(arm_obj, 0.0, 0.0, 0.01 * h * b, f)
            _set_rot(arm_obj, "Spine", _rot_xyz(rx_deg=2.5 * b), f)
            _set_rot(arm_obj, "Neck", _rot_xyz(rx_deg=-3.5 * b), f)
            _set_rot(arm_obj, "Head", _rot_xyz(rx_deg=4.0 * b), f)
            _set_rot(arm_obj, "Tail1", _rot_xyz(rz_deg=18.0 * b), f)
            _set_rot(arm_obj, "Tail2", _rot_xyz(rz_deg=22.0 * math.sin(phase - 0.6)), f)

    elif clip_name == "walk":
        n_frames = 8
        loop = True
        for f in range(1, n_frames + 1):
            phase = 2.0 * math.pi * (f - 1) / float(n_frames)
            s = math.sin(phase)
            bob = abs(math.cos(phase))
            _set_hips_loc(arm_obj, 0.0, 0.0, (0.02 * bob - 0.01) * h, f)
            _set_rot(arm_obj, "Spine", _rot_xyz(rx_deg=2.0 * math.cos(phase), rz_deg=5.0 * s), f)
            _set_rot(arm_obj, "Head", _rot_xyz(rx_deg=-4.0 * bob), f)
            _set_rot(arm_obj, "Tail1", _rot_xyz(rz_deg=14.0 * s), f)
            _set_rot(arm_obj, "Tail2", _rot_xyz(rz_deg=16.0 * math.sin(phase - 0.7)), f)
            # Diagonal gait: FL + BR together, FR + BL together
            _set_rot(arm_obj, "FrontLeftUpperLeg", _rot_xyz(rx_deg=-26.0 * s), f)
            _set_rot(arm_obj, "BackRightUpperLeg", _rot_xyz(rx_deg=-26.0 * s), f)
            _set_rot(arm_obj, "FrontRightUpperLeg", _rot_xyz(rx_deg=26.0 * s), f)
            _set_rot(arm_obj, "BackLeftUpperLeg", _rot_xyz(rx_deg=26.0 * s), f)
            _set_rot(arm_obj, "FrontLeftLowerLeg", _rot_xyz(rx_deg=22.0 * max(0.0, -s)), f)
            _set_rot(arm_obj, "BackRightLowerLeg", _rot_xyz(rx_deg=22.0 * max(0.0, -s)), f)
            _set_rot(arm_obj, "FrontRightLowerLeg", _rot_xyz(rx_deg=22.0 * max(0.0, s)), f)
            _set_rot(arm_obj, "BackLeftLowerLeg", _rot_xyz(rx_deg=22.0 * max(0.0, s)), f)

    elif clip_name == "run":
        n_frames = 6
        loop = True
        for f in range(1, n_frames + 1):
            phase = 2.0 * math.pi * (f - 1) / float(n_frames)
            s = math.sin(phase)
            c = math.cos(phase)
            _set_hips_loc(arm_obj, 0.0, 0.0, (0.048 * c - 0.01) * h, f)
            _set_rot(arm_obj, "Spine", _rot_xyz(rx_deg=14.0 * s), f)
            _set_rot(arm_obj, "Neck", _rot_xyz(rx_deg=-10.0 * s), f)
            _set_rot(arm_obj, "Tail1", _rot_xyz(rx_deg=-18.0 * s), f)
            _set_rot(arm_obj, "FrontLeftUpperLeg", _rot_xyz(rx_deg=-42.0 * s), f)
            _set_rot(arm_obj, "FrontRightUpperLeg", _rot_xyz(rx_deg=-38.0 * math.sin(phase + 0.35)), f)
            _set_rot(arm_obj, "BackLeftUpperLeg", _rot_xyz(rx_deg=42.0 * s), f)
            _set_rot(arm_obj, "BackRightUpperLeg", _rot_xyz(rx_deg=38.0 * math.sin(phase + 0.35)), f)

    elif clip_name == "bite":
        n_frames = 5
        loop = False
        poses = [
            (0.04, -0.04, -14.0, -24.0, 22.0),   # 1: crouch coil
            (-0.08, 0.03, 18.0, 28.0, -34.0),    # 2: lunge snap
            (-0.10, 0.01, 20.0, 12.0, -40.0),    # 3: bite hold
            (-0.04, 0.0, 8.0, 4.0, -14.0),       # 4: pull back
            (0.0, 0.0, 0.0, 0.0, 0.0),           # 5: recover
        ]
        for idx, (dy, dz, srx, hrx, leg_f) in enumerate(poses, start=1):
            _set_hips_loc(arm_obj, 0.0, dy * h, dz * h, idx)
            _set_rot(arm_obj, "Spine", _rot_xyz(rx_deg=srx), idx)
            _set_rot(arm_obj, "Neck", _rot_xyz(rx_deg=hrx), idx)
            _set_rot(arm_obj, "Head", _rot_xyz(rx_deg=0.7 * hrx), idx)
            _set_rot(arm_obj, "FrontLeftUpperLeg", _rot_xyz(rx_deg=-leg_f), idx)
            _set_rot(arm_obj, "FrontRightUpperLeg", _rot_xyz(rx_deg=-leg_f), idx)
            _set_rot(arm_obj, "BackLeftUpperLeg", _rot_xyz(rx_deg=0.7 * leg_f), idx)
            _set_rot(arm_obj, "BackRightUpperLeg", _rot_xyz(rx_deg=0.7 * leg_f), idx)

    elif clip_name == "hurt":
        n_frames = 3
        loop = False
        poses = [
            (0.06, -0.025, -20.0, -24.0),
            (0.03, -0.012, -10.0, -12.0),
            (0.0, 0.0, 0.0, 0.0),
        ]
        for idx, (dy, dz, srx, hrx) in enumerate(poses, start=1):
            _set_hips_loc(arm_obj, 0.0, dy * h, dz * h, idx)
            _set_rot(arm_obj, "Spine", _rot_xyz(rx_deg=srx), idx)
            _set_rot(arm_obj, "Head", _rot_xyz(rx_deg=hrx), idx)
            _set_rot(arm_obj, "Tail1", _rot_xyz(rx_deg=24.0 if idx == 1 else 0.0), idx)
    else:
        raise ValueError(f"Unknown quadruped clip: {clip_name}")

    return {"name": clip_name, "action": act, "frame_start": 1, "frame_end": n_frames, "loop": loop}


def build_procedural_clips(
    arm_obj: bpy.types.Object,
    requested_anims: list[str] | None,
    char_height: float,
) -> list[dict[str, Any]]:
    """Generate procedural starter animations on ``arm_obj``."""
    rig_type = _detect_rig_type(arm_obj)
    if rig_type == "quadruped":
        allowed = DEFAULT_QUADRUPED_CLIPS
        builder = _build_quadruped_clip
    elif rig_type == "humanoid":
        allowed = DEFAULT_HUMANOID_CLIPS
        builder = _build_humanoid_clip
    else:
        # Generic/unrecognized armature: synthesize a single subtle rest pose clip.
        _reset_pose(arm_obj)
        act = _init_action(arm_obj, "idle")
        return [{"name": "idle", "action": act, "frame_start": 1, "frame_end": 1, "loop": True}]

    if not requested_anims:
        names = list(allowed)
    else:
        names = [n.strip().lower() for n in requested_anims if n.strip()]
        # If user passed default humanoid clip names for a quadruped, map slash->bite silently.
        if rig_type == "quadruped":
            mapped: list[str] = []
            for n in names:
                if n == "slash":
                    mapped.append("bite")
                elif n in allowed:
                    mapped.append(n)
            names = mapped or list(allowed)
        else:
            names = [n for n in names if n in allowed] or list(allowed)

    # Deduplicate while preserving order.
    deduped = list(dict.fromkeys(names))

    prev_active = bpy.context.view_layer.objects.active
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="POSE")
    try:
        clips = [builder(arm_obj, name, char_height) for name in deduped]
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
        if prev_active is not None:
            bpy.context.view_layer.objects.active = prev_active
    return clips


def _load_bone_aliases(repo_root: Path) -> dict[str, str]:
    spec_path = repo_root / "assets" / "rigs" / "godot_humanoid.json"
    if not spec_path.is_file():
        return {}
    try:
        data = json.loads(spec_path.read_text(encoding="utf-8"))
        aliases = data.get("bone_aliases") or {}
        return {str(k): str(v) for k, v in aliases.items()}
    except (OSError, json.JSONDecodeError):
        return {}


def _retarget_action_via_bake(
    target_arm: bpy.types.Object,
    src_arm: bpy.types.Object,
    src_action: bpy.types.Action,
    alias_map: dict[str, str],
    fps: float,
    clip_name: str,
) -> dict[str, Any]:
    """Sample ``src_action`` from ``src_arm`` onto ``target_arm`` at ``fps``."""
    scene = bpy.context.scene
    src_arm.animation_data_create()
    src_arm.animation_data.action = src_action

    f_start = int(round(src_action.frame_range[0]))
    f_end = int(round(src_action.frame_range[1]))
    if f_end < f_start:
        f_start, f_end = 1, 1

    src_fps = float(scene.render.fps) / max(float(scene.render.fps_base), 1e-6)
    duration_s = max((f_end - f_start) / max(src_fps, 1.0), 0.0)
    n_samples = max(1, int(round(duration_s * fps)) + 1)

    target_bones = {b.name for b in target_arm.data.bones}
    bone_pairs: list[tuple[str, str]] = []
    for sb in src_arm.data.bones:
        mapped = sb.name if sb.name in target_bones else alias_map.get(sb.name)
        if mapped and mapped in target_bones:
            bone_pairs.append((sb.name, mapped))

    _reset_pose(target_arm)
    out_act = _init_action(target_arm, clip_name)

    prev_active = bpy.context.view_layer.objects.active
    bpy.ops.object.select_all(action="DESELECT")
    target_arm.select_set(True)
    bpy.context.view_layer.objects.active = target_arm
    bpy.ops.object.mode_set(mode="POSE")
    try:
        for i in range(n_samples):
            t = 0.0 if n_samples == 1 else i / float(n_samples - 1)
            src_frame = f_start + t * (f_end - f_start)
            scene.frame_set(int(round(src_frame)), subframe=src_frame - round(src_frame))
            bpy.context.view_layer.update()

            out_frame = i + 1
            for src_name, dst_name in bone_pairs:
                spb = src_arm.pose.bones.get(src_name)
                dpb = target_arm.pose.bones.get(dst_name)
                if spb is None or dpb is None:
                    continue
                # Extract source pose delta in world/armature space and apply via target rest matrix.
                src_rest = spb.bone.matrix_local.to_3x3()
                src_pose = spb.matrix.to_3x3()
                try:
                    world_delta = src_pose @ src_rest.inverted()
                except ValueError:
                    continue
                dpb.rotation_mode = "QUATERNION"
                dpb.rotation_quaternion = _char_to_local_quat(dpb.bone, world_delta)
                dpb.keyframe_insert(data_path="rotation_quaternion", frame=out_frame)
                if dst_name == "Hips":
                    delta_pos = spb.matrix.to_translation() - spb.bone.matrix_local.to_translation()
                    dpb.location = _char_to_local_vec(dpb.bone, delta_pos)
                    dpb.keyframe_insert(data_path="location", frame=out_frame)
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
        if prev_active is not None:
            bpy.context.view_layer.objects.active = prev_active

    loop_hint = any(tok in clip_name.lower() for tok in ("idle", "walk", "run", "loop"))
    return {
        "name": clip_name,
        "action": out_act,
        "frame_start": 1,
        "frame_end": n_samples,
        "loop": loop_hint,
    }


def import_external_clips(
    target_arm: bpy.types.Object,
    anim_path: Path,
    repo_root: Path,
    fps: float,
    filter_names: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Import actions from an external ``.glb``/``.fbx`` and retarget onto ``target_arm``."""
    before_objs = set(bpy.data.objects)
    before_actions = set(bpy.data.actions)

    ext = anim_path.suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(anim_path))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(anim_path))
    else:
        raise ValueError(f"Unsupported external animation format: {anim_path.suffix}")

    new_objs = [o for o in bpy.data.objects if o not in before_objs]
    new_actions = [a for a in bpy.data.actions if a not in before_actions]
    src_arm = next((o for o in new_objs if o.type == "ARMATURE"), None)

    alias_map = _load_bone_aliases(repo_root)
    wanted = {n.strip().lower() for n in (filter_names or []) if n.strip()}
    clips: list[dict[str, Any]] = []

    try:
        if src_arm is not None and new_actions:
            for act in new_actions:
                cname = act.name.replace(" ", "_").lower()
                if wanted and cname not in wanted:
                    continue
                clips.append(_retarget_action_via_bake(target_arm, src_arm, act, alias_map, fps, cname))
    finally:
        for obj in new_objs:
            if obj.name in bpy.data.objects:
                bpy.data.objects.remove(obj, do_unlink=True)
        for act in new_actions:
            if act.name in bpy.data.actions and act.users == 0:
                bpy.data.actions.remove(act, do_unlink=True)

    return clips
