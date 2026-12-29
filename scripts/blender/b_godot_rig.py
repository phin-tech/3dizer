"""Headless Blender 5.x Godot 4 SkeletonProfileHumanoid & Quadruped auto-rigger.

Usage:
    blender --background --python scripts/blender/b_godot_rig.py -- \
        --input low.glb --output rigged.glb --rig-spec assets/rigs/godot_humanoid.json \
        --landmarks-out landmarks.json --meta-out rig_meta.json \
        [--rig-type humanoid|quadruped] [--fingers] [--test-anim] [--landmarks override.json]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector


def _parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []

    parser = argparse.ArgumentParser(description="Blender Godot auto-rigger")
    parser.add_argument("--input", required=True, help="Input low-poly .glb path")
    parser.add_argument("--output", required=True, help="Output rigged .glb path")
    parser.add_argument("--rig-spec", required=True, help="Path to rig spec JSON")
    parser.add_argument("--landmarks-out", required=True, help="Output landmarks.json path")
    parser.add_argument("--meta-out", required=True, help="Output rig_meta.json path")
    parser.add_argument("--rig-type", choices=["humanoid", "quadruped"], default="humanoid")
    parser.add_argument("--fingers", action="store_true", help="Add humanoid finger bones")
    parser.add_argument("--test-anim", action="store_true", help="Add rig_test-loop animation")
    parser.add_argument("--landmarks", default=None, help="Optional user landmarks override JSON")
    return parser.parse_args(argv)


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _import_glb(filepath: str) -> list[bpy.types.Object]:
    bpy.ops.import_scene.gltf(filepath=filepath)
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH" and len(obj.data.vertices) > 0]
    if not meshes:
        raise RuntimeError(f"No mesh objects with vertices found in {filepath}")
    return meshes


def _gather_world_vertices(meshes: list[bpy.types.Object]) -> np.ndarray:
    chunks: list[np.ndarray] = []
    for obj in meshes:
        mesh = obj.data
        n = len(mesh.vertices)
        coords = np.empty(n * 3, dtype=np.float64)
        mesh.vertices.foreach_get("co", coords)
        pts = coords.reshape((n, 3))
        mat = np.array(obj.matrix_world, dtype=np.float64)
        rot = mat[:3, :3]
        trans = mat[:3, 3]
        world_pts = pts @ rot.T + trans
        chunks.append(world_pts)
    return np.vstack(chunks)


def _detect_torso_half_width(
    verts: np.ndarray,
    min_z: float,
    h: float,
    cx: float,
) -> float:
    """Estimate torso half-width at waist/chest ignoring detached A-pose arms."""
    band = verts[(verts[:, 2] >= min_z + 0.50 * h) & (verts[:, 2] <= min_z + 0.68 * h)]
    if len(band) < 10:
        return 0.13 * h

    abs_x = np.abs(band[:, 0] - cx)
    bin_w = max(0.015 * h, 1e-4)
    max_r = min(0.32 * h, float(np.max(abs_x)))
    if max_r <= bin_w * 2:
        return max(float(np.percentile(abs_x, 90)), 0.08 * h)

    n_bins = max(4, int(math.ceil(max_r / bin_w)))
    hist, edges = np.histogram(abs_x, bins=n_bins, range=(0.0, n_bins * bin_w))

    # Walk outward from the center; stop at first empty gap beyond 0.05*H.
    start_idx = 0
    for i, count in enumerate(hist):
        if count > 0:
            start_idx = i
            break

    torso_hw = None
    for i in range(start_idx, n_bins):
        r_mid = 0.5 * (edges[i] + edges[i + 1])
        if r_mid >= 0.055 * h and hist[i] == 0:
            inner_vals = abs_x[abs_x < edges[i]]
            torso_hw = float(np.max(inner_vals)) if len(inner_vals) > 0 else float(edges[i])
            break

    if torso_hw is None:
        # Arms may be horizontal (T-pose) or fused tightly; use inner cluster percentile.
        inner = abs_x[abs_x <= 0.22 * h]
        torso_hw = float(np.percentile(inner, 90)) if len(inner) >= 6 else 0.13 * h

    return float(np.clip(torso_hw, 0.07 * h, 0.20 * h))


def _slice_centroid_xy(
    verts: np.ndarray,
    z_lo: float,
    z_hi: float,
    cx_hint: float,
    cy_hint: float,
    max_dx: float | None = None,
) -> tuple[float, float]:
    pts = verts[(verts[:, 2] >= z_lo) & (verts[:, 2] <= z_hi)]
    if max_dx is not None and len(pts) > 0:
        pts = pts[np.abs(pts[:, 0] - cx_hint) <= max_dx]
    if len(pts) == 0:
        return cx_hint, cy_hint
    return float(np.median(pts[:, 0])), float(np.median(pts[:, 1]))


def _detect_neck_z(
    verts: np.ndarray,
    min_z: float,
    h: float,
    cx: float,
    torso_hw: float,
) -> float:
    """Find the minimum core X-width slice between 0.76*H and 0.88*H."""
    lo_z = min_z + 0.75 * h
    hi_z = min_z + 0.89 * h
    n_slices = 20
    edges = np.linspace(lo_z, hi_z, n_slices + 1)
    core_limit = max(torso_hw * 1.15, 0.15 * h)

    widths: list[float] = []
    centers: list[float] = []
    for i in range(n_slices):
        z0, z1 = edges[i], edges[i + 1]
        centers.append(0.5 * (z0 + z1))
        sl = verts[(verts[:, 2] >= z0) & (verts[:, 2] < z1) & (np.abs(verts[:, 0] - cx) <= core_limit)]
        if len(sl) >= 4:
            w = float(np.percentile(sl[:, 0], 95) - np.percentile(sl[:, 0], 5))
        else:
            w = float("nan")
        widths.append(w)

    arr = np.array(widths, dtype=np.float64)
    valid = np.isfinite(arr)
    if np.count_nonzero(valid) < 4:
        return min_z + 0.83 * h

    # Interpolate missing slices lightly and smooth with a 3-tap box filter.
    idx = np.arange(n_slices)
    arr_interp = np.interp(idx, idx[valid], arr[valid])
    smoothed = np.convolve(np.pad(arr_interp, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")

    # Restrict search slightly away from edges.
    search_mask = (np.array(centers) >= min_z + 0.77 * h) & (np.array(centers) <= min_z + 0.875 * h)
    if not np.any(search_mask):
        return min_z + 0.83 * h
    cand_indices = np.where(search_mask)[0]
    best_idx = cand_indices[int(np.argmin(smoothed[cand_indices]))]
    return float(centers[best_idx])


def _detect_crotch_z(
    verts: np.ndarray,
    min_z: float,
    h: float,
    cx: float,
    torso_hw: float,
) -> tuple[float, bool]:
    """Find highest slice where torso column splits into two lateral leg clusters.

    Returns (crotch_z, detected_split_bool). Falls back to 0.47*H for robes/skirts.
    """
    lo_z = min_z + 0.20 * h
    hi_z = min_z + 0.58 * h
    n_slices = 28
    edges = np.linspace(lo_z, hi_z, n_slices + 1)
    leg_x_limit = max(torso_hw * 1.30, 0.16 * h)
    gap_half = max(0.018 * h, 0.01)

    split_flags: list[bool] = []
    centers: list[float] = []
    for i in range(n_slices):
        z0, z1 = edges[i], edges[i + 1]
        centers.append(0.5 * (z0 + z1))
        sl = verts[(verts[:, 2] >= z0) & (verts[:, 2] < z1) & (np.abs(verts[:, 0] - cx) <= leg_x_limit)]
        if len(sl) < 6:
            split_flags.append(False)
            continue
        dx = sl[:, 0] - cx
        left_n = int(np.count_nonzero(dx > gap_half))
        right_n = int(np.count_nonzero(dx < -gap_half))
        mid_n = int(np.count_nonzero(np.abs(dx) <= gap_half))
        total = len(sl)
        is_split = left_n >= 2 and right_n >= 2 and (mid_n <= max(1, int(0.08 * total)))
        split_flags.append(is_split)

    # Walk down from top looking for at least 2 consecutive split slices.
    for i in range(n_slices - 2, -1, -1):
        if split_flags[i] and split_flags[max(0, i - 1)]:
            crotch = min(centers[i] + 0.5 * (edges[1] - edges[0]), min_z + 0.55 * h)
            return float(crotch), True

    return float(min_z + 0.47 * h), False


def _trace_arm_medial_axis(
    verts: np.ndarray,
    cx: float,
    torso_y: float,
    torso_hw: float,
    min_z: float,
    h: float,
    neck_z: float,
    side: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Trace arm medial axis for T-pose, A-pose, or slightly bent arms.

    side: +1.0 for character Left (+X in Blender), -1.0 for character Right (-X in Blender).
    Returns (shoulder_head, upper_arm, lower_arm, hand_head, hand_tail), angle_below_horiz_deg.
    Actually returns (upper_arm, lower_arm, hand_head, hand_tail, angle_deg).
    """
    z_lo = min_z + 0.30 * h
    z_hi = min(neck_z + 0.01 * h, min_z + 0.89 * h)
    # Use a small absolute margin past torso_hw so torso side-wall vertices never leak into arm points.
    x_thresh = torso_hw + max(0.012 * h, torso_hw * 0.08)
    arm_mask = (verts[:, 2] >= z_lo) & (verts[:, 2] <= z_hi) & (side * (verts[:, 0] - cx) > x_thresh)
    pts = verts[arm_mask]

    if len(pts) < 12:
        arm_mask = (verts[:, 2] >= z_lo) & (verts[:, 2] <= z_hi) & (side * (verts[:, 0] - cx) > torso_hw * 0.90)
        pts = verts[arm_mask]

    if len(pts) < 6:
        # Geometric fallback A-pose (slightly angled down)
        sz = neck_z - 0.045 * h
        ua = np.array([cx + side * max(torso_hw, 0.10 * h), torso_y, sz], dtype=np.float64)
        la = ua + np.array([side * 0.14 * h, 0.0, -0.06 * h])
        hh = la + np.array([side * 0.13 * h, 0.0, -0.06 * h])
        ht = hh + np.array([side * 0.07 * h, 0.0, -0.03 * h])
        return ua, la, hh, ht, 25.0

    # Inner arm vertices near torso define shoulder pivot height and Y depth.
    radial_x = side * (pts[:, 0] - cx)
    r_min = float(np.min(radial_x))
    r_max = float(np.max(radial_x))
    inner_cut = r_min + 0.25 * max(r_max - r_min, 1e-4)
    inner_pts = pts[radial_x <= inner_cut]
    if len(inner_pts) < 3:
        inner_pts = pts

    # Use upper percentile of inner_pts Z so thick sleeves / armpit webbing don't drag shoulder down.
    shoulder_z = float(np.clip(np.percentile(inner_pts[:, 2], 65), min_z + 0.70 * h, neck_z - 0.015 * h))
    shoulder_y = float(np.median(inner_pts[:, 1]))
    shoulder_x = cx + side * max(torso_hw * 0.92, r_min)
    shoulder_anchor = np.array([shoulder_x, shoulder_y, shoulder_z], dtype=np.float64)

    # Distal vertices determine the true 3D arm axis (works for T-pose, A-pose, forward reach).
    dists = np.linalg.norm(pts - shoulder_anchor, axis=1)
    d_cut = float(np.percentile(dists, 78))
    distal_pts = pts[dists >= d_cut]
    distal_center = np.median(distal_pts, axis=0)
    vec = distal_center - shoulder_anchor
    norm = float(np.linalg.norm(vec))
    if norm < 1e-4:
        u_arm = np.array([side, 0.0, 0.0], dtype=np.float64)
    else:
        u_arm = vec / norm

    # Ensure direction points outward along side X.
    if side * u_arm[0] < 0.0:
        u_arm = -u_arm

    # Project all arm vertices onto u_arm to compute medial-axis polyline samples.
    proj = (pts - shoulder_anchor) @ u_arm
    t_lo = max(0.0, float(np.percentile(proj, 2)))
    t_hi = float(np.max(proj))
    arm_len = max(t_hi - t_lo, 0.12 * h)

    def _sample_at(frac: float, window: float = 0.09) -> np.ndarray:
        tc = t_lo + frac * arm_len
        hw = window * arm_len
        sel = pts[(proj >= tc - hw) & (proj <= tc + hw)]
        if len(sel) >= 3:
            return np.median(sel, axis=0)
        return shoulder_anchor + tc * u_arm

    ua = _sample_at(0.05, window=0.10)
    # Keep upper arm head firmly at shoulder height/depth near torso edge.
    ua = np.array([shoulder_x, float(0.5 * shoulder_y + 0.5 * ua[1]), float(0.6 * shoulder_z + 0.4 * ua[2])])
    la = _sample_at(0.46, window=0.10)
    hh = _sample_at(0.84, window=0.10)
    # Hand tail reaches near the distal tip of the arm point cloud.
    tip_pts = pts[proj >= t_lo + 0.92 * arm_len]
    if len(tip_pts) >= 2:
        ht = np.median(tip_pts, axis=0)
    else:
        ht = shoulder_anchor + t_hi * u_arm

    # Guard against noisy slices pulling elbow/wrist backward past the shoulder.
    if side * (la[0] - ua[0]) <= 0.01 * h:
        la = shoulder_anchor + (t_lo + 0.46 * arm_len) * u_arm
    if side * (hh[0] - la[0]) <= 0.01 * h:
        hh = shoulder_anchor + (t_lo + 0.84 * arm_len) * u_arm

    # Ensure bone segments stay non-degenerate along the chain.
    if float(np.linalg.norm(ht - hh)) < 0.025 * h:
        ht = hh + u_arm * (0.045 * h)

    arm_vec = ht - ua
    arm_norm = max(float(np.linalg.norm(arm_vec)), 1e-6)
    horiz_comp = math.hypot(arm_vec[0], arm_vec[1])
    angle_deg = math.degrees(math.atan2(-arm_vec[2], horiz_comp))
    return ua, la, hh, ht, float(angle_deg)


def _solve_humanoid_landmarks(
    verts: np.ndarray,
    add_fingers: bool,
) -> tuple[dict[str, dict[str, list[float]]], dict[str, Any]]:
    min_v = np.min(verts, axis=0)
    max_v = np.max(verts, axis=0)
    min_z = float(min_v[2])
    h = max(float(max_v[2] - min_z), 1e-4)

    # Robust body center from mid-torso slice.
    torso_band = verts[(verts[:, 2] >= min_z + 0.50 * h) & (verts[:, 2] <= min_z + 0.72 * h)]
    if len(torso_band) >= 10:
        cx = float(np.median(torso_band[:, 0]))
        cy = float(np.median(torso_band[:, 1]))
    else:
        cx = float(0.5 * (min_v[0] + max_v[0]))
        cy = float(0.5 * (min_v[1] + max_v[1]))

    torso_hw = _detect_torso_half_width(verts, min_z, h, cx)
    neck_z = _detect_neck_z(verts, min_z, h, cx, torso_hw)
    crotch_z, crotch_detected = _detect_crotch_z(verts, min_z, h, cx, torso_hw)

    hips_z = min(crotch_z + 0.055 * h, min_z + 0.55 * h)
    hips_z = max(hips_z, min_z + 0.42 * h)

    # Torso centerline X/Y samples from hips to neck.
    def _spine_pt(frac: float) -> np.ndarray:
        z = hips_z + frac * (neck_z - hips_z)
        x, y = _slice_centroid_xy(verts, z - 0.03 * h, z + 0.03 * h, cx, cy, max_dx=torso_hw * 1.1)
        return np.array([x, y, z], dtype=np.float64)

    hips_pt = _spine_pt(0.0)
    spine_pt = _spine_pt(0.24)
    chest_pt = _spine_pt(0.50)
    upper_chest_pt = _spine_pt(0.76)
    neck_pt = _spine_pt(1.0)

    head_x, head_y = _slice_centroid_xy(verts, neck_z, min_z + 0.96 * h, neck_pt[0], neck_pt[1], max_dx=torso_hw * 1.15)
    head_base = np.array([head_x, head_y, min(neck_z + 0.038 * h, min_z + 0.90 * h)], dtype=np.float64)
    head_top = np.array([head_x, head_y, min_z + 0.965 * h], dtype=np.float64)

    # Solve both arms (Blender +X is character Left, -X is character Right).
    l_ua, l_la, l_hh, l_ht, l_deg = _trace_arm_medial_axis(
        verts, cx, float(upper_chest_pt[1]), torso_hw, min_z, h, neck_z, side=1.0
    )
    r_ua, r_la, r_hh, r_ht, r_deg = _trace_arm_medial_axis(
        verts, cx, float(upper_chest_pt[1]), torso_hw, min_z, h, neck_z, side=-1.0
    )

    l_sh = np.array([
        upper_chest_pt[0] + 0.28 * (l_ua[0] - upper_chest_pt[0]),
        0.5 * upper_chest_pt[1] + 0.5 * l_ua[1],
        max(upper_chest_pt[2], l_ua[2] + 0.006 * h),
    ])
    r_sh = np.array([
        upper_chest_pt[0] + 0.28 * (r_ua[0] - upper_chest_pt[0]),
        0.5 * upper_chest_pt[1] + 0.5 * r_ua[1],
        max(upper_chest_pt[2], r_ua[2] + 0.006 * h),
    ])

    avg_arm_deg = 0.5 * (l_deg + r_deg)
    if avg_arm_deg < 18.0:
        pose_label = "T-pose"
    elif avg_arm_deg <= 65.0:
        pose_label = "A-pose"
    else:
        pose_label = "arms-down"

    # Solve both legs (excluding detached A-pose hands via lateral torso limit).
    leg_x_limit = max(torso_hw * 1.30, 0.16 * h)

    def _solve_leg(side: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        leg_h = max(hips_z - min_z, 0.25 * h)
        default_x = cx + side * 0.06 * h
        leg_pts = verts[
            (verts[:, 2] >= min_z)
            & (verts[:, 2] <= min(crotch_z + 0.01 * h, hips_z))
            & (side * (verts[:, 0] - cx) > 0.005 * h)
            & (np.abs(verts[:, 0] - cx) <= leg_x_limit)
        ]
        # Shaft points exclude the pelvis bottom flare for reliable hip/knee X centering.
        shaft_pts = leg_pts[leg_pts[:, 2] <= crotch_z - 0.03 * h]
        if len(shaft_pts) < 4:
            shaft_pts = leg_pts

        def _leg_band(z_frac: float, band_half: float = 0.045, use_shaft: bool = False) -> np.ndarray:
            pool = shaft_pts if use_shaft else leg_pts
            zc = min_z + z_frac * leg_h
            sel = pool[np.abs(pool[:, 2] - zc) <= band_half * leg_h]
            if len(sel) >= 3:
                return np.array([float(np.mean(sel[:, 0])), float(np.mean(sel[:, 1])), zc], dtype=np.float64)
            # Fall back to the X/Y midpoint of the closest shaft vertices in Z.
            if len(pool) >= 4:
                near = pool[np.argsort(np.abs(pool[:, 2] - zc))[: min(8, len(pool))]]
                return np.array([float(np.mean(near[:, 0])), float(np.mean(near[:, 1])), zc], dtype=np.float64)
            return np.array([default_x, cy, zc], dtype=np.float64)

        hip = _leg_band(0.76, 0.06, use_shaft=True)
        hip[2] = min_z + 0.94 * leg_h
        knee = _leg_band(0.52, 0.06, use_shaft=True)
        ankle = _leg_band(0.085, 0.05)

        foot_pts = leg_pts[leg_pts[:, 2] <= min_z + 0.10 * h]
        if len(foot_pts) >= 3:
            # Character faces Blender -Y (glTF +Z), so toes extend toward min Y.
            toe_tip_y = float(np.percentile(foot_pts[:, 1], 4))
            toe_x = float(np.median(foot_pts[:, 0]))
            foot_fwd = max(ankle[1] - toe_tip_y, 0.05 * h)
            toe_head = np.array([toe_x, ankle[1] - 0.62 * foot_fwd, min_z + 0.02 * h], dtype=np.float64)
            toe_tail = np.array([toe_x, ankle[1] - foot_fwd, min_z + 0.015 * h], dtype=np.float64)
        else:
            toe_head = np.array([ankle[0], ankle[1] - 0.07 * h, min_z + 0.02 * h], dtype=np.float64)
            toe_tail = np.array([ankle[0], ankle[1] - 0.12 * h, min_z + 0.015 * h], dtype=np.float64)

        return hip, knee, ankle, toe_head, toe_tail

    l_hip, l_knee, l_ankle, l_toe, l_toe_tip = _solve_leg(1.0)
    r_hip, r_knee, r_ankle, r_toe, r_toe_tip = _solve_leg(-1.0)

    bones: dict[str, dict[str, list[float]]] = {
        "Root": {"head": [cx, cy, min_z], "tail": [cx, cy, min_z + 0.08 * h]},
        "Hips": {"head": hips_pt.tolist(), "tail": spine_pt.tolist()},
        "Spine": {"head": spine_pt.tolist(), "tail": chest_pt.tolist()},
        "Chest": {"head": chest_pt.tolist(), "tail": upper_chest_pt.tolist()},
        "UpperChest": {"head": upper_chest_pt.tolist(), "tail": neck_pt.tolist()},
        "Neck": {"head": neck_pt.tolist(), "tail": head_base.tolist()},
        "Head": {"head": head_base.tolist(), "tail": head_top.tolist()},
        "LeftShoulder": {"head": l_sh.tolist(), "tail": l_ua.tolist()},
        "LeftUpperArm": {"head": l_ua.tolist(), "tail": l_la.tolist()},
        "LeftLowerArm": {"head": l_la.tolist(), "tail": l_hh.tolist()},
        "LeftHand": {"head": l_hh.tolist(), "tail": l_ht.tolist()},
        "RightShoulder": {"head": r_sh.tolist(), "tail": r_ua.tolist()},
        "RightUpperArm": {"head": r_ua.tolist(), "tail": r_la.tolist()},
        "RightLowerArm": {"head": r_la.tolist(), "tail": r_hh.tolist()},
        "RightHand": {"head": r_hh.tolist(), "tail": r_ht.tolist()},
        "LeftUpperLeg": {"head": l_hip.tolist(), "tail": l_knee.tolist()},
        "LeftLowerLeg": {"head": l_knee.tolist(), "tail": l_ankle.tolist()},
        "LeftFoot": {"head": l_ankle.tolist(), "tail": l_toe.tolist()},
        "LeftToes": {"head": l_toe.tolist(), "tail": l_toe_tip.tolist()},
        "RightUpperLeg": {"head": r_hip.tolist(), "tail": r_knee.tolist()},
        "RightLowerLeg": {"head": r_knee.tolist(), "tail": r_ankle.tolist()},
        "RightFoot": {"head": r_ankle.tolist(), "tail": r_toe.tolist()},
        "RightToes": {"head": r_toe.tolist(), "tail": r_toe_tip.tolist()},
    }

    if add_fingers:
        for prefix, h_head, h_tail in (("Left", l_hh, l_ht), ("Right", r_hh, r_ht)):
            f_dir = h_tail - h_head
            f_len = max(float(np.linalg.norm(f_dir)), 0.04 * h)
            u_fwd = f_dir / f_len
            # Spread fingers front-to-back relative to palm axis.
            up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            u_side = np.cross(up_ref, u_fwd)
            if float(np.linalg.norm(u_side)) < 1e-4:
                u_side = np.array([0.0, -1.0, 0.0], dtype=np.float64)
            else:
                u_side = u_side / float(np.linalg.norm(u_side))
            # Ensure thumb always sits on the front (-Y) edge.
            if u_side[1] > 0.0:
                u_side = -u_side

            def _add_chain(names: tuple[str, str, str], start: np.ndarray, dir_vec: np.ndarray, total_len: float) -> None:
                p0 = start
                p1 = p0 + dir_vec * (0.36 * total_len)
                p2 = p1 + dir_vec * (0.34 * total_len)
                p3 = p2 + dir_vec * (0.30 * total_len)
                bones[names[0]] = {"head": p0.tolist(), "tail": p1.tolist()}
                bones[names[1]] = {"head": p1.tolist(), "tail": p2.tolist()}
                bones[names[2]] = {"head": p2.tolist(), "tail": p3.tolist()}

            palm_base = h_head + u_fwd * (0.45 * f_len)
            thumb_dir = u_fwd * 0.72 + u_side * 0.69
            thumb_dir = thumb_dir / float(np.linalg.norm(thumb_dir))
            _add_chain(
                (f"{prefix}ThumbMetacarpal", f"{prefix}ThumbProximal", f"{prefix}ThumbDistal"),
                h_head + u_fwd * (0.22 * f_len) + u_side * (0.28 * f_len),
                thumb_dir,
                0.55 * f_len,
            )
            spreads = [
                ("Index", 0.22, 0.62),
                ("Middle", 0.06, 0.68),
                ("Ring", -0.10, 0.62),
                ("Little", -0.25, 0.50),
            ]
            for fname, lat, length_ratio in spreads:
                _add_chain(
                    (f"{prefix}{fname}Proximal", f"{prefix}{fname}Intermediate", f"{prefix}{fname}Distal"),
                    palm_base + u_side * (lat * f_len),
                    u_fwd,
                    length_ratio * f_len,
                )

    info = {
        "rig_type": "humanoid",
        "height": round(h, 5),
        "center_x": round(cx, 5),
        "center_y": round(cy, 5),
        "torso_half_width": round(torso_hw, 5),
        "neck_z": round(neck_z, 5),
        "crotch_z": round(crotch_z, 5),
        "crotch_detected": crotch_detected,
        "hips_z": round(hips_z, 5),
        "arm_angle_deg_below_horizontal": {
            "left": round(l_deg, 2),
            "right": round(r_deg, 2),
        },
        "detected_pose": pose_label,
    }
    return bones, info


def _solve_quadruped_landmarks(
    verts: np.ndarray,
) -> tuple[dict[str, dict[str, list[float]]], dict[str, Any]]:
    min_v = np.min(verts, axis=0)
    max_v = np.max(verts, axis=0)
    min_z = float(min_v[2])
    h = max(float(max_v[2] - min_z), 1e-4)
    length_y = max(float(max_v[1] - min_v[1]), 1e-4)
    width_x = max(float(max_v[0] - min_v[0]), 1e-4)

    cx = float(np.median(verts[:, 0]))
    mid_y = float(0.5 * (min_v[1] + max_v[1]))

    # Estimate body barrel bottom height by finding where mid-Y coverage spikes.
    n_z = 24
    z_edges = np.linspace(min_z, min_z + h, n_z + 1)
    belly_z = min_z + 0.42 * h
    for i in range(4, n_z - 4):
        sl = verts[(verts[:, 2] >= z_edges[i]) & (verts[:, 2] < z_edges[i + 1])]
        if len(sl) < 6:
            continue
        mid_band = sl[np.abs(sl[:, 1] - mid_y) <= 0.14 * length_y]
        if len(mid_band) >= max(4, int(0.18 * len(sl))):
            belly_z = float(z_edges[i])
            break

    belly_z = float(np.clip(belly_z, min_z + 0.25 * h, min_z + 0.65 * h))

    # Separate legs below barrel height into front (-Y) / back (+Y) and left (+X) / right (-X).
    leg_zone = verts[verts[:, 2] <= belly_z + 0.08 * h]

    def _solve_quad_leg(is_front: bool, is_left: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        y_mask = (leg_zone[:, 1] < mid_y) if is_front else (leg_zone[:, 1] >= mid_y)
        x_mask = (leg_zone[:, 0] > cx) if is_left else (leg_zone[:, 0] <= cx)
        pts = leg_zone[y_mask & x_mask]

        side = 1.0 if is_left else -1.0
        fb = -1.0 if is_front else 1.0
        fallback_x = cx + side * 0.28 * width_x
        fallback_y = mid_y + fb * 0.26 * length_y

        def _band(z_frac: float) -> np.ndarray:
            zc = min_z + z_frac * (belly_z - min_z)
            sel = pts[np.abs(pts[:, 2] - zc) <= 0.16 * max(belly_z - min_z, 0.05 * h)]
            if len(sel) >= 3:
                return np.array([float(np.median(sel[:, 0])), float(np.median(sel[:, 1])), zc], dtype=np.float64)
            return np.array([fallback_x, fallback_y, zc], dtype=np.float64)

        upper = _band(1.05)
        lower = _band(0.52)
        foot = _band(0.08)
        foot_tip = np.array([foot[0], foot[1] - 0.05 * length_y, min_z + 0.015 * h], dtype=np.float64)
        return upper, lower, foot, foot_tip

    fl_u, fl_l, fl_f, fl_t = _solve_quad_leg(True, True)
    fr_u, fr_l, fr_f, fr_t = _solve_quad_leg(True, False)
    bl_u, bl_l, bl_f, bl_t = _solve_quad_leg(False, True)
    br_u, br_l, br_f, br_t = _solve_quad_leg(False, False)

    # Torso barrel along Y.
    front_leg_y = float(0.5 * (fl_u[1] + fr_u[1]))
    back_leg_y = float(0.5 * (bl_u[1] + br_u[1]))
    torso_pts = verts[
        (verts[:, 2] >= belly_z)
        & (verts[:, 1] >= min(front_leg_y, back_leg_y) - 0.05 * length_y)
        & (verts[:, 1] <= max(front_leg_y, back_leg_y) + 0.05 * length_y)
    ]

    def _spine_at_y(y_val: float) -> np.ndarray:
        sel = torso_pts[np.abs(torso_pts[:, 1] - y_val) <= 0.12 * length_y]
        if len(sel) >= 3:
            return np.array([float(np.median(sel[:, 0])), y_val, float(np.percentile(sel[:, 2], 62))], dtype=np.float64)
        return np.array([cx, y_val, belly_z + 0.25 * h], dtype=np.float64)

    hips_pt = _spine_at_y(back_leg_y)
    spine_pt = _spine_at_y(0.5 * (back_leg_y + front_leg_y))
    chest_pt = _spine_at_y(front_leg_y)

    # Neck/Head protrude toward front (-Y).
    front_pts = verts[verts[:, 1] < front_leg_y - 0.04 * length_y]
    if len(front_pts) >= 6:
        nose_y = float(np.percentile(front_pts[:, 1], 4))
        nose_pts = front_pts[front_pts[:, 1] <= nose_y + 0.10 * length_y]
        head_tip = np.array([float(np.median(nose_pts[:, 0])), nose_y, float(np.median(nose_pts[:, 2]))], dtype=np.float64)
        neck_cut_y = front_leg_y - 0.25 * (front_leg_y - nose_y)
        neck_pts = front_pts[np.abs(front_pts[:, 1] - neck_cut_y) <= 0.12 * length_y]
        neck_pt = np.median(neck_pts, axis=0) if len(neck_pts) >= 3 else (0.7 * chest_pt + 0.3 * head_tip)
        head_base = 0.45 * neck_pt + 0.55 * head_tip
    else:
        neck_pt = chest_pt + np.array([0.0, -0.10 * length_y, 0.12 * h])
        head_base = neck_pt + np.array([0.0, -0.08 * length_y, 0.10 * h])
        head_tip = head_base + np.array([0.0, -0.10 * length_y, 0.0])

    # Tail protrudes toward back (+Y).
    back_pts = verts[verts[:, 1] > back_leg_y + 0.04 * length_y]
    if len(back_pts) >= 6:
        tail_tip_y = float(np.percentile(back_pts[:, 1], 96))
        tip_sel = back_pts[back_pts[:, 1] >= tail_tip_y - 0.10 * length_y]
        tail_tip = np.array([float(np.median(tip_sel[:, 0])), tail_tip_y, float(np.median(tip_sel[:, 2]))], dtype=np.float64)
        tail1 = 0.72 * hips_pt + 0.28 * tail_tip
        tail2 = 0.35 * hips_pt + 0.65 * tail_tip
    else:
        tail1 = hips_pt + np.array([0.0, 0.10 * length_y, 0.03 * h])
        tail2 = tail1 + np.array([0.0, 0.10 * length_y, 0.04 * h])
        tail_tip = tail2 + np.array([0.0, 0.08 * length_y, 0.02 * h])

    bones: dict[str, dict[str, list[float]]] = {
        "Root": {"head": [cx, mid_y, min_z], "tail": [cx, mid_y, min_z + 0.08 * h]},
        "Hips": {"head": hips_pt.tolist(), "tail": spine_pt.tolist()},
        "Spine": {"head": spine_pt.tolist(), "tail": chest_pt.tolist()},
        "Chest": {"head": chest_pt.tolist(), "tail": neck_pt.tolist()},
        "Neck": {"head": neck_pt.tolist(), "tail": head_base.tolist()},
        "Head": {"head": head_base.tolist(), "tail": head_tip.tolist()},
        "Tail1": {"head": tail1.tolist(), "tail": tail2.tolist()},
        "Tail2": {"head": tail2.tolist(), "tail": tail_tip.tolist()},
        "FrontLeftUpperLeg": {"head": fl_u.tolist(), "tail": fl_l.tolist()},
        "FrontLeftLowerLeg": {"head": fl_l.tolist(), "tail": fl_f.tolist()},
        "FrontLeftFoot": {"head": fl_f.tolist(), "tail": fl_t.tolist()},
        "FrontRightUpperLeg": {"head": fr_u.tolist(), "tail": fr_l.tolist()},
        "FrontRightLowerLeg": {"head": fr_l.tolist(), "tail": fr_f.tolist()},
        "FrontRightFoot": {"head": fr_f.tolist(), "tail": fr_t.tolist()},
        "BackLeftUpperLeg": {"head": bl_u.tolist(), "tail": bl_l.tolist()},
        "BackLeftLowerLeg": {"head": bl_l.tolist(), "tail": bl_f.tolist()},
        "BackLeftFoot": {"head": bl_f.tolist(), "tail": bl_t.tolist()},
        "BackRightUpperLeg": {"head": br_u.tolist(), "tail": br_l.tolist()},
        "BackRightLowerLeg": {"head": br_l.tolist(), "tail": br_f.tolist()},
        "BackRightFoot": {"head": br_f.tolist(), "tail": br_t.tolist()},
    }

    info = {
        "rig_type": "quadruped",
        "height": round(h, 5),
        "length_y": round(length_y, 5),
        "width_x": round(width_x, 5),
        "belly_z": round(belly_z, 5),
        "center_x": round(cx, 5),
        "mid_y": round(mid_y, 5),
    }
    return bones, info


def _apply_landmark_overrides(
    bones: dict[str, dict[str, list[float]]],
    override_path: str,
) -> None:
    data = json.loads(Path(override_path).read_text(encoding="utf-8"))
    overrides = data.get("bones", data)
    for bone_name, val in overrides.items():
        if bone_name not in bones:
            continue
        if isinstance(val, dict):
            if "head" in val:
                bones[bone_name]["head"] = [float(x) for x in val["head"]]
            if "tail" in val:
                bones[bone_name]["tail"] = [float(x) for x in val["tail"]]
        elif isinstance(val, list) and len(val) == 3:
            bones[bone_name]["head"] = [float(x) for x in val]


def _create_armature(
    spec: dict[str, Any],
    bones_lm: dict[str, dict[str, list[float]]],
    add_fingers: bool,
    height: float,
) -> bpy.types.Object:
    arm_data = bpy.data.armatures.new("Armature")
    arm_obj = bpy.data.objects.new("Armature", arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)

    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    bone_defs = list(spec["bones"])
    if add_fingers and spec.get("finger_bones"):
        bone_defs.extend(spec["finger_bones"])

    edit_bones = arm_data.edit_bones
    min_len = max(0.015 * height, 1e-3)
    for bdef in bone_defs:
        name = bdef["name"]
        if name not in bones_lm:
            continue
        eb = edit_bones.new(name)
        head = Vector(bones_lm[name]["head"])
        tail = Vector(bones_lm[name]["tail"])
        if (tail - head).length < min_len:
            tail = head + Vector((0.0, 0.0, min_len))
        eb.head = head
        eb.tail = tail
        eb.use_deform = True
        eb.use_connect = False
        parent_name = bdef.get("parent")
        if parent_name and parent_name in edit_bones:
            eb.parent = edit_bones[parent_name]

    bpy.ops.armature.select_all(action="SELECT")
    bpy.ops.armature.calculate_roll(type="GLOBAL_POS_Z")
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


def _point_to_segments_sq_dist(pts: np.ndarray, heads: np.ndarray, tails: np.ndarray) -> np.ndarray:
    """Compute squared distances from N points to B line segments -> (N, B) array."""
    seg = tails - heads  # (B, 3)
    seg_len_sq = np.sum(seg * seg, axis=1)  # (B,)
    seg_len_sq_safe = np.where(seg_len_sq < 1e-12, 1.0, seg_len_sq)

    diff = pts[:, None, :] - heads[None, :, :]  # (N, B, 3)
    t = np.sum(diff * seg[None, :, :], axis=2) / seg_len_sq_safe[None, :]
    t = np.clip(t, 0.0, 1.0)
    closest = heads[None, :, :] + t[:, :, None] * seg[None, :, :]
    delta = pts[:, None, :] - closest
    return np.sum(delta * delta, axis=2)


def _envelope_fallback_weights(
    mesh_obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
    vertex_indices: np.ndarray,
    height: float,
    root_name: str,
) -> None:
    """Compute smooth inverse-power segment distance weights with Laplacian edge smoothing."""
    mesh = mesh_obj.data
    n_verts = len(mesh.vertices)
    coords = np.empty(n_verts * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", coords)
    local_pts = coords.reshape((n_verts, 3))
    mat = np.array(mesh_obj.matrix_world, dtype=np.float64)
    world_pts = local_pts @ mat[:3, :3].T + mat[:3, 3]

    deform_bones = [b for b in arm_obj.data.bones if b.use_deform and b.name != root_name]
    if not deform_bones:
        deform_bones = [b for b in arm_obj.data.bones if b.use_deform]

    bone_names = [b.name for b in deform_bones]
    arm_mat = np.array(arm_obj.matrix_world, dtype=np.float64)
    heads = np.array([arm_mat[:3, :3] @ np.array(b.head_local) + arm_mat[:3, 3] for b in deform_bones], dtype=np.float64)
    tails = np.array([arm_mat[:3, :3] @ np.array(b.tail_local) + arm_mat[:3, 3] for b in deform_bones], dtype=np.float64)

    n_bones = len(bone_names)
    sq_d = _point_to_segments_sq_dist(world_pts, heads, tails)  # (N, B)
    eps = (0.015 * max(height, 1e-3)) ** 2
    raw_w = np.power(sq_d + eps, -2.5)
    row_sum = np.sum(raw_w, axis=1, keepdims=True)
    W = raw_w / np.where(row_sum < 1e-30, 1.0, row_sum)

    # 2 iterations of neighbor-edge Laplacian weight smoothing.
    if len(mesh.edges) > 0:
        adj: list[list[int]] = [[] for _ in range(n_verts)]
        edge_idx = np.empty(len(mesh.edges) * 2, dtype=np.int32)
        mesh.edges.foreach_get("vertices", edge_idx)
        pairs = edge_idx.reshape((-1, 2))
        for a, b in pairs:
            ia, ib = int(a), int(b)
            adj[ia].append(ib)
            adj[ib].append(ia)

        for _ in range(2):
            W_new = W.copy()
            for vi in vertex_indices:
                nbrs = adj[int(vi)]
                if nbrs:
                    W_new[vi] = 0.55 * W[vi] + 0.45 * np.mean(W[nbrs], axis=0)
            W = W_new

    # Ensure vertex groups exist for all deform bones.
    vg_map: dict[str, bpy.types.VertexGroup] = {}
    for name in bone_names:
        vg = mesh_obj.vertex_groups.get(name)
        if vg is None:
            vg = mesh_obj.vertex_groups.new(name=name)
        vg_map[name] = vg

    # Assign top 4 influences normalized to 1.0 for target vertices.
    k = min(4, n_bones)
    for vi in vertex_indices:
        vi_int = int(vi)
        row = W[vi_int]
        top_idx = np.argsort(row)[-k:][::-1]
        top_vals = row[top_idx]
        s = float(np.sum(top_vals))
        if s <= 1e-12:
            top_idx = [int(np.argmin(sq_d[vi_int]))]
            top_vals = np.array([1.0], dtype=np.float64)
            s = 1.0
        for b_i, val in zip(top_idx, top_vals):
            nv = float(val / s)
            if nv > 0.0:
                vg_map[bone_names[int(b_i)]].add([vi_int], nv, "REPLACE")


def _count_unweighted_vertices(mesh_obj: bpy.types.Object, deform_group_indices: set[int]) -> np.ndarray:
    mesh = mesh_obj.data
    unweighted: list[int] = []
    for v in mesh.vertices:
        total = sum(g.weight for g in v.groups if g.group in deform_group_indices)
        if total < 1e-4:
            unweighted.append(v.index)
    return np.array(unweighted, dtype=np.int32)


def _enforce_skin_invariants(
    mesh_obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
    height: float,
    root_name: str,
) -> dict[str, Any]:
    """Clean (<0.005), limit (<=4), normalize (==1.0), and repair any stragglers."""
    bpy.ops.object.select_all(action="DESELECT")
    mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = mesh_obj

    bpy.ops.object.vertex_group_clean(group_select_mode="ALL", limit=0.005)
    bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=4)
    bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)

    deform_names = {b.name for b in arm_obj.data.bones if b.use_deform}
    deform_indices = {vg.index for vg in mesh_obj.vertex_groups if vg.name in deform_names}
    still_unweighted = _count_unweighted_vertices(mesh_obj, deform_indices)
    if len(still_unweighted) > 0:
        _envelope_fallback_weights(mesh_obj, arm_obj, still_unweighted, height, root_name)
        bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=4)
        bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)

    # Final verification pass (pure Python) guaranteeing invariants.
    mesh = mesh_obj.data
    vg_by_index = {vg.index: vg for vg in mesh_obj.vertex_groups}
    deform_bones = [b for b in arm_obj.data.bones if b.use_deform and b.name != root_name] or list(arm_obj.data.bones)
    arm_mat = arm_obj.matrix_world
    mesh_mat = mesh_obj.matrix_world

    max_inf = 0
    unweighted = 0
    max_sum_err = 0.0
    for v in mesh.vertices:
        entries = [(g.group, float(g.weight)) for g in v.groups if g.group in deform_indices and g.weight > 1e-6]
        if not entries:
            wp = mesh_mat @ v.co
            best_bone = min(
                deform_bones,
                key=lambda b: _seg_dist_sq_vec(wp, arm_mat @ b.head_local, arm_mat @ b.tail_local),
            )
            vg = mesh_obj.vertex_groups.get(best_bone.name) or mesh_obj.vertex_groups.new(name=best_bone.name)
            vg.add([v.index], 1.0, "REPLACE")
            deform_indices.add(vg.index)
            vg_by_index[vg.index] = vg
            entries = [(vg.index, 1.0)]
        elif len(entries) > 4:
            entries.sort(key=lambda item: item[1], reverse=True)
            keep = entries[:4]
            drop = entries[4:]
            total = sum(w for _, w in keep)
            for gi, _ in drop:
                vg_by_index[gi].remove([v.index])
            for gi, w in keep:
                vg_by_index[gi].add([v.index], w / total, "REPLACE")
            entries = [(gi, w / total) for gi, w in keep]

        total = sum(w for _, w in entries)
        if total < 1e-4:
            unweighted += 1
        max_inf = max(max_inf, len(entries))
        max_sum_err = max(max_sum_err, abs(total - 1.0))

    return {
        "vertex_count": len(mesh.vertices),
        "unweighted_vertices": unweighted,
        "max_influences": max_inf,
        "max_weight_sum_error": round(max_sum_err, 6),
    }


def _seg_dist_sq_vec(p: Vector, a: Vector, b: Vector) -> float:
    ab = b - a
    denom = ab.length_squared
    if denom < 1e-12:
        return (p - a).length_squared
    t = max(0.0, min(1.0, (p - a).dot(ab) / denom))
    closest = a + ab * t
    return (p - closest).length_squared


def _skin_meshes(
    meshes: list[bpy.types.Object],
    arm_obj: bpy.types.Object,
    height: float,
    root_name: str,
) -> dict[str, Any]:
    strategies: list[str] = []
    per_mesh_stats: list[dict[str, Any]] = []

    for mesh_obj in meshes:
        # Remove any existing Armature modifiers to avoid double-binding.
        for mod in list(mesh_obj.modifiers):
            if mod.type == "ARMATURE":
                mesh_obj.modifiers.remove(mod)
        mesh_obj.vertex_groups.clear()

        heat_ok = False
        try:
            bpy.ops.object.select_all(action="DESELECT")
            mesh_obj.select_set(True)
            arm_obj.select_set(True)
            bpy.context.view_layer.objects.active = arm_obj
            bpy.ops.object.parent_set(type="ARMATURE_AUTO")
            heat_ok = True
        except RuntimeError:
            heat_ok = False

        if not heat_ok:
            # Ensure parenting + Armature modifier are wired before envelope fallback.
            mesh_obj.parent = arm_obj
            mod = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
            mod.object = arm_obj

        deform_names = {b.name for b in arm_obj.data.bones if b.use_deform}
        deform_indices = {vg.index for vg in mesh_obj.vertex_groups if vg.name in deform_names}
        unweighted = _count_unweighted_vertices(mesh_obj, deform_indices)
        n_verts = len(mesh_obj.data.vertices)

        if not heat_ok or len(unweighted) > 0.5 * n_verts:
            all_idx = np.arange(n_verts, dtype=np.int32)
            _envelope_fallback_weights(mesh_obj, arm_obj, all_idx, height, root_name)
            strategy = "envelope_fallback"
        elif len(unweighted) > 0:
            _envelope_fallback_weights(mesh_obj, arm_obj, unweighted, height, root_name)
            strategy = "bone_heat+envelope_fallback"
        else:
            strategy = "bone_heat"

        # Guarantee armature modifier references arm_obj.
        if not any(m.type == "ARMATURE" and m.object == arm_obj for m in mesh_obj.modifiers):
            mod = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
            mod.object = arm_obj

        stats = _enforce_skin_invariants(mesh_obj, arm_obj, height, root_name)
        stats["mesh"] = mesh_obj.name
        stats["skin_strategy"] = strategy
        strategies.append(strategy)
        per_mesh_stats.append(stats)

    return {
        "vertex_count": sum(s["vertex_count"] for s in per_mesh_stats),
        "unweighted_vertices": sum(s["unweighted_vertices"] for s in per_mesh_stats),
        "max_influences": max((s["max_influences"] for s in per_mesh_stats), default=0),
        "max_weight_sum_error": max((s["max_weight_sum_error"] for s in per_mesh_stats), default=0.0),
        "skin_strategy": "+".join(sorted(set(strategies))),
        "meshes": per_mesh_stats,
    }


def _create_test_animation(arm_obj: bpy.types.Object, rig_type: str) -> str:
    """Create 48-frame seamless looping rig_test-loop action (Blender 5.x safe, NO action.fcurves)."""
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

    if rig_type == "quadruped":
        animated = [
            "Spine", "Chest", "Neck", "Head", "Tail1", "Tail2",
            "FrontLeftUpperLeg", "FrontRightUpperLeg",
            "BackLeftUpperLeg", "BackRightUpperLeg",
        ]
        for bname in animated:
            _key(bname, (0, 0, 0), 1)
            _key(bname, (0, 0, 0), 24)
            _key(bname, (0, 0, 0), 48)
        _key("FrontLeftUpperLeg", (22, 0, 0), 12)
        _key("BackRightUpperLeg", (22, 0, 0), 12)
        _key("FrontRightUpperLeg", (-18, 0, 0), 12)
        _key("BackLeftUpperLeg", (-18, 0, 0), 12)
        _key("Tail1", (0, 0, 22), 12)
        _key("Tail2", (0, 0, 18), 12)
        _key("Head", (10, 0, 12), 12)
        _key("FrontRightUpperLeg", (22, 0, 0), 36)
        _key("BackLeftUpperLeg", (22, 0, 0), 36)
        _key("FrontLeftUpperLeg", (-18, 0, 0), 36)
        _key("BackRightUpperLeg", (-18, 0, 0), 36)
        _key("Tail1", (0, 0, -22), 36)
        _key("Tail2", (0, 0, -18), 36)
        _key("Head", (-8, 0, -12), 36)
    else:
        animated = [
            "Spine", "Chest", "Neck", "Head",
            "LeftUpperArm", "LeftLowerArm", "RightUpperArm", "RightLowerArm",
            "LeftUpperLeg", "LeftLowerLeg", "RightUpperLeg", "RightLowerLeg",
        ]
        for bname in animated:
            _key(bname, (0, 0, 0), 1)
            _key(bname, (0, 0, 0), 24)
            _key(bname, (0, 0, 0), 48)
        # Frame 12: arm wave/flex, slight squat, head nod.
        _key("LeftUpperArm", (0, 0, 28), 12)
        _key("LeftLowerArm", (0, 0, 32), 12)
        _key("RightUpperArm", (0, 0, -28), 12)
        _key("RightLowerArm", (0, 0, -32), 12)
        _key("LeftUpperLeg", (-16, 0, 0), 12)
        _key("LeftLowerLeg", (26, 0, 0), 12)
        _key("RightUpperLeg", (-16, 0, 0), 12)
        _key("RightLowerLeg", (26, 0, 0), 12)
        _key("Head", (14, 0, 0), 12)
        # Frame 36: opposite torso twist and head turn.
        _key("Spine", (0, 14, 0), 36)
        _key("Chest", (0, 18, 0), 36)
        _key("Head", (0, -20, 0), 36)
        _key("LeftUpperArm", (18, 0, 10), 36)
        _key("RightUpperArm", (-18, 0, -10), 36)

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
    root_name = spec.get("root_bone", "Root")

    _clear_scene()
    meshes = _import_glb(args.input)
    verts = _gather_world_vertices(meshes)

    if args.rig_type == "quadruped":
        bones_lm, info = _solve_quadruped_landmarks(verts)
        add_fingers = False
    else:
        bones_lm, info = _solve_humanoid_landmarks(verts, add_fingers=args.fingers)
        add_fingers = args.fingers

    if args.landmarks:
        _apply_landmark_overrides(bones_lm, args.landmarks)
        info["landmarks_override"] = args.landmarks

    # Save resolved landmarks for inspection/tweaking.
    lm_payload = {
        "meta": info,
        "bones": bones_lm,
    }
    Path(args.landmarks_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.landmarks_out).write_text(json.dumps(lm_payload, indent=2) + "\n", encoding="utf-8")

    arm_obj = _create_armature(spec, bones_lm, add_fingers=add_fingers, height=info["height"])
    skin_stats = _skin_meshes(meshes, arm_obj, height=info["height"], root_name=root_name)

    anim_names: list[str] = []
    if args.test_anim:
        anim_names.append(_create_test_animation(arm_obj, args.rig_type))

    _export_glb(args.output, with_anim=bool(anim_names))

    bone_names = [b.name for b in arm_obj.data.bones]
    core_names = spec.get("core_bone_names", [b["name"] for b in spec["bones"]])
    matched_core = [n for n in core_names if n in bone_names]
    coverage = (len(matched_core) / len(core_names)) if core_names else 1.0

    meta = {
        "rigger": "template",
        "rig_type": args.rig_type,
        "bone_count": len(bone_names),
        "bones": bone_names,
        "core_bone_coverage": round(coverage, 4),
        "animations": anim_names,
        "fingers": add_fingers,
        "landmark_info": info,
        **skin_stats,
    }
    Path(args.meta_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.meta_out).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[b_godot_rig] Rigged {args.output}: {len(bone_names)} bones, "
          f"strategy={skin_stats['skin_strategy']}, max_inf={skin_stats['max_influences']}, "
          f"unweighted={skin_stats['unweighted_vertices']}, anims={anim_names}")


if __name__ == "__main__":
    main()
