"""NumPy OKLab pixel-art stylizer and Godot 4 2D normal/specular packer.

All input and output 2D image arrays use **top-to-bottom row ordering**
(``row 0`` = top of image, ``row H-1`` = bottom of image). When extracting
buffers from Blender's ``Image.pixels`` (which is bottom-to-top), flip rows
vertically once (``arr[::-1]``) before passing them to :func:`stylize_frame`.

``cam_normal`` is expressed in camera space where:
- ``+X`` = right
- ``+Y`` = up
- ``+Z`` = out of the screen toward the camera

The emitted ``normal`` map encodes **Godot 4 CanvasTexture 2D normals**
(``+X`` right, ``+Y`` screen-down, ``+Z`` out of screen):
- ``R = round((0.5 + 0.5 * nx) * 255)``
- ``G = round((0.5 - 0.5 * ny) * 255)``
- ``B = round((0.5 + 0.5 * max(0.0, nz)) * 255)``
"""

from __future__ import annotations

import numpy as np

from lib.pixel.palettes import oklab_to_srgb, srgb_to_oklab

_BAYER2 = np.array(
    [
        [0.0, 2.0],
        [3.0, 1.0],
    ],
    dtype=np.float32,
) / 4.0

_BAYER4 = np.array(
    [
        [0.0, 8.0, 2.0, 10.0],
        [12.0, 4.0, 14.0, 6.0],
        [3.0, 11.0, 1.0, 9.0],
        [15.0, 7.0, 13.0, 5.0],
    ],
    dtype=np.float32,
) / 16.0

_TRANSITION_HALF_WIDTH = 0.06
_BAND_THRESHOLDS: dict[int, tuple[float, ...]] = {
    2: (0.42,),
    3: (0.35, 0.74),
    4: (0.25, 0.52, 0.78),
}


def _as_hw(arr: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 3:
        a = a[..., 0]
    if a.ndim != 2:
        raise ValueError(f"{name} must have shape (H, W), got {arr.shape}")
    return a


def _as_hw3(arr: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim != 3 or a.shape[2] < 3:
        raise ValueError(f"{name} must have shape (H, W, 3), got {arr.shape}")
    return a[..., :3]


def _bayer_centered(height: int, width: int, dither: str) -> np.ndarray | None:
    mode = dither.strip().lower()
    if mode in ("", "none"):
        return None
    if mode == "bayer2":
        mat = _BAYER2
    elif mode == "bayer4":
        mat = _BAYER4
    else:
        raise ValueError(f"Unsupported dither mode {dither!r}; expected 'none', 'bayer2', or 'bayer4'")
    reps_y = (height + mat.shape[0] - 1) // mat.shape[0]
    reps_x = (width + mat.shape[1] - 1) // mat.shape[1]
    tiled = np.tile(mat, (reps_y, reps_x))[:height, :width]
    # Center to [-1.0, +1.0] around 0.5 so transition bands dither symmetrically.
    return (tiled - 0.5 + 0.5 / float(mat.size)) * 2.0


def _quantize_cel_bands(
    ndotl: np.ndarray,
    bands: int,
    dither: str,
) -> np.ndarray:
    thresholds = _BAND_THRESHOLDS.get(bands)
    if thresholds is None:
        raise ValueError(f"bands must be one of {{2, 3, 4}}, got {bands}")

    h, w = ndotl.shape
    bayer = _bayer_centered(h, w, dither)
    band_idx = np.zeros((h, w), dtype=np.int32)

    for t in thresholds:
        if bayer is not None:
            in_band = np.abs(ndotl - t) <= _TRANSITION_HALF_WIDTH
            eff_ndotl = np.where(in_band, ndotl + bayer * _TRANSITION_HALF_WIDTH, ndotl)
        else:
            eff_ndotl = ndotl
        band_idx += (eff_ndotl >= t).astype(np.int32)
    return band_idx


def _encode_godot_normal(nx: np.ndarray, ny: np.ndarray, nz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r = np.clip(np.round((0.5 + 0.5 * nx) * 255.0), 0.0, 255.0).astype(np.uint8)
    # Flip Y: Blender camera +Y is Up, Godot 4 2D screen +Y is Down.
    g = np.clip(np.round((0.5 - 0.5 * ny) * 255.0), 0.0, 255.0).astype(np.uint8)
    b = np.clip(np.round((0.5 + 0.5 * np.clip(nz, 0.0, 1.0)) * 255.0), 0.0, 255.0).astype(np.uint8)
    return r, g, b


def _nearest_palette_indices(lab_pixels: np.ndarray, pal_lab: np.ndarray) -> np.ndarray:
    if lab_pixels.shape[0] == 0:
        return np.empty(0, dtype=np.int32)
    diff = lab_pixels[:, None, :] - pal_lab[None, :, :]
    d2 = np.sum(diff * diff, axis=2)
    return np.argmin(d2, axis=1).astype(np.int32)


def stylize_frame(
    albedo_srgb: np.ndarray,
    alpha: np.ndarray,
    cam_normal: np.ndarray,
    view_depth: np.ndarray,
    metallic: np.ndarray,
    roughness: np.ndarray,
    palette_u8: np.ndarray,
    *,
    bands: int = 3,
    dither: str = "none",
    outline: str = "selective",
    light_dir: tuple[float, float, float] = (-0.42, 0.58, 0.70),
) -> dict[str, np.ndarray]:
    """Stylize a single top-to-bottom ``(H, W, ...)`` G-buffer frame into pixel art.

    Returns a dict with ``"diffuse"``, ``"normal"``, and ``"specular"`` RGBA
    ``uint8`` arrays of shape ``(H, W, 4)``.
    """
    outline_mode = outline.strip().lower()
    if outline_mode not in ("selective", "black", "none"):
        raise ValueError(f"outline must be 'selective', 'black', or 'none', got {outline!r}")

    alb = np.clip(_as_hw3(albedo_srgb, "albedo_srgb"), 0.0, 1.0)
    alp = _as_hw(alpha, "alpha")
    nrm_in = _as_hw3(cam_normal, "cam_normal")
    depth = _as_hw(view_depth, "view_depth")
    met = np.clip(_as_hw(metallic, "metallic"), 0.0, 1.0)
    rgh = np.clip(_as_hw(roughness, "roughness"), 0.0, 1.0)

    h, w = alp.shape
    pal_u8 = np.asarray(palette_u8, dtype=np.uint8)
    if pal_u8.ndim != 2 or pal_u8.shape[1] != 3 or pal_u8.shape[0] == 0:
        raise ValueError(f"palette_u8 must have shape (K, 3), got {pal_u8.shape}")
    pal_lab = srgb_to_oklab(pal_u8.astype(np.float32) / 255.0)

    # Step 1: Foreground mask.
    fg = alp >= 0.5

    # Step 2: Normalize camera normals on fg and compute N·L.
    nrm = np.zeros((h, w, 3), dtype=np.float32)
    nrm[..., 2] = 1.0
    if np.any(fg):
        fg_n = nrm_in[fg]
        norms = np.linalg.norm(fg_n, axis=1, keepdims=True)
        safe_norms = np.where(norms > 1e-6, norms, 1.0)
        unit_n = np.where(norms > 1e-6, fg_n / safe_norms, np.array([[0.0, 0.0, 1.0]], dtype=np.float32))
        nrm[fg] = unit_n

    lvec = np.asarray(light_dir, dtype=np.float32)
    l_norm = float(np.linalg.norm(lvec))
    if l_norm <= 1e-6:
        lvec = np.array([-0.42, 0.58, 0.70], dtype=np.float32)
        l_norm = float(np.linalg.norm(lvec))
    lx, ly, lz = lvec / l_norm

    ndotl = np.clip(nrm[..., 0] * lx + nrm[..., 1] * ly + nrm[..., 2] * lz, 0.0, 1.0)

    # Step 3: Stepped cel ramp in OKLab with optional Bayer transition dithering.
    band_idx = _quantize_cel_bands(ndotl, bands=bands, dither=dither)
    lab = srgb_to_oklab(alb)
    gate = np.clip(met * 0.8 + (1.0 - rgh) * 0.7, 0.15, 1.0)

    if bands == 2:
        shadow = fg & (band_idx == 0)
        lab[shadow, 0] *= 0.62
        lab[shadow, 1] += 0.006
        lab[shadow, 2] -= 0.025
    elif bands == 3:
        shadow = fg & (band_idx == 0)
        high = fg & (band_idx == 2)
        lab[shadow, 0] *= 0.62
        lab[shadow, 1] += 0.006
        lab[shadow, 2] -= 0.025
        lab[high, 0] += 0.10 * gate[high]
    else:  # bands == 4
        deep_shadow = fg & (band_idx == 0)
        mid_shadow = fg & (band_idx == 1)
        high = fg & (band_idx == 3)
        lab[deep_shadow, 0] *= 0.50
        lab[deep_shadow, 1] += 0.008
        lab[deep_shadow, 2] -= 0.032
        lab[mid_shadow, 0] *= 0.72
        lab[mid_shadow, 1] += 0.004
        lab[mid_shadow, 2] -= 0.015
        lab[high, 0] += 0.11 * gate[high]

    lab[..., 0] = np.clip(lab[..., 0], 0.0, 1.0)

    # Step 4: Interior depth & normal crease darkening across 4-connected fg pairs.
    crease_mask = np.zeros((h, w), dtype=bool)
    if np.any(fg):
        fg_depths = depth[fg]
        depth_span = float(np.max(fg_depths) - np.min(fg_depths))
        depth_thresh = max(0.06 * depth_span, 1e-3)

        # (dy, dx) for N, S, E, W neighbors.
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            if dy == -1:
                p_sl = (slice(1, h), slice(0, w))
                q_sl = (slice(0, h - 1), slice(0, w))
            elif dy == 1:
                p_sl = (slice(0, h - 1), slice(0, w))
                q_sl = (slice(1, h), slice(0, w))
            elif dx == -1:
                p_sl = (slice(0, h), slice(1, w))
                q_sl = (slice(0, h), slice(0, w - 1))
            else:
                p_sl = (slice(0, h), slice(0, w - 1))
                q_sl = (slice(0, h), slice(1, w))

            both_fg = fg[p_sl] & fg[q_sl]
            # Darken the farther (larger view_depth) pixel across depth jumps.
            farther = (depth[p_sl] - depth[q_sl]) > depth_thresh
            ndot = np.sum(nrm[p_sl] * nrm[q_sl], axis=2)
            n_crease = ndot < 0.30
            crease_mask[p_sl] |= both_fg & (farther | n_crease)

        lab[crease_mask, 0] *= 0.72

    # Step 5: Nearest-color quantization in OKLab on foreground pixels.
    diffuse = np.zeros((h, w, 4), dtype=np.uint8)
    quant_lab = np.zeros((h, w, 3), dtype=np.float32)
    if np.any(fg):
        fg_idx = _nearest_palette_indices(lab[fg], pal_lab)
        diffuse[fg, :3] = pal_u8[fg_idx]
        diffuse[fg, 3] = 255
        quant_lab[fg] = pal_lab[fg_idx]

    # Step 6: 4-connected (N, S, E, W ONLY — zero diagonal dilation) 1px outer outline.
    pad_fg = np.pad(fg, ((1, 1), (1, 1)), mode="constant", constant_values=False)
    fg_up = pad_fg[:-2, 1:-1]     # neighbor at (y - 1, x)
    fg_down = pad_fg[2:, 1:-1]    # neighbor at (y + 1, x)
    fg_left = pad_fg[1:-1, :-2]   # neighbor at (y, x - 1)
    fg_right = pad_fg[1:-1, 2:]   # neighbor at (y, x + 1)

    if outline_mode == "none":
        outline_mask = np.zeros((h, w), dtype=bool)
    else:
        outline_mask = (~fg) & (fg_up | fg_down | fg_left | fg_right)

    # Precompute nearest 4-neighbor fg attributes for outline pixels (color & normal).
    # When multiple 4-neighbors are foreground, pick the closest-to-camera (smallest depth).
    out_src_lab = np.zeros((h, w, 3), dtype=np.float32)
    out_src_nrm = np.zeros((h, w, 3), dtype=np.float32)
    out_src_nrm[..., 2] = 1.0
    out_dir_x = np.zeros((h, w), dtype=np.float32)
    out_dir_y = np.zeros((h, w), dtype=np.float32)

    if np.any(outline_mask):
        best_depth = np.full((h, w), np.inf, dtype=np.float32)

        def _consider(mask_n: np.ndarray, sl_src: tuple[slice, slice], sl_dst: tuple[slice, slice], odx: float, ody: float) -> None:
            cand_depth = np.full((h, w), np.inf, dtype=np.float32)
            cand_depth[sl_dst] = depth[sl_src]
            take = outline_mask & mask_n & (cand_depth < best_depth)
            if np.any(take):
                best_depth[take] = cand_depth[take]
                shifted_lab = np.zeros((h, w, 3), dtype=np.float32)
                shifted_lab[sl_dst] = quant_lab[sl_src]
                out_src_lab[take] = shifted_lab[take]
                shifted_nrm = np.zeros((h, w, 3), dtype=np.float32)
                shifted_nrm[sl_dst] = nrm[sl_src]
                out_src_nrm[take] = shifted_nrm[take]
                # Accumulate outward direction in camera coordinates (+X right, +Y up).
                out_dir_x[outline_mask & mask_n] += odx
                out_dir_y[outline_mask & mask_n] += ody

        # If neighbor is UP (y-1), outward direction from fg to outline is DOWN (0, -1).
        _consider(fg_up, (slice(0, h - 1), slice(0, w)), (slice(1, h), slice(0, w)), 0.0, -1.0)
        # If neighbor is DOWN (y+1), outward direction is UP (0, +1).
        _consider(fg_down, (slice(1, h), slice(0, w)), (slice(0, h - 1), slice(0, w)), 0.0, +1.0)
        # If neighbor is LEFT (x-1), outward direction is RIGHT (+1, 0).
        _consider(fg_left, (slice(0, h), slice(0, w - 1)), (slice(0, h), slice(1, w)), +1.0, 0.0)
        # If neighbor is RIGHT (x+1), outward direction is LEFT (-1, 0).
        _consider(fg_right, (slice(0, h), slice(1, w)), (slice(0, h), slice(0, w - 1)), -1.0, 0.0)

        if outline_mode == "black":
            diffuse[outline_mask, 0] = 16
            diffuse[outline_mask, 1] = 18
            diffuse[outline_mask, 2] = 22
            diffuse[outline_mask, 3] = 255
        else:  # "selective"
            sel_lab = out_src_lab[outline_mask].copy()
            sel_lab[:, 0] = np.clip(sel_lab[:, 0] * 0.32, 0.0, 0.35)
            # Snap to nearest palette entry; fall back to darkened RGB if nearest entry isn't dark enough.
            snap_idx = _nearest_palette_indices(sel_lab, pal_lab)
            snapped_rgb = pal_u8[snap_idx].copy()
            snapped_L = pal_lab[snap_idx, 0]
            too_bright = snapped_L > 0.35
            if np.any(too_bright):
                fallback_rgb = np.clip(np.round(oklab_to_srgb(sel_lab[too_bright]) * 255.0), 0.0, 255.0).astype(np.uint8)
                snapped_rgb[too_bright] = fallback_rgb
            diffuse[outline_mask, :3] = snapped_rgb
            diffuse[outline_mask, 3] = 255

    # Step 7: Godot 4 CanvasTexture 2D normal map (+X right, +Y down, +Z out).
    normal = np.zeros((h, w, 4), dtype=np.uint8)
    normal[..., 0] = 128
    normal[..., 1] = 128
    normal[..., 2] = 255
    normal[..., 3] = 0

    if np.any(fg):
        nr, ng, nb = _encode_godot_normal(nrm[fg, 0], nrm[fg, 1], nrm[fg, 2])
        normal[fg, 0] = nr
        normal[fg, 1] = ng
        normal[fg, 2] = nb
        normal[fg, 3] = 255

    if np.any(outline_mask):
        dx = out_dir_x[outline_mask]
        dy = out_dir_y[outline_mask]
        dlen = np.hypot(dx, dy)
        safe_dlen = np.where(dlen > 1e-6, dlen, 1.0)
        dx = np.where(dlen > 1e-6, dx / safe_dlen, 0.0)
        dy = np.where(dlen > 1e-6, dy / safe_dlen, 0.0)

        onx = out_src_nrm[outline_mask, 0] + dx * 0.45
        ony = out_src_nrm[outline_mask, 1] + dy * 0.45
        onz = np.maximum(out_src_nrm[outline_mask, 2], 0.1)
        olen = np.sqrt(onx * onx + ony * ony + onz * onz)
        olen = np.where(olen > 1e-6, olen, 1.0)
        onx /= olen
        ony /= olen
        onz /= olen

        or_, og, ob = _encode_godot_normal(onx, ony, onz)
        normal[outline_mask, 0] = or_
        normal[outline_mask, 1] = og
        normal[outline_mask, 2] = ob
        normal[outline_mask, 3] = 255

    # Step 8: Godot 4 2D specular map.
    specular = np.zeros((h, w, 4), dtype=np.uint8)
    if np.any(fg):
        spec_val = np.clip(np.round(np.clip(met[fg] * 0.85 + (1.0 - rgh[fg]) * 0.35, 0.0, 1.0) * 255.0), 0.0, 255.0).astype(np.uint8)
        specular[fg, 0] = spec_val
        specular[fg, 1] = spec_val
        specular[fg, 2] = spec_val
        specular[fg, 3] = 255
    if np.any(outline_mask):
        specular[outline_mask, 0] = 0
        specular[outline_mask, 1] = 0
        specular[outline_mask, 2] = 0
        specular[outline_mask, 3] = 255

    return {
        "diffuse": diffuse,
        "normal": normal,
        "specular": specular,
    }
