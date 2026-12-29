"""Curated game palettes (.hex) and perceptual OKLab color conversion / fitting.

Parsing and saving ``.hex`` palettes use only the Python stdlib so the LAN
server and CLI can list/validate palettes without NumPy. ``srgb_to_oklab``,
``oklab_to_srgb``, and ``fit_auto_palette_oklab`` import NumPy lazily so they
execute inside Blender's bundled Python 3.13 during Stage 6.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

from lib.paths import assets_dir

AUTO_PALETTES: tuple[str, ...] = ("auto-16", "auto-24", "auto-32")

_HEX_COLOR_RE = re.compile(r"^#?([0-9a-fA-F]{6})(?:\s*(?:[;#].*)?)?$")


def palettes_dir() -> Path:
    """Return the repository ``assets/palettes`` directory."""
    return assets_dir() / "palettes"


def is_auto_palette(name: str) -> bool:
    """Return True if ``name`` refers to an adaptive OKLab palette (e.g. ``auto-24``)."""
    return parse_auto_palette_size(name) is not None


def parse_auto_palette_size(name: str) -> int | None:
    """Extract target color count from ``auto-<N>`` strings, else return None."""
    cleaned = name.strip().lower()
    if not cleaned.startswith("auto-"):
        return None
    suffix = cleaned[5:]
    if not suffix.isdigit():
        return None
    n = int(suffix)
    if n < 2 or n > 256:
        raise ValueError(f"Auto palette size must be between 2 and 256, got {n}")
    return n


def list_palettes() -> list[str]:
    """Return sorted list of built-in palette names plus adaptive ``auto-*`` entries."""
    names: set[str] = set(AUTO_PALETTES)
    pdir = palettes_dir()
    if pdir.is_dir():
        for entry in pdir.glob("*.hex"):
            if entry.is_file():
                names.add(entry.stem)
    return sorted(names)


def _parse_hex_line(line: str) -> tuple[int, int, int] | None:
    stripped = line.strip()
    if not stripped:
        return None
    if stripped.startswith(";"):
        return None
    match = _HEX_COLOR_RE.match(stripped)
    if match:
        hx = match.group(1)
        return (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))
    if stripped.startswith("#"):
        # Comment line beginning with '#' that is not a 6-digit hex color.
        return None
    raise ValueError(f"Invalid hex palette line: {line!r}")


def load_palette_rgb(name_or_path: str | Path) -> list[tuple[int, int, int]]:
    """Load a ``.hex`` palette by built-in name or explicit filesystem path."""
    raw = str(name_or_path).strip()
    if not raw:
        raise ValueError("Palette name or path must not be empty")

    candidate = Path(raw).expanduser()
    if candidate.is_file():
        path = candidate
    else:
        stem = raw[:-4] if raw.lower().endswith(".hex") else raw
        path = palettes_dir() / f"{stem}.hex"
        if not path.is_file():
            available = ", ".join(list_palettes())
            raise FileNotFoundError(
                f"Palette {raw!r} not found at {path}. Available: {available}"
            )

    colors: list[tuple[int, int, int]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parsed = _parse_hex_line(line)
        if parsed is not None:
            colors.append(parsed)

    if not colors:
        raise ValueError(f"Palette file {path} contains no valid hex colors")
    return colors


def save_palette_hex(rgb_u8: Iterable[Iterable[int]], path: Path) -> None:
    """Write an iterable or ``(K, 3)`` uint8 array of RGB tuples to a ``.hex`` file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for entry in rgb_u8:
        r, g, b = int(entry[0]), int(entry[1]), int(entry[2])
        r = max(0, min(255, r))
        g = max(0, min(255, g))
        b = max(0, min(255, b))
        lines.append(f"{r:02x}{g:02x}{b:02x}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# NumPy OKLab color math & adaptive palette fitting (run inside Blender Python)
# ---------------------------------------------------------------------------


def srgb_to_oklab(rgb_0_1):
    """Convert sRGB floats in ``[0, 1]`` of shape ``(..., 3)`` to OKLab ``(L, a, b)``."""
    import numpy as np

    rgb = np.clip(np.asarray(rgb_0_1, dtype=np.float32), 0.0, 1.0)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, np.power((rgb + 0.055) / 1.055, 2.4))

    r = lin[..., 0]
    g = lin[..., 1]
    b = lin[..., 2]

    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b

    l_ = np.cbrt(np.maximum(l, 0.0))
    m_ = np.cbrt(np.maximum(m, 0.0))
    s_ = np.cbrt(np.maximum(s, 0.0))

    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_out = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return np.stack((L, a, b_out), axis=-1).astype(np.float32)


def oklab_to_srgb(lab):
    """Convert OKLab ``(L, a, b)`` of shape ``(..., 3)`` to sRGB floats in ``[0, 1]``."""
    import numpy as np

    lab_arr = np.asarray(lab, dtype=np.float32)
    L = lab_arr[..., 0]
    a = lab_arr[..., 1]
    b = lab_arr[..., 2]

    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b

    l = l_ * l_ * l_
    m = m_ * m_ * m_
    s = s_ * s_ * s_

    r_lin = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g_lin = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b_lin = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s

    lin = np.clip(np.stack((r_lin, g_lin, b_lin), axis=-1), 0.0, 1.0)
    srgb = np.where(
        lin <= 0.0031308,
        12.92 * lin,
        1.055 * np.power(lin, 1.0 / 2.4) - 0.055,
    )
    return np.clip(srgb, 0.0, 1.0).astype(np.float32)


def _kmeans_pp_init(points, k: int, rng, fixed_centers=None):
    import numpy as np

    n = points.shape[0]
    centers = []
    if fixed_centers is not None and len(fixed_centers) > 0:
        for fc in fixed_centers:
            centers.append(fc.astype(np.float32))
    else:
        idx0 = int(rng.integers(0, n))
        centers.append(points[idx0].astype(np.float32))

    # Track minimum squared distance from each point to any chosen center.
    c0 = centers[0]
    min_d2 = np.sum((points - c0) ** 2, axis=1)
    for c in centers[1:]:
        d2 = np.sum((points - c) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)

    while len(centers) < k:
        total = float(np.sum(min_d2))
        if total <= 1e-12:
            idx = int(rng.integers(0, n))
        else:
            probs = min_d2 / total
            idx = int(rng.choice(n, p=probs))
        new_c = points[idx].astype(np.float32)
        centers.append(new_c)
        d2 = np.sum((points - new_c) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)

    return np.stack(centers[:k], axis=0).astype(np.float32)


def fit_auto_palette_oklab(
    albedo_frames: list,
    alpha_frames: list,
    n_colors: int = 24,
    seed: int = 42,
):
    """Fit a deterministic OKLab palette across foreground pixels with dark outline anchors.

    Returns a ``(n_colors, 3)`` ``uint8`` RGB array.
    """
    import numpy as np

    if n_colors < 2:
        raise ValueError(f"n_colors must be >= 2, got {n_colors}")

    fg_chunks = []
    for albedo, alpha in zip(albedo_frames, alpha_frames):
        alb = np.asarray(albedo, dtype=np.float32)
        if alb.ndim == 3 and alb.shape[2] >= 3:
            alb = alb[..., :3]
        alp = np.asarray(alpha, dtype=np.float32)
        if alp.ndim == 3:
            alp = alp[..., 0]
        mask = alp >= 0.5
        if np.any(mask):
            fg_chunks.append(np.clip(alb[mask], 0.0, 1.0))

    if not fg_chunks:
        # Fallback neutral slate ramp when no foreground pixels exist.
        ramp = np.linspace(0.05, 0.90, n_colors, dtype=np.float32)
        rgb = np.stack((ramp * 0.95, ramp * 0.97, ramp), axis=-1)
        return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)

    pixels_rgb = np.concatenate(fg_chunks, axis=0)
    rng = np.random.default_rng(seed)

    # Cap sample size deterministically for fast execution on large atlases.
    max_samples = 65536
    if pixels_rgb.shape[0] > max_samples:
        idx = rng.choice(pixels_rgb.shape[0], size=max_samples, replace=False)
        pixels_rgb = pixels_rgb[idx]

    pixels_lab = srgb_to_oklab(pixels_rgb)

    # Reserve dark outline / shadow ramp anchors so selective outlines always
    # have rich dark palette entries (never muddy mid-gray).
    anchor_rgb_base = np.array([[0.055, 0.063, 0.090]], dtype=np.float32)
    fixed_anchors = [srgb_to_oklab(anchor_rgb_base)[0]]

    if n_colors >= 6:
        # Add a second shadow anchor by darkening the median foreground chroma.
        med_lab = np.median(pixels_lab, axis=0).astype(np.float32)
        shadow_anchor = np.array(
            [min(0.28, max(0.16, float(med_lab[0]) * 0.34)), float(med_lab[1]) * 0.65, float(med_lab[2]) * 0.65 - 0.015],
            dtype=np.float32,
        )
        fixed_anchors.append(shadow_anchor)

    if n_colors >= 12:
        # Add a warm dark-umber outline anchor for skin/wood/gold sprites.
        warm_anchor = srgb_to_oklab(np.array([[0.15, 0.09, 0.075]], dtype=np.float32))[0]
        fixed_anchors.append(warm_anchor)

    n_fixed = min(len(fixed_anchors), max(1, n_colors // 4))
    fixed_anchors = fixed_anchors[:n_fixed]

    centers = _kmeans_pp_init(pixels_lab, n_colors, rng, fixed_centers=fixed_anchors)

    # Run Lloyd iterations while keeping the reserved dark outline anchors pinned
    # at indices [0:n_fixed] (slightly blending wouldn't be safe for dark guarantee).
    for _ in range(18):
        # Compute squared distances in OKLab: (N, K)
        # Process in chunks if N is large to keep peak memory tiny.
        labels = np.empty(pixels_lab.shape[0], dtype=np.int32)
        chunk_size = 8192
        for start in range(0, pixels_lab.shape[0], chunk_size):
            end = min(start + chunk_size, pixels_lab.shape[0])
            diff = pixels_lab[start:end, None, :] - centers[None, :, :]
            d2 = np.sum(diff * diff, axis=2)
            labels[start:end] = np.argmin(d2, axis=1)

        new_centers = centers.copy()
        for k in range(n_fixed, n_colors):
            members = pixels_lab[labels == k]
            if members.shape[0] > 0:
                new_centers[k] = np.mean(members, axis=0)
        shift = float(np.max(np.linalg.norm(new_centers - centers, axis=1)))
        centers = new_centers
        if shift < 1e-4:
            break

    rgb_out = oklab_to_srgb(centers)
    return np.clip(np.round(rgb_out * 255.0), 0, 255).astype(np.uint8)
