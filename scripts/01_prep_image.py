#!/usr/bin/env python3
"""Stage 1: Prepare input image for 3D generation.

Steps:
  1. Load input image (supports PNG natively via pure-stdlib codec; uses PIL or
     macOS `sips` / Blender conversion for JPEG/WebP/etc.).
  2. Extract foreground alpha:
       a. Reuse existing non-trivial alpha (min_alpha < 250) unless --force-rembg.
       b. Try rembg / RMBG-2.0 / BiRefNet (active Python or <DATA_DIR>/envs/env-core).
       c. Fall back cleanly to border-sampled background color flood-fill chroma key.
  3. Defringe 1px alpha edge halo against background color.
  4. Tight crop (alpha > 16), uniformly scale, and center on size x size RGBA
     canvas with max(fg_w, fg_h) / size == fill_ratio (default 0.85).
  5. Optional --check-humanoid-pose heuristic (or MediaPipe if installed).
  6. Write input_raw.png, mask.png, rgba.png, and prep_meta.json.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.backends import env_python, find_blender, resolve_data_dir

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


# ---------------------------------------------------------------------------
# Pure-stdlib PNG reader / writer (supports 8/16-bit non-interlaced PNG)
# ---------------------------------------------------------------------------


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _unfilter_scanlines(
    raw: bytes, width: int, height: int, bpp: int, stride: int
) -> bytearray:
    out = bytearray(height * stride)
    src_pos = 0
    for y in range(height):
        flt = raw[src_pos]
        src_pos += 1
        row_start = y * stride
        prev_start = (y - 1) * stride
        if flt == 0:
            out[row_start : row_start + stride] = raw[src_pos : src_pos + stride]
        elif flt == 1:
            for i in range(stride):
                left = out[row_start + i - bpp] if i >= bpp else 0
                out[row_start + i] = (raw[src_pos + i] + left) & 0xFF
        elif flt == 2:
            if y == 0:
                out[row_start : row_start + stride] = raw[src_pos : src_pos + stride]
            else:
                for i in range(stride):
                    out[row_start + i] = (raw[src_pos + i] + out[prev_start + i]) & 0xFF
        elif flt == 3:
            for i in range(stride):
                left = out[row_start + i - bpp] if i >= bpp else 0
                up = out[prev_start + i] if y > 0 else 0
                out[row_start + i] = (raw[src_pos + i] + ((left + up) >> 1)) & 0xFF
        elif flt == 4:
            for i in range(stride):
                left = out[row_start + i - bpp] if i >= bpp else 0
                up = out[prev_start + i] if y > 0 else 0
                ul = out[prev_start + i - bpp] if (y > 0 and i >= bpp) else 0
                out[row_start + i] = (
                    raw[src_pos + i] + _paeth_predictor(left, up, ul)
                ) & 0xFF
        else:
            raise ValueError(f"Unsupported PNG filter byte {flt} on row {y}")
        src_pos += stride
    return out


def read_png_rgba(path: Path) -> tuple[int, int, bytearray]:
    """Read a PNG file into (width, height, RGBA bytearray)."""
    data = path.read_bytes()
    if data[:8] != PNG_SIGNATURE:
        raise ValueError(f"Not a PNG file: {path}")

    pos = 8
    width = height = bit_depth = color_type = interlace = 0
    idat_chunks: list[bytes] = []
    palette: bytes = b""
    trns: bytes = b""

    while pos < len(data):
        length, ctype = struct.unpack_from(">I4s", data, pos)
        pos += 8
        chunk = data[pos : pos + length]
        pos += length + 4  # skip CRC
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, comp, flt, interlace = (
                struct.unpack(">IIBBBBB", chunk)
            )
            if comp != 0 or flt != 0:
                raise ValueError(f"Unsupported PNG compression/filter method: {comp}/{flt}")
        elif ctype == b"PLTE":
            palette = chunk
        elif ctype == b"tRNS":
            trns = chunk
        elif ctype == b"IDAT":
            idat_chunks.append(chunk)
        elif ctype == b"IEND":
            break

    if interlace != 0:
        raise ValueError("Interlaced PNG requires PIL or sips conversion")

    channels_map = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
    if color_type not in channels_map:
        raise ValueError(f"Unsupported PNG color_type {color_type}")
    channels = channels_map[color_type]

    if bit_depth not in (8, 16):
        raise ValueError(f"Unsupported PNG bit_depth {bit_depth} (use PIL/sips)")

    bytes_per_sample = bit_depth // 8
    bpp = channels * bytes_per_sample
    stride = width * bpp
    raw = zlib.decompress(b"".join(idat_chunks))
    pixels = _unfilter_scanlines(raw, width, height, bpp, stride)

    rgba = bytearray(width * height * 4)
    if color_type == 6 and bit_depth == 8:
        return width, height, pixels

    if color_type == 2 and bit_depth == 8:
        for i in range(width * height):
            si = i * 3
            di = i * 4
            rgba[di] = pixels[si]
            rgba[di + 1] = pixels[si + 1]
            rgba[di + 2] = pixels[si + 2]
            rgba[di + 3] = 255
        return width, height, rgba

    if color_type == 0 and bit_depth == 8:
        for i in range(width * height):
            g = pixels[i]
            di = i * 4
            rgba[di] = g
            rgba[di + 1] = g
            rgba[di + 2] = g
            rgba[di + 3] = 255
        return width, height, rgba

    if color_type == 4 and bit_depth == 8:
        for i in range(width * height):
            si = i * 2
            di = i * 4
            g = pixels[si]
            rgba[di] = g
            rgba[di + 1] = g
            rgba[di + 2] = g
            rgba[di + 3] = pixels[si + 1]
        return width, height, rgba

    if color_type == 3 and bit_depth == 8:
        for i in range(width * height):
            idx = pixels[i]
            di = i * 4
            pi = idx * 3
            rgba[di] = palette[pi]
            rgba[di + 1] = palette[pi + 1]
            rgba[di + 2] = palette[pi + 2]
            rgba[di + 3] = trns[idx] if idx < len(trns) else 255
        return width, height, rgba

    # 16-bit fallback: take high byte of each channel
    for i in range(width * height):
        si = i * bpp
        di = i * 4
        if color_type == 6:
            rgba[di] = pixels[si]
            rgba[di + 1] = pixels[si + 2]
            rgba[di + 2] = pixels[si + 4]
            rgba[di + 3] = pixels[si + 6]
        elif color_type == 2:
            rgba[di] = pixels[si]
            rgba[di + 1] = pixels[si + 2]
            rgba[di + 2] = pixels[si + 4]
            rgba[di + 3] = 255
        elif color_type == 4:
            g = pixels[si]
            rgba[di] = g
            rgba[di + 1] = g
            rgba[di + 2] = g
            rgba[di + 3] = pixels[si + 2]
        else:
            g = pixels[si]
            rgba[di] = g
            rgba[di + 1] = g
            rgba[di + 2] = g
            rgba[di + 3] = 255
    return width, height, rgba


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def write_png_rgba(path: Path, width: int, height: int, rgba: bytes | bytearray) -> None:
    """Write 8-bit RGBA bytearray to a PNG file using stdlib zlib."""
    if len(rgba) != width * height * 4:
        raise ValueError(
            f"Expected {width * height * 4} RGBA bytes, got {len(rgba)}"
        )
    stride = width * 4
    rows = bytearray((stride + 1) * height)
    for y in range(height):
        dst = y * (stride + 1)
        src = y * stride
        rows[dst] = 0  # filter None
        rows[dst + 1 : dst + 1 + stride] = rgba[src : src + stride]
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(rows), level=6)
    out = (
        PNG_SIGNATURE
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(out)


def write_png_gray(path: Path, width: int, height: int, gray: bytes | bytearray) -> None:
    """Write 8-bit grayscale bytearray to a PNG file using stdlib zlib."""
    if len(gray) != width * height:
        raise ValueError(f"Expected {width * height} grayscale bytes, got {len(gray)}")
    rows = bytearray((width + 1) * height)
    for y in range(height):
        dst = y * (width + 1)
        src = y * width
        rows[dst] = 0
        rows[dst + 1 : dst + 1 + width] = gray[src : src + width]
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    idat = zlib.compress(bytes(rows), level=6)
    out = (
        PNG_SIGNATURE
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(out)


# ---------------------------------------------------------------------------
# Image loading (PIL -> sips -> Blender -> stdlib PNG)
# ---------------------------------------------------------------------------


def _has_pil() -> bool:
    try:
        import PIL.Image  # noqa: F401

        return True
    except Exception:
        return False


def load_image_rgba(path: Path) -> tuple[int, int, bytearray]:
    """Load any supported image file into (width, height, RGBA bytearray)."""
    if not path.is_file():
        raise FileNotFoundError(f"Input image not found: {path}")

    if _has_pil():
        from PIL import Image  # type: ignore[import-not-found]

        with Image.open(path) as im:
            im_rgba = im.convert("RGBA")
            w, h = im_rgba.size
            return w, h, bytearray(im_rgba.tobytes())

    # Try direct stdlib PNG decode first
    if path.suffix.lower() == ".png":
        try:
            return read_png_rgba(path)
        except ValueError:
            pass

    # Fallback 1: macOS sips conversion to PNG
    sips = shutil.which("sips")
    if sips:
        with tempfile.TemporaryDirectory(prefix="3dizer_sips_") as tmp:
            tmp_png = Path(tmp) / "converted.png"
            subprocess.run(
                [sips, "-s", "format", "png", str(path), "--out", str(tmp_png)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return read_png_rgba(tmp_png)

    # Fallback 2: Headless Blender conversion to PNG
    blender = find_blender()
    if blender:
        with tempfile.TemporaryDirectory(prefix="3dizer_bpy_img_") as tmp:
            tmp_png = Path(tmp) / "converted.png"
            expr = (
                "import bpy; "
                f"img = bpy.data.images.load({str(path)!r}); "
                "img.file_format = 'PNG'; "
                f"img.save_render({str(tmp_png)!r})"
            )
            subprocess.run(
                [blender, "--background", "--python-expr", expr],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return read_png_rgba(tmp_png)

    raise RuntimeError(
        f"Cannot decode {path}. Install Pillow in env-core or use PNG input."
    )


# ---------------------------------------------------------------------------
# Alpha extraction (existing -> rembg/RMBG-2.0/BiRefNet -> border flood fallback)
# ---------------------------------------------------------------------------


def _min_alpha(rgba: bytearray) -> int:
    if not rgba:
        return 255
    return min(rgba[3::4])


def _try_rembg_inprocess(input_png: Path, out_png: Path) -> str | None:
    try:
        import rembg  # type: ignore[import-not-found]
        from PIL import Image  # type: ignore[import-not-found]

        with Image.open(input_png) as im:
            result = rembg.remove(im.convert("RGBA"))
            result.save(out_png)
        return "rembg"
    except Exception:
        return None


def _try_rembg_env_core(
    input_png: Path, out_png: Path, data_dir: Path
) -> str | None:
    py = env_python(data_dir, "env-core")
    if not py.is_file():
        return None
    code = (
        "import sys\n"
        "src, dst = sys.argv[1], sys.argv[2]\n"
        "try:\n"
        "    import rembg\n"
        "    from PIL import Image\n"
        "    with Image.open(src) as im:\n"
        "        rembg.remove(im.convert('RGBA')).save(dst)\n"
        "    print('METHOD:rembg')\n"
        "except Exception:\n"
        "    sys.exit(2)\n"
    )
    proc = subprocess.run(
        [str(py), "-c", code, str(input_png), str(out_png)],
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0 and out_png.is_file():
        for line in proc.stdout.splitlines():
            if line.startswith("METHOD:"):
                return line.split(":", 1)[1].strip()
        return "rembg"
    return None


def _border_samples(width: int, height: int, rgba: bytearray) -> list[tuple[int, int, int]]:
    samples: list[tuple[int, int, int]] = []
    step_x = max(1, width // 64)
    step_y = max(1, height // 64)
    for x in range(0, width, step_x):
        for y in (0, height - 1):
            i = (y * width + x) * 4
            samples.append((rgba[i], rgba[i + 1], rgba[i + 2]))
    for y in range(0, height, step_y):
        for x in (0, width - 1):
            i = (y * width + x) * 4
            samples.append((rgba[i], rgba[i + 1], rgba[i + 2]))
    return samples


def _median_rgb(samples: list[tuple[int, int, int]]) -> tuple[int, int, int]:
    rs = sorted(p[0] for p in samples)
    gs = sorted(p[1] for p in samples)
    bs = sorted(p[2] for p in samples)
    m = len(samples) // 2
    return (rs[m], gs[m], bs[m])


def _color_dist(r1: int, g1: int, b1: int, r2: int, g2: int, b2: int) -> float:
    dr = r1 - r2
    dg = g1 - g2
    db = b1 - b2
    return math.sqrt(dr * dr + dg * dg + db * db)


def border_flood_cutout(width: int, height: int, rgba: bytearray) -> tuple[bytearray, tuple[int, int, int]]:
    """Chroma-key flood-fill cutout from border-sampled background color."""
    samples = _border_samples(width, height, rgba)
    bg_r, bg_g, bg_b = _median_rgb(samples)
    dists = [_color_dist(r, g, b, bg_r, bg_g, bg_b) for r, g, b in samples]
    dists.sort()
    p90 = dists[int(0.9 * (len(dists) - 1))] if dists else 0.0
    tol = max(18.0, min(65.0, p90 * 2.2 + 16.0))
    feather = 24.0
    tol_sq = tol * tol

    n = width * height
    bg_mask = bytearray(n)
    q: collections.deque[int] = collections.deque()

    def _enqueue(idx: int) -> None:
        if bg_mask[idx]:
            return
        pi = idx * 4
        dr = rgba[pi] - bg_r
        dg = rgba[pi + 1] - bg_g
        db = rgba[pi + 2] - bg_b
        if dr * dr + dg * dg + db * db <= tol_sq:
            bg_mask[idx] = 1
            q.append(idx)

    for x in range(width):
        _enqueue(x)
        _enqueue((height - 1) * width + x)
    for y in range(1, height - 1):
        _enqueue(y * width)
        _enqueue(y * width + (width - 1))

    while q:
        idx = q.popleft()
        x = idx % width
        y = idx // width
        if x > 0:
            _enqueue(idx - 1)
        if x + 1 < width:
            _enqueue(idx + 1)
        if y > 0:
            _enqueue(idx - width)
        if y + 1 < height:
            _enqueue(idx + width)

    # For very uniform backgrounds, also clear enclosed pockets (e.g. between arms/torso)
    if p90 < 16.0:
        tight_sq = max(10.0, p90 * 1.5 + 8.0) ** 2
        for idx in range(n):
            if not bg_mask[idx]:
                pi = idx * 4
                dr = rgba[pi] - bg_r
                dg = rgba[pi + 1] - bg_g
                db = rgba[pi + 2] - bg_b
                if dr * dr + dg * dg + db * db <= tight_sq:
                    bg_mask[idx] = 1

    out = bytearray(rgba)
    for idx in range(n):
        pi = idx * 4
        if bg_mask[idx]:
            out[pi + 3] = 0
            continue
        # Soft feather on 4-neighbors touching background
        x = idx % width
        y = idx // width
        touches_bg = (
            (x > 0 and bg_mask[idx - 1])
            or (x + 1 < width and bg_mask[idx + 1])
            or (y > 0 and bg_mask[idx - width])
            or (y + 1 < height and bg_mask[idx + width])
        )
        if touches_bg:
            d = _color_dist(out[pi], out[pi + 1], out[pi + 2], bg_r, bg_g, bg_b)
            if d < tol + feather:
                alpha_f = max(0.0, min(1.0, (d - tol) / feather))
                out[pi + 3] = int(round(out[pi + 3] * alpha_f))
    return out, (bg_r, bg_g, bg_b)


def defringe_1px_halo(
    width: int, height: int, rgba: bytearray, bg_rgb: tuple[int, int, int] | None = None
) -> tuple[bytearray, int]:
    """Remove 1px background color fringe along foreground alpha boundary."""
    out = bytearray(rgba)
    if bg_rgb is None:
        bg_samples: list[tuple[int, int, int]] = []
        step = max(1, (width * height) // 4000)
        for idx in range(0, width * height, step):
            pi = idx * 4
            if rgba[pi + 3] <= 10:
                bg_samples.append((rgba[pi], rgba[pi + 1], rgba[pi + 2]))
        if bg_samples:
            bg_rgb = _median_rgb(bg_samples)
        else:
            return out, 0

    bg_r, bg_g, bg_b = bg_rgb
    defringed = 0

    for y in range(height):
        row = y * width
        for x in range(width):
            idx = row + x
            pi = idx * 4
            a = rgba[pi + 3]
            if a == 0:
                continue
            has_transparent_nbr = (
                (x > 0 and rgba[(idx - 1) * 4 + 3] <= 16)
                or (x + 1 < width and rgba[(idx + 1) * 4 + 3] <= 16)
                or (y > 0 and rgba[(idx - width) * 4 + 3] <= 16)
                or (y + 1 < height and rgba[(idx + width) * 4 + 3] <= 16)
            )
            if not has_transparent_nbr and a == 255:
                continue

            # Collect fully opaque interior neighbors
            nr = ng = nb = count = 0
            for nx, ny in (
                (x - 1, y),
                (x + 1, y),
                (x, y - 1),
                (x, y + 1),
            ):
                if 0 <= nx < width and 0 <= ny < height:
                    npi = (ny * width + nx) * 4
                    if rgba[npi + 3] >= 245:
                        nr += rgba[npi]
                        ng += rgba[npi + 1]
                        nb += rgba[npi + 2]
                        count += 1

            if 0 < a < 255:
                af = a / 255.0
                # Blend un-premultiplied estimate with interior neighbor if available
                if af > 0.08:
                    ur = (rgba[pi] - (1.0 - af) * bg_r) / af
                    ug = (rgba[pi + 1] - (1.0 - af) * bg_g) / af
                    ub = (rgba[pi + 2] - (1.0 - af) * bg_b) / af
                    if count > 0:
                        ur = 0.5 * ur + 0.5 * (nr / count)
                        ug = 0.5 * ug + 0.5 * (ng / count)
                        ub = 0.5 * ub + 0.5 * (nb / count)
                    out[pi] = max(0, min(255, int(round(ur))))
                    out[pi + 1] = max(0, min(255, int(round(ug))))
                    out[pi + 2] = max(0, min(255, int(round(ub))))
                    defringed += 1
            elif has_transparent_nbr and count > 0:
                # 1px opaque edge pixel very close to bg color -> shift toward interior
                d_bg = _color_dist(rgba[pi], rgba[pi + 1], rgba[pi + 2], bg_r, bg_g, bg_b)
                avg_r, avg_g, avg_b = nr / count, ng / count, nb / count
                d_in = _color_dist(rgba[pi], rgba[pi + 1], rgba[pi + 2], int(avg_r), int(avg_g), int(avg_b))
                if d_bg < d_in * 0.75:
                    out[pi] = int(round(0.3 * rgba[pi] + 0.7 * avg_r))
                    out[pi + 1] = int(round(0.3 * rgba[pi + 1] + 0.7 * avg_g))
                    out[pi + 2] = int(round(0.3 * rgba[pi + 2] + 0.7 * avg_b))
                    defringed += 1

    return out, defringed


# ---------------------------------------------------------------------------
# Tight bbox, uniform resize, and square centering
# ---------------------------------------------------------------------------


def foreground_bbox(
    width: int, height: int, rgba: bytearray, alpha_threshold: int = 16
) -> tuple[int, int, int, int]:
    """Return inclusive-exclusive (x0, y0, x1, y1) of pixels with alpha > threshold."""
    min_x = width
    min_y = height
    max_x = -1
    max_y = -1
    for y in range(height):
        row = y * width
        for x in range(width):
            if rgba[(row + x) * 4 + 3] > alpha_threshold:
                if x < min_x:
                    min_x = x
                if x > max_x:
                    max_x = x
                if y < min_y:
                    min_y = y
                if y > max_y:
                    max_y = y
    if max_x < 0:
        return (0, 0, width, height)
    return (min_x, min_y, max_x + 1, max_y + 1)


def _crop_rgba(
    width: int, rgba: bytearray, bbox: tuple[int, int, int, int]
) -> tuple[int, int, bytearray]:
    x0, y0, x1, y1 = bbox
    cw = x1 - x0
    ch = y1 - y0
    out = bytearray(cw * ch * 4)
    row_bytes = cw * 4
    for dy in range(ch):
        src = ((y0 + dy) * width + x0) * 4
        dst = dy * row_bytes
        out[dst : dst + row_bytes] = rgba[src : src + row_bytes]
    return cw, ch, out


def _resize_rgba(
    src_w: int, src_h: int, src: bytearray, dst_w: int, dst_h: int
) -> bytearray:
    if src_w == dst_w and src_h == dst_h:
        return bytearray(src)

    if _has_pil():
        from PIL import Image  # type: ignore[import-not-found]

        im = Image.frombytes("RGBA", (src_w, src_h), bytes(src))
        im_resized = im.resize((dst_w, dst_h), Image.Resampling.LANCZOS)
        return bytearray(im_resized.tobytes())

    # Pure-Python premultiplied bilinear resize with precomputed coord tables
    x_ratio = (src_w - 1) / max(1, dst_w - 1) if dst_w > 1 else 0.0
    y_ratio = (src_h - 1) / max(1, dst_h - 1) if dst_h > 1 else 0.0
    x_coords = []
    for dx in range(dst_w):
        sx = dx * x_ratio
        x0 = int(sx)
        x1 = x0 + 1 if x0 + 1 < src_w else x0
        fx = sx - x0
        x_coords.append((x0 * 4, x1 * 4, fx, 1.0 - fx))

    out = bytearray(dst_w * dst_h * 4)
    src_stride = src_w * 4
    for dy in range(dst_h):
        sy = dy * y_ratio
        y0 = int(sy)
        y1 = y0 + 1 if y0 + 1 < src_h else y0
        fy = sy - y0
        i_fy = 1.0 - fy
        r0 = y0 * src_stride
        r1 = y1 * src_stride
        drow = dy * dst_w * 4
        for dx, (ox0, ox1, fx, i_fx) in enumerate(x_coords):
            w00 = i_fx * i_fy
            w10 = fx * i_fy
            w01 = i_fx * fy
            w11 = fx * fy
            p00 = r0 + ox0
            p10 = r0 + ox1
            p01 = r1 + ox0
            p11 = r1 + ox1
            a00 = src[p00 + 3]
            a10 = src[p10 + 3]
            a01 = src[p01 + 3]
            a11 = src[p11 + 3]
            a_sum = a00 * w00 + a10 * w10 + a01 * w01 + a11 * w11
            di = drow + dx * 4
            if a_sum <= 1e-6:
                continue
            r = (src[p00] * a00 * w00 + src[p10] * a10 * w10 + src[p01] * a01 * w01 + src[p11] * a11 * w11) / a_sum
            g = (src[p00 + 1] * a00 * w00 + src[p10 + 1] * a10 * w10 + src[p01 + 1] * a01 * w01 + src[p11 + 1] * a11 * w11) / a_sum
            b = (src[p00 + 2] * a00 * w00 + src[p10 + 2] * a10 * w10 + src[p01 + 2] * a01 * w01 + src[p11 + 2] * a11 * w11) / a_sum
            out[di] = max(0, min(255, int(r + 0.5)))
            out[di + 1] = max(0, min(255, int(g + 0.5)))
            out[di + 2] = max(0, min(255, int(b + 0.5)))
            out[di + 3] = max(0, min(255, int(a_sum + 0.5)))
    return out


def pad_and_center(
    width: int,
    height: int,
    rgba: bytearray,
    size: int = 1024,
    fill_ratio: float = 0.85,
) -> tuple[bytearray, tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Crop tightly, uniformly scale to fill_ratio, and center on size x size RGBA."""
    in_bbox = foreground_bbox(width, height, rgba, alpha_threshold=16)
    cw, ch, cropped = _crop_rgba(width, rgba, in_bbox)

    target_max = max(1, int(round(size * fill_ratio)))
    scale = target_max / max(cw, ch)
    new_w = max(1, min(size, int(round(cw * scale))))
    new_h = max(1, min(size, int(round(ch * scale))))
    resized = _resize_rgba(cw, ch, cropped, new_w, new_h)

    canvas = bytearray(size * size * 4)
    ox = (size - new_w) // 2
    oy = (size - new_h) // 2
    row_bytes = new_w * 4
    for y in range(new_h):
        dst = ((oy + y) * size + ox) * 4
        src = y * row_bytes
        canvas[dst : dst + row_bytes] = resized[src : src + row_bytes]

    out_bbox = foreground_bbox(size, size, canvas, alpha_threshold=16)
    return canvas, in_bbox, out_bbox


# ---------------------------------------------------------------------------
# Humanoid pose check heuristic (+ optional MediaPipe)
# ---------------------------------------------------------------------------


def _count_runs(row_opaque: list[bool], min_gap: int = 3, min_run: int = 3) -> int:
    """Count significant contiguous opaque horizontal spans in a scanline."""
    runs: list[tuple[int, int]] = []
    start = -1
    for i, val in enumerate(row_opaque):
        if val and start < 0:
            start = i
        elif not val and start >= 0:
            runs.append((start, i))
            start = -1
    if start >= 0:
        runs.append((start, len(row_opaque)))

    # Merge tiny gaps
    merged: list[tuple[int, int]] = []
    for s, e in runs:
        if e - s < min_run:
            continue
        if merged and s - merged[-1][1] < min_gap:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return len(merged)


def check_humanoid_pose(
    size: int,
    rgba: bytearray,
    out_bbox: tuple[int, int, int, int],
    in_size: tuple[int, int],
    in_bbox: tuple[int, int, int, int],
) -> dict[str, Any]:
    """Run pose sanity check for humanoid rigging readiness."""
    warnings: list[str] = []
    method = "silhouette_heuristic"

    # Try MediaPipe if installed
    try:
        import mediapipe  # type: ignore[import-not-found]  # noqa: F401

        method = "silhouette_heuristic+mediapipe_available"
    except Exception:
        pass

    x0, y0, x1, y1 = out_bbox
    fg_w = max(1, x1 - x0)
    fg_h = max(1, y1 - y0)
    aspect = fg_h / fg_w

    in_w, in_h = in_size
    ix0, iy0, ix1, iy1 = in_bbox
    touches_edge = ix0 <= 1 or iy0 <= 1 or ix1 >= in_w - 1 or iy1 >= in_h - 1
    if touches_edge:
        warnings.append(
            "Foreground silhouette touches original image border; extremities may be cropped."
        )
    if aspect < 0.9:
        warnings.append(
            f"Wide silhouette aspect ratio ({aspect:.2f}); character may be crouched, seated, or holding wide props."
        )
    elif aspect > 4.2:
        warnings.append(
            f"Very narrow silhouette aspect ratio ({aspect:.2f}); arms may be pressed tightly to torso."
        )

    min_run = max(3, int(round(fg_w * 0.03)))
    min_gap = max(2, int(round(fg_w * 0.025)))

    # Arm/torso band: 25%..55% of fg height
    arm_y0 = y0 + int(fg_h * 0.25)
    arm_y1 = y0 + int(fg_h * 0.55)
    max_arm_runs = 0
    for y in range(arm_y0, max(arm_y0 + 1, arm_y1), max(1, (arm_y1 - arm_y0) // 24)):
        row = y * size
        opaque = [rgba[(row + x) * 4 + 3] > 16 for x in range(x0, x1)]
        max_arm_runs = max(max_arm_runs, _count_runs(opaque, min_gap=min_gap, min_run=min_run))

    if max_arm_runs < 2:
        warnings.append(
            "No lateral arm gap detected in upper torso band; arms may be fused to torso (A/T-pose recommended)."
        )

    # Leg band: 68%..92% of fg height
    leg_y0 = y0 + int(fg_h * 0.68)
    leg_y1 = y0 + int(fg_h * 0.92)
    max_leg_runs = 0
    for y in range(leg_y0, max(leg_y0 + 1, leg_y1), max(1, (leg_y1 - leg_y0) // 20)):
        row = y * size
        opaque = [rgba[(row + x) * 4 + 3] > 16 for x in range(x0, x1)]
        max_leg_runs = max(max_leg_runs, _count_runs(opaque, min_gap=min_gap, min_run=min_run))

    if max_leg_runs < 2:
        warnings.append(
            "No gap detected between legs in lower band; legs may be occluded, skirted, or fused."
        )

    return {
        "checked": True,
        "method": method,
        "aspect_h_over_w": round(aspect, 4),
        "touches_input_border": touches_edge,
        "max_torso_band_runs": max_arm_runs,
        "max_leg_band_runs": max_leg_runs,
        "warnings": warnings,
    }


def prep_image(
    input_path: Path,
    out_dir: Path,
    fill_ratio: float = 0.85,
    size: int = 1024,
    force_rembg: bool = False,
    check_pose: bool = False,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """Run full Stage 1 image preparation and write deterministic outputs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_data_dir = resolve_data_dir(data_dir)

    in_w, in_h, raw_rgba = load_image_rgba(input_path)
    input_raw_path = out_dir / "input_raw.png"
    write_png_rgba(input_raw_path, in_w, in_h, raw_rgba)

    min_a = _min_alpha(raw_rgba)
    has_existing_alpha = min_a < 250
    alpha_method = ""
    bg_rgb: tuple[int, int, int] | None = None

    if has_existing_alpha and not force_rembg:
        cutout_rgba = raw_rgba
        alpha_method = "existing_alpha"
    else:
        tmp_cutout = out_dir / "_tmp_rembg.png"
        try:
            method = _try_rembg_inprocess(input_raw_path, tmp_cutout)
            if method is None:
                method = _try_rembg_env_core(input_raw_path, tmp_cutout, resolved_data_dir)
            if method is not None and tmp_cutout.is_file():
                cw, ch, cutout_rgba = load_image_rgba(tmp_cutout)
                if (cw, ch) != (in_w, in_h):
                    cutout_rgba = _resize_rgba(cw, ch, cutout_rgba, in_w, in_h)
                alpha_method = method
            else:
                cutout_rgba, bg_rgb = border_flood_cutout(in_w, in_h, raw_rgba)
                alpha_method = "border_flood_chroma_fallback"
        finally:
            if tmp_cutout.exists():
                tmp_cutout.unlink()

    defringed_rgba, defringed_pixels = defringe_1px_halo(in_w, in_h, cutout_rgba, bg_rgb)
    final_rgba, in_bbox, out_bbox = pad_and_center(
        in_w, in_h, defringed_rgba, size=size, fill_ratio=fill_ratio
    )

    rgba_path = out_dir / "rgba.png"
    mask_path = out_dir / "mask.png"
    meta_path = out_dir / "prep_meta.json"

    write_png_rgba(rgba_path, size, size, final_rgba)
    mask_bytes = bytearray(final_rgba[3::4])
    write_png_gray(mask_path, size, size, mask_bytes)

    ox0, oy0, ox1, oy1 = out_bbox
    fg_w = ox1 - ox0
    fg_h = oy1 - oy0
    fill_actual = max(fg_w, fg_h) / float(size)

    meta: dict[str, Any] = {
        "input_path": str(input_path),
        "input_size": [in_w, in_h],
        "output_size": [size, size],
        "fill_ratio_target": fill_ratio,
        "fill_ratio_actual": round(fill_actual, 4),
        "has_existing_alpha": has_existing_alpha,
        "min_input_alpha": min_a,
        "force_rembg": force_rembg,
        "alpha_method": alpha_method,
        "defringed_pixels": defringed_pixels,
        "fg_bbox_input": list(in_bbox),
        "fg_bbox_output": list(out_bbox),
        "fg_center_output": [round((ox0 + ox1) / 2.0, 2), round((oy0 + oy1) / 2.0, 2)],
        "outputs": {
            "input_raw": str(input_raw_path),
            "mask": str(mask_path),
            "rgba": str(rgba_path),
            "prep_meta": str(meta_path),
        },
    }

    if check_pose:
        meta["humanoid_pose_check"] = check_humanoid_pose(
            size=size,
            rgba=final_rgba,
            out_bbox=out_bbox,
            in_size=(in_w, in_h),
            in_bbox=in_bbox,
        )

    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 1: Extract foreground alpha, defringe, and pad onto square RGBA canvas."
    )
    parser.add_argument("--input", required=True, help="Path to source image.")
    parser.add_argument("--out-dir", required=True, help="Directory to write Stage 1 outputs.")
    parser.add_argument(
        "--fill-ratio",
        type=float,
        default=0.85,
        help="Target max(fg_w, fg_h) / size ratio (default: 0.85).",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=1024,
        help="Output square canvas width & height in pixels (default: 1024).",
    )
    parser.add_argument(
        "--force-rembg",
        action="store_true",
        help="Force background removal even if input already contains alpha.",
    )
    parser.add_argument(
        "--check-humanoid-pose",
        action="store_true",
        help="Run humanoid pose/limb separation check and store warnings in prep_meta.json.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not (0.1 <= args.fill_ratio <= 1.0):
        raise SystemExit(f"--fill-ratio must be in [0.1, 1.0], got {args.fill_ratio}")
    if args.size < 32:
        raise SystemExit(f"--size must be >= 32, got {args.size}")

    meta = prep_image(
        input_path=Path(args.input).expanduser().resolve(),
        out_dir=Path(args.out_dir).expanduser().resolve(),
        fill_ratio=args.fill_ratio,
        size=args.size,
        force_rembg=args.force_rembg,
        check_pose=args.check_humanoid_pose,
    )
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
