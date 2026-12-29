"""Camp A (3D-to-pixel) palettes, OKLab stylizer, and Godot 4 exporters.

Note: ``palettes`` (for ``.hex`` parsing) and ``godot_export`` are pure Python
stdlib so they can run inside system Python / the LAN server. ``stylize`` and
the OKLab math helpers in ``palettes`` use NumPy (bundled in Blender 5.3's
Python 3.13 runtime).
"""

from .godot_export import export_pixel_package, write_rgba_png
from .palettes import (
    list_palettes,
    load_palette_rgb,
    save_palette_hex,
)

__all__ = [
    "export_pixel_package",
    "list_palettes",
    "load_palette_rgb",
    "save_palette_hex",
    "write_rgba_png",
]
