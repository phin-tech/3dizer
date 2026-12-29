"""End-to-end tests for Stage 6 (Blender ortho G-buffer pixel renderer, CLI, and LAN server pixel API)."""

from __future__ import annotations

import http.client
import io
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import zipfile
import zlib
from pathlib import Path

from lib import manifest as manifest_mod
from lib.server import app as server_app


REPO_ROOT = Path(__file__).resolve().parent.parent
BLENDER_BIN = "/opt/homebrew/bin/blender"
PIXEL_SCRIPT = REPO_ROOT / "scripts" / "06_pixel_sprites.py"
GODOT_RIG_SCRIPT = REPO_ROOT / "scripts" / "blender" / "b_godot_rig.py"
HUMANOID_SPEC = REPO_ROOT / "assets" / "rigs" / "godot_humanoid.json"


def _decode_rgba_png(raw: bytes) -> tuple[int, int, bytes]:
    """Decode an 8-bit RGBA PNG written by stdlib zlib (filter type 0/1/2/3/4)."""
    assert raw[:8] == b"\x89PNG\r\n\x1a\n", "Not a PNG"
    pos = 8
    width = height = 0
    color_type = bit_depth = 0
    idat = bytearray()
    while pos < len(raw):
        length = struct.unpack_from(">I", raw, pos)[0]
        ctype = raw[pos + 4 : pos + 8]
        data = raw[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type = struct.unpack_from(">IIBB", data, 0)
        elif ctype == b"IDAT":
            idat.extend(data)
        elif ctype == b"IEND":
            break
    assert bit_depth == 8 and color_type == 6, f"Expected 8-bit RGBA PNG, got depth={bit_depth}, type={color_type}"
    decompressed = zlib.decompress(bytes(idat))
    stride = width * 4
    out = bytearray(height * stride)
    for y in range(height):
        src = y * (stride + 1)
        ftype = decompressed[src]
        row = decompressed[src + 1 : src + 1 + stride]
        dst = y * stride
        if ftype == 0:
            out[dst : dst + stride] = row
        else:
            raise AssertionError(f"Unsupported PNG filter type {ftype}")
    return width, height, bytes(out)


def _crop_cell(rgba: bytes, atlas_w: int, x0: int, y0: int, w: int, h: int) -> list[tuple[int, int, int, int]]:
    pixels: list[tuple[int, int, int, int]] = []
    for y in range(y0, y0 + h):
        row_start = (y * atlas_w + x0) * 4
        for x in range(w):
            i = row_start + x * 4
            pixels.append((rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]))
    return pixels


def _build_asymmetric_humanoid_and_prop(out_dir: Path) -> tuple[Path, Path]:
    """Use headless Blender to generate a rigged humanoid GLB (with right-hand sword) and a static prop GLB."""
    unrigged_glb = out_dir / "hero_low.glb"
    rigged_glb = out_dir / "hero_rigged.glb"
    prop_glb = out_dir / "chest_prop.glb"

    gen_py = f"""
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)

def make_mat(name, color, metallic=0.0, roughness=0.6):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    bsdf.inputs['Base Color'].default_value = (*color, 1.0)
    bsdf.inputs['Metallic'].default_value = metallic
    bsdf.inputs['Roughness'].default_value = roughness
    return m

armor_mat = make_mat('Armor', (0.20, 0.42, 0.78), metallic=0.7, roughness=0.35)
skin_mat = make_mat('Skin', (0.85, 0.65, 0.50), metallic=0.0, roughness=0.75)
blade_mat = make_mat('Blade', (0.85, 0.90, 0.95), metallic=0.95, roughness=0.15)
cape_mat = make_mat('Cape', (0.72, 0.14, 0.18), metallic=0.0, roughness=0.85)

parts = []
def add_box(name, loc, scale, mat):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    o = bpy.context.active_object
    o.name = name
    o.scale = scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.data.materials.append(mat)
    parts.append(o)
    return o

# Humanoid facing Blender -Y (glTF +Z), height ~1.8m, feet at Z=0
add_box('Torso', (0.0, 0.0, 1.15), (0.42, 0.24, 0.52), armor_mat)
add_box('Head', (0.0, -0.02, 1.60), (0.26, 0.26, 0.28), skin_mat)
add_box('Nose', (0.0, -0.20, 1.58), (0.06, 0.14, 0.08), skin_mat)  # clearly marks front -Y!
add_box('Cape', (0.0, 0.18, 1.02), (0.36, 0.08, 0.72), cape_mat)  # clearly marks back +Y!
add_box('LArm', (0.42, 0.0, 1.24), (0.46, 0.12, 0.12), armor_mat)
add_box('RArm', (-0.42, 0.0, 1.24), (0.46, 0.12, 0.12), armor_mat)
add_box('Sword', (-0.62, -0.34, 1.24), (0.06, 0.65, 0.08), blade_mat)  # asymmetric front-pointing blade!
add_box('LLeg', (0.11, 0.0, 0.45), (0.15, 0.16, 0.90), armor_mat)
add_box('RLeg', (-0.11, 0.0, 0.45), (0.15, 0.16, 0.90), armor_mat)

bpy.ops.object.select_all(action='DESELECT')
for p in parts:
    p.select_set(True)
bpy.context.view_layer.objects.active = parts[0]
bpy.ops.object.join()
bpy.ops.export_scene.gltf(filepath={str(unrigged_glb)!r}, export_format='GLB', export_yup=True)

# Static prop: asymmetric treasure chest / turret
bpy.ops.wm.read_factory_settings(use_empty=True)
wood_mat = make_mat('Wood', (0.48, 0.28, 0.14), metallic=0.0, roughness=0.8)
gold_mat = make_mat('Gold', (0.95, 0.75, 0.18), metallic=0.9, roughness=0.25)
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.35))
base = bpy.context.active_object
base.scale = (0.9, 0.6, 0.7)
bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
base.data.materials.append(wood_mat)
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, -0.33, 0.40))
lock = bpy.context.active_object
lock.scale = (0.16, 0.10, 0.20)
bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
lock.data.materials.append(gold_mat)
bpy.ops.export_scene.gltf(filepath={str(prop_glb)!r}, export_format='GLB', export_yup=True)
"""
    proc = subprocess.run(
        [BLENDER_BIN, "--background", "--factory-startup", "--python-exit-code", "1", "--python-expr", gen_py],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Fixture build failed:\n{proc.stdout}\n{proc.stderr}"

    rig_proc = subprocess.run(
        [
            BLENDER_BIN,
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(GODOT_RIG_SCRIPT),
            "--",
            "--input",
            str(unrigged_glb),
            "--output",
            str(rigged_glb),
            "--rig-spec",
            str(HUMANOID_SPEC),
            "--landmarks-out",
            str(out_dir / "landmarks.json"),
            "--meta-out",
            str(out_dir / "rig_meta.json"),
            "--rig-type",
            "humanoid",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert rig_proc.returncode == 0, f"Rigging fixture failed:\n{rig_proc.stdout}\n{rig_proc.stderr}"
    return rigged_glb, prop_glb


def _open_server_conn(server: server_app.ThreeDizerHTTPServer, timeout: float = 30.0) -> http.client.HTTPConnection:
    conn = http.client.HTTPConnection("127.0.0.1", server.bind_port, timeout=timeout)
    try:
        conn.connect()
        return conn
    except PermissionError:
        client_sock, srv_sock = socket.socketpair()
        client_sock.settimeout(timeout)
        t = threading.Thread(
            target=server.process_request_thread,
            args=(srv_sock, ("127.0.0.1", 0)),
            daemon=True,
        )
        t.start()
        conn.sock = client_sock
        return conn


@unittest.skipUnless(Path(BLENDER_BIN).is_file(), "Blender 5.x required for Stage 6 pixel tests")
class TestPixelStageAndAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="3dizer_pixel_test_")
        cls.tmp_dir = Path(cls._tmp.name)
        cls.rigged_glb, cls.prop_glb = _build_asymmetric_humanoid_and_prop(cls.tmp_dir)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_rigged_humanoid_pixel_sheet_and_facing(self) -> None:
        out_dir = self.tmp_dir / "out_hero"
        export_dir = self.tmp_dir / "godot_export"
        proc = subprocess.run(
            [
                sys.executable,
                str(PIXEL_SCRIPT),
                "--input",
                str(self.rigged_glb),
                "--out-dir",
                str(out_dir),
                "--asset-name",
                "knight",
                "--size",
                "48",
                "--view",
                "custom",
                "--pitch",
                "30",
                "--dirs",
                "4",
                "--anims",
                "idle,walk,slash",
                "--palette",
                "dead-cells-32",
                "--outline",
                "selective",
                "--dither",
                "bayer2",
                "--export-dir",
                str(export_dir),
                "--blender-bin",
                BLENDER_BIN,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

        expected_files = [
            "knight_diffuse.png",
            "knight_normal.png",
            "knight_specular.png",
            "knight_frames.tres",
            "knight_sprite.tscn",
            "knight_aseprite.json",
            "palette.hex",
            "pixel_meta.json",
            "knight_pixel_bundle.zip",
        ]
        for fname in expected_files:
            fpath = out_dir / fname
            self.assertTrue(fpath.is_file(), msg=f"Missing {fname}")
            self.assertGreater(fpath.stat().st_size, 0, msg=f"Empty {fname}")

        for exp_name in ("knight_diffuse.png", "knight_normal.png", "knight_specular.png", "knight_frames.tres", "knight_sprite.tscn"):
            self.assertTrue((export_dir / exp_name).is_file())

        meta = json.loads((out_dir / "pixel_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["pitch_deg"], 30.0)
        self.assertEqual(len(meta["clips"]), 12)  # 3 anims * 4 dirs
        self.assertEqual(meta["cell_w"], 48)
        self.assertEqual(meta["cell_h"], 48)
        self.assertEqual(meta["directions"], ["s", "e", "n", "w"])

        # Verify 'e' vs 'w' facing produce distinct mirrored silhouettes (sword/nose forward!).
        clip_by_name = {c["name"]: c for c in meta["clips"]}
        self.assertIn("idle_e", clip_by_name)
        self.assertIn("idle_w", clip_by_name)
        w, h, rgba = _decode_rgba_png((out_dir / "knight_diffuse.png").read_bytes())
        self.assertEqual(w, meta["atlas_w"])
        self.assertEqual(h, meta["atlas_h"])

        f_e = clip_by_name["idle_e"]["frames"][0]
        f_w = clip_by_name["idle_w"]["frames"][0]
        cell_e = _crop_cell(rgba, w, f_e["x"], f_e["y"], f_e["w"], f_e["h"])
        cell_w = _crop_cell(rgba, w, f_w["x"], f_w["y"], f_w["w"], f_w["h"])
        sil_e = [p[3] > 0 for p in cell_e]
        sil_w = [p[3] > 0 for p in cell_w]
        self.assertGreater(sum(sil_e), 50, "Expected visible character silhouette in idle_e")
        self.assertNotEqual(sil_e, sil_w, "Expected distinct silhouettes for 'e' vs 'w' facing")

        # Horizontal centroid of the 'e' silhouette must be shifted right (+X) vs 'w' shifted left (-X)
        # because our sword/nose protrude forward (-Y in Blender).
        xs_e = [i % 48 for i, on in enumerate(sil_e) if on]
        xs_w = [i % 48 for i, on in enumerate(sil_w) if on]
        mean_x_e = sum(xs_e) / len(xs_e)
        mean_x_w = sum(xs_w) / len(xs_w)
        self.assertGreater(mean_x_e, mean_x_w, f"Expected 'e' facing right ({mean_x_e:.2f}) > 'w' facing left ({mean_x_w:.2f})")

        # Verify Godot 4 .tres and .tscn reference expected textures/autoplay
        tres = (out_dir / "knight_frames.tres").read_text(encoding="utf-8")
        self.assertIn("CanvasTexture", tres)
        self.assertIn("knight_normal.png", tres)
        self.assertIn("knight_specular.png", tres)
        tscn = (out_dir / "knight_sprite.tscn").read_text(encoding="utf-8")
        self.assertIn("texture_filter = 1", tscn)
        self.assertIn('autoplay = "idle_s"', tscn)

    def test_static_prop_iso_8dir_auto_palette(self) -> None:
        out_dir = self.tmp_dir / "out_prop"
        proc = subprocess.run(
            [
                sys.executable,
                str(PIXEL_SCRIPT),
                "--input",
                str(self.prop_glb),
                "--out-dir",
                str(out_dir),
                "--asset-name",
                "chest",
                "--size",
                "48",
                "--view",
                "iso",
                "--dirs",
                "8",
                "--palette",
                "auto-24",
                "--blender-bin",
                BLENDER_BIN,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        meta = json.loads((out_dir / "pixel_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["view"], "iso")
        self.assertAlmostEqual(meta["pitch_deg"], 26.565, places=2)
        self.assertEqual(meta["dirs_count"], 8)
        self.assertEqual(len(meta["clips"]), 8)
        self.assertTrue((out_dir / "chest_pixel_bundle.zip").is_file())
        pal_lines = [ln.strip() for ln in (out_dir / "palette.hex").read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(pal_lines), 24)

    def test_server_pixel_endpoints_and_bundle_export(self) -> None:
        store_dir = self.tmp_dir / "srv_store"
        store_dir.mkdir(parents=True, exist_ok=True)
        orig_home = os.environ.get("THREEDIZER_HOME")
        os.environ["THREEDIZER_HOME"] = str(store_dir)
        server = server_app.create_server(host="127.0.0.1", port=0, static_dir=self.tmp_dir / "dist")
        srv_thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        srv_thread.start()

        def _req(method: str, path: str, body: dict | None = None) -> tuple[int, dict[str, str], bytes]:
            data = json.dumps(body).encode("utf-8") if body is not None else None
            hdrs = {"Content-Type": "application/json", "Content-Length": str(len(data))} if data is not None else {}
            conn = _open_server_conn(server, timeout=30.0)
            try:
                conn.request(method, path, body=data, headers=hdrs)
                resp = conn.getresponse()
                raw = resp.read()
                return resp.status, {k.lower(): v for k, v in resp.getheaders()}, raw
            finally:
                conn.close()

        try:
            # Create a completed run containing the static prop GLB
            dummy_in = self.tmp_dir / "dummy.png"
            dummy_in.write_bytes(b"png")
            rm = manifest_mod.RunManifest.create(
                input_path=dummy_in,
                output_path=self.tmp_dir / "chest_api.glb",
                params={"rig": "none"},
                compute_targets={"pack": "mac"},
            )
            pkg_dir = rm.stage_dir("pack", create=True)
            (pkg_dir / "final.glb").write_bytes(self.prop_glb.read_bytes())
            rm.mark_stage_done("pack", 0.1, {"final_glb": str(pkg_dir / "final.glb")})
            rm.data["queue_state"] = "completed"
            rm.data["asset_name"] = "chest_api"
            rm.save()

            # Check GET /api/system exposes pixel options
            s_code, _, s_raw = _req("GET", "/api/system")
            self.assertEqual(s_code, 200)
            sys_info = json.loads(s_raw.decode("utf-8"))
            self.assertIn("dead-cells-32", sys_info["options"]["pixel_palettes"])
            self.assertIn("custom", sys_info["options"]["pixel_views"])

            # Enqueue pixel render job
            p_code, _, p_raw = _req(
                "POST",
                f"/api/jobs/{rm.run_id}/pixel",
                {
                    "size": 32,
                    "view": "topdown",
                    "dirs": 4,
                    "palette": "sweetie-16",
                    "outline": "black",
                    "dither": "none",
                },
            )
            self.assertEqual(p_code, 202, msg=p_raw.decode("utf-8", errors="replace"))

            # Wait for completion
            deadline = time.monotonic() + 60.0
            summary: dict = {}
            while time.monotonic() < deadline:
                g_code, _, g_raw = _req("GET", f"/api/jobs/{rm.run_id}")
                self.assertEqual(g_code, 200)
                summary = json.loads(g_raw.decode("utf-8"))
                if summary["queue_state"] in ("completed", "failed", "cancelled") and summary.get("pixel"):
                    break
                time.sleep(0.25)

            self.assertEqual(summary.get("queue_state"), "completed", msg=json.dumps(summary, indent=2))
            self.assertIsNotNone(summary.get("pixel"))
            self.assertEqual(summary["pixel"]["palette"], "sweetie-16")
            self.assertEqual(summary["pixel"]["dirs_count"], 4)
            for key in ("pixel_diffuse", "pixel_normal", "pixel_specular", "pixel_tres", "pixel_tscn", "pixel_meta", "pixel_bundle"):
                self.assertIsNotNone(summary["urls"].get(key), msg=f"Missing urls.{key}")

            # Download pixel_bundle.zip
            z_code, z_hdrs, z_raw = _req("GET", f"/api/jobs/{rm.run_id}/files/pixel_bundle.zip")
            self.assertEqual(z_code, 200)
            self.assertEqual(z_hdrs.get("content-type"), "application/zip")
            with zipfile.ZipFile(io.BytesIO(z_raw), "r") as zf:
                names = set(zf.namelist())
                self.assertIn("chest_api_diffuse.png", names)
                self.assertIn("chest_api_normal.png", names)
                self.assertIn("chest_api_frames.tres", names)
                self.assertIn("pixel_meta.json", names)

            # Export pixel files to Godot destination directory
            godot_dir = self.tmp_dir / "godot_res_sprites"
            e_code, _, e_raw = _req(
                "POST",
                f"/api/jobs/{rm.run_id}/export-pixel-to-godot",
                {"dest_dir": str(godot_dir)},
            )
            self.assertEqual(e_code, 200, msg=e_raw.decode("utf-8", errors="replace"))
            exp = json.loads(e_raw.decode("utf-8"))
            self.assertTrue(exp["ok"])
            self.assertGreaterEqual(len(exp["files"]), 5)
            self.assertTrue((godot_dir / "chest_api_diffuse.png").is_file())
            self.assertTrue((godot_dir / "chest_api_frames.tres").is_file())
            self.assertTrue((godot_dir / "chest_api_sprite.tscn").is_file())
        finally:
            server.shutdown()
            server.server_close()
            srv_thread.join(timeout=5.0)
            if orig_home is None:
                os.environ.pop("THREEDIZER_HOME", None)
            else:
                os.environ["THREEDIZER_HOME"] = orig_home


if __name__ == "__main__":
    unittest.main()
