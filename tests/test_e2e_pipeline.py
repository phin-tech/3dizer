"""End-to-end 5-stage pipeline integration tests through `bin/3dize`."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import tempfile
import unittest
import zlib
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
BIN_3DIZE = REPO_ROOT / "bin" / "3dize"

CORE_GODOT_HUMANOID_BONES = {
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
}


def _write_rgba_png(path: Path, width: int, height: int, pixel_fn) -> None:
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    rows = bytearray()
    for y in range(height):
        rows.append(0)
        for x in range(width):
            r, g, b, a = pixel_fn(x, y)
            rows.extend((r, g, b, a))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(rows), level=6)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    path.write_bytes(png)


def _make_humanoid_concept_png(path: Path) -> None:
    w, h = 256, 256

    def pix(x: int, y: int):
        nx = (x - 128) / 128.0
        ny = y / 256.0
        # Head
        if (nx * nx) / (0.14 * 0.14) + ((ny - 0.18) ** 2) / (0.10 * 0.10) <= 1.0:
            return (210, 175, 145, 255)
        # Torso
        if abs(nx) <= 0.18 and 0.27 <= ny <= 0.58:
            return (70, 115, 185, 255)
        # A-pose arms
        arm_y = 0.30 + (abs(nx) - 0.18) * 0.65
        if 0.18 < abs(nx) <= 0.55 and abs(ny - arm_y) <= 0.06:
            return (150, 160, 175, 255)
        # Two separated legs
        if 0.05 <= abs(nx) <= 0.17 and 0.58 < ny <= 0.92:
            return (85, 65, 50, 255)
        return (0, 0, 0, 0)

    _write_rgba_png(path, w, h, pix)


def _parse_glb_json(glb_path: Path) -> dict:
    raw = glb_path.read_bytes()
    magic, version, _length = struct.unpack_from("<III", raw, 0)
    assert magic == 0x46546C67 and version == 2
    chunk_len, chunk_type = struct.unpack_from("<II", raw, 12)
    assert chunk_type == 0x4E4F534A
    return json.loads(raw[20 : 20 + chunk_len].decode("utf-8"))


class TestEndToEnd3dizePipeline(unittest.TestCase):
    def test_full_rigged_humanoid_and_resume_retopo_plus_static_prop(self) -> None:
        with tempfile.TemporaryDirectory(prefix="3dizer_e2e_") as td:
            tmp = Path(td)
            store_dir = tmp / "store"
            godot_dir = tmp / "godot_project"
            godot_dir.mkdir(parents=True)

            concept_png = tmp / "paladin_concept.png"
            _make_humanoid_concept_png(concept_png)

            env = dict(os.environ)
            env["THREEDIZER_HOME"] = str(store_dir)

            # 1. Full 5-stage rigged humanoid run invoked from inside a simulated Godot project cwd!
            paladin_glb = godot_dir / "res" / "chars" / "paladin.glb"
            cmd_humanoid = [
                str(BIN_3DIZE),
                str(concept_png),
                "-o",
                str(paladin_glb),
                "--backend",
                "mock",
                "--compute",
                "mac",
                "--faces",
                "900",
                "--tex-size",
                "512",
                "--rig",
                "humanoid",
                "--height",
                "1.8",
                "--test-anim",
            ]
            res = subprocess.run(cmd_humanoid, cwd=str(godot_dir), env=env, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, msg=f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
            self.assertTrue(paladin_glb.is_file())

            # Inspect store run manifest & report
            runs = sorted((store_dir / "runs").iterdir())
            self.assertEqual(len(runs), 1)
            run_dir = runs[0]
            manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
            for st in ("prep", "gen", "retopo", "rig", "pack"):
                self.assertEqual(manifest["stages"][st]["status"], "completed")

            report = json.loads((run_dir / "05_package" / "report.json").read_text(encoding="utf-8"))
            self.assertTrue(report["godot_ready"], msg=json.dumps(report, indent=2))
            self.assertTrue(report["orm_shared"])
            self.assertEqual(report["gltf_material_count"], 1)
            self.assertEqual(report["embedded_image_count"], 3)
            self.assertTrue(report["has_skeleton"])
            self.assertLessEqual(report["max_influences_per_vertex"], 4)
            self.assertEqual(report["unweighted_vertices"], 0)
            self.assertIn("rig_test-loop", report["gltf_animations"])
            self.assertIn("rig_test-loop", report["loop_animations"])
            self.assertTrue((run_dir / "05_package" / "preview.png").is_file())

            # Verify final Godot .glb binary JSON contract directly
            gltf = _parse_glb_json(paladin_glb)
            self.assertEqual(len(gltf["materials"]), 1)
            self.assertEqual(len(gltf["images"]), 3)
            node_names = {n.get("name", "") for n in gltf.get("nodes", [])}
            self.assertTrue(CORE_GODOT_HUMANOID_BONES.issubset(node_names))
            self.assertFalse(any(n.endswith("_end") for n in node_names), msg=f"Unexpected leaf bones: {node_names}")
            anim_names = [a.get("name") for a in gltf.get("animations", [])]
            self.assertIn("rig_test-loop", anim_names)

            # 2. Test `--resume <run_id> --from retopo` to produce a lower-poly mobile variant without regenerating Stage 1/2!
            paladin_mobile_glb = godot_dir / "res" / "chars" / "paladin_mobile.glb"
            cmd_resume = [
                str(BIN_3DIZE),
                "--resume",
                manifest["run_id"][:14],  # unique prefix lookup!
                "--from",
                "retopo",
                "--faces",
                "450",
                "--tex-size",
                "256",
                "--rig",
                "humanoid",
                "--no-preview",
                "-o",
                str(paladin_mobile_glb),
            ]
            res2 = subprocess.run(cmd_resume, cwd=str(godot_dir), env=env, capture_output=True, text=True)
            self.assertEqual(res2.returncode, 0, msg=f"STDOUT:\n{res2.stdout}\nSTDERR:\n{res2.stderr}")
            self.assertTrue(paladin_mobile_glb.is_file())

            # 3. Static game prop run with Godot `-convcolonly` collider!
            crate_glb = godot_dir / "res" / "props" / "relic_crate.glb"
            cmd_prop = [
                str(BIN_3DIZE),
                str(concept_png),
                "-o",
                str(crate_glb),
                "--backend",
                "mock",
                "--compute",
                "mac",
                "--faces",
                "600",
                "--tex-size",
                "512",
                "--height",
                "0.85",
                "--collision",
                "convex",
                "--no-preview",
            ]
            res3 = subprocess.run(cmd_prop, cwd=str(godot_dir), env=env, capture_output=True, text=True)
            self.assertEqual(res3.returncode, 0, msg=f"STDOUT:\n{res3.stdout}\nSTDERR:\n{res3.stderr}")
            self.assertTrue(crate_glb.is_file())
            prop_gltf = _parse_glb_json(crate_glb)
            prop_nodes = {n.get("name", "") for n in prop_gltf.get("nodes", [])}
            self.assertIn("relic_crate-convcolonly", prop_nodes)


if __name__ == "__main__":
    unittest.main()
