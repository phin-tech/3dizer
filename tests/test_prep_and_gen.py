"""Offline unit and integration tests for Module 2 (bootstrap, prep, high-poly gen)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.backends import canonicalize, hunyuan, read_glb_magic_info, trellis, triposg

PYTHON = sys.executable


def _load_module(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


prep_mod = _load_module("stage1_prep", "scripts/01_prep_image.py")
boot_mod = _load_module("stage0_boot", "scripts/00_bootstrap.py")


def _write_synthetic_rgba_humanoid(path: Path, w: int = 320, h: int = 360) -> None:
    """Create a synthetic transparent RGBA PNG containing a crisp A-pose humanoid silhouette."""
    buf = bytearray(w * h * 4)

    def paint(x0: int, y0: int, x1: int, y1: int, r: int, g: int, b: int, a: int = 255) -> None:
        for y in range(max(0, y0), min(h, y1)):
            row = y * w
            for x in range(max(0, x0), min(w, x1)):
                i = (row + x) * 4
                buf[i] = r
                buf[i + 1] = g
                buf[i + 2] = b
                buf[i + 3] = a

    # Deliberately offset right/down so centering is tested too
    cx, top = 190, 40
    # Head
    paint(cx - 18, top, cx + 18, top + 36, 220, 180, 145)
    # Torso
    paint(cx - 32, top + 40, cx + 32, top + 140, 50, 105, 195)
    # Left & right arms separated from torso by clear gap
    paint(cx - 72, top + 48, cx - 44, top + 150, 65, 120, 210)
    paint(cx + 44, top + 48, cx + 72, top + 150, 65, 120, 210)
    # Left & right legs separated by clear gap
    paint(cx - 30, top + 144, cx - 8, top + 260, 40, 55, 85)
    paint(cx + 8, top + 144, cx + 30, top + 260, 40, 55, 85)

    prep_mod.write_png_rgba(path, w, h, buf)


def _write_synthetic_unmasked_prop(path: Path, w: int = 300, h: int = 260) -> None:
    """Create an opaque RGB-like PNG (alpha=255) with a solid background and off-center prop."""
    buf = bytearray(w * h * 4)
    # Solid light slate background
    bg = (225, 232, 240, 255)
    for i in range(0, len(buf), 4):
        buf[i : i + 4] = bg

    # Off-center relic crate rectangle (wider than tall), clamped to image bounds
    y0, y1 = int(h * 0.25), int(h * 0.75)
    x0, x1 = int(w * 0.10), int(w * 0.70)
    for y in range(y0, y1):
        row = y * w
        for x in range(x0, x1):
            i = (row + x) * 4
            buf[i] = 175 if (x + y) % 16 > 4 else 90
            buf[i + 1] = 115 if (x + y) % 16 > 4 else 65
            buf[i + 2] = 45
            buf[i + 3] = 255

    prep_mod.write_png_rgba(path, w, h, buf)


class TestBootstrap(unittest.TestCase):
    def test_dry_run_mac_plan(self) -> None:
        with tempfile.TemporaryDirectory(prefix="3dizer_test_boot_") as tmp:
            proc = subprocess.run(
                [
                    PYTHON,
                    str(REPO_ROOT / "scripts" / "00_bootstrap.py"),
                    "--target",
                    "mac",
                    "--data-dir",
                    tmp,
                    "--dry-run",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            plan = json.loads(proc.stdout)
            self.assertEqual(plan["target"], "mac")
            env_names = [e["name"] for e in plan["envs"]]
            self.assertIn("env-core", env_names)
            self.assertIn("env-hunyuan", env_names)
            self.assertIn("env-trellis", env_names)
            self.assertNotIn("env-unirig", env_names)

            repo_names = [r["name"] for r in plan["repos"]]
            self.assertIn("Hunyuan3D-2.1", repo_names)
            self.assertIn("Hunyuan3D-2.1-mlx", repo_names)
            self.assertIn("trellis-mac", repo_names)
            self.assertIn("TripoSG", repo_names)

            weight_ids = [w["id"] for w in plan["weights"]]
            self.assertIn("tencent/Hunyuan3D-2.1", weight_ids)
            self.assertIn("RealESRGAN_x4plus.pth", weight_ids)

    def test_dry_run_cuda_and_colab_and_skip_weights(self) -> None:
        with tempfile.TemporaryDirectory(prefix="3dizer_test_boot_cu_") as tmp:
            proc_cu = subprocess.run(
                [
                    PYTHON,
                    str(REPO_ROOT / "scripts" / "00_bootstrap.py"),
                    "--target",
                    "cuda-12gb",
                    "--backends",
                    "hunyuan,trellis",
                    "--data-dir",
                    tmp,
                    "--skip-weights",
                    "--dry-run",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            plan_cu = json.loads(proc_cu.stdout)
            self.assertEqual(plan_cu["weights"], [])
            env_names = [e["name"] for e in plan_cu["envs"]]
            self.assertIn("env-unirig", env_names)
            hy_env = next(e for e in plan_cu["envs"] if e["name"] == "env-hunyuan")
            self.assertIn("mmgp", hy_env["packages"])

            proc_co = subprocess.run(
                [
                    PYTHON,
                    str(REPO_ROOT / "scripts" / "00_bootstrap.py"),
                    "--target",
                    "colab",
                    "--data-dir",
                    tmp,
                    "--dry-run",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            plan_co = json.loads(proc_co.stdout)
            self.assertIn("/content/drive", plan_co["hf_home"])
            self.assertIn("env-unirig", [e["name"] for e in plan_co["envs"]])

    def test_check_offline(self) -> None:
        with tempfile.TemporaryDirectory(prefix="3dizer_test_check_") as tmp:
            proc = subprocess.run(
                [
                    PYTHON,
                    str(REPO_ROOT / "scripts" / "00_bootstrap.py"),
                    "--target",
                    "mac",
                    "--data-dir",
                    tmp,
                    "--check",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            report = json.loads(proc.stdout)
            self.assertEqual(report["target"], "mac")
            self.assertIn("tools", report)
            self.assertIsNotNone(report["tools"]["blender"])
            self.assertIn("envs", report)
            self.assertFalse(report["envs"]["env-hunyuan"]["ready"])
            self.assertFalse(report["ready"])


class TestPrepImage(unittest.TestCase):
    def test_prep_existing_alpha_humanoid(self) -> None:
        with tempfile.TemporaryDirectory(prefix="3dizer_test_prep_a_") as tmp:
            tmp_dir = Path(tmp)
            src = tmp_dir / "hero_rgba.png"
            out_dir = tmp_dir / "01_prep"
            _write_synthetic_rgba_humanoid(src)

            subprocess.run(
                [
                    PYTHON,
                    str(REPO_ROOT / "scripts" / "01_prep_image.py"),
                    "--input",
                    str(src),
                    "--out-dir",
                    str(out_dir),
                    "--fill-ratio",
                    "0.85",
                    "--size",
                    "1024",
                    "--check-humanoid-pose",
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            for name in ("input_raw.png", "mask.png", "rgba.png", "prep_meta.json"):
                self.assertTrue((out_dir / name).is_file(), f"Missing {name}")

            meta = json.loads((out_dir / "prep_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["alpha_method"], "existing_alpha")

            w, h, rgba = prep_mod.read_png_rgba(out_dir / "rgba.png")
            self.assertEqual((w, h), (1024, 1024))
            x0, y0, x1, y1 = prep_mod.foreground_bbox(w, h, rgba, alpha_threshold=16)
            fill_actual = max(x1 - x0, y1 - y0) / 1024.0
            self.assertAlmostEqual(fill_actual, 0.85, delta=0.02)

            cx = (x0 + x1) / 2.0
            cy = (y0 + y1) / 2.0
            self.assertAlmostEqual(cx, 512.0, delta=3.0)
            self.assertAlmostEqual(cy, 512.0, delta=3.0)

            pose = meta["humanoid_pose_check"]
            self.assertTrue(pose["checked"])
            self.assertGreaterEqual(pose["max_torso_band_runs"], 2)
            self.assertGreaterEqual(pose["max_leg_band_runs"], 2)

    def test_prep_unmasked_solid_background(self) -> None:
        with tempfile.TemporaryDirectory(prefix="3dizer_test_prep_rgb_") as tmp:
            tmp_dir = Path(tmp)
            src = tmp_dir / "crate_rgb.png"
            out_dir = tmp_dir / "01_prep"
            _write_synthetic_unmasked_prop(src)

            subprocess.run(
                [
                    PYTHON,
                    str(REPO_ROOT / "scripts" / "01_prep_image.py"),
                    "--input",
                    str(src),
                    "--out-dir",
                    str(out_dir),
                    "--fill-ratio",
                    "0.85",
                    "--size",
                    "1024",
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            meta = json.loads((out_dir / "prep_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["alpha_method"], "border_flood_chroma_fallback")

            w, h, rgba = prep_mod.read_png_rgba(out_dir / "rgba.png")
            self.assertEqual((w, h), (1024, 1024))
            # Corner must be transparent after cutout
            self.assertEqual(rgba[3], 0)

            x0, y0, x1, y1 = prep_mod.foreground_bbox(w, h, rgba, alpha_threshold=16)
            fill_actual = max(x1 - x0, y1 - y0) / 1024.0
            self.assertAlmostEqual(fill_actual, 0.85, delta=0.02)
            self.assertAlmostEqual((x0 + x1) / 2.0, 512.0, delta=3.0)
            self.assertAlmostEqual((y0 + y1) / 2.0, 512.0, delta=3.0)

    def test_pose_warning_on_fused_silhouette(self) -> None:
        with tempfile.TemporaryDirectory(prefix="3dizer_test_prep_warn_") as tmp:
            tmp_dir = Path(tmp)
            src = tmp_dir / "blob.png"
            out_dir = tmp_dir / "01_prep"
            buf = bytearray(200 * 300 * 4)
            for y in range(40, 260):
                for x in range(70, 130):
                    i = (y * 200 + x) * 4
                    buf[i : i + 4] = (120, 130, 140, 255)
            prep_mod.write_png_rgba(src, 200, 300, buf)

            meta = prep_mod.prep_image(
                input_path=src, out_dir=out_dir, size=512, fill_ratio=0.85, check_pose=True
            )
            warnings = meta["humanoid_pose_check"]["warnings"]
            self.assertTrue(any("arm gap" in w.lower() for w in warnings), warnings)


class TestGenerateHighpolyAndBackends(unittest.TestCase):
    def test_mock_humanoid_canonical_gltf_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory(prefix="3dizer_test_gen_hum_") as tmp:
            tmp_dir = Path(tmp)
            rgba_path = tmp_dir / "rgba.png"
            out_dir = tmp_dir / "02_highpoly"
            _write_synthetic_rgba_humanoid(rgba_path, w=256, h=256)

            subprocess.run(
                [
                    PYTHON,
                    str(REPO_ROOT / "scripts" / "02_generate_highpoly.py"),
                    "--input",
                    str(rgba_path),
                    "--out-dir",
                    str(out_dir),
                    "--backend",
                    "mock",
                    "--height",
                    "1.8",
                    "--seed",
                    "7",
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            high_glb = out_dir / "high.glb"
            self.assertTrue(high_glb.is_file())
            self.assertTrue((out_dir / "gen_meta.json").is_file())

            header = read_glb_magic_info(high_glb)
            self.assertEqual(header["magic"], "glTF")
            self.assertEqual(header["version"], 2)

            bounds = canonicalize.inspect_glb_bounds(high_glb)
            self.assertGreaterEqual(bounds["triangle_count"], 20000)
            self.assertAlmostEqual(bounds["gltf_min"][1], 0.0, delta=0.01)
            self.assertAlmostEqual(bounds["gltf_max"][1], 1.8, delta=0.01)
            self.assertAlmostEqual(bounds["gltf_center"][0], 0.0, delta=0.01)
            self.assertAlmostEqual(bounds["gltf_center"][2], 0.0, delta=0.01)

            meta = json.loads((out_dir / "gen_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["generation"]["archetype"], "humanoid")

    def test_mock_prop_canonical_gltf(self) -> None:
        with tempfile.TemporaryDirectory(prefix="3dizer_test_gen_prop_") as tmp:
            tmp_dir = Path(tmp)
            rgba_path = tmp_dir / "rgba.png"
            out_dir = tmp_dir / "02_highpoly"
            _write_synthetic_unmasked_prop(rgba_path, w=200, h=180)

            subprocess.run(
                [
                    PYTHON,
                    str(REPO_ROOT / "scripts" / "02_generate_highpoly.py"),
                    "--input",
                    str(rgba_path),
                    "--out-dir",
                    str(out_dir),
                    "--backend",
                    "mock",
                    "--archetype",
                    "prop",
                    "--height",
                    "0.9",
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            high_glb = out_dir / "high.glb"
            header = read_glb_magic_info(high_glb)
            self.assertEqual(header["magic"], "glTF")
            # Confirm embedded glTF JSON contains PBR textures
            raw = high_glb.read_bytes()
            gltf_json = json.loads(raw[20 : 20 + header["json_chunk_length"]].decode("utf-8"))
            self.assertGreaterEqual(len(gltf_json.get("materials", [])), 1)
            self.assertGreaterEqual(len(gltf_json.get("textures", [])), 1)
            bounds = canonicalize.inspect_glb_bounds(high_glb)
            self.assertGreaterEqual(bounds["triangle_count"], 20000)
            self.assertAlmostEqual(bounds["gltf_min"][1], 0.0, delta=0.01)
            self.assertAlmostEqual(bounds["gltf_max"][1], 0.9, delta=0.01)
            self.assertAlmostEqual(bounds["gltf_center"][0], 0.0, delta=0.01)
            self.assertAlmostEqual(bounds["gltf_center"][2], 0.0, delta=0.01)

    def test_hunyuan_commands_and_substage_isolation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="3dizer_test_hy_") as tmp:
            data_dir = Path(tmp) / "data"
            in_png = Path(tmp) / "rgba.png"
            out_dir = Path(tmp) / "02_highpoly"

            # Mac without MLX checkout -> mps_sliced with fallback
            plan_mac = hunyuan.build_execution_plan(
                input_png=in_png,
                out_dir=out_dir,
                data_dir=data_dir,
                compute="mac",
                substage="all",
            )
            self.assertTrue(plan_mac["process_isolated"])
            self.assertEqual(len(plan_mac["steps"]), 2)
            self.assertEqual(plan_mac["steps"][0]["substage"], "02a_shape")
            self.assertEqual(plan_mac["steps"][0]["device"], "mps")
            self.assertEqual(plan_mac["steps"][0]["mps_fallback"], "1")
            self.assertEqual(plan_mac["steps"][1]["substage"], "02b_paint")
            self.assertEqual(plan_mac["steps"][1]["painter_impl"], "mps_sliced")

            # Mac with MLX repo checkout -> mlx painter
            (data_dir / "models" / "repos" / "Hunyuan3D-2.1-mlx").mkdir(parents=True)
            plan_mlx = hunyuan.build_execution_plan(
                input_png=in_png,
                out_dir=out_dir,
                data_dir=data_dir,
                compute="mac",
                substage="paint",
            )
            self.assertEqual(len(plan_mlx["steps"]), 1)
            self.assertEqual(plan_mlx["steps"][0]["substage"], "02b_paint")
            self.assertEqual(plan_mlx["steps"][0]["painter_impl"], "mlx")

            # CUDA 12GB --low-vram -> mmgp offload on paint, native CUDA on shape
            plan_cuda = hunyuan.build_execution_plan(
                input_png=in_png,
                out_dir=out_dir,
                data_dir=data_dir,
                compute="cuda",
                substage="all",
                low_vram=True,
            )
            self.assertEqual(plan_cuda["steps"][0]["device"], "cuda")
            self.assertEqual(plan_cuda["steps"][1]["painter_impl"], "cuda_mmgp_offload")
            self.assertEqual(plan_cuda["steps"][1]["offload_mode"], "mmgp")
            self.assertIn("--low-vram", plan_cuda["steps"][1]["cmd"])

            # Colab -> native CUDA paint, zero offload, Drive HF_HOME
            plan_colab = hunyuan.build_execution_plan(
                input_png=in_png,
                out_dir=out_dir,
                data_dir=data_dir,
                compute="colab",
                substage="all",
            )
            self.assertEqual(plan_colab["steps"][1]["painter_impl"], "cuda_native")
            self.assertEqual(plan_colab["steps"][1]["offload_mode"], "none")
            self.assertIn("/content/drive", plan_colab["steps"][1]["hf_home"])

            # Shape-only substage -> single step outputting shape_raw.glb
            plan_shape = hunyuan.build_execution_plan(
                input_png=in_png,
                out_dir=out_dir,
                data_dir=data_dir,
                compute="colab",
                substage="shape",
            )
            self.assertEqual(len(plan_shape["steps"]), 1)
            self.assertEqual(plan_shape["steps"][0]["substage"], "02a_shape")
            self.assertTrue(plan_shape["steps"][0]["output"].endswith("shape_raw.glb"))

            # Missing venv raises actionable bootstrap hint
            with self.assertRaises(RuntimeError) as ctx:
                hunyuan.run_shape(in_png, out_dir / "shape_raw.glb", data_dir, compute="mac")
            self.assertIn("00_bootstrap.py", str(ctx.exception))

    def test_trellis_and_triposg_command_builders(self) -> None:
        with tempfile.TemporaryDirectory(prefix="3dizer_test_tr_") as tmp:
            data_dir = Path(tmp) / "data"
            in_png = Path(tmp) / "rgba.png"
            out_glb = Path(tmp) / "high_raw.glb"

            _, _, meta_mac = trellis.build_command(in_png, out_glb, data_dir, compute="mac")
            self.assertEqual(meta_mac["variant"], "trellis-mac")
            self.assertEqual(meta_mac["device"], "mps")

            cmd_cu, _, meta_cu = trellis.build_command(
                in_png, out_glb, data_dir, compute="cuda", low_vram=True
            )
            self.assertEqual(meta_cu["variant"], "trellis-1.2b")
            self.assertIn("--low-vram", cmd_cu)

            _, _, meta_co = trellis.build_command(in_png, out_glb, data_dir, compute="colab")
            self.assertEqual(meta_co["variant"], "trellis-2-4b")
            self.assertEqual(meta_co["model_id"], "microsoft/TRELLIS.2-4B")

            _, _, meta_tsg = triposg.build_command(in_png, out_glb, data_dir, compute="mac")
            self.assertEqual(meta_tsg["model_id"], "VAST-AI/TripoSG")
            self.assertEqual(meta_tsg["device"], "mps")


if __name__ == "__main__":
    unittest.main()
