"""Unit tests for 3dizer core CLI, portable store, presets, manifest, notebook, and remote transports."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib import config as cfg_mod
from lib import manifest as manifest_mod
from lib import paths
from lib import runner as runner_mod
from lib.remote import colab_cli, colab_drive, ssh_cuda


class TestPortableStoreAndSymlinks(unittest.TestCase):
    def _clean_env(self, base: Path) -> dict[str, str]:
        env = dict(os.environ)
        env.pop("THREEDIZER_HOME", None)
        env.pop("XDG_CONFIG_HOME", None)
        env.pop("XDG_DATA_HOME", None)
        env["HOME"] = str(base / "fake_home")
        return env

    def test_precedence_env_over_config_over_default(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            xdg_cfg = tmp / "cfg"
            xdg_data = tmp / "data"
            cfg_target = tmp / "from_config"
            env_target = tmp / "from_env"
            (xdg_cfg / "3dizer").mkdir(parents=True)
            (xdg_cfg / "3dizer" / "config.toml").write_text(
                f'data_dir = "{cfg_target}"\n',
                encoding="utf-8",
            )

            # 3. Default (XDG_DATA_HOME)
            with mock.patch.dict(
                os.environ,
                {"XDG_CONFIG_HOME": str(tmp / "empty_cfg"), "XDG_DATA_HOME": str(xdg_data)},
                clear=True,
            ):
                resolved = paths.resolve_data_dir(create=True)
                self.assertEqual(resolved, (xdg_data / "3dizer").resolve())
                self.assertTrue(resolved.is_dir())
                self.assertEqual(paths.runs_dir(), resolved / "runs")
                self.assertEqual(paths.envs_dir(), resolved / "envs")
                self.assertEqual(paths.models_dir(), resolved / "models")

            # 2. Config file data_dir beats default
            with mock.patch.dict(
                os.environ,
                {"XDG_CONFIG_HOME": str(xdg_cfg), "XDG_DATA_HOME": str(xdg_data)},
                clear=True,
            ):
                resolved = paths.resolve_data_dir(create=True)
                self.assertEqual(resolved, cfg_target.resolve())
                self.assertTrue(resolved.is_dir())

            # 1. THREEDIZER_HOME beats config and default
            with mock.patch.dict(
                os.environ,
                {
                    "THREEDIZER_HOME": str(env_target),
                    "XDG_CONFIG_HOME": str(xdg_cfg),
                    "XDG_DATA_HOME": str(xdg_data),
                },
                clear=True,
            ):
                resolved = paths.resolve_data_dir(create=True)
                self.assertEqual(resolved, env_target.resolve())
                self.assertTrue(resolved.is_dir())

    def test_symlinked_bins_invoked_from_tmp(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            link_dir = tmp / "bin"
            link_dir.mkdir()
            home_link = link_dir / "3dizer-home"
            cli_link = link_dir / "3dize"
            home_link.symlink_to(REPO_ROOT / "bin" / "3dizer-home")
            cli_link.symlink_to(REPO_ROOT / "bin" / "3dize")

            xdg_cfg = tmp / "xdg_cfg"
            xdg_data = tmp / "xdg_data"
            cfg_target = tmp / "cfg_store"
            env_target = tmp / "env_store"
            (xdg_cfg / "3dizer").mkdir(parents=True)
            (xdg_cfg / "3dizer" / "config.toml").write_text(
                f'data_dir = "{cfg_target}"\n',
                encoding="utf-8",
            )

            # Mode 1: env override from /tmp
            env = self._clean_env(tmp)
            env.update(
                {
                    "THREEDIZER_HOME": str(env_target),
                    "XDG_CONFIG_HOME": str(xdg_cfg),
                    "XDG_DATA_HOME": str(xdg_data),
                }
            )
            p1 = subprocess.run([str(home_link)], cwd="/tmp", env=env, capture_output=True, text=True, check=True)
            self.assertEqual(Path(p1.stdout.strip()).resolve(), env_target.resolve())

            # Mode 2: config.toml override from /tmp
            env2 = self._clean_env(tmp)
            env2.update({"XDG_CONFIG_HOME": str(xdg_cfg), "XDG_DATA_HOME": str(xdg_data)})
            p2 = subprocess.run([str(home_link)], cwd="/tmp", env=env2, capture_output=True, text=True, check=True)
            self.assertEqual(Path(p2.stdout.strip()).resolve(), cfg_target.resolve())

            # Mode 3: default XDG_DATA_HOME from /tmp
            env3 = self._clean_env(tmp)
            env3.update({"XDG_CONFIG_HOME": str(tmp / "no_cfg"), "XDG_DATA_HOME": str(xdg_data)})
            p3 = subprocess.run([str(home_link)], cwd="/tmp", env=env3, capture_output=True, text=True, check=True)
            self.assertEqual(Path(p3.stdout.strip()).resolve(), (xdg_data / "3dizer").resolve())

            # Symlinked `3dize doctor --json` from /tmp
            p_doc = subprocess.run(
                [str(cli_link), "doctor", "--json"],
                cwd="/tmp",
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            report = json.loads(p_doc.stdout)
            self.assertTrue(report["python"]["ok"])
            self.assertEqual(Path(report["repo_root"]).resolve(), REPO_ROOT.resolve())
            self.assertEqual(Path(report["data_dir"]["path"]).resolve(), env_target.resolve())
            self.assertEqual(set(report["presets"]), {"draft", "mobile", "indie", "hero"})

            # Symlinked `3dize runs --json` from /tmp
            p_runs = subprocess.run(
                [str(cli_link), "runs", "--json"],
                cwd="/tmp",
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(json.loads(p_runs.stdout), [])


class TestPresetsAndConfig(unittest.TestCase):
    def test_all_presets_match_spec(self) -> None:
        expected = {
            "draft": ("triposg", 2000, 1024, "auto"),
            "mobile": ("hunyuan", 1500, 1024, "auto"),
            "indie": ("hunyuan", 5000, 2048, "auto"),
            "hero": ("hunyuan", 15000, 4096, "auto"),
        }
        for name, (backend, faces, tex_size, topology) in expected.items():
            cfg = cfg_mod.resolve_config({"preset": name}, cfg_path=Path("/nonexistent/config.toml"))
            self.assertEqual(cfg.preset, name)
            self.assertEqual(cfg.backend, backend)
            self.assertEqual(cfg.faces, faces)
            self.assertEqual(cfg.tex_size, tex_size)
            self.assertEqual(cfg.topology, topology)

    def test_merge_precedence_defaults_config_preset_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_file = Path(td) / "config.toml"
            cfg_file.write_text(
                """
default_preset = "mobile"
default_backend = "trellis"
default_compute = "mac"

[cuda_host]
ssh = "user@4070.local"
vram_gb = 12

[colab]
gpu = "A100"
transport = "cli"
drive_cache = "/content/drive/MyDrive/custom-cache"
session_name = "my-warm"
""",
                encoding="utf-8",
            )
            # Without CLI preset/faces overrides -> user config picks mobile preset
            cfg1 = cfg_mod.resolve_config({}, cfg_path=cfg_file)
            self.assertEqual(cfg1.preset, "mobile")
            self.assertEqual(cfg1.faces, 1500)
            self.assertEqual(cfg1.tex_size, 1024)
            self.assertEqual(cfg1.backend, "hunyuan")  # preset overrides user config default_backend
            self.assertEqual(cfg1.colab.gpu, "A100")
            self.assertEqual(cfg1.colab_gpu, "A100")
            self.assertEqual(cfg1.colab.session_name, "my-warm")
            self.assertEqual(cfg1.cuda_host.ssh, "user@4070.local")
            self.assertEqual(cfg1.effective_height(), 1.0)

            # With CLI overrides -> CLI wins over preset & config
            cfg2 = cfg_mod.resolve_config(
                {
                    "preset": "hero",
                    "faces": 8000,
                    "backend": "trellis",
                    "rig": "humanoid",
                    "rig_compute": "cuda",
                    "compute": "colab",
                    "colab_gpu": "H100",
                },
                cfg_path=cfg_file,
            )
            self.assertEqual(cfg2.preset, "hero")
            self.assertEqual(cfg2.faces, 8000)
            self.assertEqual(cfg2.tex_size, 4096)
            self.assertEqual(cfg2.backend, "trellis")
            self.assertEqual(cfg2.compute, "colab")
            self.assertEqual(cfg2.rig_compute, "cuda")
            self.assertEqual(cfg2.colab_gpu, "H100")
            self.assertEqual(cfg2.effective_height(), 1.8)


class TestManifestAndRunnerContract(unittest.TestCase):
    def test_stages_from_including_paint(self) -> None:
        self.assertEqual(
            manifest_mod.stages_from("prep", include_rig=False),
            (["prep", "gen", "retopo", "pack"], "all"),
        )
        self.assertEqual(
            manifest_mod.stages_from("prep", include_rig=True),
            (["prep", "gen", "retopo", "rig", "pack"], "all"),
        )
        self.assertEqual(
            manifest_mod.stages_from("paint", include_rig=True),
            (["gen", "retopo", "rig", "pack"], "paint"),
        )
        self.assertEqual(
            manifest_mod.stages_from("paint", include_rig=False),
            (["gen", "retopo", "pack"], "paint"),
        )
        self.assertEqual(
            manifest_mod.stages_from("retopo", include_rig=False),
            (["retopo", "pack"], "all"),
        )
        self.assertEqual(
            manifest_mod.stages_from("rig", include_rig=True),
            (["rig", "pack"], "all"),
        )
        self.assertEqual(
            manifest_mod.stages_from("pack", include_rig=True),
            (["pack"], "all"),
        )

    def test_manifest_create_lookup_and_list(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            runs_root = tmp / "runs"
            img = tmp / "goblin_hero.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
            out_glb = tmp / "goblin.glb"

            m = manifest_mod.RunManifest.create(
                input_path=img,
                output_path=out_glb,
                params={"preset": "indie", "rig": "humanoid"},
                compute_targets={"gen": "mac", "rig": "cuda"},
                base_runs_dir=runs_root,
                date_str="20261229",
            )
            self.assertTrue(m.run_id.startswith("20261229-goblin_hero-"))
            self.assertTrue(m.manifest_path.is_file())
            self.assertEqual(len(m.data["input_sha256"]), 64)

            m.mark_stage_start("prep", compute="mac", command=["python3", "01_prep_image.py"])
            m.mark_stage_done("prep", duration_s=0.42, artifacts={"rgba": "/tmp/rgba.png"})

            # Exact lookup
            self.assertEqual(manifest_mod.find_run(m.run_id, runs_root), m.run_dir.resolve())
            # Prefix lookup
            self.assertEqual(manifest_mod.find_run("20261229-goblin_hero", runs_root), m.run_dir.resolve())

            loaded = manifest_mod.RunManifest.load(m.run_dir)
            self.assertEqual(loaded.data["stages"]["prep"]["status"], "completed")
            self.assertAlmostEqual(loaded.data["stages"]["prep"]["duration_s"], 0.42)
            self.assertEqual(loaded.data["artifacts"]["rgba"], "/tmp/rgba.png")

            rows = manifest_mod.list_runs(runs_root)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["run_id"], m.run_id)

    def test_runner_exact_stage_cli_contract_and_resume_paint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            img = tmp / "knight.png"
            img.write_bytes(b"fake-png-bytes")
            out_glb = tmp / "knight.glb"
            data_dir = tmp / "store"
            recorded: list[list[str]] = []

            def fake_run(cmd, env=None, check=False):
                recorded.append(list(cmd))
                return subprocess.CompletedProcess(cmd, 0)

            cfg = cfg_mod.resolve_config(
                {
                    "preset": "indie",
                    "compute": "mac",
                    "rig": "humanoid",
                    "rig_compute": "cuda",
                    "rigger": "auto",
                    "colab_gpu": "L4",
                    "collision": "convex",
                    "symmetry": True,
                    "test_anim": True,
                    "force_rembg": True,
                },
                cfg_path=Path("/nonexistent/config.toml"),
            )

            with mock.patch.dict(os.environ, {"THREEDIZER_HOME": str(data_dir)}):
                m = runner_mod.run_pipeline(
                    cfg,
                    input_path=img,
                    output_path=out_glb,
                    runner=fake_run,
                    python_bin="/usr/bin/env_py",
                )
                self.assertEqual(len(recorded), 5)

                # Stage 1 flags
                s1 = recorded[0]
                self.assertTrue(s1[1].endswith("scripts/01_prep_image.py"))
                for flag in ("--input", "--out-dir", "--fill-ratio", "--size", "--force-rembg", "--check-humanoid-pose"):
                    self.assertIn(flag, s1)

                # Stage 2 flags
                s2 = recorded[1]
                self.assertTrue(s2[1].endswith("scripts/02_generate_highpoly.py"))
                self.assertEqual(s2[s2.index("--substage") + 1], "all")
                self.assertEqual(s2[s2.index("--compute") + 1], "mac")
                self.assertEqual(s2[s2.index("--height") + 1], "1.8")

                # Stage 3 flags
                s3 = recorded[2]
                self.assertTrue(s3[1].endswith("scripts/03_retopo_bake.py"))
                for flag in (
                    "--input",
                    "--out-dir",
                    "--faces",
                    "--tex-size",
                    "--topology",
                    "--rig-mode",
                    "--normal-format",
                    "--cage-extrusion",
                    "--symmetry",
                    "--blender-bin",
                ):
                    self.assertIn(flag, s3)

                # Stage 4 flags (uses --rig-compute cuda!)
                s4 = recorded[3]
                self.assertTrue(s4[1].endswith("scripts/04_rig.py"))
                self.assertEqual(s4[s4.index("--compute") + 1], "cuda")
                self.assertEqual(s4[s4.index("--rig") + 1], "humanoid")
                self.assertIn("--test-anim", s4)
                self.assertIn("--blender-bin", s4)

                # Stage 5 flags
                s5 = recorded[4]
                self.assertTrue(s5[1].endswith("scripts/05_package.py"))
                self.assertTrue(s5[s5.index("--input") + 1].endswith("04_rig/rigged.glb"))
                self.assertEqual(s5[s5.index("--collision") + 1], "convex")
                self.assertEqual(s5[s5.index("--target-faces") + 1], "5000")
                self.assertIn("--blender-bin", s5)

                # Resume from paint
                recorded.clear()
                runner_mod.run_pipeline(
                    cfg,
                    output_path=out_glb,
                    resume=m.run_id[:16],
                    from_stage="paint",
                    runner=fake_run,
                    python_bin="/usr/bin/env_py",
                )
                self.assertEqual(len(recorded), 4)
                self.assertTrue(recorded[0][1].endswith("scripts/02_generate_highpoly.py"))
                self.assertEqual(recorded[0][recorded[0].index("--substage") + 1], "paint")


class TestColabCliTransport(unittest.TestCase):
    def test_ephemeral_stops_on_success(self) -> None:
        calls: list[list[str]] = []

        def fake_runner(cmd, check=True, capture_output=True, text=True):
            calls.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            inp = tmp / "rgba.png"
            inp.write_bytes(b"png")
            out_dir = tmp / "out"
            result = colab_cli.run_remote_stage(
                "gen",
                {"input": inp},
                {"backend": "hunyuan", "substage": "all"},
                out_dir,
                gpu="L4",
                session_name=None,
                ephemeral=True,
                colab_bin="colab",
                runner=fake_runner,
            )
            self.assertEqual(result, out_dir / "high.glb")
            verbs = [c[1] for c in calls]
            self.assertEqual(verbs, ["new", "drivemount", "upload", "exec", "download", "stop"])
            sess = calls[0][calls[0].index("-s") + 1]
            self.assertEqual(calls[-1], ["colab", "stop", "-s", sess])

    def test_ephemeral_stops_on_exec_failure(self) -> None:
        calls: list[list[str]] = []

        def fake_runner(cmd, check=True, capture_output=True, text=True):
            calls.append(list(cmd))
            if cmd[1] == "exec":
                raise subprocess.CalledProcessError(1, cmd, stderr="boom")
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            inp = tmp / "rgba.png"
            inp.write_bytes(b"png")
            with self.assertRaises(subprocess.CalledProcessError):
                colab_cli.run_remote_stage(
                    "gen",
                    {"input": inp},
                    {"backend": "hunyuan"},
                    tmp / "out",
                    gpu="L4",
                    ephemeral=True,
                    colab_bin="colab",
                    runner=fake_runner,
                )
            verbs = [c[1] for c in calls]
            self.assertEqual(verbs, ["new", "drivemount", "upload", "exec", "stop"])
            sess = calls[0][calls[0].index("-s") + 1]
            self.assertEqual(calls[-1], ["colab", "stop", "-s", sess])

    def test_warm_session_reused_without_stopping(self) -> None:
        calls: list[list[str]] = []

        def fake_runner(cmd, check=True, capture_output=True, text=True):
            calls.append(list(cmd))
            if cmd[1] == "status":
                return subprocess.CompletedProcess(cmd, 0, stdout="Session 3dizer-warm is running", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            inp = tmp / "low.glb"
            inp.write_bytes(b"glb")
            result = colab_cli.run_remote_stage(
                "rig",
                {"input": inp},
                {"rig": "auto"},
                tmp / "out",
                gpu="L4",
                session_name="3dizer-warm",
                ephemeral=True,
                colab_bin="colab",
                runner=fake_runner,
            )
            self.assertEqual(result.name, "rigged.glb")
            verbs = [c[1] for c in calls]
            self.assertEqual(verbs, ["status", "drivemount", "upload", "exec", "download"])
            self.assertNotIn("new", verbs)
            self.assertNotIn("stop", verbs)

    def test_generated_remote_runner_script_parses_cleanly(self) -> None:
        src = colab_cli.build_remote_runner_script(
            stage_kind="gen",
            remote_inputs={"input": "/content/in/rgba.png"},
            args_dict={"backend": "hunyuan", "substage": "all", "seed": 42},
            remote_out_dir="/content/out",
            output_filename="high.glb",
        )
        ast.parse(src, filename="colab_remote_runner.py")
        self.assertIn("torch.cuda.empty_cache()", src)
        self.assertIn("hunyuan3d-dit-v2-1", src)
        self.assertIn("TRELLIS.2-4B", src)


class TestColabDriveTransport(unittest.TestCase):
    def test_queue_to_done_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            drive = Path(td) / "gdrive"
            drive.mkdir()
            inp = Path(td) / "rgba.png"
            inp.write_bytes(b"rgba-content")
            out_dir = Path(td) / "local_out"
            job_id = "test-job-001"
            progress: list[str] = []

            def fake_worker() -> None:
                job_json = drive / "3dizer" / "queue" / job_id / "job.json"
                deadline = time.monotonic() + 5.0
                while not job_json.is_file() and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(job_json.is_file())
                job = json.loads(job_json.read_text(encoding="utf-8"))
                self.assertEqual(job["stage_kind"], "gen")
                self.assertTrue((job_json.parent / "rgba.png").is_file())

                done_dir = drive / "3dizer" / "done" / job_id
                done_dir.mkdir(parents=True, exist_ok=True)
                (done_dir / "high.glb").write_bytes(b"GLB-BINARY-DATA")
                (done_dir / "status.json").write_text(
                    json.dumps({"job_id": job_id, "status": "done", "output_filename": "high.glb"}),
                    encoding="utf-8",
                )

            t = threading.Thread(target=fake_worker, daemon=True)
            t.start()
            res = colab_drive.submit_and_wait(
                "gen",
                {"input": inp},
                {"backend": "hunyuan"},
                out_dir,
                drive_dir=drive,
                job_id=job_id,
                timeout_s=5.0,
                poll_interval_s=0.05,
                on_progress=progress.append,
            )
            t.join(timeout=2.0)
            self.assertEqual(res, out_dir / "high.glb")
            self.assertEqual(res.read_bytes(), b"GLB-BINARY-DATA")
            self.assertTrue(any("queued job" in p for p in progress))
            self.assertTrue(any("done" in p for p in progress))


class TestSshCudaTransport(unittest.TestCase):
    def test_low_vram_flag_added_automatically_for_12gb(self) -> None:
        cmd_12 = ssh_cuda.build_remote_command(
            "gen",
            "/tmp/in/rgba.png",
            "/tmp/out",
            {"backend": "hunyuan"},
            vram_gb=12,
        )
        self.assertIn("--low-vram", cmd_12)

        cmd_24 = ssh_cuda.build_remote_command(
            "gen",
            "/tmp/in/rgba.png",
            "/tmp/out",
            {"backend": "hunyuan"},
            vram_gb=24,
        )
        self.assertNotIn("--low-vram", cmd_24)

    def test_ssh_scp_dispatch_and_cleanup(self) -> None:
        calls: list[list[str]] = []

        def fake_runner(cmd, check=True, capture_output=True, text=True):
            calls.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            inp = tmp / "rgba.png"
            inp.write_bytes(b"png")
            out = ssh_cuda.run_remote_stage(
                "gen",
                {"input": inp},
                {"backend": "hunyuan"},
                tmp / "out",
                ssh_target="user@4070.local",
                vram_gb=12,
                runner=fake_runner,
            )
            self.assertEqual(out, tmp / "out" / "high.glb")
            self.assertEqual(calls[0][0], "ssh")
            self.assertEqual(calls[1][0], "scp")
            self.assertEqual(calls[2][0], "ssh")
            self.assertIn("--low-vram", calls[2][2])
            self.assertEqual(calls[3][0], "scp")
            self.assertEqual(calls[4][0], "ssh")
            self.assertIn("rm -rf", calls[4][2])


class TestColabNotebook(unittest.TestCase):
    def test_notebook_json_and_python_syntax_valid(self) -> None:
        nb_path = REPO_ROOT / "notebooks" / "3dizer_colab.ipynb"
        self.assertTrue(nb_path.is_file())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertIn("nbformat_minor", nb)
        self.assertIn("metadata", nb)
        self.assertIn("cells", nb)
        self.assertGreaterEqual(len(nb["cells"]), 4)

        all_code = ""
        for idx, cell in enumerate(nb["cells"]):
            self.assertIn(cell["cell_type"], ("markdown", "code"))
            src = "".join(cell["source"])
            if cell["cell_type"] == "code":
                # Every code cell must parse cleanly as Python 3
                ast.parse(src, filename=f"3dizer_colab.ipynb#cell-{idx}")
                all_code += src + "\n"

        self.assertIn("drive.mount", all_code)
        self.assertIn("/content/drive/MyDrive/3dizer-cache/hf", all_code)
        self.assertIn("run_hunyuan_stage2", all_code)
        self.assertIn("run_unirig_stage4", all_code)
        self.assertIn("torch.cuda.empty_cache()", all_code)
        self.assertIn("RealESRGAN_x4plus", all_code)
        self.assertIn("TRELLIS.2", all_code)
        self.assertIn("UniRig", all_code)
        self.assertIn("/content/drive/MyDrive/3dizer", all_code)


if __name__ == "__main__":
    unittest.main()
