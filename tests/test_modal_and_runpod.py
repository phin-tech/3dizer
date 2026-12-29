"""Unit tests for Modal and RunPod Serverless cloud GPU transports, workers, config, and wiring."""

from __future__ import annotations

import ast
import base64
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib import config as cfg_mod
from lib import paths
from lib import runner as runner_mod
from lib.remote import modal_cloud, runpod_serverless
from lib.server import app as server_app
from lib.server import queue as queue_mod


def _load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeHTTPResponse:
    def __init__(self, body: dict | str | bytes) -> None:
        if isinstance(body, dict):
            self._data = json.dumps(body).encode("utf-8")
        elif isinstance(body, str):
            self._data = body.encode("utf-8")
        else:
            self._data = body

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


class TestModalAndRunpodConfigAndRunner(unittest.TestCase):
    def test_valid_computes_and_modal_gpus(self) -> None:
        self.assertIn("modal", cfg_mod.VALID_COMPUTES)
        self.assertIn("runpod", cfg_mod.VALID_COMPUTES)
        self.assertEqual(cfg_mod.VALID_MODAL_GPUS, ("L4", "L40S", "A100", "H100"))
        self.assertIn("modal_gpu", queue_mod.CONFIG_OVERRIDE_KEYS)

    def test_config_loads_modal_and_runpod_sections(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_file = Path(td) / "config.toml"
            cfg_file.write_text(
                """
default_compute = "modal"

[modal]
app_name = "my-3dizer-worker"
gpu = "A100"
endpoint_url = "https://example.modal.run/run"
auth_token = "secret-tok"

[runpod]
endpoint_id = "ep-12345"
api_key = "rp-key-xyz"
timeout_s = 420
""",
                encoding="utf-8",
            )
            cfg = cfg_mod.resolve_config({}, cfg_path=cfg_file)
            self.assertEqual(cfg.compute, "modal")
            self.assertEqual(cfg.modal_gpu, "A100")
            self.assertEqual(cfg.modal.app_name, "my-3dizer-worker")
            self.assertEqual(cfg.modal.gpu, "A100")
            self.assertEqual(cfg.modal.endpoint_url, "https://example.modal.run/run")
            self.assertEqual(cfg.modal.auth_token, "secret-tok")
            self.assertEqual(cfg.runpod.endpoint_id, "ep-12345")
            self.assertEqual(cfg.runpod.api_key, "rp-key-xyz")
            self.assertEqual(cfg.runpod.timeout_s, 420)

            cfg_override = cfg_mod.resolve_config({"modal_gpu": "H100"}, cfg_path=cfg_file)
            self.assertEqual(cfg_override.modal_gpu, "H100")

    def test_find_modal_cli(self) -> None:
        with mock.patch("shutil.which", return_value="/usr/local/bin/modal"):
            self.assertEqual(paths.find_modal_cli(), "/usr/local/bin/modal")
        with mock.patch("shutil.which", return_value=None), mock.patch("pathlib.Path.is_file", return_value=False):
            self.assertIsNone(paths.find_modal_cli())

    def test_build_stage_command_includes_modal_gpu_only_for_modal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            img = tmp / "hero.png"
            img.write_bytes(b"png")
            out_glb = tmp / "hero.glb"
            recorded: list[list[str]] = []

            def fake_run(cmd, env=None, check=False):
                recorded.append(list(cmd))
                return subprocess.CompletedProcess(cmd, 0)

            cfg_modal = cfg_mod.resolve_config(
                {"compute": "modal", "rig": "auto", "rig_compute": "modal", "modal_gpu": "H100"},
                cfg_path=Path("/nonexistent/config.toml"),
            )
            with mock.patch.dict(os.environ, {"THREEDIZER_HOME": str(tmp / "store")}):
                runner_mod.run_pipeline(
                    cfg_modal,
                    input_path=img,
                    output_path=out_glb,
                    runner=fake_run,
                    python_bin="/usr/bin/py",
                )
            gen_cmd = recorded[1]
            rig_cmd = recorded[3]
            self.assertEqual(gen_cmd[gen_cmd.index("--compute") + 1], "modal")
            self.assertEqual(gen_cmd[gen_cmd.index("--modal-gpu") + 1], "H100")
            self.assertEqual(rig_cmd[rig_cmd.index("--compute") + 1], "modal")
            self.assertEqual(rig_cmd[rig_cmd.index("--modal-gpu") + 1], "H100")

            # Existing non-modal commands stay unchanged (no --modal-gpu flag added)
            recorded.clear()
            cfg_mac = cfg_mod.resolve_config(
                {"compute": "mac", "rig": "humanoid", "rig_compute": "cuda"},
                cfg_path=Path("/nonexistent/config.toml"),
            )
            with mock.patch.dict(os.environ, {"THREEDIZER_HOME": str(tmp / "store")}):
                runner_mod.run_pipeline(
                    cfg_mac,
                    input_path=img,
                    output_path=out_glb,
                    runner=fake_run,
                    python_bin="/usr/bin/py",
                )
            self.assertNotIn("--modal-gpu", recorded[1])
            self.assertNotIn("--modal-gpu", recorded[3])

    def test_doctor_and_modal_cli_subcommand(self) -> None:
        buf = io.StringIO()
        with mock.patch.dict(
            os.environ,
            {
                "THREEDIZER_MODAL_ENDPOINT": "https://test.modal.run",
                "RUNPOD_API_KEY": "rp-key",
                "RUNPOD_ENDPOINT_ID": "ep-99",
            },
        ), mock.patch("sys.stdout", buf):
            rc = runner_mod.cli_main(["doctor", "--json"])
        self.assertEqual(rc, 0)
        report = json.loads(buf.getvalue())
        self.assertTrue(report["modal"]["ok"])
        self.assertEqual(report["modal"]["endpoint_url"], "https://test.modal.run")
        self.assertTrue(report["runpod"]["ok"])
        self.assertEqual(report["runpod"]["endpoint_id"], "ep-99")

        buf2 = io.StringIO()
        with mock.patch.dict(
            os.environ,
            {"THREEDIZER_MODAL_ENDPOINT": "https://test.modal.run"},
        ), mock.patch("sys.stdout", buf2):
            rc2 = runner_mod.cli_main(["modal", "status"])
        self.assertEqual(rc2, 0)
        status_obj = json.loads(buf2.getvalue())
        self.assertTrue(status_obj["configured"])
        self.assertEqual(status_obj["mode"], "https_endpoint")

        buf3 = io.StringIO()
        with mock.patch("lib.remote.modal_cloud.deploy_worker", return_value={"ok": True, "app_name": "3dizer-worker"}) as mock_dep, mock.patch("sys.stdout", buf3):
            rc3 = runner_mod.cli_main(["modal", "deploy", "--gpu", "A100"])
        self.assertEqual(rc3, 0)
        mock_dep.assert_called_once_with(gpu="A100", app_name="3dizer-worker")


class TestModalCloudTransport(unittest.TestCase):
    def test_mode_a_https_endpoint(self) -> None:
        glb_bytes = b"glTF-MODAL-HTTPS-DATA"
        captured: dict = {}

        def fake_opener(req, timeout=None):
            captured["url"] = req.full_url
            captured["method"] = req.get_method()
            captured["auth"] = req.get_header("Authorization")
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeHTTPResponse(
                {
                    "ok": True,
                    "output_filename": "high_raw.glb",
                    "glb_b64": base64.b64encode(glb_bytes).decode("ascii"),
                }
            )

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            inp = tmp / "rgba.png"
            inp.write_bytes(b"fake-rgba")
            out_dir = tmp / "out"
            result = modal_cloud.run_remote_stage(
                "gen",
                {"input": inp},
                {"backend": "hunyuan", "seed": 7},
                out_dir,
                gpu="L40S",
                endpoint_url="https://demo.modal.run/web_run_stage",
                auth_token="tok-abc",
                output_filename="high_raw.glb",
                opener=fake_opener,
            )
            self.assertEqual(result, out_dir / "high_raw.glb")
            self.assertEqual(result.read_bytes(), glb_bytes)
            self.assertEqual(captured["url"], "https://demo.modal.run/web_run_stage")
            self.assertEqual(captured["method"], "POST")
            self.assertEqual(captured["auth"], "Bearer tok-abc")
            self.assertEqual(captured["body"]["stage_kind"], "gen")
            self.assertEqual(captured["body"]["gpu"], "L40S")
            self.assertEqual(
                base64.b64decode(captured["body"]["inputs_b64"]["input"]),
                b"fake-rgba",
            )

    def test_mode_b_modal_sdk_subprocess(self) -> None:
        glb_bytes = b"glTF-MODAL-SDK-DATA"
        captured: dict = {}

        def fake_runner(cmd, input=None, capture_output=True, text=True, timeout=None, check=False):
            captured["cmd"] = list(cmd)
            captured["stdin"] = json.loads(input or "{}")
            resp_json = json.dumps(
                {
                    "ok": True,
                    "output_filename": "unirig_raw.glb",
                    "glb_b64": base64.b64encode(glb_bytes).decode("ascii"),
                }
            )
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=f"modal log line\n__3DIZER_MODAL_RESULT__={resp_json}\n",
                stderr="",
            )

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            inp = tmp / "low.glb"
            inp.write_bytes(b"low-glb")
            fake_bin = tmp / "modal"
            fake_py = tmp / "python3"
            fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            fake_py.chmod(0o755)

            with mock.patch.dict(os.environ, {"THREEDIZER_MODAL_ENDPOINT": ""}):
                result = modal_cloud.run_remote_stage(
                    "rig",
                    {"input": inp},
                    {"rig": "auto"},
                    tmp / "out",
                    gpu="A100",
                    app_name="3dizer-worker",
                    output_filename="unirig_raw.glb",
                    modal_bin=str(fake_bin),
                    runner=fake_runner,
                )
            self.assertEqual(result.read_bytes(), glb_bytes)
            self.assertEqual(captured["cmd"][0], str(fake_py))
            self.assertIn("run_stage_a100", captured["cmd"][2])
            self.assertEqual(captured["stdin"]["stage_kind"], "rig")
            self.assertEqual(captured["stdin"]["gpu"], "A100")

    def test_missing_config_raises_actionable_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            inp = tmp / "rgba.png"
            inp.write_bytes(b"rgba")
            with mock.patch.dict(os.environ, {"THREEDIZER_MODAL_ENDPOINT": ""}), mock.patch(
                "lib.paths.find_modal_cli", return_value=None
            ), mock.patch("shutil.which", return_value=None), mock.patch(
                "lib.paths.find_uv", return_value=None
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    modal_cloud.run_remote_stage(
                        "gen",
                        {"input": inp},
                        {"backend": "hunyuan"},
                        tmp / "out",
                    )
            msg = str(ctx.exception)
            self.assertIn("endpoint_url", msg)
            self.assertIn("3dize modal deploy", msg)

    def test_deploy_worker_invokes_modal_deploy(self) -> None:
        calls: list[list[str]] = []

        def fake_runner(cmd, check=False, capture_output=True, text=True):
            calls.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, stdout="Deployed!", stderr="")

        res = modal_cloud.deploy_worker(gpu="L40S", modal_bin="/opt/bin/modal", runner=fake_runner)
        self.assertTrue(res["ok"])
        self.assertEqual(calls[0][0], "/opt/bin/modal")
        self.assertEqual(calls[0][1], "deploy")
        self.assertTrue(calls[0][2].endswith("scripts/modal_worker.py"))


class TestRunpodServerlessTransport(unittest.TestCase):
    def test_run_to_status_completed_roundtrip(self) -> None:
        glb_bytes = b"glTF-RUNPOD-DATA"
        calls: list[tuple[str, str, str | None]] = []
        status_seq = iter(
            [
                {"id": "job-42", "status": "IN_QUEUE"},
                {"id": "job-42", "status": "IN_PROGRESS"},
                {
                    "id": "job-42",
                    "status": "COMPLETED",
                    "output": {
                        "ok": True,
                        "output_filename": "high_raw.glb",
                        "glb_b64": base64.b64encode(glb_bytes).decode("ascii"),
                    },
                },
            ]
        )
        progress: list[str] = []

        def fake_opener(req, timeout=None):
            method = req.get_method()
            calls.append((method, req.full_url, req.get_header("Authorization")))
            if method == "POST":
                return _FakeHTTPResponse({"id": "job-42", "status": "IN_QUEUE"})
            return _FakeHTTPResponse(next(status_seq))

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            inp = tmp / "rgba.png"
            inp.write_bytes(b"img-bytes")
            out_dir = tmp / "out"
            result = runpod_serverless.run_remote_stage(
                "gen",
                {"input": inp},
                {"backend": "hunyuan"},
                out_dir,
                endpoint_id="ep-abc",
                api_key="rp-secret",
                output_filename="high_raw.glb",
                poll_interval_s=0.0,
                on_progress=progress.append,
                opener=fake_opener,
                sleep_fn=lambda _: None,
            )
            self.assertEqual(result, out_dir / "high_raw.glb")
            self.assertEqual(result.read_bytes(), glb_bytes)
            self.assertEqual(calls[0], ("POST", "https://api.runpod.ai/v2/ep-abc/run", "Bearer rp-secret"))
            self.assertEqual(calls[1], ("GET", "https://api.runpod.ai/v2/ep-abc/status/job-42", "Bearer rp-secret"))
            self.assertEqual(len(calls), 4)
            self.assertTrue(any("COMPLETED" in p for p in progress))

    def test_failed_status_propagates_error(self) -> None:
        def fake_opener(req, timeout=None):
            if req.get_method() == "POST":
                return _FakeHTTPResponse({"id": "job-fail", "status": "IN_QUEUE"})
            return _FakeHTTPResponse({"id": "job-fail", "status": "FAILED", "error": "CUDA OOM"})

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            inp = tmp / "rgba.png"
            inp.write_bytes(b"img")
            with self.assertRaises(RuntimeError) as ctx:
                runpod_serverless.run_remote_stage(
                    "gen",
                    {"input": inp},
                    {"backend": "hunyuan"},
                    tmp / "out",
                    endpoint_id="ep-abc",
                    api_key="rp-secret",
                    opener=fake_opener,
                    sleep_fn=lambda _: None,
                )
            self.assertIn("FAILED", str(ctx.exception))
            self.assertIn("CUDA OOM", str(ctx.exception))

    def test_missing_runpod_credentials_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            inp = tmp / "rgba.png"
            inp.write_bytes(b"img")
            with mock.patch.dict(os.environ, {"RUNPOD_API_KEY": "", "RUNPOD_ENDPOINT_ID": ""}):
                with self.assertRaises(RuntimeError) as ctx:
                    runpod_serverless.run_remote_stage(
                        "gen",
                        {"input": inp},
                        {"backend": "hunyuan"},
                        tmp / "out",
                    )
            self.assertIn("RUNPOD_API_KEY", str(ctx.exception))


class TestWorkerFilesAndPayloadHandlers(unittest.TestCase):
    def _make_fake_hy3d_modules(self, expected_glb: bytes) -> dict[str, types.ModuleType]:
        class FakeMesh:
            def export(self, path: str) -> None:
                Path(path).write_bytes(b"shape-raw")

        class FakeShapePipe:
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                return cls()

            def __call__(self, **kwargs):
                return [FakeMesh()]

        class FakePaintConfig:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        class FakePaintPipe:
            def __init__(self, conf):
                self.conf = conf

            def __call__(self, *, mesh_path: str, image_path: str, output_mesh_path: str) -> None:
                Path(output_mesh_path).write_bytes(expected_glb)

        hy3dshape = types.ModuleType("hy3dshape")
        hy3dshape_p = types.ModuleType("hy3dshape.pipelines")
        hy3dshape_p.Hunyuan3DDiTFlowMatchingPipeline = FakeShapePipe

        hy3dpaint = types.ModuleType("hy3dpaint")
        hy3dpaint_p = types.ModuleType("hy3dpaint.textureGenPipeline")
        hy3dpaint_p.Hunyuan3DPaintConfig = FakePaintConfig
        hy3dpaint_p.Hunyuan3DPaintPipeline = FakePaintPipe

        return {
            "hy3dshape": hy3dshape,
            "hy3dshape.pipelines": hy3dshape_p,
            "hy3dpaint": hy3dpaint,
            "hy3dpaint.textureGenPipeline": hy3dpaint_p,
        }

    def test_modal_worker_ast_and_payload_execution(self) -> None:
        worker_path = REPO_ROOT / "scripts" / "modal_worker.py"
        self.assertTrue(worker_path.is_file())
        source = worker_path.read_text(encoding="utf-8")
        ast.parse(source, filename="scripts/modal_worker.py")
        self.assertIn('modal.App(APP_NAME)', source)
        self.assertIn("run_stage_l4", source)
        self.assertIn("run_stage_l40s", source)
        self.assertIn("run_stage_a100", source)
        self.assertIn("run_stage_h100", source)
        self.assertIn("fastapi_endpoint", source)

        mod = _load_module_from_path("test_modal_worker_mod", worker_path)
        expected = b"glTF-WORKER-HUNYUAN"
        fake_mods = self._make_fake_hy3d_modules(expected)
        committed = {"count": 0}

        with tempfile.TemporaryDirectory() as td, mock.patch.dict(
            os.environ, {}, clear=False
        ), mock.patch.dict(sys.modules, fake_mods):
            os.environ.pop("HF_HOME", None)
            os.environ.pop("HF_HUB_CACHE", None)
            os.environ.pop("TORCH_HOME", None)
            res = mod.execute_stage_payload(
                {
                    "stage_kind": "gen",
                    "inputs_b64": {"input": base64.b64encode(b"rgba-in").decode("ascii")},
                    "args": {"backend": "hunyuan", "substage": "all", "seed": 42},
                    "output_filename": "high_raw.glb",
                },
                weights_root=Path(td) / "weights",
                commit_fn=lambda: committed.__setitem__("count", committed["count"] + 1),
            )
        self.assertTrue(res["ok"])
        self.assertEqual(res["output_filename"], "high_raw.glb")
        self.assertEqual(base64.b64decode(res["glb_b64"]), expected)
        self.assertEqual(committed["count"], 1)

        # Auth helper checks
        self.assertTrue(mod.verify_bearer_token(None, expected_token=""))
        self.assertFalse(mod.verify_bearer_token(None, expected_token="secret"))
        self.assertFalse(mod.verify_bearer_token("Bearer wrong", expected_token="secret"))
        self.assertTrue(mod.verify_bearer_token("Bearer secret", expected_token="secret"))

    def test_runpod_handler_ast_and_payload_execution(self) -> None:
        handler_path = REPO_ROOT / "deploy" / "runpod" / "handler.py"
        dockerfile_path = REPO_ROOT / "deploy" / "runpod" / "Dockerfile"
        self.assertTrue(handler_path.is_file())
        self.assertTrue(dockerfile_path.is_file())
        ast.parse(handler_path.read_text(encoding="utf-8"), filename="deploy/runpod/handler.py")
        dockerfile_text = dockerfile_path.read_text(encoding="utf-8")
        self.assertIn("cuda:12.4", dockerfile_text)
        self.assertIn("RealESRGAN_x4plus.pth", dockerfile_text)
        self.assertIn("UniRig", dockerfile_text)

        mod = _load_module_from_path("test_runpod_handler_mod", handler_path)
        expected = b"glTF-RUNPOD-WORKER-OUT"
        fake_mods = self._make_fake_hy3d_modules(expected)

        with tempfile.TemporaryDirectory() as td, mock.patch.dict(
            os.environ, {}, clear=False
        ), mock.patch.dict(sys.modules, fake_mods):
            os.environ.pop("HF_HOME", None)
            os.environ.pop("HF_HUB_CACHE", None)
            os.environ.pop("TORCH_HOME", None)
            res = mod.execute_job(
                {
                    "stage_kind": "gen",
                    "inputs_b64": {"input": base64.b64encode(b"rgba-in").decode("ascii")},
                    "args": {"backend": "hunyuan", "substage": "all"},
                    "output_filename": "high_raw.glb",
                },
                cache_root=Path(td) / "cache",
            )
            self.assertTrue(res["ok"])
            self.assertEqual(base64.b64decode(res["glb_b64"]), expected)

        # Handler wraps errors cleanly
        err_res = mod.handler({"input": {"stage_kind": "bogus"}})
        self.assertFalse(err_res["ok"])
        self.assertIn("bogus", err_res["error"])


class TestStageScriptsDispatchWiring(unittest.TestCase):
    def test_stage2_dispatch_modal_and_runpod(self) -> None:
        mod2 = _load_module_from_path("test_stage02_mod", REPO_ROOT / "scripts" / "02_generate_highpoly.py")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            inp = tmp / "rgba.png"
            inp.write_bytes(b"rgba")
            out_dir = tmp / "out"
            out_dir.mkdir()

            ns_modal = mod2.build_parser().parse_args(
                ["--input", str(inp), "--out-dir", str(out_dir), "--compute", "modal", "--modal-gpu", "H100"]
            )
            with mock.patch("lib.remote.modal_cloud.run_remote_stage", return_value=out_dir / "high_raw.glb") as m_modal:
                res = mod2._dispatch_remote("modal", inp, out_dir, ns_modal)
            self.assertEqual(res["transport"], "modal_cloud")
            self.assertEqual(res["gpu"], "H100")
            m_modal.assert_called_once()
            self.assertEqual(m_modal.call_args.kwargs["gpu"], "H100")

            ns_runpod = mod2.build_parser().parse_args(
                ["--input", str(inp), "--out-dir", str(out_dir), "--compute", "runpod"]
            )
            with mock.patch("lib.remote.runpod_serverless.run_remote_stage", return_value=out_dir / "high_raw.glb") as m_rp:
                res2 = mod2._dispatch_remote("runpod", inp, out_dir, ns_runpod)
            self.assertEqual(res2["transport"], "runpod_serverless")
            m_rp.assert_called_once()

    def test_stage4_dispatch_modal_and_runpod(self) -> None:
        mod4 = _load_module_from_path("test_stage04_mod", REPO_ROOT / "scripts" / "04_rig.py")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            inp = tmp / "low.glb"
            inp.write_bytes(b"glb")
            raw_out = tmp / "out" / "unirig_raw.glb"

            ns_modal = mod4._parse_args(
                ["--input", str(inp), "--out-dir", str(tmp / "out"), "--rig", "auto", "--compute", "modal", "--modal-gpu", "A100"]
            )
            with mock.patch("lib.remote.modal_cloud.run_remote_stage", return_value=raw_out) as m_modal:
                mod4._dispatch_remote_unirig(ns_modal, inp, raw_out)
            m_modal.assert_called_once()
            self.assertEqual(m_modal.call_args.kwargs["stage_kind"], "rig")
            self.assertEqual(m_modal.call_args.kwargs["gpu"], "A100")

            ns_runpod = mod4._parse_args(
                ["--input", str(inp), "--out-dir", str(tmp / "out"), "--rig", "auto", "--compute", "runpod"]
            )
            with mock.patch("lib.remote.runpod_serverless.run_remote_stage", return_value=raw_out) as m_rp:
                mod4._dispatch_remote_unirig(ns_runpod, inp, raw_out)
            m_rp.assert_called_once()
            self.assertEqual(m_rp.call_args.kwargs["stage_kind"], "rig")


class TestSystemApiFields(unittest.TestCase):
    def test_api_system_includes_modal_and_runpod_metadata(self) -> None:
        srv = server_app.create_server(host="127.0.0.1", port=0, start_queue=False)
        try:
            import http.client
            import socket
            import threading

            conn = http.client.HTTPConnection("127.0.0.1", srv.bind_port, timeout=10.0)
            try:
                conn.connect()
            except PermissionError:
                client_sock, srv_sock = socket.socketpair()
                threading.Thread(
                    target=srv.process_request_thread,
                    args=(srv_sock, ("127.0.0.1", 0)),
                    daemon=True,
                ).start()
                conn.sock = client_sock

            with mock.patch.dict(
                os.environ,
                {
                    "MODAL_TOKEN_ID": "ak-test",
                    "RUNPOD_API_KEY": "rp-test",
                    "RUNPOD_ENDPOINT_ID": "ep-test",
                },
            ):
                conn.request("GET", "/api/system")
                resp = conn.getresponse()
                data = json.loads(resp.read().decode("utf-8"))
            conn.close()

            self.assertEqual(resp.status, 200)
            self.assertTrue(data["modal_ok"])
            self.assertTrue(data["modal"]["configured"])
            self.assertEqual(data["modal"]["app_name"], "3dizer-worker")
            self.assertEqual(data["modal"]["gpu"], "L40S")
            self.assertTrue(data["runpod_ok"])
            self.assertTrue(data["runpod"]["configured"])
            self.assertEqual(data["runpod"]["endpoint_id"], "ep-test")
            self.assertEqual(data["options"]["modal_gpus"], ["L4", "L40S", "A100", "H100"])
            self.assertIn("modal", data["options"]["computes"])
            self.assertIn("runpod", data["options"]["computes"])
        finally:
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
