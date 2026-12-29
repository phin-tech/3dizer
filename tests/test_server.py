"""Integration tests for the 3dizer LAN HTTP/SSE server, job queue, and launchd generator."""

from __future__ import annotations

import base64
import http.client
import json
import os
import plistlib
import socket
import struct
import tempfile
import threading
import time
import unittest
import zlib
from pathlib import Path
from unittest import mock

from lib import paths
from lib.server import app as server_app
from lib.server import launchd


def _write_rgba_png_bytes(width: int = 128, height: int = 128) -> bytes:
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    rows = bytearray()
    for y in range(height):
        rows.append(0)
        ny = y / float(height)
        for x in range(width):
            nx = (x - width / 2.0) / (width / 2.0)
            # Simple humanoid silhouette for rigging + prep checks
            if (nx * nx) / (0.14 * 0.14) + ((ny - 0.18) ** 2) / (0.10 * 0.10) <= 1.0:
                rows.extend((210, 175, 145, 255))
            elif abs(nx) <= 0.18 and 0.27 <= ny <= 0.58:
                rows.extend((70, 115, 185, 255))
            elif 0.18 < abs(nx) <= 0.52 and abs(ny - (0.30 + (abs(nx) - 0.18) * 0.65)) <= 0.06:
                rows.extend((150, 160, 175, 255))
            elif 0.05 <= abs(nx) <= 0.17 and 0.58 < ny <= 0.92:
                rows.extend((85, 65, 50, 255))
            else:
                rows.extend((0, 0, 0, 0))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(rows), level=6)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _build_multipart_body(fields: dict[str, str], files: dict[str, tuple[str, bytes, str]]) -> tuple[bytes, str]:
    boundary = "----3dizerTestBoundary7MA4YWxkTrZu0gW"
    parts: list[bytes] = []
    for key, val in fields.items():
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{key}"\r\n\r\n'
            f"{val}\r\n".encode("utf-8")
        )
    for key, (filename, data, ctype) in files.items():
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{key}"; filename="{filename}"\r\n'
            f"Content-Type: {ctype}\r\n\r\n".encode("utf-8")
            + data
            + b"\r\n"
        )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _parse_glb_header(raw: bytes) -> dict:
    magic, version, total_len = struct.unpack_from("<III", raw, 0)
    assert magic == 0x46546C67 and version == 2 and total_len == len(raw)
    chunk_len, chunk_type = struct.unpack_from("<II", raw, 12)
    assert chunk_type == 0x4E4F534A
    return json.loads(raw[20 : 20 + chunk_len].decode("utf-8"))


def _open_server_conn(server: server_app.ThreeDizerHTTPServer, timeout: float = 30.0) -> http.client.HTTPConnection:
    """Connect over loopback TCP when permitted, falling back to an AF_UNIX socketpair in networkless sandboxes."""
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


class _SSECollector:
    """Background reader collecting SSE events from GET /api/events."""

    def __init__(self, server: server_app.ThreeDizerHTTPServer) -> None:
        self._server = server
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.events: list[tuple[str, dict]] = []
        self.connected = threading.Event()
        self._conn: http.client.HTTPConnection | None = None
        self.error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()
        if not self.connected.wait(timeout=5.0):
            raise TimeoutError(f"SSE client failed to receive initial 'connected' event (error={self.error!r})")

    def stop(self) -> None:
        self._stop.set()
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:
                pass
        self._thread.join(timeout=3.0)

    def _run(self) -> None:
        try:
            conn = _open_server_conn(self._server, timeout=30.0)
            self._conn = conn
            conn.request("GET", "/api/events")
            resp = conn.getresponse()
            if resp.status != 200:
                return
            event_name = "message"
            data_lines: list[str] = []
            while not self._stop.is_set():
                raw = resp.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if line.startswith(":"):
                    continue
                if line == "":
                    if data_lines:
                        payload = json.loads("\n".join(data_lines))
                        with self._lock:
                            self.events.append((event_name, payload))
                        if event_name == "connected":
                            self.connected.set()
                    event_name = "message"
                    data_lines = []
                elif line.startswith("event:"):
                    event_name = line[len("event:") :].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[len("data:") :].strip())
        except Exception as exc:
            self.error = exc

    def snapshot(self) -> list[tuple[str, dict]]:
        with self._lock:
            return list(self.events)


class TestServerAndQueue(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="3dizer_srv_")
        self.tmp_dir = Path(self._tmp.name)
        self.store_dir = self.tmp_dir / "store"
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self._orig_env = os.environ.get("THREEDIZER_HOME")
        os.environ["THREEDIZER_HOME"] = str(self.store_dir)

        self.server = server_app.create_server(host="127.0.0.1", port=0, static_dir=self.tmp_dir / "dist")
        self.port = self.server.bind_port
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._srv_thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        self._srv_thread.start()

        self.sse = _SSECollector(self.server)
        self.sse.start()

    def tearDown(self) -> None:
        self.sse.stop()
        self.server.shutdown()
        self.server.server_close()
        self._srv_thread.join(timeout=5.0)
        if self._orig_env is None:
            os.environ.pop("THREEDIZER_HOME", None)
        else:
            os.environ["THREEDIZER_HOME"] = self._orig_env
        self._tmp.cleanup()

    def _raw_req(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        conn = _open_server_conn(self.server, timeout=30.0)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            raw = resp.read()
            hdrs = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, hdrs, raw
        finally:
            conn.close()

    def _req_json(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json", "Content-Length": str(len(data))} if data is not None else {}
        status, _hdrs, raw = self._raw_req(method, path, body=data, headers=headers)
        return status, json.loads(raw.decode("utf-8"))

    def _wait_for_terminal_state(self, run_id: str, timeout: float = 180.0, require_after_updated_at: str | None = None) -> dict:
        deadline = time.monotonic() + timeout
        last_summary: dict = {}
        while time.monotonic() < deadline:
            status, summary = self._req_json("GET", f"/api/jobs/{run_id}")
            self.assertEqual(status, 200, msg=summary)
            last_summary = summary
            state = summary["queue_state"]
            if state in ("completed", "failed", "cancelled"):
                if require_after_updated_at is None or summary.get("updated_at", "") >= require_after_updated_at:
                    return summary
            time.sleep(0.35)
        self.fail(f"Timed out waiting for job {run_id}; last state={last_summary}")

    def test_system_and_colab_missing_cli(self) -> None:
        status, sys_info = self._req_json("GET", "/api/system")
        self.assertEqual(status, 200)
        self.assertTrue(sys_info["ok"])
        self.assertEqual(Path(sys_info["data_dir"]).resolve(), self.store_dir.resolve())
        self.assertTrue(sys_info["blender_ok"])
        self.assertIn("presets", sys_info)
        preset_names = [p["name"] for p in sys_info["presets"]]
        self.assertEqual(preset_names[:4], ["draft", "mobile", "indie", "hero"])
        self.assertIn("mock", sys_info["options"]["backends"])
        self.assertIn("colab-drive", sys_info["options"]["computes"])
        self.assertIn("L4", sys_info["options"]["colab_gpus"])
        self.assertIsInstance(sys_info["lan_urls"], list)
        self.assertGreaterEqual(len(sys_info["lan_urls"]), 1)

        with mock.patch("lib.paths.find_colab_cli", return_value=None):
            c_status, c_body = self._req_json("POST", "/api/colab", {"action": "status", "gpu": "L4"})
            self.assertEqual(c_status, 400)
            self.assertIn("colab", c_body["error"].lower())

        bad_status, _ = self._req_json("POST", "/api/colab", {"action": "invalid"})
        self.assertEqual(bad_status, 400)

    def test_full_api_lifecycle_json_multipart_resume_export_delete(self) -> None:
        png_bytes = _write_rgba_png_bytes(128, 128)
        b64_data_url = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")

        # 1. Create job via JSON base64 upload
        status, created = self._req_json(
            "POST",
            "/api/jobs",
            {
                "filename": "knight_concept.png",
                "asset_name": "knight",
                "image_base64": b64_data_url,
                "params": {
                    "backend": "mock",
                    "compute": "mac",
                    "faces": 400,
                    "tex_size": 256,
                    "rig": "none",
                    "no_preview": True,
                },
            },
        )
        self.assertEqual(status, 201, msg=created)
        run_id = created["run_id"]
        self.assertEqual(created["asset_name"], "knight")
        self.assertIn(created["queue_state"], ("queued", "running", "completed"))

        # 2. Wait for completion and verify SSE stream captured updates + logs + UI status/duration fields
        done = self._wait_for_terminal_state(run_id)
        self.assertEqual(done["queue_state"], "completed", msg=json.dumps(done, indent=2))
        self.assertEqual(done["status"], "completed")
        self.assertIsNotNone(done["duration_s"])
        self.assertEqual(done["stages"]["prep"]["status"], "completed")
        self.assertEqual(done["stages"]["gen"]["status"], "completed")
        self.assertEqual(done["stages"]["retopo"]["status"], "completed")
        self.assertEqual(done["stages"]["rig"]["status"], "skipped")
        self.assertEqual(done["stages"]["pack"]["status"], "completed")
        self.assertIsNotNone(done["report"])
        self.assertTrue(done["report"]["godot_ready"])
        self.assertIsNotNone(done["urls"]["final_glb"])
        self.assertIsNotNone(done["urls"]["download_glb"])
        self.assertIsNotNone(done["urls"]["basecolor"])
        self.assertIsNotNone(done["urls"]["normal"])
        self.assertIsNotNone(done["urls"]["orm"])
        self.assertIsInstance(done["logs"], list)
        self.assertGreater(len(done["logs"]), 0)

        events = self.sse.snapshot()
        event_names = [e[0] for e in events]
        self.assertIn("connected", event_names)
        self.assertIn("job_updated", event_names)
        self.assertIn("job_log", event_names)

        # 3. Verify GET /api/jobs/<run_id>/files/final.glb + download header + traversal block
        f_status, f_hdrs, glb_bytes = self._raw_req("GET", done["urls"]["final_glb"])
        self.assertEqual(f_status, 200)
        self.assertEqual(f_hdrs.get("content-type"), "model/gltf-binary")
        gltf = _parse_glb_header(glb_bytes)
        self.assertEqual(len(gltf["materials"]), 1)

        dl_status, dl_hdrs, _ = self._raw_req("GET", done["urls"]["download_glb"])
        self.assertEqual(dl_status, 200)
        self.assertIn("attachment;", dl_hdrs.get("content-disposition", ""))
        self.assertIn("knight.glb", dl_hdrs.get("content-disposition", ""))

        # Safe path traversal check
        trav_status, _, _ = self._raw_req("GET", f"/api/jobs/{run_id}/files/..%2Fmanifest.json")
        self.assertIn(trav_status, (400, 403, 404))

        # 4. Resume from rig stage with humanoid + custom landmarks override
        custom_landmarks = {
            "rig_mode": "humanoid",
            "source": "test_override",
        }
        prev_mtime_url = done["urls"]["final_glb"]
        r_status, resumed = self._req_json(
            "POST",
            f"/api/jobs/{run_id}/resume",
            {
                "from_stage": "rig",
                "params": {"rig": "humanoid", "no_preview": True},
                "landmarks": custom_landmarks,
            },
        )
        self.assertEqual(r_status, 202, msg=resumed)
        # Ensure we wait for the resumed execution to actually finish (not read stale completed state)
        time.sleep(0.2)
        resumed_done = self._wait_for_terminal_state(run_id, require_after_updated_at=resumed["updated_at"])
        self.assertEqual(resumed_done["queue_state"], "completed", msg=json.dumps(resumed_done, indent=2))
        self.assertEqual(resumed_done["stages"]["rig"]["status"], "completed")
        self.assertTrue(resumed_done["report"]["has_skeleton"])
        self.assertIsNotNone(resumed_done["urls"]["rigged_glb"])
        self.assertIsNotNone(resumed_done["urls"]["landmarks"])
        self.assertNotEqual(resumed_done["urls"]["final_glb"], prev_mtime_url)

        override_file = self.store_dir / "runs" / run_id / "04_rig" / "landmarks_override.json"
        self.assertTrue(override_file.is_file())
        self.assertEqual(json.loads(override_file.read_text(encoding="utf-8"))["source"], "test_override")

        # 5. Export to Godot path
        godot_dest = self.tmp_dir / "godot_project" / "chars" / "knight_exported.glb"
        e_status, e_body = self._req_json(
            "POST",
            f"/api/jobs/{run_id}/export-to-godot",
            {"dest_path": str(godot_dest)},
        )
        self.assertEqual(e_status, 200, msg=e_body)
        self.assertTrue(e_body["ok"])
        self.assertTrue(godot_dest.is_file())
        self.assertEqual(e_body["bytes"], godot_dest.stat().st_size)

        bad_exp_status, _ = self._req_json(
            "POST",
            f"/api/jobs/{run_id}/export-to-godot",
            {"dest_path": str(self.tmp_dir / "bad.txt")},
        )
        self.assertEqual(bad_exp_status, 400)

        # 6. Create second job via multipart/form-data upload
        mp_body, mp_ctype = _build_multipart_body(
            fields={
                "asset_name": "crate",
                "params": json.dumps(
                    {
                        "backend": "mock",
                        "compute": "mac",
                        "faces": 400,
                        "tex_size": 256,
                        "rig": "none",
                        "no_preview": True,
                    }
                ),
            },
            files={"file": ("crate.png", png_bytes, "image/png")},
        )
        mp_status, _, mp_raw = self._raw_req(
            "POST",
            "/api/jobs",
            body=mp_body,
            headers={"Content-Type": mp_ctype, "Content-Length": str(len(mp_body))},
        )
        self.assertEqual(mp_status, 201)
        mp_created = json.loads(mp_raw.decode("utf-8"))
        mp_run_id = mp_created["run_id"]
        self.assertEqual(mp_created["asset_name"], "crate")
        mp_done = self._wait_for_terminal_state(mp_run_id)
        self.assertEqual(mp_done["queue_state"], "completed", msg=json.dumps(mp_done, indent=2))
        self.assertIsNotNone(mp_done["urls"]["final_glb"])

        # 7. Verify GET /api/jobs lists both jobs newest-first
        list_status, list_body = self._req_json("GET", "/api/jobs")
        self.assertEqual(list_status, 200)
        ids = [j["run_id"] for j in list_body["jobs"]]
        self.assertIn(run_id, ids)
        self.assertIn(mp_run_id, ids)

        # 8. Delete first job with delete_files=1 and confirm job_deleted SSE event
        d_status, d_body = self._req_json("DELETE", f"/api/jobs/{run_id}?delete_files=1")
        self.assertEqual(d_status, 200, msg=d_body)
        self.assertTrue(d_body["deleted"])
        self.assertFalse((self.store_dir / "runs" / run_id).exists())

        deadline = time.monotonic() + 3.0
        deleted_seen = False
        while time.monotonic() < deadline:
            if any(name == "job_deleted" and data.get("run_id") == run_id for name, data in self.sse.snapshot()):
                deleted_seen = True
                break
            time.sleep(0.05)
        self.assertTrue(deleted_seen, msg="Expected job_deleted SSE event")

    def test_cors_preflight_and_static_fallback_and_built_spa(self) -> None:
        opt_status, opt_hdrs, _ = self._raw_req("OPTIONS", "/api/jobs")
        self.assertEqual(opt_status, 204)
        self.assertEqual(opt_hdrs.get("access-control-allow-origin"), "*")

        fb_status, _, fb_raw = self._raw_req("GET", "/")
        self.assertEqual(fb_status, 200)
        self.assertIn("3dizer", fb_raw.decode("utf-8").lower())

        # If web/dist/ is built, verify real Svelte SPA index.html + JS asset serving too
        real_dist = paths.web_dist_dir()
        if (real_dist / "index.html").is_file():
            self.server.static_dir = real_dist.resolve()
            spa_status, spa_hdrs, spa_raw = self._raw_req("GET", "/")
            self.assertEqual(spa_status, 200)
            self.assertIn("text/html", spa_hdrs.get("content-type", ""))
            spa_html = spa_raw.decode("utf-8")
            self.assertIn("/assets/", spa_html)
            # SPA client-route fallback
            route_status, _, route_raw = self._raw_req("GET", "/runs/some-id")
            self.assertEqual(route_status, 200)
            self.assertEqual(route_raw.decode("utf-8"), spa_html)


class TestLaunchdService(unittest.TestCase):
    def test_plist_install_status_uninstall_in_temp_dir(self) -> None:
        with tempfile.TemporaryDirectory(prefix="3dizer_launchd_") as td:
            plist_dir = Path(td) / "LaunchAgents"
            store_dir = Path(td) / "store"
            with mock.patch.dict(os.environ, {"THREEDIZER_HOME": str(store_dir)}):
                dry = launchd.install_service(host="0.0.0.0", port=9432, plist_dir=plist_dir, dry_run=True)
                self.assertTrue(dry["ok"])
                self.assertTrue(dry["dry_run"])
                self.assertFalse((plist_dir / f"{launchd.SERVICE_LABEL}.plist").exists())

                inst = launchd.install_service(host="0.0.0.0", port=9432, plist_dir=plist_dir, dry_run=False, load=False)
                self.assertTrue(inst["ok"])
                plist_file = Path(inst["plist_path"])
                self.assertTrue(plist_file.is_file())

                with plist_file.open("rb") as fh:
                    parsed = plistlib.load(fh)
                self.assertEqual(parsed["Label"], "tech.phin.3dizer")
                self.assertTrue(parsed["RunAtLoad"])
                self.assertTrue(parsed["KeepAlive"])
                self.assertIn("serve", parsed["ProgramArguments"])
                self.assertIn("9432", parsed["ProgramArguments"])
                self.assertIn("THREEDIZER_HOME", parsed["EnvironmentVariables"])
                self.assertIn("PYTHONPATH", parsed["EnvironmentVariables"])
                self.assertIn("PATH", parsed["EnvironmentVariables"])

                st = launchd.service_status(plist_dir=plist_dir)
                self.assertTrue(st["installed"])
                self.assertEqual(st["config"]["program_arguments"], parsed["ProgramArguments"])

                un = launchd.uninstall_service(plist_dir=plist_dir)
                self.assertTrue(un["ok"])
                self.assertTrue(un["removed"])
                self.assertFalse(plist_file.exists())


if __name__ == "__main__":
    unittest.main()
