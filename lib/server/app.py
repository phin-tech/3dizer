"""Stdlib ThreadingHTTPServer exposing the 3dizer REST API, SSE stream, and SPA static files."""

from __future__ import annotations

import base64
import binascii
import email.parser
import email.policy
import json
import mimetypes
import os
import queue
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from lib import config as cfg_mod
from lib import manifest as manifest_mod
from lib import paths
from lib.remote import colab_cli
from lib.server.events import EventBroker, format_sse
from lib.server.queue import JobQueue, resolve_artifact_path


mimetypes.add_type("model/gltf-binary", ".glb")
mimetypes.add_type("image/webp", ".webp")
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("application/javascript", ".mjs")

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8432
MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MiB safety cap
ALLOWED_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp"})
PRESET_ORDER = ("draft", "mobile", "indie", "hero")

_JOB_ROUTE_RE = re.compile(r"^/api/jobs/([^/]+)$")
_JOB_RESUME_RE = re.compile(r"^/api/jobs/([^/]+)/resume$")
_JOB_PIXEL_RE = re.compile(r"^/api/jobs/([^/]+)/pixel$")
_JOB_EXPORT_RE = re.compile(r"^/api/jobs/([^/]+)/export-to-godot$")
_JOB_EXPORT_PIXEL_RE = re.compile(r"^/api/jobs/([^/]+)/export-pixel-to-godot$")
_JOB_FILE_RE = re.compile(r"^/api/jobs/([^/]+)/files/([^/]+)$")

_DATA_URL_RE = re.compile(r"^data:[^;]+;base64,(.*)$", re.DOTALL | re.IGNORECASE)


def _discover_lan_urls(host: str, port: int) -> list[str]:
    urls: list[str] = []
    seen: set[str] = set()

    def _add(url: str) -> None:
        if url not in seen:
            seen.add(url)
            urls.append(url)

    # Bound explicitly to loopback? Return loopback URL directly.
    if host in ("127.0.0.1", "localhost"):
        _add(f"http://{host}:{port}")
        return urls

    if host and host not in ("0.0.0.0", "::"):
        _add(f"http://{host}:{port}")

    # Primary outbound interface IP (UDP connect sends no packets).
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            ip = sock.getsockname()[0]
            if ip and not ip.startswith("127."):
                _add(f"http://{ip}:{port}")
    except OSError:
        pass

    hostname = socket.gethostname()
    try:
        infos = socket.getaddrinfo(hostname, None, socket.AF_INET)
        for info in infos:
            ip = str(info[4][0])
            if ip and not ip.startswith("127."):
                _add(f"http://{ip}:{port}")
    except OSError:
        pass

    if hostname:
        local_name = hostname if hostname.endswith(".local") else f"{hostname.split('.')[0]}.local"
        _add(f"http://{local_name}:{port}")

    if not urls:
        _add(f"http://127.0.0.1:{port}")
    return urls


def _load_preset_summaries() -> list[dict[str, Any]]:
    names = cfg_mod.list_presets()
    order_map = {name: idx for idx, name in enumerate(PRESET_ORDER)}
    names.sort(key=lambda n: (order_map.get(n, 999), n))

    items: list[dict[str, Any]] = []
    for name in names:
        try:
            data, _ = cfg_mod.load_preset(name)
        except Exception:
            continue
        items.append(
            {
                "name": str(data.get("name", name)),
                "backend": str(data.get("backend", "hunyuan")),
                "faces": int(data.get("faces", 5000)),
                "tex_size": int(data.get("tex_size", 2048)),
            }
        )
    return items


def _parse_multipart(content_type: str, body: bytes) -> tuple[dict[str, str], dict[str, tuple[str, bytes]]]:
    """Parse ``multipart/form-data`` using stdlib ``email.parser.BytesParser`` (Python 3.11+)."""
    header = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1", errors="replace")
    msg = email.parser.BytesParser(policy=email.policy.default).parsebytes(header + body)
    if not msg.is_multipart():
        raise ValueError("Request body is not valid multipart/form-data")

    fields: dict[str, str] = {}
    files: dict[str, tuple[str, bytes]] = {}
    for part in msg.iter_parts():
        disp = part.get_content_disposition()
        if disp != "form-data":
            continue
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        filename = part.get_filename()
        raw_payload = part.get_payload(decode=True)
        if raw_payload is None:
            text_payload = part.get_payload()
            raw_payload = text_payload.encode("utf-8") if isinstance(text_payload, str) else b""
        if filename is not None:
            files[str(name)] = (str(filename), raw_payload)
        else:
            charset = part.get_content_charset() or "utf-8"
            fields[str(name)] = raw_payload.decode(charset, errors="replace")
    return fields, files


def _save_upload(filename: str, data: bytes) -> Path:
    if not data:
        raise ValueError("Uploaded image data is empty")
    raw_path = Path(filename or "upload.png")
    ext = raw_path.suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTS:
        ext = ".png"
    slug = manifest_mod.slugify(raw_path.stem or "upload", max_len=36)
    ts = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    uploads = paths.uploads_dir(create=True)
    target = uploads / f"{ts}-{slug}{ext}"
    counter = 2
    while target.exists():
        target = uploads / f"{ts}-{slug}-{counter}{ext}"
        counter += 1
    target.write_bytes(data)
    return target


def _decode_base64_image(raw_b64: str) -> bytes:
    cleaned = raw_b64.strip()
    match = _DATA_URL_RE.match(cleaned)
    if match:
        cleaned = match.group(1)
    try:
        return base64.b64decode(cleaned, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Invalid base64 image payload: {exc}") from exc


def _content_type_for_path(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".glb":
        return "model/gltf-binary"
    if ext == ".png":
        return "image/png"
    if ext in (".jpg", ".jpeg"):
        return "image/jpeg"
    if ext == ".webp":
        return "image/webp"
    if ext == ".json":
        return "application/json; charset=utf-8"
    if ext == ".zip":
        return "application/zip"
    if ext in (".tres", ".tscn", ".hex", ".log"):
        return "text/plain; charset=utf-8"
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def _copy_atomic(src: Path, dst: Path) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)
    return dst.stat().st_size


class ThreeDizerHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[BaseHTTPRequestHandler],
        *,
        static_dir: Path | None = None,
        start_queue: bool = True,
    ) -> None:
        self.bind_host = server_address[0]
        self.broker = EventBroker()
        self.job_queue = JobQueue(self.broker)
        self.static_dir = (static_dir if static_dir is not None else paths.web_dist_dir()).resolve()
        self.colab_lock = threading.Lock()
        self.colab_active_cache = False
        super().__init__(server_address, handler_class)
        self.bind_port = int(self.server_address[1])
        if start_queue:
            self.job_queue.start()

    def get_colab_active(self) -> bool:
        with self.colab_lock:
            return self.colab_active_cache

    def set_colab_active(self, active: bool) -> None:
        with self.colab_lock:
            self.colab_active_cache = bool(active)

    def server_close(self) -> None:
        self.broker.close_all()
        self.job_queue.stop(timeout=5.0)
        super().server_close()


class ThreeDizerRequestHandler(BaseHTTPRequestHandler):
    server: ThreeDizerHTTPServer  # type: ignore[assignment]
    protocol_version = "HTTP/1.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Quiet noisy polling logs unless explicitly enabled via env.
        if os.environ.get("THREEDIZER_HTTP_LOG", "").strip() == "1":
            super().log_message(format, *args)

    def _add_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Accept")

    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._add_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_error_json(self, message: str, status: int) -> None:
        self._send_json({"error": message}, status=status)

    def _read_body(self) -> bytes:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return b""
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length < 0:
            raise ValueError("Negative Content-Length header")
        if length > MAX_UPLOAD_BYTES:
            raise ValueError(f"Request body too large (max {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB)")
        return self.rfile.read(length)

    def _read_json_body(self) -> dict[str, Any]:
        body = self._read_body()
        if not body:
            return {}
        try:
            parsed = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON body: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(HTTPStatus.NO_CONTENT)
        self._add_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_HEAD(self) -> None:  # noqa: N802
        self.do_GET()

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/api/system":
            self._handle_get_system()
            return
        if path == "/api/events":
            self._handle_sse_events()
            return
        if path == "/api/jobs":
            self._handle_list_jobs()
            return

        m_file = _JOB_FILE_RE.match(path)
        if m_file:
            run_id = unquote(m_file.group(1))
            artifact_name = unquote(m_file.group(2))
            download = qs.get("download", ["0"])[0] in ("1", "true", "yes")
            self._handle_get_job_file(run_id, artifact_name, download=download)
            return

        m_job = _JOB_ROUTE_RE.match(path)
        if m_job:
            run_id = unquote(m_job.group(1))
            self._handle_get_job(run_id)
            return

        if path.startswith("/api/"):
            self._send_error_json(f"Unknown API route: {path}", 404)
            return

        self._handle_static(path)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/colab":
            self._handle_post_colab()
            return
        if path == "/api/jobs":
            self._handle_create_job()
            return

        m_resume = _JOB_RESUME_RE.match(path)
        if m_resume:
            self._handle_resume_job(unquote(m_resume.group(1)))
            return

        m_pixel = _JOB_PIXEL_RE.match(path)
        if m_pixel:
            self._handle_pixel_job(unquote(m_pixel.group(1)))
            return

        m_export = _JOB_EXPORT_RE.match(path)
        if m_export:
            self._handle_export_to_godot(unquote(m_export.group(1)))
            return

        m_export_px = _JOB_EXPORT_PIXEL_RE.match(path)
        if m_export_px:
            self._handle_export_pixel_to_godot(unquote(m_export_px.group(1)))
            return

        self._send_error_json(f"Unknown API route: {path}", 404)

    def do_DELETE(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        m_job = _JOB_ROUTE_RE.match(path)
        if m_job:
            run_id = unquote(m_job.group(1))
            delete_files = qs.get("delete_files", ["0"])[0] in ("1", "true", "yes")
            self._handle_delete_job(run_id, delete_files=delete_files)
            return

        self._send_error_json(f"Unknown API route: {path}", 404)

    # --- Handlers ---

    def _handle_get_system(self) -> None:
        cfg = cfg_mod.resolve_config({})
        data_dir = paths.resolve_data_dir(create=False)
        hostname = socket.gethostname()
        modal_endpoint = os.environ.get("THREEDIZER_MODAL_ENDPOINT", "").strip() or cfg.modal.endpoint_url.strip()
        modal_ok = bool(paths.find_modal_cli() or os.environ.get("MODAL_TOKEN_ID", "").strip() or modal_endpoint)
        runpod_api_key = os.environ.get("RUNPOD_API_KEY", "").strip() or cfg.runpod.api_key.strip()
        runpod_endpoint_id = os.environ.get("RUNPOD_ENDPOINT_ID", "").strip() or cfg.runpod.endpoint_id.strip()
        runpod_ok = bool(runpod_api_key and runpod_endpoint_id)
        payload: dict[str, Any] = {
            "ok": True,
            "hostname": hostname,
            "lan_urls": _discover_lan_urls(self.server.bind_host, self.server.bind_port),
            "data_dir": str(data_dir),
            "blender_ok": paths.find_blender() is not None,
            "uv_ok": paths.find_uv() is not None,
            "colab_cli_ok": paths.find_colab_cli() is not None,
            "modal_ok": modal_ok,
            "runpod_ok": runpod_ok,
            "cuda_host": {
                "ssh": cfg.cuda_host.ssh,
                "vram_gb": cfg.cuda_host.vram_gb,
            },
            "colab": {
                "gpu": cfg.colab.gpu,
                "session_name": cfg.colab.session_name,
                "transport": cfg.colab.transport,
                "active": self.server.get_colab_active(),
            },
            "modal": {
                "app_name": cfg.modal.app_name,
                "gpu": cfg.modal.gpu,
                "configured": modal_ok,
            },
            "runpod": {
                "endpoint_id": runpod_endpoint_id,
                "configured": runpod_ok,
            },
            "presets": _load_preset_summaries(),
            "options": {
                "backends": list(cfg_mod.VALID_BACKENDS),
                "computes": list(cfg_mod.VALID_COMPUTES),
                "colab_gpus": list(cfg_mod.VALID_COLAB_GPUS),
                "modal_gpus": list(cfg_mod.VALID_MODAL_GPUS),
                "rigs": list(cfg_mod.VALID_RIGS),
                "riggers": list(cfg_mod.VALID_RIGGERS),
                "collisions": list(cfg_mod.VALID_COLLISIONS),
                "topologies": list(cfg_mod.VALID_TOPOLOGIES),
                "pixel_palettes": [
                    "dead-cells-32",
                    "endesga-32",
                    "sweetie-16",
                    "apollo-48",
                    "auto-24",
                    "auto-32",
                ],
                "pixel_views": list(cfg_mod.VALID_PIXEL_VIEWS),
            },
        }
        self._send_json(payload, status=200)

    def _handle_post_colab(self) -> None:
        try:
            body = self._read_json_body()
        except ValueError as exc:
            self._send_error_json(str(exc), 400)
            return

        action = str(body.get("action") or "").strip().lower()
        if action not in ("up", "down", "status"):
            self._send_error_json("Field 'action' must be one of: up, down, status", 400)
            return

        cfg = cfg_mod.resolve_config({})
        gpu = str(body.get("gpu") or cfg.colab.gpu).strip().upper()
        if gpu not in cfg_mod.VALID_COLAB_GPUS:
            self._send_error_json(f"Invalid 'gpu': {gpu}. Expected one of {cfg_mod.VALID_COLAB_GPUS}", 400)
            return

        colab_bin = paths.find_colab_cli()
        if not colab_bin:
            self._send_error_json(
                "'colab' CLI is not installed. Install with: uv tool install google-colab-cli",
                400,
            )
            return

        session_name = str(body.get("session_name") or cfg.colab.session_name)
        drive_mount = bool(body.get("drive_mount", True))
        try:
            if action == "up":
                res = colab_cli.session_up(session_name, gpu=gpu, drive_mount=drive_mount, colab_bin=colab_bin)
                active = bool(res.get("active", True))
            elif action == "down":
                res = colab_cli.session_down(session_name, colab_bin=colab_bin)
                active = False if res.get("stopped") else self.server.get_colab_active()
                res["active"] = active
            else:
                res = colab_cli.session_status(session_name, colab_bin=colab_bin)
                active = bool(res.get("active", False))
        except (subprocess.CalledProcessError, OSError, RuntimeError) as exc:
            err_msg = str(exc)
            if isinstance(exc, subprocess.CalledProcessError):
                err_msg = ((exc.stderr or "") + "\n" + (exc.stdout or "")).strip() or err_msg
            self._send_error_json(err_msg, 500)
            return

        self.server.set_colab_active(active)
        self.server.broker.publish(
            "colab_status",
            {
                "action": action,
                "session_name": session_name,
                "gpu": gpu,
                "active": active,
                "result": res,
            },
        )
        self._send_json(res, status=200)

    def _handle_list_jobs(self) -> None:
        self._send_json(self.server.job_queue.list_jobs(), status=200)

    def _handle_get_job(self, run_id: str) -> None:
        try:
            summary = self.server.job_queue.get_job_summary(run_id, include_detail=True)
        except FileNotFoundError:
            self._send_error_json(f"Job not found: {run_id}", 404)
            return
        except ValueError as exc:
            self._send_error_json(str(exc), 400)
            return
        self._send_json(summary, status=200)

    def _handle_create_job(self) -> None:
        ctype = (self.headers.get("Content-Type") or "").strip()
        ctype_lower = ctype.lower()

        try:
            raw_body = self._read_body()
            if ctype_lower.startswith("multipart/form-data"):
                fields, files = _parse_multipart(ctype, raw_body)
                file_entry = files.get("file") or files.get("image")
                if file_entry is None:
                    raise ValueError("Multipart upload requires a 'file' (or 'image') field")
                filename, image_bytes = file_entry
                asset_name = fields.get("asset_name") or None
                params_raw = fields.get("params") or ""
                if params_raw.strip():
                    parsed_params = json.loads(params_raw)
                    if not isinstance(parsed_params, dict):
                        raise ValueError("Multipart 'params' field must be a JSON object")
                    params = parsed_params
                else:
                    params = {}
            elif ctype_lower.startswith("application/json") or not ctype_lower:
                parsed = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                if not isinstance(parsed, dict):
                    raise ValueError("JSON body must be an object")
                image_b64 = parsed.get("image_base64")
                if not isinstance(image_b64, str) or not image_b64.strip():
                    raise ValueError("JSON body requires non-empty 'image_base64'")
                filename = str(parsed.get("filename") or "upload.png")
                image_bytes = _decode_base64_image(image_b64)
                asset_name = str(parsed["asset_name"]) if parsed.get("asset_name") else None
                raw_params = parsed.get("params")
                if raw_params is None:
                    params = {}
                elif isinstance(raw_params, dict):
                    params = raw_params
                else:
                    raise ValueError("'params' must be a JSON object")
            else:
                raise ValueError(f"Unsupported Content-Type: {ctype}")

            input_path = _save_upload(filename, image_bytes)
            summary = self.server.job_queue.enqueue_new_job(
                input_path=input_path,
                asset_name=asset_name,
                params=params,
            )
        except (ValueError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            self._send_error_json(str(exc), 400)
            return
        except FileNotFoundError as exc:
            self._send_error_json(str(exc), 404)
            return
        except Exception as exc:
            self._send_error_json(str(exc), 500)
            return

        self._send_json(summary, status=201)

    def _handle_resume_job(self, run_id: str) -> None:
        try:
            body = self._read_json_body()
            from_stage = str(body.get("from_stage") or "").strip()
            if not from_stage:
                raise ValueError("Field 'from_stage' is required")
            asset_name = str(body["asset_name"]) if body.get("asset_name") else None
            params = body.get("params")
            if params is not None and not isinstance(params, dict):
                raise ValueError("'params' must be a JSON object")
            landmarks = body.get("landmarks")
            summary = self.server.job_queue.enqueue_resume_job(
                run_id,
                from_stage=from_stage,
                asset_name=asset_name,
                params=params,
                landmarks=landmarks,
            )
        except FileNotFoundError:
            self._send_error_json(f"Job not found: {run_id}", 404)
            return
        except ValueError as exc:
            self._send_error_json(str(exc), 400)
            return
        except Exception as exc:
            self._send_error_json(str(exc), 500)
            return

        self._send_json(summary, status=202)

    def _handle_pixel_job(self, run_id: str) -> None:
        try:
            body = self._read_json_body()
            summary = self.server.job_queue.enqueue_pixel_job(run_id, body)
        except FileNotFoundError as exc:
            self._send_error_json(str(exc), 404)
            return
        except ValueError as exc:
            self._send_error_json(str(exc), 400)
            return
        except Exception as exc:
            self._send_error_json(str(exc), 500)
            return

        self._send_json(summary, status=202)

    def _handle_export_pixel_to_godot(self, run_id: str) -> None:
        try:
            body = self._read_json_body()
            dest_raw = body.get("dest_dir")
            if not isinstance(dest_raw, str) or not dest_raw.strip():
                raise ValueError("Field 'dest_dir' is required")
            dest_dir = Path(os.path.expandvars(dest_raw.strip())).expanduser()

            run_dir = manifest_mod.find_run(run_id)
            run_manifest = manifest_mod.RunManifest.load(run_dir)
            pixel_dir = run_dir / "06_pixel"
            if not pixel_dir.is_dir():
                raise FileNotFoundError("No pixel spritesheet outputs exist for this run yet")

            copied: list[str] = []
            dest_dir.mkdir(parents=True, exist_ok=True)
            allowed_exts = {".png", ".tres", ".tscn", ".json"}
            for artifact_name in (
                "pixel_diffuse.png",
                "pixel_normal.png",
                "pixel_specular.png",
                "pixel_frames.tres",
                "pixel_sprite.tscn",
                "pixel_aseprite.json",
            ):
                src = resolve_artifact_path(run_dir, run_manifest.data, artifact_name)
                if src is not None and src.suffix.lower() in allowed_exts:
                    dst = dest_dir / src.name
                    _copy_atomic(src, dst)
                    copied.append(str(dst))
            if not copied:
                raise FileNotFoundError("No exportable pixel files found in 06_pixel/")
        except FileNotFoundError as exc:
            self._send_error_json(str(exc), 404)
            return
        except ValueError as exc:
            self._send_error_json(str(exc), 400)
            return
        except OSError as exc:
            self._send_error_json(f"Failed to export pixel bundle: {exc}", 500)
            return

        self._send_json({"ok": True, "dest_dir": str(dest_dir), "files": copied}, status=200)

    def _handle_export_to_godot(self, run_id: str) -> None:
        try:
            body = self._read_json_body()
            dest_raw = body.get("dest_path")
            if not isinstance(dest_raw, str) or not dest_raw.strip():
                raise ValueError("Field 'dest_path' is required")
            dest_path = Path(os.path.expandvars(dest_raw.strip())).expanduser()
            if dest_path.suffix.lower() != ".glb":
                raise ValueError("Destination path must end with '.glb'")

            run_dir = manifest_mod.find_run(run_id)
            run_manifest = manifest_mod.RunManifest.load(run_dir)

            src_path: Path | None = None
            for candidate in ("final.glb", "rigged.glb", "low.glb"):
                resolved = resolve_artifact_path(run_dir, run_manifest.data, candidate)
                if resolved is not None:
                    src_path = resolved
                    break
            if src_path is None:
                raise FileNotFoundError("No packaged or generated GLB artifact is available to export yet")

            size = _copy_atomic(src_path, dest_path)
        except FileNotFoundError as exc:
            self._send_error_json(str(exc), 404)
            return
        except ValueError as exc:
            self._send_error_json(str(exc), 400)
            return
        except OSError as exc:
            self._send_error_json(f"Failed to export GLB: {exc}", 500)
            return

        self._send_json({"ok": True, "dest_path": str(dest_path), "bytes": size}, status=200)

    def _handle_delete_job(self, run_id: str, *, delete_files: bool) -> None:
        try:
            res = self.server.job_queue.delete_job(run_id, delete_files=delete_files)
        except FileNotFoundError:
            self._send_error_json(f"Job not found: {run_id}", 404)
            return
        except ValueError as exc:
            self._send_error_json(str(exc), 400)
            return
        self._send_json(res, status=200)

    def _handle_get_job_file(self, run_id: str, artifact_name: str, *, download: bool) -> None:
        try:
            run_dir = manifest_mod.find_run(run_id)
            run_manifest = manifest_mod.RunManifest.load(run_dir)
        except FileNotFoundError:
            self._send_error_json(f"Job not found: {run_id}", 404)
            return
        except ValueError as exc:
            self._send_error_json(str(exc), 400)
            return

        fpath = resolve_artifact_path(run_dir, run_manifest.data, artifact_name)
        if fpath is None or not fpath.is_file():
            self._send_error_json(f"Artifact not found: {artifact_name}", 404)
            return

        try:
            st = fpath.stat()
        except OSError:
            self._send_error_json(f"Unable to read artifact: {artifact_name}", 500)
            return

        ctype = _content_type_for_path(fpath)
        self.send_response(200)
        self._add_cors_headers()
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(st.st_size))
        self.send_header("Cache-Control", "no-cache")
        if download:
            asset = manifest_mod.slugify(str(run_manifest.data.get("asset_name") or run_manifest.run_id))
            ext = fpath.suffix if fpath.suffix else ".bin"
            dl_name = f"{asset}{ext}" if artifact_name == "final.glb" else artifact_name
            self.send_header("Content-Disposition", f'attachment; filename="{dl_name}"')
        self.end_headers()

        if self.command == "HEAD":
            return
        try:
            with fpath.open("rb") as fh:
                shutil.copyfileobj(fh, self.wfile, length=64 * 1024)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _handle_sse_events(self) -> None:
        sub_q = self.server.broker.subscribe()
        try:
            self.send_response(200)
            self._add_cors_headers()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

            if self.command == "HEAD":
                return

            self.wfile.write(format_sse("connected", {"ok": True}))
            self.wfile.flush()

            while True:
                try:
                    item = sub_q.get(timeout=15.0)
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    continue

                if item is None:
                    break
                event_name, event_data = item
                self.wfile.write(format_sse(event_name, event_data))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            self.server.broker.unsubscribe(sub_q)

    def _handle_static(self, req_path: str) -> None:
        static_root = self.server.static_dir
        rel = unquote(req_path).lstrip("/")
        if ".." in Path(rel).parts:
            self._send_error_json("Forbidden", 403)
            return

        if not static_root.is_dir():
            body = (
                "<!doctype html><html><head><meta charset='utf-8'><title>3dizer server</title></head>"
                "<body><h1>3dizer backend is running</h1>"
                "<p>Frontend build not found at <code>web/dist/</code>. API is live at <code>/api/system</code>.</p>"
                "</body></html>"
            ).encode("utf-8")
            self.send_response(200)
            self._add_cors_headers()
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
            return

        candidate = (static_root / (rel or "index.html")).resolve()
        try:
            candidate.relative_to(static_root)
        except ValueError:
            self._send_error_json("Forbidden", 403)
            return

        if candidate.is_file():
            target = candidate
        elif not Path(rel).suffix:
            index_file = static_root / "index.html"
            if not index_file.is_file():
                self._send_error_json("Not found", 404)
                return
            target = index_file
        else:
            self._send_error_json("Not found", 404)
            return

        try:
            st = target.stat()
        except OSError:
            self._send_error_json("Not found", 404)
            return

        self.send_response(200)
        self._add_cors_headers()
        self.send_header("Content-Type", _content_type_for_path(target))
        self.send_header("Content-Length", str(st.st_size))
        self.end_headers()
        if self.command == "HEAD":
            return
        try:
            with target.open("rb") as fh:
                shutil.copyfileobj(fh, self.wfile, length=64 * 1024)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass


def create_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    *,
    static_dir: Path | None = None,
    start_queue: bool = True,
) -> ThreeDizerHTTPServer:
    """Create a configured ``ThreeDizerHTTPServer`` instance without entering ``serve_forever``."""
    return ThreeDizerHTTPServer(
        (host, int(port)),
        ThreeDizerRequestHandler,
        static_dir=static_dir,
        start_queue=start_queue,
    )


def run_server(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> int:
    """Start the 3dizer HTTP/SSE server and block until SIGINT/SIGTERM."""
    paths.resolve_data_dir(create=True)
    server = create_server(host=host, port=port)
    urls = _discover_lan_urls(host, server.bind_port)
    print(f"[3dize serve] listening on http://{host}:{server.bind_port}")
    for u in urls:
        print(f"[3dize serve] LAN URL: {u}")
    print(f"[3dize serve] data dir: {paths.resolve_data_dir(create=False)}")
    sys.stdout.flush()

    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("\n[3dize serve] shutting down...")
    finally:
        server.server_close()
    return 0
