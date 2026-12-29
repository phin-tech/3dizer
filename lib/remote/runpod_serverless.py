"""RunPod Serverless v2 HTTP transport (pure stdlib ``urllib.request``).

Submits jobs to ``POST https://api.runpod.ai/v2/{endpoint_id}/run`` and polls
``GET https://api.runpod.ai/v2/{endpoint_id}/status/{job_id}`` until
``COMPLETED`` (extracting ``output["glb_b64"]``) or a failure status.
"""

from __future__ import annotations

import base64
import binascii
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable


OpenerFn = Callable[..., Any]
SleepFn = Callable[[float], None]
ProgressFn = Callable[[str], None]

DEFAULT_API_BASE = "https://api.runpod.ai/v2"
DEFAULT_TIMEOUT_S = 600
DEFAULT_POLL_INTERVAL_S = 2.0
TERMINAL_FAILURE_STATUSES = frozenset({"FAILED", "CANCELLED", "TIMED_OUT"})


def _encode_inputs(input_files: dict[str, str | Path]) -> dict[str, str]:
    encoded: dict[str, str] = {}
    for key, file_path in input_files.items():
        path = Path(file_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Input file for RunPod stage '{key}' not found: {path}")
        encoded[key] = base64.b64encode(path.read_bytes()).decode("ascii")
    return encoded


def _write_atomic_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, dest)


def _http_json(
    method: str,
    url: str,
    *,
    api_key: str,
    body_obj: dict[str, Any] | None = None,
    timeout_s: int = 60,
    opener: OpenerFn = urllib.request.urlopen,
) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
    }
    data: bytes | None = None
    if body_obj is not None:
        data = json.dumps(body_obj).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with opener(req, timeout=timeout_s) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace").strip()
        except Exception:
            pass
        raise RuntimeError(
            f"RunPod API {method} {url} returned HTTP {exc.code}: {detail or exc.reason}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to reach RunPod API {url}: {exc.reason}") from exc

    try:
        text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
        parsed = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Invalid JSON from RunPod API {url}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError(f"Unexpected RunPod response payload type: {type(parsed).__name__}")
    return parsed


def _extract_glb_and_write(output: Any, out_path: Path) -> Path:
    if not isinstance(output, dict):
        raise RuntimeError(
            f"RunPod job completed with unexpected output type: {type(output).__name__}"
        )
    if output.get("ok") is False:
        raise RuntimeError(f"RunPod worker reported error: {output.get('error') or 'unknown error'}")
    glb_b64 = output.get("glb_b64")
    if not isinstance(glb_b64, str) or not glb_b64.strip():
        raise RuntimeError("RunPod job output missing non-empty 'glb_b64' field.")
    try:
        glb_bytes = base64.b64decode(glb_b64, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise RuntimeError(f"RunPod job returned invalid base64 GLB data: {exc}") from exc
    if not glb_bytes:
        raise RuntimeError("RunPod job returned empty GLB bytes.")
    _write_atomic_bytes(out_path, glb_bytes)
    return out_path


def run_remote_stage(
    stage_kind: str,
    input_files: dict[str, str | Path],
    args_dict: dict[str, Any],
    out_dir: str | Path,
    *,
    endpoint_id: str = "",
    api_key: str = "",
    output_filename: str | None = None,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
    api_base: str = DEFAULT_API_BASE,
    on_progress: ProgressFn | None = None,
    opener: OpenerFn = urllib.request.urlopen,
    sleep_fn: SleepFn = time.sleep,
) -> Path:
    """Submit a stage job to RunPod Serverless v2 and wait for the resulting GLB."""
    if stage_kind not in ("gen", "rig"):
        raise ValueError(f"Unsupported RunPod stage_kind: {stage_kind}")

    resolved_endpoint_id = (endpoint_id or os.environ.get("RUNPOD_ENDPOINT_ID", "")).strip()
    resolved_api_key = (api_key or os.environ.get("RUNPOD_API_KEY", "")).strip()
    if not resolved_endpoint_id or not resolved_api_key:
        raise RuntimeError(
            "RunPod Serverless is not configured. Set RUNPOD_API_KEY and RUNPOD_ENDPOINT_ID "
            "(or [runpod].api_key and [runpod].endpoint_id in ~/.config/3dizer/config.toml)."
        )

    local_out_dir = Path(out_dir)
    local_out_dir.mkdir(parents=True, exist_ok=True)
    out_name = output_filename or ("high.glb" if stage_kind == "gen" else "rigged.glb")
    out_path = local_out_dir / out_name

    base = api_base.rstrip("/")
    run_url = f"{base}/{resolved_endpoint_id}/run"
    payload = {
        "input": {
            "stage_kind": stage_kind,
            "inputs_b64": _encode_inputs(input_files),
            "args": dict(args_dict),
            "output_filename": out_name,
        }
    }

    submit_resp = _http_json(
        "POST",
        run_url,
        api_key=resolved_api_key,
        body_obj=payload,
        timeout_s=min(60, max(10, int(timeout_s))),
        opener=opener,
    )
    status = str(submit_resp.get("status") or "").upper()
    job_id = str(submit_resp.get("id") or "")

    if status == "COMPLETED":
        return _extract_glb_and_write(submit_resp.get("output"), out_path)
    if status in TERMINAL_FAILURE_STATUSES:
        err = submit_resp.get("error") or submit_resp.get("output") or status
        raise RuntimeError(f"RunPod job {job_id or '<unknown>'} ended with status {status}: {err}")
    if not job_id:
        raise RuntimeError(f"RunPod /run response missing 'id': {submit_resp}")

    if on_progress is not None:
        on_progress(f"[runpod] submitted job {job_id} (status={status or 'IN_QUEUE'})")

    status_url = f"{base}/{resolved_endpoint_id}/status/{job_id}"
    deadline = time.monotonic() + float(timeout_s)
    last_status = status

    while True:
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Timed out waiting for RunPod job {job_id} after {timeout_s}s (last status={last_status})"
            )
        sleep_fn(poll_interval_s)
        poll_resp = _http_json(
            "GET",
            status_url,
            api_key=resolved_api_key,
            timeout_s=60,
            opener=opener,
        )
        cur_status = str(poll_resp.get("status") or "").upper()
        if cur_status and cur_status != last_status and on_progress is not None:
            on_progress(f"[runpod] job {job_id}: {cur_status}")
        last_status = cur_status

        if cur_status == "COMPLETED":
            return _extract_glb_and_write(poll_resp.get("output"), out_path)
        if cur_status in TERMINAL_FAILURE_STATUSES:
            err = poll_resp.get("error") or poll_resp.get("output") or cur_status
            raise RuntimeError(f"RunPod job {job_id} ended with status {cur_status}: {err}")
