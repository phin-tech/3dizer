"""Modal serverless cloud GPU transport (zero core pip dependency on client).

Supports two execution modes:
- Mode A (HTTPS Endpoint): If ``endpoint_url`` or ``$THREEDIZER_MODAL_ENDPOINT`` is
  configured, sends a JSON POST via Python stdlib ``urllib.request`` (with optional
  ``Authorization: Bearer <token>``) and writes the decoded ``glb_b64`` atomically.
- Mode B (Modal SDK via CLI/uvx): Invokes ``modal.Function.from_name(app_name,
  f"run_stage_{gpu.lower()}").remote(payload)`` via the ``modal`` tool's Python
  or ``uvx --from modal python`` (payload passed on stdin to avoid argv limits).
"""

from __future__ import annotations

import base64
import binascii
import json
import os
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from lib import paths


RunnerFn = Callable[..., subprocess.CompletedProcess[str]]
OpenerFn = Callable[..., Any]

VALID_MODAL_GPUS = ("L4", "L40S", "A100", "H100")
DEFAULT_APP_NAME = "3dizer-worker"
DEFAULT_GPU = "L40S"
DEFAULT_TIMEOUT_S = 900
_SDK_RESULT_MARKER = "__3DIZER_MODAL_RESULT__="


def _normalize_gpu(gpu: str) -> str:
    norm = (gpu or DEFAULT_GPU).strip().upper()
    if norm not in VALID_MODAL_GPUS:
        raise ValueError(
            f"Unsupported Modal GPU '{gpu}'. Expected one of: {', '.join(VALID_MODAL_GPUS)}"
        )
    return norm


def _encode_inputs(input_files: dict[str, str | Path]) -> dict[str, str]:
    encoded: dict[str, str] = {}
    for key, file_path in input_files.items():
        path = Path(file_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Input file for Modal stage '{key}' not found: {path}")
        encoded[key] = base64.b64encode(path.read_bytes()).decode("ascii")
    return encoded


def _write_atomic_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, dest)


def _decode_glb_response(resp_data: dict[str, Any], out_path: Path) -> Path:
    if not isinstance(resp_data, dict):
        raise RuntimeError(f"Modal worker returned unexpected payload type: {type(resp_data).__name__}")
    if resp_data.get("ok") is False:
        err = resp_data.get("error") or "unknown Modal worker error"
        raise RuntimeError(f"Modal worker failed: {err}")
    glb_b64 = resp_data.get("glb_b64")
    if not isinstance(glb_b64, str) or not glb_b64.strip():
        raise RuntimeError("Modal worker response missing non-empty 'glb_b64' field.")
    try:
        glb_bytes = base64.b64decode(glb_b64, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise RuntimeError(f"Modal worker returned invalid base64 GLB data: {exc}") from exc
    if not glb_bytes:
        raise RuntimeError("Modal worker returned empty GLB payload.")
    _write_atomic_bytes(out_path, glb_bytes)
    return out_path


def _find_modal_python_cmd(
    *,
    modal_bin: str | None = None,
    uv_bin: str | None = None,
) -> list[str] | None:
    resolved_modal = modal_bin if modal_bin is not None else paths.find_modal_cli()
    if resolved_modal:
        mpath = Path(resolved_modal)
        # Prefer Python inside the same venv as the modal CLI entrypoint.
        for candidate in (mpath.parent / "python3", mpath.parent / "python"):
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return [str(candidate)]
        resolved_mpath = mpath.resolve()
        for candidate in (resolved_mpath.parent / "python3", resolved_mpath.parent / "python"):
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return [str(candidate)]
        # Parse shebang if modal script lives in a separate wrapper dir.
        try:
            first_line = mpath.read_text(encoding="utf-8", errors="ignore").splitlines()[0]
            if first_line.startswith("#!"):
                interp = first_line[2:].strip().split()
                if interp and Path(interp[0]).is_file() and os.access(interp[0], os.X_OK):
                    return interp
        except (OSError, IndexError):
            pass

    uvx = shutil.which("uvx")
    if uvx:
        return [uvx, "--from", "modal", "python"]

    resolved_uv = uv_bin if uv_bin is not None else paths.find_uv()
    if resolved_uv:
        return [resolved_uv, "run", "--with", "modal", "python"]

    return None


def _build_sdk_snippet(app_name: str, fn_name: str) -> str:
    return (
        "import json, sys\n"
        "import modal\n"
        "payload = json.loads(sys.stdin.read())\n"
        f"fn = modal.Function.from_name({app_name!r}, {fn_name!r})\n"
        "result = fn.remote(payload)\n"
        f"sys.stdout.write({(_SDK_RESULT_MARKER)!r} + json.dumps(result) + '\\n')\n"
    )


def _extract_marked_json(stdout: str) -> dict[str, Any]:
    for line in reversed(stdout.splitlines()):
        if line.startswith(_SDK_RESULT_MARKER):
            raw = line[len(_SDK_RESULT_MARKER) :].strip()
            return json.loads(raw)
    stripped = stdout.strip()
    if stripped:
        return json.loads(stripped)
    raise RuntimeError("Modal SDK runner produced empty stdout.")


def _run_via_endpoint(
    payload: dict[str, Any],
    endpoint_url: str,
    *,
    auth_token: str = "",
    timeout_s: int = DEFAULT_TIMEOUT_S,
    opener: OpenerFn = urllib.request.urlopen,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"

    req = urllib.request.Request(endpoint_url, data=body, headers=headers, method="POST")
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
            f"Modal HTTPS endpoint returned HTTP {exc.code}: {detail or exc.reason}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to reach Modal HTTPS endpoint '{endpoint_url}': {exc.reason}") from exc

    try:
        text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
        return json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Invalid JSON response from Modal HTTPS endpoint: {exc}") from exc


def _run_via_sdk(
    payload: dict[str, Any],
    *,
    app_name: str,
    gpu: str,
    modal_bin: str | None = None,
    uv_bin: str | None = None,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    runner: RunnerFn = subprocess.run,
) -> dict[str, Any]:
    py_cmd = _find_modal_python_cmd(modal_bin=modal_bin, uv_bin=uv_bin)
    if not py_cmd:
        raise RuntimeError(
            "Modal is not configured. Either:\n"
            "  1. Set [modal].endpoint_url in ~/.config/3dizer/config.toml "
            "(or $THREEDIZER_MODAL_ENDPOINT), OR\n"
            "  2. Install Modal CLI (`uv tool install modal && modal setup`) and deploy "
            "with `3dize modal deploy`."
        )

    fn_name = f"run_stage_{gpu.lower()}"
    snippet = _build_sdk_snippet(app_name, fn_name)
    cmd = [*py_cmd, "-c", snippet]
    proc = runner(
        cmd,
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        detail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()
        raise RuntimeError(
            f"Modal SDK invocation failed for {app_name}.{fn_name} (exit {proc.returncode}): "
            f"{detail or 'no output'}. Ensure you ran `modal setup` and `3dize modal deploy`."
        )
    try:
        return _extract_marked_json(proc.stdout or "")
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Modal SDK returned invalid JSON: {exc}") from exc


def run_remote_stage(
    stage_kind: str,
    input_files: dict[str, str | Path],
    args_dict: dict[str, Any],
    out_dir: str | Path,
    *,
    gpu: str = DEFAULT_GPU,
    app_name: str = DEFAULT_APP_NAME,
    endpoint_url: str = "",
    auth_token: str = "",
    output_filename: str | None = None,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    modal_bin: str | None = None,
    uv_bin: str | None = None,
    opener: OpenerFn = urllib.request.urlopen,
    runner: RunnerFn = subprocess.run,
) -> Path:
    """Execute a single remote stage (``gen`` or ``rig``) on Modal serverless GPUs."""
    if stage_kind not in ("gen", "rig"):
        raise ValueError(f"Unsupported Modal stage_kind: {stage_kind}")
    norm_gpu = _normalize_gpu(gpu)

    local_out_dir = Path(out_dir)
    local_out_dir.mkdir(parents=True, exist_ok=True)
    out_name = output_filename or ("high.glb" if stage_kind == "gen" else "rigged.glb")
    out_path = local_out_dir / out_name

    payload: dict[str, Any] = {
        "stage_kind": stage_kind,
        "gpu": norm_gpu,
        "inputs_b64": _encode_inputs(input_files),
        "args": dict(args_dict),
        "output_filename": out_name,
    }

    resolved_endpoint = (endpoint_url or os.environ.get("THREEDIZER_MODAL_ENDPOINT", "")).strip()
    resolved_token = (auth_token or os.environ.get("THREEDIZER_MODAL_AUTH_TOKEN", "")).strip()

    if resolved_endpoint:
        resp_data = _run_via_endpoint(
            payload,
            resolved_endpoint,
            auth_token=resolved_token,
            timeout_s=timeout_s,
            opener=opener,
        )
    else:
        resp_data = _run_via_sdk(
            payload,
            app_name=app_name or DEFAULT_APP_NAME,
            gpu=norm_gpu,
            modal_bin=modal_bin,
            uv_bin=uv_bin,
            timeout_s=timeout_s,
            runner=runner,
        )

    return _decode_glb_response(resp_data, out_path)


def deploy_worker(
    gpu: str = DEFAULT_GPU,
    *,
    app_name: str = DEFAULT_APP_NAME,
    worker_script: Path | None = None,
    modal_bin: str | None = None,
    uv_bin: str | None = None,
    runner: RunnerFn = subprocess.run,
) -> dict[str, Any]:
    """Deploy ``scripts/modal_worker.py`` to Modal using ``modal`` CLI or ``uvx``."""
    norm_gpu = _normalize_gpu(gpu)
    script = worker_script or (paths.scripts_dir() / "modal_worker.py")
    if not script.is_file():
        raise FileNotFoundError(f"Modal worker script not found: {script}")

    resolved_modal = modal_bin if modal_bin is not None else paths.find_modal_cli()
    if resolved_modal:
        cmd = [resolved_modal, "deploy", str(script)]
    else:
        uvx = shutil.which("uvx")
        resolved_uv = uv_bin if uv_bin is not None else paths.find_uv()
        if uvx:
            cmd = [uvx, "--from", "modal", "modal", "deploy", str(script)]
        elif resolved_uv:
            cmd = [resolved_uv, "tool", "run", "--from", "modal", "modal", "deploy", str(script)]
        else:
            raise RuntimeError(
                "Neither 'modal' CLI nor 'uv'/'uvx' was found. "
                "Install Modal CLI with: uv tool install modal && modal setup"
            )

    proc = runner(cmd, check=False, capture_output=True, text=True)
    combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    if proc.returncode != 0:
        raise RuntimeError(
            f"Modal deploy failed (exit {proc.returncode}): {combined or 'no output'}"
        )
    return {
        "ok": True,
        "app_name": app_name,
        "default_gpu": norm_gpu,
        "script": str(script),
        "command": cmd,
        "output": combined,
    }


def worker_status(
    *,
    app_name: str = DEFAULT_APP_NAME,
    gpu: str = DEFAULT_GPU,
    endpoint_url: str = "",
    modal_bin: str | None = None,
) -> dict[str, Any]:
    """Return local readiness metadata for Modal execution."""
    resolved_modal = modal_bin if modal_bin is not None else paths.find_modal_cli()
    token_id_present = bool(os.environ.get("MODAL_TOKEN_ID", "").strip())
    resolved_endpoint = (endpoint_url or os.environ.get("THREEDIZER_MODAL_ENDPOINT", "")).strip()
    configured = bool(resolved_modal or token_id_present or resolved_endpoint)
    return {
        "ok": configured,
        "configured": configured,
        "app_name": app_name,
        "gpu": gpu,
        "modal_cli": resolved_modal,
        "token_env_present": token_id_present,
        "endpoint_url": resolved_endpoint or None,
        "mode": "https_endpoint" if resolved_endpoint else ("modal_sdk" if configured else "unconfigured"),
    }
