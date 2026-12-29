"""Google Drive folder-queue transport pairing with ``notebooks/3dizer_colab.ipynb``.

Writes jobs atomically to ``<drive_dir>/3dizer/queue/<job_id>/{<inputs>, job.json}``,
polls ``<drive_dir>/3dizer/done/<job_id>/status.json``, and copies results back to
the local output directory.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


ProgressFn = Callable[[str], None]


def resolve_drive_dir(explicit: str | Path | None = None, config_drive_dir: str = "") -> Path:
    """Resolve the local Google Drive mount directory."""
    if explicit:
        p = Path(explicit).expanduser().resolve()
    elif os.environ.get("THREEDIZER_DRIVE_DIR", "").strip():
        p = Path(os.environ["THREEDIZER_DRIVE_DIR"].strip()).expanduser().resolve()
    elif config_drive_dir.strip():
        p = Path(config_drive_dir.strip()).expanduser().resolve()
    else:
        raise RuntimeError(
            "Google Drive directory not configured. Set $THREEDIZER_DRIVE_DIR or "
            "[colab].local_drive_dir in config.toml."
        )
    if not p.is_dir():
        raise FileNotFoundError(f"Configured Google Drive directory does not exist: {p}")
    return p


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
        fh.write("\n")
    os.replace(tmp, path)


def submit_and_wait(
    stage_kind: str,
    input_files: dict[str, str | Path],
    args_dict: dict[str, Any],
    out_dir: str | Path,
    *,
    drive_dir: str | Path | None = None,
    config_drive_dir: str = "",
    job_id: str | None = None,
    output_filename: str | None = None,
    timeout_s: float = 900.0,
    poll_interval_s: float = 2.0,
    on_progress: ProgressFn | None = None,
) -> Path:
    """Submit a job to the Drive queue and block until the Colab notebook finishes it."""
    root = resolve_drive_dir(drive_dir, config_drive_dir)
    jid = job_id or f"{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
    out_name = output_filename or ("high.glb" if stage_kind == "gen" else "rigged.glb")

    queue_job_dir = root / "3dizer" / "queue" / jid
    done_job_dir = root / "3dizer" / "done" / jid
    queue_job_dir.mkdir(parents=True, exist_ok=True)

    copied_inputs: dict[str, str] = {}
    for key, src in input_files.items():
        src_path = Path(src)
        dst_path = queue_job_dir / src_path.name
        shutil.copy2(src_path, dst_path)
        copied_inputs[key] = src_path.name

    job_payload = {
        "job_id": jid,
        "stage_kind": stage_kind,
        "inputs": copied_inputs,
        "args": args_dict,
        "output_filename": out_name,
        "submitted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    _atomic_write_json(queue_job_dir / "job.json", job_payload)

    if on_progress:
        on_progress(f"[colab-drive] queued job {jid} -> {queue_job_dir}")

    status_path = done_job_dir / "status.json"
    deadline = time.monotonic() + timeout_s
    last_state: str | None = None

    while True:
        if status_path.is_file():
            try:
                with status_path.open("r", encoding="utf-8") as fh:
                    status_data = json.load(fh)
            except (OSError, json.JSONDecodeError):
                status_data = {}

            state = str(status_data.get("status", "")).lower()
            if state and state != last_state and on_progress:
                msg = status_data.get("message", "")
                on_progress(f"[colab-drive] job {jid}: {state}" + (f" ({msg})" if msg else ""))
                last_state = state

            if state in ("done", "completed", "ok", "success"):
                local_out_dir = Path(out_dir)
                local_out_dir.mkdir(parents=True, exist_ok=True)
                result_name = str(status_data.get("output_filename") or out_name)
                remote_result = done_job_dir / result_name
                if not remote_result.is_file():
                    raise FileNotFoundError(
                        f"Colab Drive job {jid} reported '{state}' but output is missing: {remote_result}"
                    )
                local_result = local_out_dir / out_name
                shutil.copy2(remote_result, local_result)
                # Copy any auxiliary artifacts listed in status.json
                for extra in status_data.get("artifacts", []) or []:
                    extra_path = done_job_dir / str(extra)
                    if extra_path.is_file() and extra_path.name != result_name:
                        shutil.copy2(extra_path, local_out_dir / extra_path.name)
                if on_progress:
                    on_progress(f"[colab-drive] job {jid} downloaded -> {local_result}")
                return local_result

            if state in ("failed", "error"):
                err = status_data.get("error") or status_data.get("message") or "unknown remote error"
                raise RuntimeError(f"Colab Drive job {jid} failed: {err}")

        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Timed out after {timeout_s:.0f}s waiting for Colab Drive job {jid} ({status_path})"
            )
        time.sleep(poll_interval_s)
