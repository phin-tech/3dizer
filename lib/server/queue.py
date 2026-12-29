"""Single-worker sequential GPU job queue, live log streaming, and manifest serialization."""

from __future__ import annotations

import json
import os
import queue
import shutil
import signal
import subprocess
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lib import config as cfg_mod
from lib import manifest as manifest_mod
from lib import paths
from lib import runner as runner_mod
from lib.server.events import EventBroker


CONFIG_OVERRIDE_KEYS: tuple[str, ...] = (
    "preset",
    "backend",
    "painter",
    "compute",
    "rig_compute",
    "colab_gpu",
    "modal_gpu",
    "faces",
    "tex_size",
    "topology",
    "normal_format",
    "cage_extrusion",
    "symmetry",
    "height",
    "seed",
    "low_vram",
    "rig",
    "rigger",
    "fingers",
    "test_anim",
    "landmarks",
    "collision",
    "no_preview",
    "force_rembg",
)

# Whitelist of servable artifact names -> relative path inside run_dir.
ARTIFACT_RELPATHS: dict[str, str] = {
    "rgba": "01_prep/rgba.png",
    "mask": "01_prep/mask.png",
    "high.glb": "02_highpoly/high.glb",
    "low.glb": "03_game_mesh/low.glb",
    "rigged.glb": "04_rig/rigged.glb",
    "final.glb": "05_package/final.glb",
    "preview.png": "05_package/preview.png",
    "basecolor.png": "03_game_mesh/textures/basecolor.png",
    "normal.png": "03_game_mesh/textures/normal.png",
    "orm.png": "03_game_mesh/textures/orm.png",
    "landmarks.json": "04_rig/landmarks.json",
    "report.json": "05_package/report.json",
    "pixel_meta.json": "06_pixel/pixel_meta.json",
    "palette.hex": "06_pixel/palette.hex",
    "job.log": "job.log",
}

PIXEL_ARTIFACT_SUFFIXES: dict[str, str] = {
    "pixel_diffuse.png": "_diffuse.png",
    "pixel_normal.png": "_normal.png",
    "pixel_specular.png": "_specular.png",
    "pixel_frames.tres": "_frames.tres",
    "pixel_sprite.tscn": "_sprite.tscn",
    "pixel_aseprite.json": "_aseprite.json",
    "pixel_bundle.zip": "_pixel_bundle.zip",
}

ALLOWED_ARTIFACTS: frozenset[str] = (
    frozenset(ARTIFACT_RELPATHS.keys())
    | frozenset(PIXEL_ARTIFACT_SUFFIXES.keys())
    | {"input"}
)

# Mapping from JobSummary.urls key -> artifact_name in /api/jobs/<run_id>/files/<artifact_name>
SUMMARY_URL_ARTIFACTS: dict[str, str] = {
    "input": "input",
    "rgba": "rgba",
    "high_glb": "high.glb",
    "low_glb": "low.glb",
    "rigged_glb": "rigged.glb",
    "final_glb": "final.glb",
    "preview": "preview.png",
    "basecolor": "basecolor.png",
    "normal": "normal.png",
    "orm": "orm.png",
    "landmarks": "landmarks.json",
    "report": "report.json",
    "pixel_diffuse": "pixel_diffuse.png",
    "pixel_normal": "pixel_normal.png",
    "pixel_specular": "pixel_specular.png",
    "pixel_tres": "pixel_frames.tres",
    "pixel_tscn": "pixel_sprite.tscn",
    "pixel_aseprite": "pixel_aseprite.json",
    "pixel_meta": "pixel_meta.json",
}


def resolve_artifact_path(run_dir: Path, manifest_data: dict[str, Any], artifact_name: str) -> Path | None:
    """Safely resolve a whitelisted artifact name to an existing file on disk."""
    if not artifact_name or "/" in artifact_name or "\\" in artifact_name or ".." in artifact_name:
        return None
    if artifact_name not in ALLOWED_ARTIFACTS:
        return None

    if artifact_name == "input":
        raw_input = manifest_data.get("input_path")
        if isinstance(raw_input, str) and raw_input.strip():
            cand = Path(raw_input).expanduser()
            if cand.is_file():
                return cand
        fallback = run_dir / "01_prep" / "input_raw.png"
        return fallback if fallback.is_file() else None

    if artifact_name in PIXEL_ARTIFACT_SUFFIXES:
        suffix = PIXEL_ARTIFACT_SUFFIXES[artifact_name]
        pixel_dir = (run_dir / "06_pixel").resolve()
        try:
            pixel_dir.relative_to(run_dir.resolve())
        except ValueError:
            return None
        if not pixel_dir.is_dir():
            return None

        meta = _read_json_if_exists(pixel_dir / "pixel_meta.json")
        candidates: list[str] = []
        if meta and isinstance(meta.get("asset_name"), str) and meta["asset_name"].strip():
            candidates.append(meta["asset_name"].strip())
        if isinstance(manifest_data.get("asset_name"), str) and manifest_data["asset_name"].strip():
            an = manifest_data["asset_name"].strip()
            if an not in candidates:
                candidates.append(an)
        for cname in candidates:
            cand = (pixel_dir / f"{cname}{suffix}").resolve()
            try:
                cand.relative_to(run_dir.resolve())
            except ValueError:
                continue
            if cand.is_file():
                return cand
        matches = sorted(
            (p.resolve() for p in pixel_dir.glob(f"*{suffix}") if p.is_file()),
            key=lambda p: p.stat().st_mtime_ns,
            reverse=True,
        )
        for cand in matches:
            try:
                cand.relative_to(run_dir.resolve())
            except ValueError:
                continue
            return cand
        return None

    rel = ARTIFACT_RELPATHS[artifact_name]
    cand = (run_dir / rel).resolve()
    try:
        cand.relative_to(run_dir.resolve())
    except ValueError:
        return None
    if cand.is_file():
        return cand

    # For final.glb, allow fallback to output_path only when inside run_dir.
    if artifact_name == "final.glb":
        out_raw = manifest_data.get("output_path")
        if isinstance(out_raw, str) and out_raw.strip():
            out_cand = Path(out_raw).expanduser().resolve()
            try:
                out_cand.relative_to(run_dir.resolve())
            except ValueError:
                return None
            if out_cand.is_file():
                return out_cand
    return None


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _read_tail_lines(path: Path, max_lines: int = 200) -> list[str]:
    if not path.is_file():
        return []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            return [line.rstrip("\r\n") for line in deque(fh, maxlen=max_lines)]
    except OSError:
        return []


def _derive_queue_state(data: dict[str, Any], runtime_state: str | None) -> tuple[str, str | None, str | None]:
    stages = data.get("stages") or {}
    running_stage = next(
        (s for s in manifest_mod.PIPELINE_STAGES if (stages.get(s) or {}).get("status") == "running"),
        None,
    )
    failed_stage = next(
        (s for s in manifest_mod.PIPELINE_STAGES if (stages.get(s) or {}).get("status") == "failed"),
        None,
    )

    if runtime_state is not None:
        err = data.get("error")
        if err is None and failed_stage is not None:
            err = (stages.get(failed_stage) or {}).get("error")
        return runtime_state, running_stage, err

    persisted = data.get("queue_state")
    if persisted in ("cancelled", "failed", "completed"):
        err = data.get("error")
        if err is None and failed_stage is not None:
            err = (stages.get(failed_stage) or {}).get("error")
        return str(persisted), None, err

    if failed_stage is not None:
        return "failed", None, (stages.get(failed_stage) or {}).get("error")
    if running_stage is not None:
        # Not active in this process -> interrupted before completion.
        return "failed", None, data.get("error") or f"Interrupted during stage '{running_stage}'"

    statuses = [(stages.get(s) or {}).get("status", "pending") for s in manifest_mod.PIPELINE_STAGES]
    pack_status = (stages.get("pack") or {}).get("status")
    if pack_status == "completed" or all(st in ("completed", "skipped") for st in statuses):
        return "completed", None, None
    return "queued", None, None


def build_job_summary(
    run_dir: Path,
    manifest_data: dict[str, Any],
    *,
    runtime_state: str | None = None,
    runtime_stage: str | None = None,
    runtime_error: str | None = None,
    include_detail: bool = False,
) -> dict[str, Any]:
    """Serialize a run manifest + on-disk artifacts into the API ``JobSummary`` shape."""
    run_id = str(manifest_data.get("run_id") or run_dir.name)
    queue_state, current_stage, error = _derive_queue_state(manifest_data, runtime_state)
    if runtime_stage is not None and queue_state == "running":
        current_stage = runtime_stage
    if runtime_error is not None:
        error = runtime_error
    if queue_state != "running":
        current_stage = None

    raw_stages = manifest_data.get("stages") or {}
    stages_out: dict[str, dict[str, Any]] = {}
    total_dur = 0.0
    has_dur = False
    for s in manifest_mod.PIPELINE_STAGES:
        entry = raw_stages.get(s) or {}
        dur = entry.get("duration_s")
        if isinstance(dur, (int, float)):
            total_dur += float(dur)
            has_dur = True
        stages_out[s] = {
            "status": entry.get("status", "pending"),
            "started_at": entry.get("started_at"),
            "finished_at": entry.get("finished_at"),
            "duration_s": dur,
            "compute": entry.get("compute"),
            "error": entry.get("error"),
        }

    urls: dict[str, str | None] = {}
    for key, artifact_name in SUMMARY_URL_ARTIFACTS.items():
        fpath = resolve_artifact_path(run_dir, manifest_data, artifact_name)
        if fpath is not None:
            try:
                mtime_ns = fpath.stat().st_mtime_ns
            except OSError:
                urls[key] = None
            else:
                urls[key] = f"/api/jobs/{run_id}/files/{artifact_name}?v={mtime_ns}"
        else:
            urls[key] = None

    urls["download_glb"] = (
        f"/api/jobs/{run_id}/files/final.glb?download=1"
        if urls.get("final_glb") is not None
        else None
    )
    pixel_bundle_path = resolve_artifact_path(run_dir, manifest_data, "pixel_bundle.zip")
    urls["pixel_bundle"] = (
        f"/api/jobs/{run_id}/files/pixel_bundle.zip?download=1"
        if pixel_bundle_path is not None
        else None
    )

    report_path = run_dir / "05_package" / "report.json"
    report = _read_json_if_exists(report_path)
    pixel_meta = _read_json_if_exists(run_dir / "06_pixel" / "pixel_meta.json")

    summary: dict[str, Any] = {
        "run_id": run_id,
        "asset_name": str(manifest_data.get("asset_name") or ""),
        "created_at": str(manifest_data.get("created_at") or ""),
        "updated_at": str(manifest_data.get("updated_at") or ""),
        "status": queue_state,
        "queue_state": queue_state,
        "current_stage": current_stage,
        "duration_s": round(total_dur, 3) if has_dur else None,
        "error": error,
        "params": dict(manifest_data.get("params") or {}),
        "compute": dict(manifest_data.get("compute") or {}),
        "stages": stages_out,
        "report": report,
        "pixel": pixel_meta,
        "urls": urls,
    }

    if include_detail:
        summary["landmarks"] = _read_json_if_exists(run_dir / "04_rig" / "landmarks.json")
        summary["logs"] = _read_tail_lines(run_dir / "job.log", max_lines=200)
    return summary


def filter_config_overrides(raw_params: dict[str, Any] | None) -> dict[str, Any]:
    """Keep only valid ``resolve_config`` override keys with non-None values."""
    if not isinstance(raw_params, dict):
        return {}
    out: dict[str, Any] = {}
    for key in CONFIG_OVERRIDE_KEYS:
        if key in raw_params and raw_params[key] is not None:
            val = raw_params[key]
            if isinstance(val, str) and key in ("landmarks", "preset") and not val.strip():
                continue
            out[key] = val
    return out


def _reset_stages_for_resume(run_manifest: manifest_mod.RunManifest, from_stage: str, include_rig: bool) -> None:
    stages_to_run, _ = manifest_mod.stages_from(from_stage, include_rig=include_rig)
    stages = run_manifest.data.setdefault("stages", {})
    for stage in stages_to_run:
        stages[stage] = manifest_mod._default_stage_entry()
    if from_stage in ("prep", "gen", "paint", "retopo") and not include_rig:
        stages["rig"] = manifest_mod._default_stage_entry()
    run_manifest.data["queue_state"] = "queued"
    run_manifest.data["error"] = None
    run_manifest.save()


@dataclass
class _QueuedTask:
    run_id: str
    run_dir: Path
    cfg: cfg_mod.ResolvedConfig | None
    output_path: Path | None
    from_stage: str
    is_resume: bool
    generation: int
    task_kind: str = "pipeline"
    pixel_params: dict[str, Any] | None = None


class JobQueue:
    """Single-worker sequential queue executing 3dizer pipeline jobs on the host GPU/CPU."""

    def __init__(self, broker: EventBroker) -> None:
        self._broker = broker
        self._tasks: queue.Queue[_QueuedTask | None] = queue.Queue()
        self._lock = threading.Lock()
        self._started = False
        self._stopping = False
        self._worker: threading.Thread | None = None

        self._queued_ids: list[str] = []
        self._active_run_id: str | None = None
        self._active_stage: str | None = None
        self._active_proc: subprocess.Popen[str] | None = None
        self._cancelled_ids: set[str] = set()
        self._task_generations: dict[str, int] = {}
        self._runtime_states: dict[str, str] = {}
        self._runtime_errors: dict[str, str | None] = {}
        self._run_idle_events: dict[str, threading.Event] = {}

    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            self._stopping = False
            self._started = True
            self._worker = threading.Thread(target=self._worker_loop, name="3dizer-job-worker", daemon=True)
            self._worker.start()

    def stop(self, timeout: float = 5.0) -> None:
        with self._lock:
            if not self._started:
                return
            self._stopping = True
            if self._active_run_id:
                self._cancelled_ids.add(self._active_run_id)
            proc = self._active_proc
            worker = self._worker
        if proc is not None:
            self._terminate_proc(proc)
        self._tasks.put(None)
        if worker is not None:
            worker.join(timeout=timeout)
        with self._lock:
            self._started = False
            self._worker = None

    def active_run_id(self) -> str | None:
        with self._lock:
            return self._active_run_id

    def queue_depth(self) -> int:
        with self._lock:
            return len(self._queued_ids)

    def _get_runtime_snapshot(self, run_id: str) -> tuple[str | None, str | None, str | None]:
        with self._lock:
            state = self._runtime_states.get(run_id)
            stage = self._active_stage if self._active_run_id == run_id else None
            err = self._runtime_errors.get(run_id)
            return state, stage, err

    def get_job_summary(self, run_id: str, *, include_detail: bool = False) -> dict[str, Any]:
        run_dir = manifest_mod.find_run(run_id)
        run_manifest = manifest_mod.RunManifest.load(run_dir)
        state, stage, err = self._get_runtime_snapshot(run_manifest.run_id)
        return build_job_summary(
            run_dir,
            run_manifest.data,
            runtime_state=state,
            runtime_stage=stage,
            runtime_error=err,
            include_detail=include_detail,
        )

    def list_jobs(self, limit: int = 200) -> dict[str, Any]:
        runs_root = paths.runs_dir(create=False)
        items: list[dict[str, Any]] = []
        if runs_root.is_dir():
            for entry in runs_root.iterdir():
                mpath = entry / "manifest.json"
                if not entry.is_dir() or not mpath.is_file():
                    continue
                try:
                    data = json.loads(mpath.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                rid = str(data.get("run_id") or entry.name)
                state, stage, err = self._get_runtime_snapshot(rid)
                items.append(
                    build_job_summary(
                        entry.resolve(),
                        data,
                        runtime_state=state,
                        runtime_stage=stage,
                        runtime_error=err,
                        include_detail=False,
                    )
                )

        items.sort(key=lambda j: (j.get("created_at", ""), j.get("run_id", "")), reverse=True)
        with self._lock:
            q_depth = len(self._queued_ids)
            active_id = self._active_run_id
        return {
            "jobs": items[:limit],
            "queue_depth": q_depth,
            "active_run_id": active_id,
        }

    def enqueue_new_job(
        self,
        *,
        input_path: Path,
        asset_name: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        raw_params = dict(params or {})
        out_path_raw = raw_params.pop("out_path", None)
        overrides = filter_config_overrides(raw_params)
        cfg = cfg_mod.resolve_config(overrides)
        compute_map = runner_mod._stage_compute_map(cfg)

        slug = manifest_mod.slugify(asset_name or input_path.stem)
        placeholder_out = Path(f"{slug}.glb")
        run_manifest = manifest_mod.RunManifest.create(
            input_path=input_path,
            output_path=placeholder_out,
            params=cfg.to_dict(),
            compute_targets=compute_map,
        )

        if isinstance(out_path_raw, str) and out_path_raw.strip():
            resolved_out = Path(os.path.expandvars(out_path_raw.strip())).expanduser()
            if not resolved_out.is_absolute():
                resolved_out = (run_manifest.run_dir / resolved_out).resolve()
        else:
            resolved_out = (run_manifest.run_dir / "05_package" / f"{slug}.glb").resolve()

        run_manifest.data["asset_name"] = resolved_out.stem or slug
        run_manifest.data["output_path"] = str(resolved_out)
        run_manifest.data["queue_state"] = "queued"
        run_manifest.data["error"] = None
        run_manifest.save()

        self._enqueue_task(
            run_id=run_manifest.run_id,
            run_dir=run_manifest.run_dir,
            cfg=cfg,
            output_path=resolved_out,
            from_stage="prep",
            is_resume=False,
        )
        summary = self.get_job_summary(run_manifest.run_id, include_detail=False)
        self._broker.publish("job_updated", summary)
        return summary

    def enqueue_resume_job(
        self,
        run_id: str,
        *,
        from_stage: str,
        asset_name: str | None = None,
        params: dict[str, Any] | None = None,
        landmarks: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if from_stage not in manifest_mod.FROM_CHOICES:
            raise ValueError(f"Invalid from_stage '{from_stage}'. Expected one of {manifest_mod.FROM_CHOICES}")

        run_dir = manifest_mod.find_run(run_id)
        run_manifest = manifest_mod.RunManifest.load(run_dir)

        prev_params = filter_config_overrides(run_manifest.data.get("params") or {})
        raw_new = dict(params or {})
        out_path_raw = raw_new.pop("out_path", None)
        new_overrides = filter_config_overrides(raw_new)

        merged_overrides = dict(prev_params)
        if "preset" in new_overrides and new_overrides["preset"] != prev_params.get("preset"):
            # Let the newly selected preset reset preset-controlled fields unless explicitly overridden.
            for k in ("backend", "painter", "faces", "tex_size", "topology", "normal_format", "cage_extrusion", "symmetry"):
                if k not in new_overrides:
                    merged_overrides.pop(k, None)
        merged_overrides.update(new_overrides)

        if landmarks is not None:
            if not isinstance(landmarks, dict):
                raise ValueError("'landmarks' must be a JSON object")
            rig_dir = run_manifest.stage_dir("rig", create=True)
            override_path = rig_dir / "landmarks_override.json"
            override_path.write_text(json.dumps(landmarks, indent=2) + "\n", encoding="utf-8")
            merged_overrides["landmarks"] = str(override_path)

        cfg = cfg_mod.resolve_config(merged_overrides)
        if from_stage == "rig" and cfg.rig == "none":
            prev_rig = (run_manifest.data.get("params") or {}).get("rig")
            if prev_rig and prev_rig != "none":
                cfg.rig = str(prev_rig)

        compute_map = runner_mod._stage_compute_map(cfg)

        if isinstance(out_path_raw, str) and out_path_raw.strip():
            resolved_out = Path(os.path.expandvars(out_path_raw.strip())).expanduser()
            if not resolved_out.is_absolute():
                resolved_out = (run_manifest.run_dir / resolved_out).resolve()
        elif asset_name and asset_name.strip():
            slug = manifest_mod.slugify(asset_name.strip())
            resolved_out = (run_manifest.run_dir / "05_package" / f"{slug}.glb").resolve()
        else:
            existing_out = run_manifest.data.get("output_path")
            if isinstance(existing_out, str) and existing_out.strip():
                resolved_out = Path(existing_out).expanduser()
            else:
                slug = manifest_mod.slugify(str(run_manifest.data.get("asset_name") or "asset"))
                resolved_out = (run_manifest.run_dir / "05_package" / f"{slug}.glb").resolve()

        run_manifest.update_params(cfg.to_dict(), compute_targets=compute_map, output_path=resolved_out)
        if asset_name and asset_name.strip():
            run_manifest.data["asset_name"] = manifest_mod.slugify(asset_name.strip())
            run_manifest.save()
        _reset_stages_for_resume(run_manifest, from_stage, include_rig=(cfg.rig != "none"))

        self._enqueue_task(
            run_id=run_manifest.run_id,
            run_dir=run_manifest.run_dir,
            cfg=cfg,
            output_path=resolved_out,
            from_stage=from_stage,
            is_resume=True,
        )
        summary = self.get_job_summary(run_manifest.run_id, include_detail=False)
        self._broker.publish("job_updated", summary)
        return summary

    def enqueue_pixel_job(
        self,
        run_id: str,
        pixel_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        run_dir = manifest_mod.find_run(run_id)
        run_manifest = manifest_mod.RunManifest.load(run_dir)
        params = dict(pixel_params or {})

        view = str(params.get("view") or "topdown").strip().lower()
        if view not in cfg_mod.VALID_PIXEL_VIEWS:
            raise ValueError(f"Invalid pixel view '{view}'. Expected one of {cfg_mod.VALID_PIXEL_VIEWS}")
        outline = str(params.get("outline") or "selective").strip().lower()
        if outline not in cfg_mod.VALID_PIXEL_OUTLINES:
            raise ValueError(f"Invalid pixel outline '{outline}'. Expected one of {cfg_mod.VALID_PIXEL_OUTLINES}")
        dither = str(params.get("dither") or "none").strip().lower()
        if dither not in cfg_mod.VALID_PIXEL_DITHERS:
            raise ValueError(f"Invalid pixel dither '{dither}'. Expected one of {cfg_mod.VALID_PIXEL_DITHERS}")

        size = int(params.get("size") or 64)
        if size < 16 or size > 256:
            raise ValueError(f"Pixel size must be between 16 and 256, got {size}")

        dirs_val = params.get("dirs")
        dirs: int | None = int(dirs_val) if dirs_val not in (None, "") else None
        if dirs is not None and dirs not in (1, 2, 4, 8):
            raise ValueError(f"Pixel dirs must be one of 1, 2, 4, 8, got {dirs}")

        pitch_val = params.get("pitch")
        pitch: float | None = float(pitch_val) if pitch_val not in (None, "") else None
        if pitch is not None and (pitch < 0.0 or pitch > 75.0):
            raise ValueError(f"Pixel pitch must be between 0 and 75 degrees, got {pitch}")

        raw_anims = params.get("anims")
        if isinstance(raw_anims, list):
            anims_str = ",".join(str(x).strip() for x in raw_anims if str(x).strip()) or None
        elif isinstance(raw_anims, str) and raw_anims.strip():
            anims_str = raw_anims.strip()
        else:
            anims_str = None

        src_glb: Path | None = None
        for cand_name in ("final.glb", "rigged.glb", "low.glb"):
            resolved = resolve_artifact_path(run_dir, run_manifest.data, cand_name)
            if resolved is not None:
                src_glb = resolved
                break
        if src_glb is None:
            raise FileNotFoundError("No GLB artifact found to render pixel sprites from")

        normalized_pixel: dict[str, Any] = {
            "input_glb": str(src_glb),
            "asset_name": str(params.get("asset_name") or run_manifest.data.get("asset_name") or "asset"),
            "size": size,
            "view": view,
            "pitch": pitch,
            "dirs": dirs,
            "anims": anims_str,
            "fps": float(params.get("fps") or 10.0),
            "palette": str(params.get("palette") or "dead-cells-32"),
            "outline": outline,
            "dither": dither,
            "bands": int(params.get("bands") or 3),
            "inflate": str(params.get("inflate")) if params.get("inflate") not in (None, "") else "auto",
            "anim_glb": str(params["anim_glb"]) if params.get("anim_glb") else None,
        }

        run_manifest.data["queue_state"] = "queued"
        run_manifest.data["error"] = None
        run_manifest.save()

        self._enqueue_task(
            run_id=run_manifest.run_id,
            run_dir=run_manifest.run_dir,
            cfg=None,
            output_path=None,
            from_stage="pixel",
            is_resume=False,
            task_kind="pixel",
            pixel_params=normalized_pixel,
        )
        summary = self.get_job_summary(run_manifest.run_id, include_detail=False)
        self._broker.publish("job_updated", summary)
        return summary

    def _enqueue_task(
        self,
        *,
        run_id: str,
        run_dir: Path,
        cfg: cfg_mod.ResolvedConfig | None,
        output_path: Path | None,
        from_stage: str,
        is_resume: bool,
        task_kind: str = "pipeline",
        pixel_params: dict[str, Any] | None = None,
    ) -> None:
        self.start()
        with self._lock:
            gen = self._task_generations.get(run_id, 0) + 1
            self._task_generations[run_id] = gen
            self._cancelled_ids.discard(run_id)
            self._runtime_states[run_id] = "queued"
            self._runtime_errors[run_id] = None
            self._queued_ids.append(run_id)
            task = _QueuedTask(
                run_id=run_id,
                run_dir=run_dir,
                cfg=cfg,
                output_path=output_path,
                from_stage=from_stage,
                is_resume=is_resume,
                generation=gen,
                task_kind=task_kind,
                pixel_params=pixel_params,
            )
        self._tasks.put(task)

    def cancel_job(self, run_id: str, *, wait: bool = False, timeout: float = 5.0) -> dict[str, Any]:
        run_dir = manifest_mod.find_run(run_id)
        run_manifest = manifest_mod.RunManifest.load(run_dir)
        rid = run_manifest.run_id

        proc_to_kill: subprocess.Popen[str] | None = None
        idle_ev: threading.Event | None = None
        was_queued = False
        was_active = False

        with self._lock:
            if rid in self._queued_ids:
                self._cancelled_ids.add(rid)
                self._queued_ids = [x for x in self._queued_ids if x != rid]
                self._runtime_states[rid] = "cancelled"
                self._runtime_errors[rid] = None
                was_queued = True
            if self._active_run_id == rid:
                self._cancelled_ids.add(rid)
                self._runtime_states[rid] = "cancelled"
                proc_to_kill = self._active_proc
                idle_ev = self._run_idle_events.get(rid)
                was_active = True

        if proc_to_kill is not None:
            self._terminate_proc(proc_to_kill)

        if wait and was_active and idle_ev is not None:
            idle_ev.wait(timeout=timeout)

        if was_queued and not was_active:
            run_manifest.data["queue_state"] = "cancelled"
            run_manifest.data["error"] = None
            run_manifest.save()
            summary = self.get_job_summary(rid, include_detail=False)
            self._broker.publish("job_updated", summary)
            return {"ok": True, "run_id": rid, "cancelled": True, "queue_state": "cancelled"}

        if was_active:
            summary = self.get_job_summary(rid, include_detail=False)
            return {"ok": True, "run_id": rid, "cancelled": True, "queue_state": summary["queue_state"]}

        summary = self.get_job_summary(rid, include_detail=False)
        return {"ok": True, "run_id": rid, "cancelled": False, "queue_state": summary["queue_state"]}

    def delete_job(self, run_id: str, *, delete_files: bool = False) -> dict[str, Any]:
        run_dir = manifest_mod.find_run(run_id)
        run_manifest = manifest_mod.RunManifest.load(run_dir)
        rid = run_manifest.run_id

        res = self.cancel_job(rid, wait=delete_files, timeout=5.0)

        if delete_files:
            runs_root = paths.runs_dir(create=False).resolve()
            resolved = run_dir.resolve()
            try:
                resolved.relative_to(runs_root)
            except ValueError as exc:
                raise ValueError(f"Refusing to delete path outside runs directory: {resolved}") from exc
            if resolved.is_dir():
                shutil.rmtree(resolved)
            with self._lock:
                self._runtime_states.pop(rid, None)
                self._runtime_errors.pop(rid, None)
                self._cancelled_ids.discard(rid)
            self._broker.publish("job_deleted", {"run_id": rid})
            return {"ok": True, "run_id": rid, "deleted": True}

        return {"ok": True, "run_id": rid, "deleted": False, "cancelled": res.get("cancelled", False)}

    @staticmethod
    def _terminate_proc(proc: subprocess.Popen[str]) -> None:
        if proc.poll() is not None:
            return
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except (OSError, ProcessLookupError):
            try:
                proc.terminate()
            except OSError:
                return
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except (OSError, ProcessLookupError):
                try:
                    proc.kill()
                except OSError:
                    pass

    def _worker_loop(self) -> None:
        while True:
            task = self._tasks.get()
            if task is None:
                return

            rid = task.run_id
            with self._lock:
                if (
                    self._stopping
                    or task.generation != self._task_generations.get(rid)
                    or rid in self._cancelled_ids
                ):
                    continue
                self._queued_ids = [x for x in self._queued_ids if x != rid]
                self._active_run_id = rid
                self._active_stage = task.from_stage if task.from_stage != "paint" else "gen"
                self._runtime_states[rid] = "running"
                self._runtime_errors[rid] = None
                idle_ev = threading.Event()
                self._run_idle_events[rid] = idle_ev

            try:
                self._execute_task(task)
            finally:
                with self._lock:
                    self._active_run_id = None
                    self._active_stage = None
                    self._active_proc = None
                    ev = self._run_idle_events.pop(rid, None)
                    if ev is not None:
                        ev.set()

    def _execute_task(self, task: _QueuedTask) -> None:
        rid = task.run_id
        log_path = task.run_dir / "job.log"
        log_lock = threading.Lock()

        def _append_log(line: str, stage: str | None = None) -> None:
            clean = line.rstrip("\r\n")
            with log_lock:
                try:
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    with log_path.open("a", encoding="utf-8") as fh:
                        fh.write(clean + "\n")
                except OSError:
                    pass
            if stage is None:
                with self._lock:
                    stage = self._active_stage if self._active_run_id == rid else None
            self._broker.publish("job_log", {"run_id": rid, "stage": stage, "line": clean})

        def _should_cancel() -> bool:
            with self._lock:
                return self._stopping or (rid in self._cancelled_ids)

        def _publish_current(manifest_obj: manifest_mod.RunManifest) -> None:
            state, stage, err = self._get_runtime_snapshot(rid)
            summary = build_job_summary(
                manifest_obj.run_dir,
                manifest_obj.data,
                runtime_state=state,
                runtime_stage=stage,
                runtime_error=err,
                include_detail=False,
            )
            self._broker.publish("job_updated", summary)

        def _on_stage_event(event: str, stage: str, manifest_obj: manifest_mod.RunManifest, extra: dict[str, Any]) -> None:
            if event == "stage_started":
                with self._lock:
                    if self._active_run_id == rid:
                        self._active_stage = stage
            _publish_current(manifest_obj)

        def _streaming_runner(cmd: list[str], env: dict[str, str] | None = None, check: bool = False) -> subprocess.CompletedProcess[str]:
            if _should_cancel():
                raise runner_mod.JobCancelledError(f"Job '{rid}' cancelled")
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            with self._lock:
                self._active_proc = proc
            try:
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    _append_log(raw_line)
                rc = proc.wait()
            finally:
                if proc.stdout is not None:
                    try:
                        proc.stdout.close()
                    except OSError:
                        pass
                with self._lock:
                    if self._active_proc is proc:
                        self._active_proc = None
            return subprocess.CompletedProcess(cmd, rc, stdout="", stderr="")

        try:
            run_manifest = manifest_mod.RunManifest.load(task.run_dir)
        except Exception as exc:
            with self._lock:
                self._runtime_states[rid] = "failed"
                self._runtime_errors[rid] = str(exc)
            return

        run_manifest.data["queue_state"] = "running"
        run_manifest.data["error"] = None
        run_manifest.save()
        _publish_current(run_manifest)

        if task.task_kind == "pixel":
            pp = task.pixel_params or {}
            out_dir = task.run_dir / "06_pixel"
            out_dir.mkdir(parents=True, exist_ok=True)
            cmd = runner_mod.build_pixel_command(
                input_glb=Path(str(pp["input_glb"])),
                out_dir=out_dir,
                asset_name=str(pp.get("asset_name") or run_manifest.data.get("asset_name") or "asset"),
                size=int(pp.get("size") or 64),
                view=str(pp.get("view") or "topdown"),
                pitch=pp.get("pitch"),
                dirs=pp.get("dirs"),
                anims=pp.get("anims"),
                fps=float(pp.get("fps") or 10.0),
                palette=str(pp.get("palette") or "dead-cells-32"),
                outline=str(pp.get("outline") or "selective"),
                dither=str(pp.get("dither") or "none"),
                bands=int(pp.get("bands") or 3),
                inflate=pp.get("inflate"),
                anim_glb=pp.get("anim_glb"),
            )
            child_env = dict(os.environ)
            child_env["THREEDIZER_HOME"] = str(paths.resolve_data_dir(create=True))
            child_env["PYTHONPATH"] = str(paths.repo_root()) + (
                os.pathsep + child_env["PYTHONPATH"] if child_env.get("PYTHONPATH") else ""
            )
            _append_log(f"[3dize] [pixel] {' '.join(cmd)}", stage="pixel")
            try:
                proc = _streaming_runner(cmd, env=child_env, check=False)
                if proc.returncode != 0:
                    raise RuntimeError(f"Pixel render exited with code {proc.returncode}")
                with self._lock:
                    final_state = "cancelled" if rid in self._cancelled_ids else "completed"
                    self._runtime_states[rid] = final_state
                    self._runtime_errors[rid] = None
                run_manifest.data["queue_state"] = final_state
                run_manifest.data["error"] = None
                run_manifest.save()
                _publish_current(run_manifest)
            except runner_mod.JobCancelledError:
                with self._lock:
                    self._runtime_states[rid] = "cancelled"
                    self._runtime_errors[rid] = None
                run_manifest.data["queue_state"] = "cancelled"
                run_manifest.data["error"] = None
                run_manifest.save()
                _append_log("[3dize] pixel job cancelled", stage="pixel")
                _publish_current(run_manifest)
            except Exception as exc:
                err = str(exc)
                with self._lock:
                    self._runtime_states[rid] = "failed"
                    self._runtime_errors[rid] = err
                run_manifest.data["queue_state"] = "failed"
                run_manifest.data["error"] = err
                run_manifest.save()
                _append_log(f"[3dize] ERROR: {err}", stage="pixel")
                _publish_current(run_manifest)
            return

        if task.is_resume:
            _append_log(f"[3dize] --- resuming from stage '{task.from_stage}' ---")

        try:
            assert task.cfg is not None and task.output_path is not None
            runner_mod.run_pipeline(
                task.cfg,
                output_path=task.output_path,
                resume=rid if task.is_resume else None,
                from_stage=task.from_stage,
                runner=_streaming_runner,
                run_manifest=run_manifest,
                on_stage_event=_on_stage_event,
                log_callback=lambda line: _append_log(line),
                should_cancel=_should_cancel,
            )
            with self._lock:
                if rid in self._cancelled_ids:
                    final_state = "cancelled"
                else:
                    final_state = "completed"
                self._runtime_states[rid] = final_state
                self._runtime_errors[rid] = None
            run_manifest.data["queue_state"] = final_state
            run_manifest.data["error"] = None
            run_manifest.save()
            _publish_current(run_manifest)
        except runner_mod.JobCancelledError:
            with self._lock:
                self._runtime_states[rid] = "cancelled"
                self._runtime_errors[rid] = None
            run_manifest.data["queue_state"] = "cancelled"
            run_manifest.data["error"] = None
            run_manifest.save()
            _append_log("[3dize] job cancelled")
            _publish_current(run_manifest)
        except Exception as exc:
            if _should_cancel():
                with self._lock:
                    self._runtime_states[rid] = "cancelled"
                    self._runtime_errors[rid] = None
                run_manifest.data["queue_state"] = "cancelled"
                run_manifest.data["error"] = None
                run_manifest.save()
                _append_log("[3dize] job cancelled")
                _publish_current(run_manifest)
            else:
                err = str(exc)
                with self._lock:
                    self._runtime_states[rid] = "failed"
                    self._runtime_errors[rid] = err
                run_manifest.data["queue_state"] = "failed"
                run_manifest.data["error"] = err
                run_manifest.save()
                _append_log(f"[3dize] ERROR: {err}")
                _publish_current(run_manifest)
