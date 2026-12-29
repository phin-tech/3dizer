"""Run directory creation, manifest telemetry, and resume/stage logic for 3dizer."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lib import paths


PIPELINE_STAGES: tuple[str, ...] = ("prep", "gen", "retopo", "rig", "pack")
FROM_CHOICES: tuple[str, ...] = ("prep", "gen", "paint", "retopo", "rig", "pack")

STAGE_SUBDIRS: dict[str, str] = {
    "prep": "01_prep",
    "gen": "02_highpoly",
    "retopo": "03_game_mesh",
    "rig": "04_rig",
    "pack": "05_package",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def slugify(name: str, max_len: int = 40) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_")
    cleaned = cleaned or "asset"
    return cleaned[:max_len]


def stages_from(from_stage: str, include_rig: bool) -> tuple[list[str], str]:
    """Return ``(stages_to_run, gen_substage)`` for a given ``--from`` selector.

    ``--from paint`` starts at Stage 2 (``gen``) with ``gen_substage = "paint"``.
    """
    if from_stage not in FROM_CHOICES:
        raise ValueError(f"Invalid --from stage '{from_stage}'. Expected one of {FROM_CHOICES}")

    if from_stage == "paint":
        gen_substage = "paint"
        start_stage = "gen"
    else:
        gen_substage = "all"
        start_stage = from_stage

    start_idx = PIPELINE_STAGES.index(start_stage)
    selected: list[str] = []
    for stage in PIPELINE_STAGES[start_idx:]:
        if stage == "rig" and not include_rig and from_stage != "rig":
            continue
        selected.append(stage)
    return selected, gen_substage


def _default_stage_entry() -> dict[str, Any]:
    return {
        "status": "pending",
        "started_at": None,
        "finished_at": None,
        "duration_s": None,
        "compute": None,
        "command": None,
        "artifacts": {},
        "error": None,
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=False)
        fh.write("\n")
    os.replace(tmp_path, path)


@dataclass
class RunManifest:
    run_dir: Path
    data: dict[str, Any] = field(default_factory=dict)

    @property
    def run_id(self) -> str:
        return str(self.data["run_id"])

    @property
    def manifest_path(self) -> Path:
        return self.run_dir / "manifest.json"

    def stage_dir(self, stage: str, create: bool = True) -> Path:
        sub = STAGE_SUBDIRS[stage]
        p = self.run_dir / sub
        if create:
            p.mkdir(parents=True, exist_ok=True)
        return p

    @classmethod
    def create(
        cls,
        input_path: Path,
        output_path: Path,
        params: dict[str, Any],
        compute_targets: dict[str, str],
        *,
        base_runs_dir: Path | None = None,
        date_str: str | None = None,
    ) -> "RunManifest":
        resolved_input = input_path.expanduser().resolve()
        input_hash = sha256_file(resolved_input)
        hash8 = input_hash[:8]
        slug = slugify(resolved_input.stem)
        day = date_str or datetime.now(timezone.utc).strftime("%Y%m%d")

        runs_root = base_runs_dir if base_runs_dir is not None else paths.runs_dir(create=True)
        runs_root.mkdir(parents=True, exist_ok=True)

        run_id = f"{day}-{slug}-{hash8}"
        run_dir = runs_root / run_id
        counter = 2
        while run_dir.exists():
            run_id = f"{day}-{slug}-{hash8}-{counter}"
            run_dir = runs_root / run_id
            counter += 1
        run_dir.mkdir(parents=True, exist_ok=True)

        now = utc_now_iso()
        data: dict[str, Any] = {
            "schema_version": 1,
            "run_id": run_id,
            "created_at": now,
            "updated_at": now,
            "asset_name": output_path.stem or resolved_input.stem,
            "input_path": str(resolved_input),
            "input_sha256": input_hash,
            "output_path": str(output_path.expanduser()),
            "params": params,
            "compute": compute_targets,
            "stages": {s: _default_stage_entry() for s in PIPELINE_STAGES},
            "artifacts": {},
        }
        manifest = cls(run_dir=run_dir, data=data)
        manifest.save()
        return manifest

    @classmethod
    def load(cls, run_dir: Path) -> "RunManifest":
        mpath = run_dir / "manifest.json"
        if not mpath.is_file():
            raise FileNotFoundError(f"Manifest not found: {mpath}")
        with mpath.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        stages = data.setdefault("stages", {})
        for s in PIPELINE_STAGES:
            stages.setdefault(s, _default_stage_entry())
        data.setdefault("artifacts", {})
        data.setdefault("compute", {})
        data.setdefault("params", {})
        return cls(run_dir=run_dir.resolve(), data=data)

    def save(self) -> None:
        self.data["updated_at"] = utc_now_iso()
        _atomic_write_json(self.manifest_path, self.data)

    def update_params(self, params: dict[str, Any], compute_targets: dict[str, str] | None = None, output_path: Path | None = None) -> None:
        self.data["params"] = params
        if compute_targets is not None:
            self.data["compute"] = compute_targets
        if output_path is not None:
            self.data["output_path"] = str(output_path.expanduser())
            if output_path.stem:
                self.data["asset_name"] = output_path.stem
        self.save()

    def mark_stage_start(self, stage: str, compute: str, command: list[str] | None = None) -> None:
        entry = self.data["stages"].setdefault(stage, _default_stage_entry())
        entry.update(
            {
                "status": "running",
                "started_at": utc_now_iso(),
                "finished_at": None,
                "duration_s": None,
                "compute": compute,
                "command": list(command) if command else None,
                "error": None,
            }
        )
        self.save()

    def mark_stage_done(
        self,
        stage: str,
        duration_s: float,
        artifacts: dict[str, str] | None = None,
    ) -> None:
        entry = self.data["stages"].setdefault(stage, _default_stage_entry())
        entry["status"] = "completed"
        entry["finished_at"] = utc_now_iso()
        entry["duration_s"] = round(float(duration_s), 3)
        entry["error"] = None
        if artifacts:
            entry["artifacts"] = dict(artifacts)
            self.data["artifacts"].update(artifacts)
        self.save()

    def mark_stage_failed(self, stage: str, duration_s: float, error: str) -> None:
        entry = self.data["stages"].setdefault(stage, _default_stage_entry())
        entry["status"] = "failed"
        entry["finished_at"] = utc_now_iso()
        entry["duration_s"] = round(float(duration_s), 3)
        entry["error"] = error
        self.save()

    def mark_stage_skipped(self, stage: str, reason: str = "") -> None:
        entry = self.data["stages"].setdefault(stage, _default_stage_entry())
        entry["status"] = "skipped"
        entry["finished_at"] = utc_now_iso()
        entry["error"] = reason or None
        self.save()


def find_run(run_id_or_prefix: str, base_runs_dir: Path | None = None) -> Path:
    """Resolve a run directory by exact run ID or unique prefix match."""
    runs_root = base_runs_dir if base_runs_dir is not None else paths.runs_dir(create=False)
    if not runs_root.is_dir():
        raise FileNotFoundError(f"No runs directory found at {runs_root}")

    query = run_id_or_prefix.strip()
    if not query:
        raise ValueError("Run ID or prefix cannot be empty")

    exact = runs_root / query
    if exact.is_dir() and (exact / "manifest.json").is_file():
        return exact.resolve()

    matches = sorted(
        p.resolve()
        for p in runs_root.iterdir()
        if p.is_dir() and p.name.startswith(query) and (p / "manifest.json").is_file()
    )
    if len(matches) == 1:
        return matches[0]
    if len(matches) == 0:
        raise FileNotFoundError(f"No run matching '{query}' found in {runs_root}")
    names = ", ".join(m.name for m in matches[:10])
    raise ValueError(f"Ambiguous run prefix '{query}' matches multiple runs: {names}")


def list_runs(base_runs_dir: Path | None = None, limit: int = 20) -> list[dict[str, Any]]:
    """List recent runs sorted newest first."""
    runs_root = base_runs_dir if base_runs_dir is not None else paths.runs_dir(create=False)
    if not runs_root.is_dir():
        return []

    rows: list[dict[str, Any]] = []
    for entry in runs_root.iterdir():
        mpath = entry / "manifest.json"
        if not entry.is_dir() or not mpath.is_file():
            continue
        try:
            with mpath.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, json.JSONDecodeError):
            continue
        stages = data.get("stages", {})
        stage_summary = {
            s: (stages.get(s, {}) or {}).get("status", "pending")
            for s in PIPELINE_STAGES
        }
        rows.append(
            {
                "run_id": data.get("run_id", entry.name),
                "created_at": data.get("created_at", ""),
                "updated_at": data.get("updated_at", ""),
                "asset_name": data.get("asset_name", ""),
                "input_path": data.get("input_path", ""),
                "output_path": data.get("output_path", ""),
                "run_dir": str(entry.resolve()),
                "stages": stage_summary,
            }
        )

    rows.sort(key=lambda r: (r.get("updated_at", ""), r.get("run_id", "")), reverse=True)
    return rows[:limit]
