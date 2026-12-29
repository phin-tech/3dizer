"""macOS launchd LaunchAgent generator and lifecycle helpers for 3dizer."""

from __future__ import annotations

import os
import plistlib
import subprocess
import sys
from pathlib import Path
from typing import Any

from lib import paths


SERVICE_LABEL = "tech.phin.3dizer"
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8432


def default_plist_dir() -> Path:
    return Path.home() / "Library" / "LaunchAgents"


def plist_path(plist_dir: Path | None = None) -> Path:
    target_dir = Path(plist_dir).expanduser() if plist_dir is not None else default_plist_dir()
    return target_dir / f"{SERVICE_LABEL}.plist"


def build_plist_dict(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    *,
    python_bin: str | None = None,
    data_dir: Path | None = None,
    log_dir: Path | None = None,
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build the launchd property list dictionary for ``tech.phin.3dizer``."""
    repo = paths.repo_root()
    py = python_bin or sys.executable
    resolved_data = (data_dir or paths.resolve_data_dir(create=False)).expanduser().resolve()
    resolved_logs = (log_dir or (resolved_data / "logs")).expanduser().resolve()

    local_bin = str(Path.home() / ".local" / "bin")
    env: dict[str, str] = {
        "THREEDIZER_HOME": str(resolved_data),
        "PYTHONPATH": str(repo),
        "PYTHONUNBUFFERED": "1",
        "PATH": f"/opt/homebrew/bin:/usr/local/bin:{local_bin}:/usr/bin:/bin:/usr/sbin:/sbin",
    }
    if extra_env:
        env.update(extra_env)

    return {
        "Label": SERVICE_LABEL,
        "ProgramArguments": [
            py,
            "-m",
            "lib.runner",
            "serve",
            "--host",
            str(host),
            "--port",
            str(int(port)),
        ],
        "WorkingDirectory": str(repo),
        "RunAtLoad": True,
        "KeepAlive": True,
        "StandardOutPath": str(resolved_logs / "server.out.log"),
        "StandardErrorPath": str(resolved_logs / "server.err.log"),
        "EnvironmentVariables": env,
    }


def render_plist_bytes(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    *,
    python_bin: str | None = None,
    data_dir: Path | None = None,
    log_dir: Path | None = None,
    extra_env: dict[str, str] | None = None,
) -> bytes:
    payload = build_plist_dict(
        host=host,
        port=port,
        python_bin=python_bin,
        data_dir=data_dir,
        log_dir=log_dir,
        extra_env=extra_env,
    )
    return plistlib.dumps(payload, fmt=plistlib.FMT_XML, sort_keys=False)


def _gui_domain() -> str:
    return f"gui/{os.getuid()}"


def _is_default_plist_dir(plist_dir: Path | None) -> bool:
    if plist_dir is None:
        return True
    try:
        return Path(plist_dir).expanduser().resolve() == default_plist_dir().resolve()
    except OSError:
        return False


def install_service(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    *,
    plist_dir: Path | None = None,
    dry_run: bool = False,
    load: bool = True,
) -> dict[str, Any]:
    """Generate and install the ``tech.phin.3dizer`` LaunchAgent plist."""
    target = plist_path(plist_dir)
    log_dir = paths.logs_dir(create=not dry_run)
    data_dir = paths.resolve_data_dir(create=not dry_run)
    payload = build_plist_dict(
        host=host,
        port=port,
        data_dir=data_dir,
        log_dir=log_dir,
    )
    xml_bytes = plistlib.dumps(payload, fmt=plistlib.FMT_XML, sort_keys=False)

    result: dict[str, Any] = {
        "ok": True,
        "label": SERVICE_LABEL,
        "plist_path": str(target),
        "host": host,
        "port": int(port),
        "dry_run": dry_run,
        "loaded": False,
        "plist": payload,
    }

    if dry_run:
        result["plist_xml"] = xml_bytes.decode("utf-8")
        return result

    target.parent.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    target.write_bytes(xml_bytes)

    if load and sys.platform == "darwin" and _is_default_plist_dir(plist_dir):
        domain = _gui_domain()
        # Bootout first if already loaded so updates apply cleanly.
        subprocess.run(
            ["launchctl", "bootout", f"{domain}/{SERVICE_LABEL}"],
            capture_output=True,
            text=True,
            check=False,
        )
        proc = subprocess.run(
            ["launchctl", "bootstrap", domain, str(target)],
            capture_output=True,
            text=True,
            check=False,
        )
        result["loaded"] = proc.returncode == 0
        if proc.returncode != 0:
            result["ok"] = False
            result["error"] = (proc.stderr or proc.stdout).strip() or f"launchctl bootstrap failed ({proc.returncode})"

    return result


def uninstall_service(
    *,
    plist_dir: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Unload (if active) and remove the ``tech.phin.3dizer`` LaunchAgent plist."""
    target = plist_path(plist_dir)
    result: dict[str, Any] = {
        "ok": True,
        "label": SERVICE_LABEL,
        "plist_path": str(target),
        "dry_run": dry_run,
        "removed": False,
        "unloaded": False,
    }

    if dry_run:
        return result

    if sys.platform == "darwin" and _is_default_plist_dir(plist_dir):
        proc = subprocess.run(
            ["launchctl", "bootout", f"{_gui_domain()}/{SERVICE_LABEL}"],
            capture_output=True,
            text=True,
            check=False,
        )
        result["unloaded"] = proc.returncode == 0

    if target.is_file():
        target.unlink()
        result["removed"] = True

    return result


def service_status(*, plist_dir: Path | None = None) -> dict[str, Any]:
    """Inspect installation and launchd runtime status for ``tech.phin.3dizer``."""
    target = plist_path(plist_dir)
    installed = target.is_file()
    loaded = False
    raw_status = ""
    config_info: dict[str, Any] = {}

    if installed:
        try:
            with target.open("rb") as fh:
                parsed = plistlib.load(fh)
            prog = parsed.get("ProgramArguments") or []
            config_info["program_arguments"] = prog
            config_info["stdout_log"] = parsed.get("StandardOutPath")
            config_info["stderr_log"] = parsed.get("StandardErrorPath")
            config_info["working_directory"] = parsed.get("WorkingDirectory")
        except Exception as exc:
            config_info["parse_error"] = str(exc)

    if sys.platform == "darwin" and _is_default_plist_dir(plist_dir):
        proc = subprocess.run(
            ["launchctl", "print", f"{_gui_domain()}/{SERVICE_LABEL}"],
            capture_output=True,
            text=True,
            check=False,
        )
        loaded = proc.returncode == 0
        raw_status = (proc.stdout or proc.stderr or "").strip()

    return {
        "label": SERVICE_LABEL,
        "plist_path": str(target),
        "installed": installed,
        "loaded": loaded,
        "config": config_info,
        "raw": raw_status[:2000],
    }
