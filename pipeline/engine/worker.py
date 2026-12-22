#!/usr/bin/env python3
"""JSON-line IPC worker and CLI entrypoint for fMRIPipeline.

Modes:
  1. Long-lived IPC server:
       python3 -u pipeline/engine/worker.py serve
     Reads newline-delimited JSON requests on stdin:
       {"id": "req-1", "cmd": "<command>", "params": {...}}
     Emits zero or more streaming event lines on stdout:
       {"id": "req-1", "event": "progress", "stage": "...", "fraction": 0.5, "message": "..."}
       {"id": "req-1", "event": "log", "line": "..."}
     And terminates every request with exactly one response line:
       {"id": "req-1", "ok": true, "result": {...}}
       {"id": "req-1", "ok": false, "error": {"code": "...", "message": "...", "detail": "..."}}

  2. Single-command CLI:
       python3 pipeline/engine/worker.py <command> [--json-params '{...}']
"""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import sys
import traceback
from pathlib import Path
from typing import Any, Callable, TextIO

ENGINE_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = ENGINE_DIR.parent
for _path in (str(PIPELINE_DIR), str(ENGINE_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

if __package__:
    from . import profiles  # noqa: E402
    from .profiles import ProfileError  # noqa: E402
    from .relay_client import RelayClient, RelayError  # noqa: E402
else:
    import profiles  # noqa: E402
    from profiles import ProfileError  # noqa: E402
    from relay_client import RelayClient, RelayError  # noqa: E402

WORKER_VERSION = "1.0.0"

EventEmitter = Callable[[dict[str, Any]], None]


def _load_optional_module(name: str) -> Any | None:
    for mod_name in (f"engine.{name}", name):
        try:
            return importlib.import_module(mod_name)
        except ModuleNotFoundError as exc:
            if exc.name in (mod_name, name, "engine"):
                continue
            raise
    return None


def _require_dicom_ingest() -> Any:
    mod = _load_optional_module("dicom_ingest")
    if mod is None:
        raise ImportError("dicom_ingest module is not available in pipeline/engine")
    return mod


def _get_known_tasks() -> list[str]:
    mod = _load_optional_module("bids_schema")
    if mod is None or not hasattr(mod, "KNOWN_TASKS"):
        return []
    known = mod.KNOWN_TASKS
    if isinstance(known, dict):
        return list(known.keys())
    return list(known)


def _require_param(params: dict[str, Any], key: str) -> Any:
    if key not in params:
        raise KeyError(f"Missing required parameter: '{key}'")
    return params[key]


def _make_progress_cb(req_id: Any, emit_event: EventEmitter | None) -> Callable[..., None]:
    def _cb(*args: Any, **kwargs: Any) -> None:
        if emit_event is None:
            return
        if len(args) == 1 and isinstance(args[0], dict):
            payload = dict(args[0])
            stage = str(payload.get("stage", ""))
            fraction = float(payload.get("fraction", 0.0))
            message = str(payload.get("message", ""))
        else:
            stage = str(args[0] if len(args) > 0 else kwargs.get("stage", ""))
            fraction = float(args[1] if len(args) > 1 else kwargs.get("fraction", 0.0))
            message = str(args[2] if len(args) > 2 else kwargs.get("message", ""))
        emit_event(
            {
                "id": req_id,
                "event": "progress",
                "stage": stage,
                "fraction": max(0.0, min(1.0, fraction)),
                "message": message,
            }
        )

    return _cb


def _make_log_cb(req_id: Any, emit_event: EventEmitter | None) -> Callable[[str], None]:
    def _cb(line: str) -> None:
        if emit_event is None or not line:
            return
        emit_event({"id": req_id, "event": "log", "line": str(line)})

    return _cb


def dispatch(
    cmd: str,
    params: dict[str, Any],
    *,
    req_id: Any = None,
    emit_event: EventEmitter | None = None,
    client_factory: Callable[[dict[str, Any]], RelayClient] = RelayClient,
) -> dict[str, Any]:
    """Execute one IPC command and return its result dictionary."""
    if not isinstance(params, dict):
        raise ValueError("'params' must be a JSON object")

    progress_cb = _make_progress_cb(req_id, emit_event)
    log_cb = _make_log_cb(req_id, emit_event)

    if cmd == "ping":
        return {
            "version": WORKER_VERSION,
            "python": platform.python_version(),
            "known_tasks": _get_known_tasks(),
        }

    if cmd == "list_profiles":
        return profiles.list_profiles()

    if cmd == "save_profile":
        profile = _require_param(params, "profile")
        set_active = bool(params.get("set_active", False))
        return profiles.save_profile(profile, set_active=set_active)

    if cmd == "delete_profile":
        profile_id = _require_param(params, "profile_id")
        return profiles.delete_profile(profile_id)

    if cmd == "check_connectivity":
        prof = profiles.get_profile(params.get("profile_id"))
        client = client_factory(prof)
        ingest_mod = _load_optional_module("dicom_ingest")
        finder = getattr(ingest_mod, "find_dcm2niix", None) if ingest_mod is not None else None
        return client.check_connectivity(dcm2niix_finder=finder)

    if cmd == "inspect_raw":
        ingest_mod = _require_dicom_ingest()
        dicom_paths = _require_param(params, "dicom_paths")
        dcm_path = params.get("dcm2niix_path", "")
        if not dcm_path and params.get("profile_id"):
            dcm_path = profiles.get_profile(params.get("profile_id")).get("dcm2niix_path", "")
        return ingest_mod.inspect_raw(
            dicom_paths,
            behavior_path=params.get("behavior_path", ""),
            subject_id=params.get("subject_id", ""),
            session_id=params.get("session_id", "01"),
            population=params.get("population", "stroke"),
            response_hand=params.get("response_hand", "n/a"),
            dcm2niix_path=dcm_path,
            progress_cb=progress_cb,
        )

    if cmd == "inspect_bids":
        ingest_mod = _require_dicom_ingest()
        bids_path = _require_param(params, "bids_path")
        return ingest_mod.inspect_bids(
            bids_path,
            subject_id=params.get("subject_id", ""),
            session_id=params.get("session_id", ""),
            population=params.get("population", "stroke"),
            response_hand=params.get("response_hand", "n/a"),
            progress_cb=progress_cb,
        )

    if cmd == "revalidate_plan":
        ingest_mod = _require_dicom_ingest()
        plan = _require_param(params, "plan")
        return ingest_mod.revalidate_plan(plan)

    if cmd == "stage_bids":
        ingest_mod = _require_dicom_ingest()
        plan = _require_param(params, "plan")
        prof = profiles.get_profile(params.get("profile_id"))
        return ingest_mod.stage_bids(
            plan,
            prof["local_staging_dir"],
            profile_id=prof["id"],
            progress_cb=progress_cb,
        )

    if cmd == "push_staged":
        prof = profiles.get_profile(params.get("profile_id"))
        bundle = _require_param(params, "bundle")
        client = client_factory(prof)
        return client.push_staged(
            bundle,
            progress_cb=progress_cb,
            log_cb=log_cb,
            confirm_new_session=bool(params.get("confirm_new_session", False)),
            overwrite_existing=bool(params.get("overwrite_existing", False)),
        )

    if cmd == "remote_plan":
        prof = profiles.get_profile(params.get("profile_id"))
        subject_id = _require_param(params, "subject_id")
        client = client_factory(prof)
        return client.remote_plan(subject_id)

    if cmd == "list_subjects":
        prof = profiles.get_profile(params.get("profile_id"))
        client = client_factory(prof)
        return {
            "profile_id": prof["id"],
            "subjects": client.list_subjects(),
        }

    if cmd == "start_job":
        prof = profiles.get_profile(params.get("profile_id"))
        subject_id = _require_param(params, "subject_id")
        client = client_factory(prof)
        return client.start_job(
            subject_id,
            lesion_mode=params.get("lesion_mode", "none"),
            fast=bool(params.get("fast", False)),
            reuse_preproc=bool(params.get("reuse_preproc", False)),
            reuse_qc=bool(params.get("reuse_qc", False)),
            total_threads=params.get("total_threads"),
            total_mem_mb=params.get("total_mem_mb"),
            allow_concurrent=bool(params.get("allow_concurrent", False)),
        )

    if cmd == "stop_job":
        prof = profiles.get_profile(params.get("profile_id"))
        subject_id = _require_param(params, "subject_id")
        client = client_factory(prof)
        return client.stop_job(subject_id)

    if cmd == "job_status":
        prof = profiles.get_profile(params.get("profile_id"))
        subject_id = _require_param(params, "subject_id")
        client = client_factory(prof)
        return client.job_status(subject_id)

    if cmd == "tail_log":
        prof = profiles.get_profile(params.get("profile_id"))
        subject_id = _require_param(params, "subject_id")
        lines = params.get("lines", 200)
        client = client_factory(prof)
        return client.tail_log(subject_id, lines=lines)

    if cmd == "upload_reviewed_lesion":
        prof = profiles.get_profile(params.get("profile_id"))
        subject_id = _require_param(params, "subject_id")
        mask_path = _require_param(params, "mask_path")
        client = client_factory(prof)
        return client.upload_reviewed_lesion(
            subject_id,
            mask_path,
            progress_cb=progress_cb,
            log_cb=log_cb,
        )

    if cmd == "sync_results":
        prof = profiles.get_profile(params.get("profile_id"))
        subject_id = params.get("subject_id", "")
        client = client_factory(prof)
        return client.sync_results(
            subject_id=subject_id,
            progress_cb=progress_cb,
            log_cb=log_cb,
            allow_running=bool(params.get("allow_running", False)),
        )

    raise KeyError(f"Unknown command: '{cmd}'")


def _error_payload(exc: BaseException) -> dict[str, str]:
    if isinstance(exc, RelayError):
        return {
            "code": exc.code,
            "message": exc.message,
            "detail": exc.detail,
        }
    if isinstance(exc, ProfileError):
        return {
            "code": "PROFILE_ERROR",
            "message": str(exc),
            "detail": "",
        }
    if isinstance(exc, FileNotFoundError):
        return {
            "code": "NOT_FOUND",
            "message": str(exc),
            "detail": "",
        }
    if isinstance(exc, ValueError):
        return {
            "code": "VALIDATION_ERROR",
            "message": str(exc),
            "detail": "",
        }
    if isinstance(exc, KeyError):
        msg = exc.args[0] if exc.args else str(exc)
        code = "UNKNOWN_COMMAND" if str(msg).startswith("Unknown command:") else "INVALID_PARAMS"
        return {
            "code": code,
            "message": str(msg),
            "detail": "",
        }
    if isinstance(exc, ImportError):
        return {
            "code": "DEPENDENCY_ERROR",
            "message": str(exc),
            "detail": "",
        }
    return {
        "code": "INTERNAL_ERROR",
        "message": str(exc) or exc.__class__.__name__,
        "detail": traceback.format_exc(),
    }


def _write_json_line(stream: TextIO, obj: dict[str, Any]) -> None:
    stream.write(json.dumps(obj, ensure_ascii=False) + "\n")
    stream.flush()


def handle_request_dict(
    request: Any,
    *,
    emit_event: EventEmitter | None = None,
    client_factory: Callable[[dict[str, Any]], RelayClient] = RelayClient,
) -> dict[str, Any]:
    """Process one parsed request object and return the final response envelope."""
    if not isinstance(request, dict):
        return {
            "id": None,
            "ok": False,
            "error": {
                "code": "INVALID_REQUEST",
                "message": "Request must be a JSON object",
                "detail": "",
            },
        }
    req_id = request.get("id")
    cmd = request.get("cmd")
    params = request.get("params")
    if params is None:
        params = {}
    if not isinstance(cmd, str) or not cmd.strip():
        return {
            "id": req_id,
            "ok": False,
            "error": {
                "code": "INVALID_REQUEST",
                "message": "Request missing non-empty 'cmd' string",
                "detail": "",
            },
        }
    try:
        result = dispatch(
            cmd.strip(),
            params,
            req_id=req_id,
            emit_event=emit_event,
            client_factory=client_factory,
        )
        return {"id": req_id, "ok": True, "result": result}
    except Exception as exc:  # noqa: BLE001 - IPC worker must never crash on request error
        return {"id": req_id, "ok": False, "error": _error_payload(exc)}


def serve_loop(
    in_stream: TextIO | None = None,
    out_stream: TextIO | None = None,
    *,
    client_factory: Callable[[dict[str, Any]], RelayClient] = RelayClient,
) -> int:
    """Run the newline-delimited JSON stdin/stdout request loop until EOF."""
    stdin = in_stream or sys.stdin
    stdout = out_stream or sys.stdout

    def _emit(event_obj: dict[str, Any]) -> None:
        _write_json_line(stdout, event_obj)

    for raw_line in stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            _write_json_line(
                stdout,
                {
                    "id": None,
                    "ok": False,
                    "error": {
                        "code": "INVALID_JSON",
                        "message": f"Malformed JSON request: {exc.msg}",
                        "detail": str(exc),
                    },
                },
            )
            continue
        resp = handle_request_dict(req, emit_event=_emit, client_factory=client_factory)
        _write_json_line(stdout, resp)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="worker.py",
        description="fMRIPipeline JSON-line IPC worker and CLI.",
    )
    parser.add_argument(
        "cmd",
        help="Either 'serve' for IPC stdin/stdout loop, or a command name from engine_contract.md.",
    )
    parser.add_argument(
        "--json-params",
        default="{}",
        help="JSON object of command parameters (for single-command CLI mode).",
    )
    parser.add_argument(
        "--id",
        default="cli",
        help="Optional request id tag for CLI mode.",
    )
    args = parser.parse_args(argv)

    if args.cmd == "serve":
        return serve_loop()

    try:
        params = json.loads(args.json_params)
    except json.JSONDecodeError as exc:
        resp = {
            "id": args.id,
            "ok": False,
            "error": {
                "code": "INVALID_JSON",
                "message": f"Invalid --json-params: {exc.msg}",
                "detail": str(exc),
            },
        }
        _write_json_line(sys.stdout, resp)
        return 1

    def _cli_event(event_obj: dict[str, Any]) -> None:
        _write_json_line(sys.stderr, event_obj)

    resp = handle_request_dict(
        {"id": args.id, "cmd": args.cmd, "params": params},
        emit_event=_cli_event,
    )
    _write_json_line(sys.stdout, resp)
    return 0 if resp.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
