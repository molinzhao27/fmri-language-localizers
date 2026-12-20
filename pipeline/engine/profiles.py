#!/usr/bin/env python3
"""Dataset profile management for fMRIPipeline.

Stores dataset profiles in:
  ~/Library/Application Support/fMRIPipeline/profiles.json
(overridable via the FMRIPIPELINE_CONFIG_DIR environment variable for testing).

Writes are atomic (temp file in the same directory with 0o600 permissions + os.replace).
"""

from __future__ import annotations

import copy
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

PROFILE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
VALID_TRANSPORT_MODES = frozenset({"relay", "direct"})

STRING_HOST_FIELDS = ("relay_host", "pc_host", "pc_direct_host")
STRING_USER_FIELDS = ("relay_user", "pc_user")
STRING_REMOTE_PATH_FIELDS = (
    "relay_root",
    "relay_code_dir",
    "pc_project_root",
    "pc_software_root",
    "pc_code_dir",
)
STRING_LOCAL_PATH_FIELDS = (
    "local_derivatives_dir",
    "local_staging_dir",
    "dcm2niix_path",
    "viewer_app_path",
)


class ProfileError(ValueError):
    """Raised when a profile is invalid or cannot be loaded/modified."""


def config_dir() -> Path:
    """Return the configuration directory for fMRIPipeline."""
    override = os.environ.get("FMRIPIPELINE_CONFIG_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / "Library" / "Application Support" / "fMRIPipeline"


def profiles_path() -> Path:
    """Return the path to profiles.json."""
    return config_dir() / "profiles.json"


def _expand_local_path(value: str) -> str:
    """Expand ~ on non-empty local paths and strip redundant trailing slashes."""
    if not value:
        return ""
    expanded = os.path.expanduser(value)
    if expanded != "/":
        expanded = expanded.rstrip("/")
    return expanded


def _normalize_remote_path(value: str) -> str:
    """Strip redundant trailing slashes from remote paths while preserving '/'."""
    if not value:
        return ""
    if value != "/":
        return value.rstrip("/")
    return value


def _check_no_control_chars(field: str, value: str) -> None:
    for ch in value:
        code = ord(ch)
        if code < 32 or code == 127:
            raise ProfileError(f"Profile field '{field}' contains invalid control characters")


def _check_host_field(field: str, value: str, required: bool) -> str:
    if not isinstance(value, str):
        raise ProfileError(f"Profile field '{field}' must be a string")
    value = value.strip()
    _check_no_control_chars(field, value)
    if required and not value:
        raise ProfileError(f"Profile field '{field}' is required")
    if value:
        if any(ch.isspace() for ch in value):
            raise ProfileError(f"Profile field '{field}' must not contain whitespace")
        if value.startswith("-"):
            raise ProfileError(f"Profile field '{field}' must not start with '-'")
    return value


def _check_user_field(field: str, value: str) -> str:
    if not isinstance(value, str):
        raise ProfileError(f"Profile field '{field}' must be a string")
    value = value.strip()
    _check_no_control_chars(field, value)
    if value:
        if any(ch.isspace() for ch in value):
            raise ProfileError(f"Profile field '{field}' must not contain whitespace")
        if value.startswith("-") or "@" in value:
            raise ProfileError(f"Profile field '{field}' contains invalid characters")
    return value


def _check_path_field(field: str, value: str, required: bool, local: bool) -> str:
    if not isinstance(value, str):
        raise ProfileError(f"Profile field '{field}' must be a string")
    _check_no_control_chars(field, value)
    value = value.strip()
    if required and not value:
        raise ProfileError(f"Profile field '{field}' is required")
    if local:
        return _expand_local_path(value)
    return _normalize_remote_path(value)


def default_profiles() -> list[dict[str, Any]]:
    """Return the built-in default dataset profiles."""
    staging_dir = _expand_local_path("~/Library/Caches/fMRIPipeline/staging")
    return [
        {
            "id": "patients",
            "name": "Patients (Clinical / Stroke)",
            "default_population": "stroke",
            "default_lesion": True,
            "transport_mode": "relay",
            "relay_host": "100.112.173.61",
            "relay_user": "molin",
            "relay_root": "/Users/molin/fmri-datasets/patients",
            "relay_code_dir": "/Users/molin/.t3/projects/fmri/code",
            "pc_host": "molinpc-lan",
            "pc_direct_host": "molinpc",
            "pc_user": "molin",
            "pc_project_root": "/mnt/bigd/patients",
            "pc_software_root": "/mnt/bigd/fMRI",
            "pc_code_dir": "/mnt/bigd/fMRI/code",
            "local_derivatives_dir": _expand_local_path("~/Documents/fMRI/derivatives-patients"),
            "local_staging_dir": staging_dir,
            "dcm2niix_path": "",
            "viewer_app_path": "/Applications/fMRIViewer.app",
            "total_threads": 16,
            "total_mem_mb": 28000,
        },
        {
            "id": "controls",
            "name": "Controls / Pilot (NNC)",
            "default_population": "nnc",
            "default_lesion": False,
            "transport_mode": "relay",
            "relay_host": "100.112.173.61",
            "relay_user": "molin",
            "relay_root": "/Users/molin/.t3/projects/fmri",
            "relay_code_dir": "/Users/molin/.t3/projects/fmri/code",
            "pc_host": "molinpc-lan",
            "pc_direct_host": "molinpc",
            "pc_user": "molin",
            "pc_project_root": "/mnt/bigd/fMRI",
            "pc_software_root": "/mnt/bigd/fMRI",
            "pc_code_dir": "/mnt/bigd/fMRI/code",
            "local_derivatives_dir": _expand_local_path("~/Documents/fMRI/derivatives"),
            "local_staging_dir": staging_dir,
            "dcm2niix_path": "",
            "viewer_app_path": "/Applications/fMRIViewer.app",
            "total_threads": 16,
            "total_mem_mb": 28000,
        },
    ]


def validate_profile(profile: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a dataset profile dict, returning a clean copy."""
    if not isinstance(profile, dict):
        raise ProfileError("Profile must be a JSON object")

    raw_id = profile.get("id")
    if not isinstance(raw_id, str) or not PROFILE_ID_RE.match(raw_id):
        raise ProfileError(
            "Profile 'id' must match ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"
        )

    raw_name = profile.get("name")
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise ProfileError("Profile 'name' must be a non-empty string")
    _check_no_control_chars("name", raw_name)
    name = raw_name.strip()

    raw_pop = profile.get("default_population", "stroke")
    if not isinstance(raw_pop, str) or not raw_pop.strip():
        raise ProfileError("Profile 'default_population' must be a non-empty string")
    _check_no_control_chars("default_population", raw_pop)
    default_population = raw_pop.strip()

    default_lesion = profile.get("default_lesion", False)
    if not isinstance(default_lesion, bool):
        raise ProfileError("Profile 'default_lesion' must be a boolean")

    transport_mode = profile.get("transport_mode", "relay")
    if not isinstance(transport_mode, str) or transport_mode not in VALID_TRANSPORT_MODES:
        raise ProfileError(
            f"Profile 'transport_mode' must be one of {sorted(VALID_TRANSPORT_MODES)}"
        )

    is_relay = transport_mode == "relay"

    relay_host = _check_host_field("relay_host", profile.get("relay_host", ""), required=is_relay)
    relay_user = _check_user_field("relay_user", profile.get("relay_user", ""))
    relay_root = _check_path_field("relay_root", profile.get("relay_root", ""), required=is_relay, local=False)
    relay_code_dir = _check_path_field(
        "relay_code_dir", profile.get("relay_code_dir", ""), required=is_relay, local=False
    )

    pc_host = _check_host_field("pc_host", profile.get("pc_host", ""), required=is_relay)
    pc_direct_host = _check_host_field(
        "pc_direct_host", profile.get("pc_direct_host", ""), required=not is_relay and not pc_host
    )
    if not is_relay and not pc_direct_host and not pc_host:
        raise ProfileError("Profile requires 'pc_direct_host' (or 'pc_host') in direct mode")

    pc_user = _check_user_field("pc_user", profile.get("pc_user", ""))
    pc_project_root = _check_path_field(
        "pc_project_root", profile.get("pc_project_root", ""), required=True, local=False
    )
    pc_software_root = _check_path_field(
        "pc_software_root", profile.get("pc_software_root", ""), required=True, local=False
    )
    pc_code_dir = _check_path_field(
        "pc_code_dir", profile.get("pc_code_dir", ""), required=True, local=False
    )

    local_derivatives_dir = _check_path_field(
        "local_derivatives_dir", profile.get("local_derivatives_dir", ""), required=True, local=True
    )
    local_staging_dir = _check_path_field(
        "local_staging_dir",
        profile.get("local_staging_dir", "~/Library/Caches/fMRIPipeline/staging"),
        required=True,
        local=True,
    )
    dcm2niix_path = _check_path_field(
        "dcm2niix_path", profile.get("dcm2niix_path", ""), required=False, local=True
    )
    viewer_app_path = _check_path_field(
        "viewer_app_path",
        profile.get("viewer_app_path", "/Applications/fMRIViewer.app"),
        required=False,
        local=True,
    )

    total_threads = profile.get("total_threads", 16)
    if not isinstance(total_threads, int) or isinstance(total_threads, bool) or total_threads <= 0:
        raise ProfileError("Profile 'total_threads' must be a positive integer")

    total_mem_mb = profile.get("total_mem_mb", 28000)
    if not isinstance(total_mem_mb, int) or isinstance(total_mem_mb, bool) or total_mem_mb <= 0:
        raise ProfileError("Profile 'total_mem_mb' must be a positive integer")

    return {
        "id": raw_id,
        "name": name,
        "default_population": default_population,
        "default_lesion": default_lesion,
        "transport_mode": transport_mode,
        "relay_host": relay_host,
        "relay_user": relay_user,
        "relay_root": relay_root,
        "relay_code_dir": relay_code_dir,
        "pc_host": pc_host,
        "pc_direct_host": pc_direct_host,
        "pc_user": pc_user,
        "pc_project_root": pc_project_root,
        "pc_software_root": pc_software_root,
        "pc_code_dir": pc_code_dir,
        "local_derivatives_dir": local_derivatives_dir,
        "local_staging_dir": local_staging_dir,
        "dcm2niix_path": dcm2niix_path,
        "viewer_app_path": viewer_app_path,
        "total_threads": total_threads,
        "total_mem_mb": total_mem_mb,
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON to path with 0o600 permissions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.tmp-", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _validate_store(raw: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ProfileError("Profile store must be a JSON object")
    raw_profiles = raw.get("profiles")
    if not isinstance(raw_profiles, list) or not raw_profiles:
        raise ProfileError("Profile store must contain a non-empty 'profiles' list")
    validated: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw_profiles:
        prof = validate_profile(item)
        if prof["id"] in seen:
            raise ProfileError(f"Duplicate profile id: {prof['id']}")
        seen.add(prof["id"])
        validated.append(prof)
    active = raw.get("active_profile_id")
    if not isinstance(active, str) or active not in seen:
        active = validated[0]["id"]
    return {"profiles": validated, "active_profile_id": active}


def load_store() -> dict[str, Any]:
    """Load the profile store, initializing built-in defaults on first run."""
    path = profiles_path()
    if not path.exists():
        defaults = default_profiles()
        store = {"profiles": [validate_profile(p) for p in defaults], "active_profile_id": defaults[0]["id"]}
        _atomic_write_json(path, store)
        return copy.deepcopy(store)

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ProfileError(f"Corrupt profiles.json at {path}: {exc}") from exc
    return _validate_store(raw)


def save_store(store: dict[str, Any]) -> dict[str, Any]:
    """Validate and atomically save the profile store."""
    validated = _validate_store(store)
    _atomic_write_json(profiles_path(), validated)
    return copy.deepcopy(validated)


def list_profiles() -> dict[str, Any]:
    """Return {'profiles': [...], 'active_profile_id': '...'}."""
    return load_store()


def get_profile(profile_id: str | None = None) -> dict[str, Any]:
    """Fetch a profile by id, or the active profile if profile_id is None/empty."""
    store = load_store()
    target_id = (profile_id or "").strip() or store["active_profile_id"]
    for prof in store["profiles"]:
        if prof["id"] == target_id:
            return copy.deepcopy(prof)
    raise ProfileError(f"Unknown profile id: {target_id}")


def save_profile(profile: dict[str, Any], set_active: bool = False) -> dict[str, Any]:
    """Insert or update a profile and persist atomically."""
    validated = validate_profile(profile)
    store = load_store()
    profiles = store["profiles"]
    replaced = False
    for idx, existing in enumerate(profiles):
        if existing["id"] == validated["id"]:
            profiles[idx] = validated
            replaced = True
            break
    if not replaced:
        profiles.append(validated)
    if set_active:
        store["active_profile_id"] = validated["id"]
    saved = save_store(store)
    return {
        "profile": copy.deepcopy(validated),
        "profiles": saved["profiles"],
        "active_profile_id": saved["active_profile_id"],
    }


def delete_profile(profile_id: str) -> dict[str, Any]:
    """Delete a profile by id, refusing to remove the last remaining profile."""
    if not isinstance(profile_id, str) or not profile_id.strip():
        raise ProfileError("profile_id must be a non-empty string")
    store = load_store()
    remaining = [p for p in store["profiles"] if p["id"] != profile_id]
    if len(remaining) == len(store["profiles"]):
        raise ProfileError(f"Unknown profile id: {profile_id}")
    if not remaining:
        raise ProfileError("Cannot delete the last remaining profile")
    active = store["active_profile_id"]
    if active == profile_id:
        active = remaining[0]["id"]
    saved = save_store({"profiles": remaining, "active_profile_id": active})
    return {
        "profiles": saved["profiles"],
        "active_profile_id": saved["active_profile_id"],
    }
