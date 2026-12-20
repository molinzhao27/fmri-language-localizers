"""fMRIPipeline engine package: BIDS schema and DICOM/Stim-PC ingestion."""

from . import bids_schema, dicom_ingest
from .bids_schema import (
    ALL_TASKS,
    BIDSIGNORE,
    DATASET_DESCRIPTION,
    KNOWN_TASKS,
    PARTICIPANTS_JSON,
    REST_TASK,
    TASK_BOLD_JSONS,
    TASK_SPECS,
    bootstrap_rawdata_root,
    normalize_session_id,
    normalize_subject_id,
    upsert_participants_tsv,
    upsert_sessions_tsv,
)
from .dicom_ingest import (
    find_dcm2niix,
    inspect_bids,
    inspect_raw,
    parse_behavior_folder,
    preflight_check,
    revalidate_plan,
    stage_bids,
)

__all__ = [
    "ALL_TASKS",
    "BIDSIGNORE",
    "DATASET_DESCRIPTION",
    "KNOWN_TASKS",
    "PARTICIPANTS_JSON",
    "REST_TASK",
    "TASK_BOLD_JSONS",
    "TASK_SPECS",
    "bids_schema",
    "bootstrap_rawdata_root",
    "dicom_ingest",
    "find_dcm2niix",
    "inspect_bids",
    "inspect_raw",
    "normalize_session_id",
    "normalize_subject_id",
    "parse_behavior_folder",
    "preflight_check",
    "revalidate_plan",
    "stage_bids",
    "upsert_participants_tsv",
    "upsert_sessions_tsv",
]
