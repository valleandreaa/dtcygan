#!/usr/bin/env python
"""Build the fixed 3-month sarcoma cohort and its training weights."""


from copy import deepcopy
from pathlib import Path
import shutil
from typing import Any

import pandas as pd


from src.surgery_rt_cohort import (  # noqa: E402
    build_surgery_rt_cohort,
    configure_preoperative_rt,
    load_causal_config,
    load_patient_records,
    save_surgery_rt_cohort,
)
from weighting import prepare_training_weights  # noqa: E402


def get_path(record: dict[str, Any], path: str) -> Any:
    if path in record:
        return record[path]
    value: Any = record
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def date(value: Any) -> pd.Timestamp:
    if isinstance(value, dict) and "$date" in value:
        value = value["$date"]
    parsed = pd.to_datetime(value, errors="coerce", utc=True)
    if pd.isna(parsed):
        return pd.NaT
    return pd.Timestamp(parsed).tz_localize(None)


def event_date(event: dict[str, Any]) -> pd.Timestamp:
    for name in (
        "date_field",
        "date_pathology_report",
        "radiotherapy_start_date",
        "date_index_surgery",
        "cycle_start_date",
        "date_local_recurrence",
        "date_death",
        "interventional_radiology_date",
    ):
        parsed = date(event.get(name))
        if pd.notna(parsed):
            return parsed
    return pd.NaT


def resolve_time_zero(patient: dict[str, Any], config: dict[str, Any]) -> pd.Timestamp:
    candidates = config.get("time", {}).get("time_zero_candidates", [])
    for candidate in candidates:
        parsed = date(get_path(patient, str(candidate)))
        if pd.notna(parsed):
            return parsed
    return pd.NaT


def source_observation_ranges(patient: dict[str, Any]) -> list:
    ranges: list = []
    episodes = patient.get("episodes", [])
    if not isinstance(episodes, list):
        return ranges
    for episode in episodes:
        if not isinstance(episode, dict):
            continue
        start = date(episode.get("start_date"))
        end = date(episode.get("end_date"))
        if pd.notna(start) and pd.notna(end):
            ranges.append((start, end))
    return ranges


def is_observed(
    start: pd.Timestamp,
    end_exclusive: pd.Timestamp,
    source_ranges: list,
) -> bool:
    return any(source_start < end_exclusive and source_end >= start for source_start, source_end in source_ranges)


def rebin_patient_to_three_months(
    patient: dict[str, Any],
    config: dict[str, Any],
    interval_months: int = None,
    n_intervals: int = None,
) -> dict[str, Any]:
    """Create observed three-month episodes from exact-dated timeline events."""

    result = deepcopy(dict(patient))
    interval_months = interval_months or int(config["time"]["interval_months"])
    n_intervals = n_intervals or int(config["time"]["n_intervals"])
    time_zero = resolve_time_zero(patient, config)
    if pd.isna(time_zero):
        # Preserve the original record so the cohort builder applies its normal
        # missing-time-zero exclusion rather than inventing a date.
        return result
    timeline = patient.get("diagnosis_treatment_sequence", [])
    events = [dict(item) for item in timeline if isinstance(item, dict)] if isinstance(timeline, list) else []
    source_ranges = source_observation_ranges(patient)
    episodes: list = []
    for interval in range(n_intervals):
        start = time_zero + pd.DateOffset(months=interval * interval_months)
        end_exclusive = time_zero + pd.DateOffset(months=(interval + 1) * interval_months)
        if not is_observed(start, end_exclusive, source_ranges):
            continue
        in_interval = [
            event
            for event in events
            if pd.notna(event_date(event)) and start <= event_date(event) < end_exclusive
        ]
        # The source timeline uses sections such as ``follow_up`` for disease
        # status records. The downstream state extractor intentionally reads
        # ``last_status`` from the diagnosis/status container, so classification
        # must follow content as well as the literal section label.
        diagnosis = [
            event
            for event in in_interval
            if str(event.get("section", "")).lower() == "diagnosis"
            or str(event.get("last_status", "")).strip()
        ]
        diagnosis_ids = {id(event) for event in diagnosis}
        treatments = [event for event in in_interval if id(event) not in diagnosis_ids]
        sections = {str(event.get("section", "")).strip().lower().replace("_", "-") for event in treatments}
        episodes.append(
            {
                "episode_id": interval + 1,
                "start_date": start.isoformat(),
                "end_date": (end_exclusive - pd.Timedelta(days=1)).isoformat(),
                "duration_days": int((end_exclusive - start).days),
                "n_interventions": len(in_interval),
                "treatments": treatments,
                "diagnosis": diagnosis,
                "surgery": int("surgery" in sections),
                "chemotherapy": int("systemic-therapy" in sections or "chemotherapy" in sections),
                "radiotherapy": int("radiotherapy" in sections),
                "interventional_radiology": int("interventional-radiology" in sections),
                "metastasis": int("metastasis" in sections),
                "local_recurrence": int("local-recurrence" in sections),
                "final_status": int(any(str(event.get("last_status", "")).strip() for event in diagnosis)),
            }
        )
    result["episodes"] = episodes
    result["analysis_episode_contract"] = {
        "interval_months": interval_months,
        "n_intervals": n_intervals,
        "horizon_months": interval_months * n_intervals,
        "source": "exact_dated_diagnosis_treatment_sequence",
    }
    return result


def reset_output(path: Path, *, overwrite: bool) -> None:
    if path.exists() and any(path.iterdir()):
        if not overwrite:
            raise FileExistsError(f"Output exists: {path}")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def run_experiment(
    source_path: Path,
    causal_config_path: Path,
    training_config_path: Path,
    cohort_output: Path,
    weight_output: Path,
    overwrite: bool,
) -> tuple[Path, Path, Path]:
    reset_output(cohort_output, overwrite=overwrite)
    reset_output(weight_output, overwrite=overwrite)
    base_causal = load_causal_config(causal_config_path)
    configured = configure_preoperative_rt(base_causal)
    records = load_patient_records(source_path)
    rebinned = [rebin_patient_to_three_months(record, configured) for record in records]
    cohort = build_surgery_rt_cohort(rebinned, configured)
    save_surgery_rt_cohort(cohort, cohort_output, configured)
    return prepare_training_weights(
        cohort_output.joinpath("person_period.csv"),
        training_config_path,
        causal_config_path,
        weight_output,
    )


