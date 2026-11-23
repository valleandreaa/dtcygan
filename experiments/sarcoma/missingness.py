#!/usr/bin/env python
"""Create protected, reproducible missingness datasets for sarcoma DTCyGAN."""


import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


def feature_columns(group: dict[str, Any]) -> list[str]:
    columns: list[str] = []
    for kind in ("numeric", "binary", "categorical"):
        columns.extend(str(value) for value in group.get(kind, []) or [])
    ordinal = group.get("ordinal", {}) or {}
    columns.extend(str(value) for value in ordinal)
    return list(dict.fromkeys(columns))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inject_missingness(
    frame: pd.DataFrame,
    baseline_columns: list[str],
    state_columns: list[str],
    rate: float,
    seed: int,
    patient_id_col: str = "patient_id",
    protected_columns: set[str] | None = None,
) -> tuple:
    if not 0.0 < rate < 1.0:
        raise ValueError("Missingness rate must be strictly between zero and one")
    if patient_id_col not in frame:
        raise ValueError(f"Dataset is missing patient identifier {patient_id_col!r}")

    result = frame.copy()
    rng = np.random.default_rng(seed)
    details: dict[str, Any] = {}
    if protected_columns is None:
        config_path = Path.cwd().joinpath("config", "sarcoma.yaml")
        settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        protected_columns = set(settings["cohort_contract"]["missingness"]["protected_columns"])
    if patient_id_col not in protected_columns:
        raise ValueError("The patient identifier must be protected")

    for column in baseline_columns:
        if column not in result or column in protected_columns:
            continue
        patient_values = (
            result[[patient_id_col, column]]
            .dropna(subset=[column])
            .drop_duplicates(subset=[patient_id_col])
        )
        patient_ids = patient_values[patient_id_col].astype(str).to_numpy()
        n_selected = min(len(patient_ids), int(round(len(patient_ids) * rate)))
        selected = set(rng.choice(patient_ids, size=n_selected, replace=False).tolist())
        before = int(result[column].isna().sum())
        mask = result[patient_id_col].astype(str).isin(selected) & result[column].notna()
        result.loc[mask, column] = np.nan
        details[column] = {
            "scope": "patient",
            "eligible_patients": int(len(patient_ids)),
            "selected_patients": int(n_selected),
            "new_missing_cells": int(result[column].isna().sum() - before),
        }

    for column in state_columns:
        if column not in result or column in protected_columns:
            continue
        candidates = result.index[result[column].notna()].to_numpy()
        n_selected = min(len(candidates), int(round(len(candidates) * rate)))
        selected = rng.choice(candidates, size=n_selected, replace=False)
        before = int(result[column].isna().sum())
        result.loc[selected, column] = np.nan
        details[column] = {
            "scope": "cell",
            "eligible_cells": int(len(candidates)),
            "selected_cells": int(n_selected),
            "new_missing_cells": int(result[column].isna().sum() - before),
        }

    for column in protected_columns & set(frame.columns):
        if not result[column].equals(frame[column]):
            raise AssertionError(f"Protected column changed: {column}")

    return result, details


def prepare(
    source: Path,
    config_path: Path,
    output_root: Path,
    rates: list[float],
    seed: int,
) -> list:
    source = source.resolve()
    config_path = config_path.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    groups = config.get("feature_groups", {}) or {}
    missingness = config.get("cohort_contract", {}).get("missingness")
    if not missingness:
        default_path = Path.cwd().joinpath("config", "sarcoma.yaml")
        defaults = yaml.safe_load(default_path.read_text(encoding="utf-8"))
        missingness = defaults["cohort_contract"]["missingness"]
    protected_columns = set(missingness["protected_columns"])
    baseline_columns = feature_columns(groups.get("baseline", {}) or {})
    state_columns = feature_columns(groups.get("state", {}) or {})
    overlap = set(baseline_columns) & set(state_columns)
    if overlap:
        raise ValueError(f"Features occur in baseline and state groups: {sorted(overlap)}")
    frame = pd.read_csv(source, dtype={"patient_id": "string"})
    output_root.mkdir(parents=True, exist_ok=True)
    source_hash = sha256_file(source)
    manifest: list = []
    for rate in rates:
        label = f"missing_{int(round(rate * 100)):02d}pct"
        output_dir = output_root.joinpath(label)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_frame, details = inject_missingness(
            frame,
            baseline_columns=baseline_columns,
            state_columns=state_columns,
            rate=rate,
            seed=seed,
            protected_columns=protected_columns,
        )
        dataset_path = output_dir.joinpath("person_period.csv")
        output_frame.to_csv(dataset_path, index=False)
        provenance = {
            "label": label,
            "source": str(source),
            "source_sha256": source_hash,
            "config": str(config_path),
            "rate": rate,
            "seed": seed,
            "patient_id_column": "patient_id",
            "protected_columns": sorted(protected_columns),
            "protected_model_features": sorted(
                (set(baseline_columns) | set(state_columns)) & protected_columns
            ),
            "baseline_columns": baseline_columns,
            "state_columns": state_columns,
            "columns": details,
            "output": str(dataset_path.resolve()),
        }
        provenance_path = output_dir.joinpath("provenance.json")
        provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
        manifest.append(provenance)
    output_root.joinpath("manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


