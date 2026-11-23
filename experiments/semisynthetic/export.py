"""Export T4 semi-synthetic MIMIC sequences for unmodified DTCyGAN training.

The source pickle is produced by ``gen_synthetic_mimic.py``. Observed MIMIC
covariates, time-varying treatment assignments, and factual outcomes become
DTCyGAN training records. The known potential outcomes are retained in a
separate field that DTCyGAN's dataset loader ignores.
"""


import json
import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np
import yaml


config_path = Path.cwd().joinpath("config", "semisynthetic.yaml")


def json_yaml_compatible(value: Any, *, indent: int = None) -> str:
    """Serialize JSON numbers in a form that PyYAML also types as numeric."""

    serialized = json.dumps(value, indent=indent, allow_nan=False)
    # PyYAML 1.1 treats JSON's valid ``4e-05`` spelling as a string. Adding a
    # decimal point keeps valid JSON and makes yaml.safe_load return a float.
    return re.sub(
        r"(?<![\w.])(-?\d+)([eE][+-]\d+)",
        r"\1.0\2",
        serialized,
    )


def finite_number(value: Any, *, field: str) -> float:
    array = np.asarray(value, dtype=float)
    if array.size != 1:
        raise ValueError(f"{field!r} must be scalar; observed shape {array.shape}")
    result = float(array.reshape(-1)[0])
    if not np.isfinite(result):
        raise ValueError(f"{field!r} must be finite")
    return result


def sequence(value: Any, *, field: str) -> list[float]:
    array = np.asarray(value, dtype=float).reshape(-1)
    if not len(array):
        raise ValueError(f"{field!r} must contain at least one timestamp")
    if not np.isfinite(array).all():
        raise ValueError(f"{field!r} contains a non-finite value")
    return [float(item) for item in array]


def potential_outcomes(
    treatment: list[int],
    factual: list[float],
    counterfactual: list[float],
) -> tuple:
    """Recover Y(0) and Y(1) from T4's factual/counterfactual storage."""

    y0: list[float] = []
    y1: list[float] = []
    for assigned, observed, alternative in zip(treatment, factual, counterfactual):
        if assigned == 0:
            y0.append(float(observed))
            y1.append(float(alternative))
        elif assigned == 1:
            y0.append(float(alternative))
            y1.append(float(observed))
        else:
            raise ValueError(f"Treatment must be binary, observed {assigned!r}")
    return y0, y1


def explicit_split_labels(
    n_patients: int,
    seed: int,
    train_fraction: float = None,
    validation_fraction: float = None,
) -> list[str]:
    """Create deterministic, non-overlapping patient-level splits."""

    if train_fraction is None or validation_fraction is None:
        split = yaml.safe_load(config_path.read_text(encoding="utf-8"))["split"]
        train_fraction = (
            split["export_train_fraction"] if train_fraction is None else train_fraction
        )
        validation_fraction = (
            split["export_validation_fraction"]
            if validation_fraction is None
            else validation_fraction
        )
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("train and validation fractions must lie in (0, 1)")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Explicit splits must leave a non-empty test fraction")
    if n_patients < 3:
        raise ValueError("Explicit train/validation/test splitting needs at least 3 patients")

    train_count = int(n_patients * train_fraction)
    validation_count = int(n_patients * validation_fraction)
    test_count = n_patients - train_count - validation_count
    if min(train_count, validation_count, test_count) <= 0:
        raise ValueError("Every explicit split must contain at least one patient")

    labels = np.empty(n_patients, dtype=object)
    permutation = np.random.default_rng(seed).permutation(n_patients)
    validation_end = train_count + validation_count
    labels[permutation[:train_count]] = "train"
    labels[permutation[train_count:validation_end]] = "validation"
    labels[permutation[validation_end:]] = "test"
    return [str(label) for label in labels]


def build_dtcygan_dataset(
    data: dict,
    features: list[str],
    timesteps: int = ...,
    demographics: list[str] = None,
    conditioning_contract: str = "time_local",
    split_seed: int = None,
    external_truth: dict = None,
    split_assignments: dict[str, str] = None,
) -> dict[str, Any]:
    """Convert T4 MIMIC records to DTCyGAN's temporal patient JSON format."""

    # Explicit None still means export every available timestep.
    settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    export_defaults = settings["export_defaults"]
    timesteps = export_defaults["timesteps"] if timesteps is Ellipsis else timesteps
    demographics = settings["features"]["static"] if demographics is None else demographics
    training_treatment_features = tuple(settings["features"]["treatment"])
    if not data:
        raise ValueError("The T4 semi-synthetic pickle contains no patients")
    feature_names = [str(name) for name in features]
    demographic_names = [str(name) for name in demographics]
    if not feature_names:
        raise ValueError("header.pkl contains no temporal features")
    if len(set([*feature_names, *demographic_names])) != len(
        [*feature_names, *demographic_names]
    ):
        raise ValueError("Temporal feature and demographic names must be unique")
    if timesteps is not None and timesteps <= 0:
        raise ValueError("timesteps must be positive when provided")

    if split_assignments is not None:
        source_ids = [str(value) for value in data]
        if set(split_assignments) != set(source_ids):
            raise ValueError("Split manifest IDs do not exactly match the source pickle")
        split_labels = [str(split_assignments[source_id]) for source_id in source_ids]
        if set(split_labels) != {"train", "validation", "test"}:
            raise ValueError("Split manifest must contain train, validation, and test")
    else:
        split_labels = (
            explicit_split_labels(len(data), seed=split_seed)
            if split_seed is not None
            else [None] * len(data)
        )

    patients: list = []
    exported_lengths: list[int] = []
    for patient_index, (source_patient_id, datum) in enumerate(data.items(), start=1):
        required = [
            *feature_names,
            *demographic_names,
            "treatment",
            "outcome",
        ]
        missing = [name for name in required if name not in datum]
        if missing:
            raise ValueError(f"T4 patient {patient_index} is missing fields: {missing}")

        treatment_raw = sequence(datum["treatment"], field="treatment")
        treatment = [int(value) for value in treatment_raw]
        if any(value not in (0, 1) for value in treatment):
            raise ValueError("T4 treatment sequence must be binary")

        outcome = np.asarray(datum["outcome"], dtype=float)
        if outcome.ndim == 2 and outcome.shape[0] == 2:
            factual = sequence(outcome[0], field="outcome factual")
            counterfactual = sequence(outcome[1], field="outcome counterfactual")
            y0, y1 = potential_outcomes(treatment, factual, counterfactual)
        elif outcome.ndim == 1 and external_truth is not None:
            source_key = str(source_patient_id)
            if source_key not in external_truth:
                raise ValueError(f"External truth is missing source patient {source_key}")
            factual = sequence(outcome, field="outcome factual")
            y0 = sequence(external_truth[source_key]["y0"], field="truth y0")
            y1 = sequence(external_truth[source_key]["y1"], field="truth y1")
            counterfactual = [
                y0[index] if assigned == 1 else y1[index]
                for index, assigned in enumerate(treatment)
            ]
        else:
            raise ValueError(
                "T4 outcome must be legacy (2, timestamps), or factual-only with external_truth"
            )

        feature_sequences = {
            name: sequence(datum[name], field=name) for name in feature_names
        }
        available_lengths = {
            len(treatment),
            len(factual),
            len(counterfactual),
            *(len(values) for values in feature_sequences.values()),
        }
        if len(available_lengths) != 1:
            raise ValueError(
                f"T4 patient {patient_index} has inconsistent temporal lengths: "
                f"{sorted(available_lengths)}"
            )
        available = available_lengths.pop()
        length = min(available, timesteps) if timesteps is not None else available
        exported_lengths.append(length)
        treatment = treatment[:length]
        factual = factual[:length]
        counterfactual = counterfactual[:length]
        y0 = y0[:length]
        y1 = y1[:length]

        patient_id = f"MIMIC_SS_{patient_index:06d}"
        static = {
            name: finite_number(datum[name], field=name)
            for name in demographic_names
        }
        clinical_records: list = []
        treatment_records: list = []
        actual_treatment_records: list = []
        truth_records: list = []
        for timestamp in range(length):
            clinical_record = {
                name: feature_sequences[name][timestamp]
                for name in feature_names
            }
            clinical_record.update(static)
            clinical_record.update({"_id": patient_id, "timestep": timestamp})
            clinical_records.append(clinical_record)
            treatment_records.append(
                {
                    "temporal_treatment": treatment[timestamp],
                    "outcome_factual": factual[timestamp],
                    "_id": patient_id,
                    "timestep": timestamp,
                }
            )
            actual_treatment_records.append(
                {
                    "temporal_treatment": treatment[timestamp],
                    "_id": patient_id,
                    "timestep": timestamp,
                }
            )
            truth_records.append(
                {
                    "timestep": timestamp,
                    "treatment": treatment[timestamp],
                    "y0": y0[timestamp],
                    "y1": y1[timestamp],
                    "ite": y1[timestamp] - y0[timestamp],
                }
            )

        patient_record = {
            "patient_id": patient_id,
            "clinical": clinical_records,
            "treatment": treatment_records,
            "actual_treatment": actual_treatment_records,
            # Removed into a separate artifact in leakage-free export mode.
            "counterfactual_truth": truth_records,
        }
        split_label = split_labels[patient_index - 1]
        if split_label is not None:
            patient_record["split"] = split_label
        patients.append(patient_record)

    return {
        "metadata": {
            "format": "dtcygan-temporal-v1",
            "source": "T4 semi-synthetic MIMIC",
            "n_patients": len(patients),
            "sequence_length": max(exported_lengths),
            "min_sequence_length": min(exported_lengths),
            "requested_timesteps": timesteps,
            "clinical_features": [*feature_names, *demographic_names],
            "training_treatment_features": list(training_treatment_features),
            "conditioning": "time_local",
            "truth_field": "patients[].counterfactual_truth",
            "truth_definition": "ite = Y(1) - Y(0)",
            "truth_excluded_from_training": True,
            "patient_identifiers": "sequential export identifiers; source IDs omitted",
            "split_counts": {
                name: sum(patient.get("split") == name for patient in patients)
                for name in ("train", "validation", "test")
            }
            if split_seed is not None or split_assignments is not None
            else None,
        },
        "patients": patients,
    }


def build_dtcygan_config(
    features: list[str],
    sequence_length: int,
    demographics: list[str] = None,
    seed: int = None,
    batch_size: int = None,
) -> dict[str, Any]:
    """Return a DTCyGAN config specialized to the exported MIMIC features."""

    settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    export_defaults = settings["export_defaults"]
    demographics = settings["features"]["static"] if demographics is None else demographics
    seed = export_defaults["seed"] if seed is None else seed
    batch_size = export_defaults["batch_size"] if batch_size is None else batch_size
    training_treatment_features = tuple(settings["features"]["treatment"])
    return {
        "seq_len": int(sequence_length),
        "batch_size": int(batch_size),
        "epochs": settings["training"]["epochs"],
        "generator_lr": settings["training"]["generator_lr"],
        "discriminator_lr": settings["training"]["discriminator_lr"],
        "beta1": settings["training"]["beta1"],
        "beta2": settings["training"]["beta2"],
        "cycle_weight": settings["training"]["cycle_weight"],
        "identity_weight": settings["training"]["identity_weight"],
        "generator_hidden": settings["training"]["generator_hidden"],
        "discriminator_hidden": settings["training"]["discriminator_hidden"],
        "layers": settings["training"]["layers"],
        "seed": int(seed),
        "device": None,
        "adv_loss": "lsgan",
        "criterion": "l1",
        "counterfactual_mode": "temporal_step_flip",
        "factual_weight": settings["training"]["factual_weight"],
        "condition_weight": settings["training"]["condition_weight"],
        "conditioning_feature": "temporal_treatment",
        "conditioning_contract": "time_local",
        "broadcast_actual_treatment": False,
        "require_explicit_splits": True,
        "causal_weighting": {"enabled": False},
        "clinical_features": {
            "numeric": [
                *[str(name) for name in features],
                *[str(name) for name in demographics],
            ],
            "one_hot": [],
            "ordinal": {},
        },
        "treatment_features": {
            "numeric": list(training_treatment_features),
            "one_hot": [],
            "ordinal": {},
        },
    }


def export_files(
    input_path: Path,
    header_path: Path,
    output_path: Path,
    config_output_path: Path,
    timesteps: int = ...,
    seed: int = None,
    split_seed: int = None,
    truth_output_path: Path = None,
    batch_size: int = None,
    source_truth_path: Path = None,
    split_manifest_path: Path = None,
) -> dict[str, Any]:
    # Ellipsis distinguishes an omitted default from explicit None.
    export_defaults = yaml.safe_load(config_path.read_text(encoding="utf-8"))["export_defaults"]
    timesteps = export_defaults["timesteps"] if timesteps is Ellipsis else timesteps
    seed = export_defaults["seed"] if seed is None else seed
    split_seed = export_defaults["split_seed"] if split_seed is None else split_seed
    batch_size = export_defaults["batch_size"] if batch_size is None else batch_size
    with Path(input_path).open("rb") as handle:
        data = pickle.load(handle)
    with Path(header_path).open("rb") as handle:
        features = pickle.load(handle)
    external_truth = None
    if source_truth_path is not None:
        source_truth_payload = json.loads(Path(source_truth_path).read_text())
        external_truth = {
            str(row["source_patient_id"]): row
            for row in source_truth_payload["patients"]
        }
    split_assignments = None
    if split_manifest_path is not None:
        split_payload = json.loads(Path(split_manifest_path).read_text())
        split_assignments = {
            str(row["source_patient_id"]): str(row["split"])
            for row in split_payload["patients"]
        }

    dataset = build_dtcygan_dataset(
        data,
        features,
        timesteps=timesteps,
        conditioning_contract="time_local",
        split_seed=split_seed if split_assignments is None else None,
        external_truth=external_truth,
        split_assignments=split_assignments,
    )

    truth_patients = [
        {
            "patient_id": patient["patient_id"],
            "split": patient["split"],
            "counterfactual_truth": patient.pop("counterfactual_truth"),
        }
        for patient in dataset["patients"]
    ]
    truth_payload = {
        "metadata": {
            "source": dataset["metadata"]["source"],
            "n_patients": dataset["metadata"]["n_patients"],
            "sequence_length": dataset["metadata"]["sequence_length"],
            "split_counts": dataset["metadata"]["split_counts"],
            "training_dataset_contains_truth": False,
        },
        "patients": truth_patients,
    }
    truth_output = Path(truth_output_path)
    truth_output.parent.mkdir(parents=True, exist_ok=True)
    truth_output.write_text(
        json.dumps(truth_payload, separators=(",", ":"), allow_nan=False),
        encoding="utf-8",
    )
    dataset["metadata"]["truth_field"] = None
    dataset["metadata"]["truth_definition"] = None
    dataset["metadata"]["truth_location"] = "external evaluation artifact"
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(dataset, separators=(",", ":"), allow_nan=False),
        encoding="utf-8",
    )

    config = build_dtcygan_config(
        features,
        int(dataset["metadata"]["sequence_length"]),
        seed=seed,
        batch_size=batch_size,
    )
    config_output = Path(config_output_path)
    config_output.parent.mkdir(parents=True, exist_ok=True)
    # JSON is valid YAML, so DTCyGAN's YAML loader accepts this directly while
    # T4 does not need an additional PyYAML dependency.
    config_output.write_text(
        json_yaml_compatible(config, indent=2), encoding="utf-8"
    )

    return dataset["metadata"]


