"""Evaluate a trained DTCyGAN against fully synthetic temporal ground truth.

The evaluator is specific to the JSON produced by export.py. Counterfactual
truth is used only here, after training, and evaluation defaults to the
checkpoint's held-out patients.
"""

import csv
import json
import math
from pathlib import Path

import matplotlib
import numpy as np
import torch
from scipy.stats import wasserstein_distance

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt

from src.training import (
    Config,
    SyntheticSequenceDataset,
    build_clinical_generator,
    resolve_device,
)


def resolve_checkpoint(checkpoint: str) -> Path:
    return Path(checkpoint)


def load_payload(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_external_truth(path: Path) -> dict:
    patients = load_payload(path)["patients"]
    truth_by_patient = {}
    errors = []
    for patient in patients:
        patient_id = patient.get("patient_id")
        patient_truth = patient.get("counterfactual_truth")
        if patient_id is None:
            errors.append("patient without patient_id")
            continue
        patient_id = str(patient_id)
        if patient_id in truth_by_patient:
            errors.append(f"duplicate patient_id {patient_id}")
        elif not patient_truth:
            errors.append(f"missing counterfactual truth for {patient_id}")
        else:
            truth_by_patient[patient_id] = patient
    if errors:
        raise ValueError("Invalid oracle truth: " + "; ".join(errors))
    return truth_by_patient


def validate_oracle_truth(
    truth_by_patient: dict,
    dataset: SyntheticSequenceDataset,
) -> None:
    errors = []
    dataset_ids = set(dataset.patient_ids)
    dataset_by_id = dict(zip(dataset.patient_ids, dataset.patients))
    truth_ids = set(truth_by_patient)
    if truth_ids != dataset_ids:
        missing = sorted(dataset_ids - truth_ids)
        unexpected = sorted(truth_ids - dataset_ids)
        errors.append(f"patient IDs differ (missing={missing}, unexpected={unexpected})")

    for patient_id in sorted(dataset_ids & truth_ids):
        patient = dataset_by_id[patient_id]
        truth_patient = truth_by_patient[patient_id]
        expected_split = patient.get("split")
        truth_split = truth_patient.get("split")
        if truth_split is not None and truth_split != expected_split:
            errors.append(f"split mismatch for {patient_id}")
        timestamps = {
            int(record["timestep"])
            for record in truth_patient["counterfactual_truth"]
        }
        expected_timestamps = set(range(dataset.seq_len))
        if timestamps != expected_timestamps:
            errors.append(f"incomplete timeline for {patient_id}")

    if errors:
        raise ValueError("Invalid oracle truth: " + "; ".join(errors))


def load_bundle(
    checkpoint_path: Path,
    payload: dict,
    desired_device: str | None,
) -> tuple:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = Config.from_dict(checkpoint["config"])
    metadata = checkpoint.get("metadata") or {}

    dataset = SyntheticSequenceDataset(
        payload,
        config.seq_len,
        spec_clinical=metadata.get("clinical_feature_spec"),
        spec_treatment=metadata.get("treatment_feature_spec"),
        broadcast_actual_treatment=config.broadcast_actual_treatment,
    )

    device = resolve_device(desired_device or config.device)
    generator = build_clinical_generator(config, dataset).to(device)
    generator.load_state_dict(checkpoint["Gx"])
    generator.eval()

    return config, metadata, checkpoint, dataset, generator, device


def build_feature_contract(
    config: Config,
    dataset: SyntheticSequenceDataset,
) -> dict:
    """Describe the exact feature routing and tensor widths used by DTCyGAN."""

    clinical = dataset.clin_columns
    treatment = dataset.treat_columns
    condition = dataset.cond_columns
    temporal = [name for name in clinical if name.startswith("x_")]
    static = [name for name in clinical if name.startswith("static_")]
    conditioning = (
        [config.conditioning_feature] if config.conditioning_feature else []
    )

    features = {
        "clinical_temporal": temporal,
        "clinical_static_repeated_each_step": static,
        "clinical_other": [
            name for name in clinical if name not in {*temporal, *static}
        ],
        "treatment_domain_targets": treatment,
        "conditioning": condition,
    }
    tensors = {
        "x_clin": ["batch", dataset.seq_len, dataset.clin_dim],
        "mask_clin": ["batch", dataset.seq_len, dataset.clin_dim],
        "x_treat": ["batch", dataset.seq_len, dataset.treat_dim],
        "mask_treat": ["batch", dataset.seq_len, dataset.treat_dim],
        "actual_treatment": ["batch", dataset.seq_len, dataset.cond_dim],
        "mask_actual": ["batch", dataset.seq_len, dataset.cond_dim],
    }

    loss_routing = {
        "factual": treatment,
        "conditioning": conditioning,
        "cycle": treatment,
        "identity": treatment,
        "adversarial": [*clinical, *treatment, *condition],
    }

    contract = {
        "sequence_length": dataset.seq_len,
        "include_missingness_indicators": config.include_missingness_indicators,
        "features": features,
        "tensors": tensors,
        "components": build_component_contracts(config, dataset),
        "loss_feature_routing": loss_routing,
    }
    return contract


def build_component_contracts(
    config: Config,
    dataset: SyntheticSequenceDataset,
) -> dict:
    multiplier = 2 if config.include_missingness_indicators else 1
    clinical = dataset.clin_columns
    treatment = dataset.treat_columns
    condition = dataset.cond_columns
    mask_inputs = config.include_missingness_indicators

    gx = {
        "value_inputs": [*clinical, *condition],
        "mask_inputs": mask_inputs,
        "effective_input_channels_per_step": (
            dataset.clin_dim + dataset.cond_dim
        ) * multiplier,
        "outputs": treatment,
        "output_channels_per_step": dataset.treat_dim,
        "recursively_generates_clinical_state": config.recursive_state_generation,
        "generated_state_features": dataset.state_columns,
        "forecast_start": dataset.forecast_start,
    }
    gx["value_inputs_by_tensor"] = {
        "x_clin": clinical,
        "actual_treatment": condition,
    }

    gy = {
        "value_inputs": [
            *[f"generated::{name}" for name in treatment],
            *condition,
        ],
        "mask_inputs": mask_inputs,
        "effective_input_channels_per_step": (
            dataset.treat_dim + dataset.cond_dim
        ) * multiplier,
        "outputs": [f"reconstructed::{name}" for name in treatment],
        "output_channels_per_step": dataset.treat_dim,
        "does_not_reconstruct_clinical_features": True,
    }
    gy["value_inputs_by_tensor"] = {
        "generated_x_treat": treatment,
        "actual_treatment": condition,
    }

    discriminator_width = (
        dataset.clin_dim + dataset.treat_dim + dataset.cond_dim
    ) * multiplier
    discriminator_inputs = [*clinical, *treatment, *condition]

    dx = {
        "value_inputs": discriminator_inputs,
        "mask_inputs": mask_inputs,
        "effective_input_channels_per_step": discriminator_width,
        "output": "one patient-sequence score",
    }
    dx["value_inputs_by_tensor"] = {
        "x_clin": clinical,
        "real_or_generated_x_treat": treatment,
        "actual_or_counterfactual_treatment": condition,
    }

    dy = {
        "value_inputs": discriminator_inputs,
        "mask_inputs": mask_inputs,
        "effective_input_channels_per_step": discriminator_width,
        "output": "one patient-sequence score",
    }
    dy["value_inputs_by_tensor"] = {
        "x_clin": clinical,
        "real_or_reconstructed_x_treat": treatment,
        "actual_treatment": condition,
    }

    return {"Gx": gx, "Gy": gy, "Dx": dx, "Dy": dy}


def safe_correlation(left: np.ndarray, right: np.ndarray) -> float:
    left = left.ravel()
    right = right.ravel()
    if len(left) < 2 or np.std(left) == 0 or np.std(right) == 0:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def regression_metrics(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    truth = truth.ravel()
    prediction = prediction.ravel()

    residual = prediction - truth
    mse = float(np.mean(np.square(residual)))
    variance = float(np.var(truth))
    return {
        "mae": float(np.mean(np.abs(residual))),
        "rmse": math.sqrt(mse),
        "nrmse": math.sqrt(mse) / max(float(np.std(truth)), 1e-8),
        "r2": float(1.0 - mse / variance) if variance > 0 else float("nan"),
        "correlation": safe_correlation(truth, prediction),
        "wasserstein": float(wasserstein_distance(truth, prediction)),
        "truth_mean": float(np.mean(truth)),
        "prediction_mean": float(np.mean(prediction)),
        "truth_std": float(np.std(truth)),
        "prediction_std": float(np.std(prediction)),
    }


def binary_metrics(truth: np.ndarray, score: np.ndarray) -> dict[str, float]:
    truth = truth.ravel()
    score = score.ravel()
    clipped = np.clip(score, 0.0, 1.0)
    return {
        "accuracy": float(np.mean((clipped >= 0.5) == truth)),
        "brier": float(np.mean(np.square(clipped - truth))),
        "wasserstein": float(wasserstein_distance(truth, score)),
        "prediction_out_of_range_fraction": float(
            np.mean((score < 0.0) | (score > 1.0))
        ),
        "truth_rate": float(np.mean(truth)),
        "prediction_mean": float(np.mean(score)),
    }


def batched(values: list[int], size: int):
    for start in range(0, len(values), size):
        yield values[start : start + size]


def prepare_batch(
    dataset: SyntheticSequenceDataset,
    batch_indices: list[int],
    device: torch.device,
) -> dict:
    samples = [dataset[index] for index in batch_indices]
    clinical = torch.stack([sample["x_clin"] for sample in samples]).to(device)
    clinical_mask = torch.stack([sample["mask_clin"] for sample in samples]).to(
        device
    )

    treatment = torch.stack([sample["x_treat"] for sample in samples]).to(device)
    treatment_mask = torch.stack(
        [sample["mask_treat"] for sample in samples]
    ).to(device)

    condition = torch.stack(
        [sample["actual_treatment"] for sample in samples]
    ).to(device)
    condition_mask = torch.stack(
        [sample["mask_actual"] for sample in samples]
    ).to(device)

    step_mask = (clinical_mask.sum(dim=2) + treatment_mask.sum(dim=2)) > 0
    return {
        "clinical": clinical,
        "clinical_mask": clinical_mask,
        "treatment": treatment,
        "condition": condition,
        "condition_mask": condition_mask,
        "lengths": step_mask.sum(dim=1).clamp(min=1).long(),
    }


def load_oracle_outcomes(
    dataset: SyntheticSequenceDataset,
    batch_indices: list[int],
    truth_by_patient=None,
) -> tuple:
    batch_y0 = np.zeros((len(batch_indices), dataset.seq_len), dtype=float)
    batch_y1 = np.zeros_like(batch_y0)

    for row, dataset_index in enumerate(batch_indices):
        patient_id = dataset.patient_ids[dataset_index]
        if truth_by_patient is None:
            truth = dataset.patients[dataset_index].get("counterfactual_truth", [])
        else:
            truth_patient = truth_by_patient[patient_id]
            truth = truth_patient.get("counterfactual_truth", [])

        truth_by_time = {int(record["timestep"]): record for record in truth}
        for timestamp in range(dataset.seq_len):
            batch_y0[row, timestamp] = float(truth_by_time[timestamp]["y0"])
            batch_y1[row, timestamp] = float(truth_by_time[timestamp]["y1"])
    return batch_y0, batch_y1


def generate_interventions(
    generator: torch.nn.Module,
    batch: dict,
    dataset: SyntheticSequenceDataset,
    batch_size: int,
    treatment_index: int,
    outcome_index: int,
    time_local_condition: bool,
    regimen_indices: list[int],
    intervention_chunk_size: int,
) -> dict:
    clinical = batch["clinical"]
    clinical_mask = batch["clinical_mask"]
    condition = batch["condition"]
    condition_mask = batch["condition_mask"]
    lengths = batch["lengths"]
    predictions = {
        "pred_y0": np.zeros((batch_size, dataset.seq_len), dtype=float),
        "pred_y1": np.zeros((batch_size, dataset.seq_len), dtype=float),
        "pred_treatment_a0": np.zeros((batch_size, dataset.seq_len), dtype=float),
        "pred_treatment_a1": np.zeros((batch_size, dataset.seq_len), dtype=float),
        "future_prediction_delta": np.zeros(
            (batch_size, dataset.seq_len), dtype=float
        ),
        "future_ite_delta": np.zeros((batch_size, dataset.seq_len), dtype=float),
    }

    for chunk_start in range(0, dataset.seq_len, intervention_chunk_size):
        timestamps = list(
            range(
                chunk_start,
                min(dataset.seq_len, chunk_start + intervention_chunk_size),
            )
        )
        variants = len(timestamps)
        base_condition = condition.unsqueeze(0).repeat(variants, 1, 1, 1)
        condition_a0 = base_condition.clone()
        condition_a1 = base_condition.clone()
        for variant, timestamp in enumerate(timestamps):
            if time_local_condition:
                condition_a0[variant, :, timestamp, 0] = 0.0
                condition_a1[variant, :, timestamp, 0] = 1.0
            else:
                condition_index = regimen_indices[timestamp]
                condition_a0[variant, :, :, condition_index] = 0.0
                condition_a1[variant, :, :, condition_index] = 1.0

        expanded_clinical = clinical.unsqueeze(0).expand(variants, -1, -1, -1)
        expanded_clinical_mask = clinical_mask.unsqueeze(0).expand(
            variants, -1, -1, -1
        )
        expanded_condition_mask = condition_mask.unsqueeze(0).expand(
            variants, -1, -1, -1
        )
        expanded_lengths = lengths.unsqueeze(0).expand(variants, -1)
        flat_batch = variants * batch_size

        def generate_for(condition_variants: torch.Tensor) -> torch.Tensor:
            output, _ = generator(
                (expanded_clinical * expanded_clinical_mask).reshape(
                    flat_batch, dataset.seq_len, dataset.clin_dim
                ),
                expanded_clinical_mask.reshape(
                    flat_batch, dataset.seq_len, dataset.clin_dim
                ),
                (condition_variants * expanded_condition_mask).reshape(
                    flat_batch, dataset.seq_len, dataset.cond_dim
                ),
                expanded_condition_mask.reshape(
                    flat_batch, dataset.seq_len, dataset.cond_dim
                ),
                expanded_lengths.reshape(flat_batch),
            )
            return output.reshape(
                variants, batch_size, dataset.seq_len, dataset.treat_dim
            )

        output_a0 = generate_for(condition_a0)
        output_a1 = generate_for(condition_a1)
        for variant, timestamp in enumerate(timestamps):
            predictions["pred_y0"][:, timestamp] = (
                output_a0[variant, :, timestamp, outcome_index].cpu().numpy()
            )
            predictions["pred_y1"][:, timestamp] = (
                output_a1[variant, :, timestamp, outcome_index].cpu().numpy()
            )
            predictions["pred_treatment_a0"][:, timestamp] = (
                output_a0[variant, :, timestamp, treatment_index].cpu().numpy()
            )
            predictions["pred_treatment_a1"][:, timestamp] = (
                output_a1[variant, :, timestamp, treatment_index].cpu().numpy()
            )

        future_condition = base_condition.clone()
        future_a0 = condition_a0.clone()
        future_a1 = condition_a1.clone()
        has_future = False
        for variant, timestamp in enumerate(timestamps):
            if timestamp + 1 >= dataset.seq_len:
                continue
            has_future = True
            if time_local_condition:
                for tensor in (future_condition, future_a0, future_a1):
                    tensor[variant, :, timestamp + 1 :, 0] = (
                        1.0 - tensor[variant, :, timestamp + 1 :, 0]
                    )
            else:
                for tensor in (future_condition, future_a0, future_a1):
                    tensor[variant, :, :, timestamp + 1 :] = (
                        1.0 - tensor[variant, :, :, timestamp + 1 :]
                    )
        if not has_future:
            continue

        changed_factual = generate_for(future_condition)
        changed_a0 = generate_for(future_a0)
        changed_a1 = generate_for(future_a1)
        for variant, timestamp in enumerate(timestamps):
            if timestamp + 1 >= dataset.seq_len:
                continue
            if time_local_condition:
                factual_assignment = condition[:, timestamp, 0]
            else:
                factual_assignment = condition[:, 0, regimen_indices[timestamp]]
            factual_branch = torch.where(
                factual_assignment >= 0.5,
                output_a1[variant, :, timestamp, outcome_index],
                output_a0[variant, :, timestamp, outcome_index],
            )
            predictions["future_prediction_delta"][:, timestamp] = (
                changed_factual[variant, :, timestamp, outcome_index]
                - factual_branch
            ).abs().cpu().numpy()
            predictions["future_ite_delta"][:, timestamp] = (
                (
                    changed_a1[variant, :, timestamp, outcome_index]
                    - changed_a0[variant, :, timestamp, outcome_index]
                )
                - (
                    output_a1[variant, :, timestamp, outcome_index]
                    - output_a0[variant, :, timestamp, outcome_index]
                )
            ).abs().cpu().numpy()
    return predictions


def combine_batches(accumulated: dict, evaluation_start: int) -> dict:
    arrays = {
        key: np.concatenate(parts, axis=0) for key, parts in accumulated.items()
    }
    return {key: value[:, evaluation_start:] for key, value in arrays.items()}


def summarize_evaluation(
    name: str,
    indices: list[int],
    dataset: SyntheticSequenceDataset,
    arrays: dict,
    evaluation_start: int,
) -> tuple:
    truth_ite = arrays["truth_y1"] - arrays["truth_y0"]
    predicted_ite = arrays["pred_y1"] - arrays["pred_y0"]
    factual_metrics = regression_metrics(
        arrays["factual_outcome"], arrays["pred_factual_outcome"]
    )
    potential_metrics = regression_metrics(
        np.concatenate((arrays["truth_y0"].ravel(), arrays["truth_y1"].ravel())),
        np.concatenate((arrays["pred_y0"].ravel(), arrays["pred_y1"].ravel())),
    )
    treatment_metrics = binary_metrics(
        arrays["factual_treatment"], arrays["pred_factual_treatment"]
    )
    pehe = float(np.sqrt(np.mean(np.square(predicted_ite - truth_ite))))
    causal_metrics = {
        "pehe": pehe,
        "normalized_pehe": pehe / max(float(np.std(truth_ite)), 1e-8),
        "true_ate": float(np.mean(truth_ite)),
        "predicted_ate": float(np.mean(predicted_ite)),
        "ate_absolute_error": float(
            abs(np.mean(predicted_ite) - np.mean(truth_ite))
        ),
        "ite_correlation": safe_correlation(truth_ite, predicted_ite),
        "effect_sign_accuracy": float(
            np.mean(np.sign(predicted_ite) == np.sign(truth_ite))
        ),
        "mean_absolute_conditioning_response": float(np.mean(np.abs(predicted_ite))),
    }
    conditioning_metrics = {
        "a0_adherence": float(np.mean(arrays["pred_treatment_a0"] < 0.5)),
        "a1_adherence": float(np.mean(arrays["pred_treatment_a1"] >= 0.5)),
        "balanced_adherence": float(
            0.5
            * (
                np.mean(arrays["pred_treatment_a0"] < 0.5)
                + np.mean(arrays["pred_treatment_a1"] >= 0.5)
            )
        ),
        "mean_treatment_separation": float(
            np.mean(arrays["pred_treatment_a1"] - arrays["pred_treatment_a0"])
        ),
    }
    temporal_metrics = {
        "truth_outcome_lag1_correlation": safe_correlation(
            arrays["factual_outcome"][:, :-1], arrays["factual_outcome"][:, 1:]
        ),
        "predicted_outcome_lag1_correlation": safe_correlation(
            arrays["pred_factual_outcome"][:, :-1],
            arrays["pred_factual_outcome"][:, 1:],
        ),
    }
    temporal_metrics["lag1_correlation_absolute_error"] = abs(
        temporal_metrics["predicted_outcome_lag1_correlation"]
        - temporal_metrics["truth_outcome_lag1_correlation"]
    )
    future_prediction = arrays["future_prediction_delta"][:, :-1]
    future_ite = arrays["future_ite_delta"][:, :-1]
    leakage_metrics = {
        "future_treatment_prediction_mae": float(np.mean(future_prediction)),
        "future_treatment_prediction_max": float(np.max(future_prediction)),
        "future_treatment_ite_mae": float(np.mean(future_ite)),
        "future_treatment_ite_max": float(np.max(future_ite)),
        "threshold": 1.0e-7,
    }
    leakage_metrics["passes_no_anticipation"] = bool(
        leakage_metrics["future_treatment_prediction_mae"]
        <= leakage_metrics["threshold"]
        and leakage_metrics["future_treatment_ite_mae"]
        <= leakage_metrics["threshold"]
    )

    timestep_rows = []
    for offset, timestamp in enumerate(range(evaluation_start, dataset.seq_len)):
        factual_at_t = regression_metrics(
            arrays["factual_outcome"][:, offset],
            arrays["pred_factual_outcome"][:, offset],
        )
        truth_ite_t = truth_ite[:, offset]
        predicted_ite_t = predicted_ite[:, offset]
        timestep_rows.append(
            {
                "split": name,
                "timestep": timestamp,
                "factual_outcome_rmse": factual_at_t["rmse"],
                "factual_outcome_r2": factual_at_t["r2"],
                "pehe": float(
                    np.sqrt(np.mean(np.square(predicted_ite_t - truth_ite_t)))
                ),
                "true_ate": float(np.mean(truth_ite_t)),
                "predicted_ate": float(np.mean(predicted_ite_t)),
                "ate_absolute_error": float(
                    abs(np.mean(predicted_ite_t) - np.mean(truth_ite_t))
                ),
                "effect_sign_accuracy": float(
                    np.mean(np.sign(predicted_ite_t) == np.sign(truth_ite_t))
                ),
            }
        )

    result = {
        "n_patients": len(indices),
        "n_patient_timestamps": int(
            len(indices) * (dataset.seq_len - evaluation_start)
        ),
        "factual_outcome": factual_metrics,
        "factual_treatment": treatment_metrics,
        "potential_outcomes": potential_metrics,
        "causal_effect": causal_metrics,
        "conditioning": conditioning_metrics,
        "temporal_fidelity": temporal_metrics,
        "leakage_audit": leakage_metrics,
    }
    arrays["truth_ite"] = truth_ite
    arrays["predicted_ite"] = predicted_ite
    return result, timestep_rows, arrays


def evaluate_split(
    name: str,
    indices: list[int],
    dataset: SyntheticSequenceDataset,
    generator: torch.nn.Module,
    device: torch.device,
    batch_size: int,
    truth_by_patient: dict = None,
    intervention_chunk_size: int = 1,
    evaluation_start: int = 0,
) -> tuple:
    """Evaluate factual prediction and point-treatment potential outcomes."""

    treatment_index = dataset.treat_columns.index("temporal_treatment")
    outcome_index = dataset.treat_columns.index("outcome_factual")

    time_local_condition = dataset.cond_columns == ["temporal_treatment"]
    condition_columns = [
        f"temporal_treatment_t{timestamp:03d}"
        for timestamp in range(dataset.seq_len)
    ]
    regimen_indices = (
        []
        if time_local_condition
        else [
            dataset.cond_columns.index(column)
            for column in condition_columns
        ]
    )

    accumulated: dict = {
        key: []
        for key in (
            "factual_treatment",
            "factual_outcome",
            "pred_factual_treatment",
            "pred_factual_outcome",
            "truth_y0",
            "truth_y1",
            "pred_y0",
            "pred_y1",
            "pred_treatment_a0",
            "pred_treatment_a1",
            "future_prediction_delta",
            "future_ite_delta",
        )
    }

    with torch.inference_mode():
        for batch_indices in batched(indices, batch_size):
            batch = prepare_batch(dataset, batch_indices, device)
            clinical = batch["clinical"]
            clinical_mask = batch["clinical_mask"]
            treatment = batch["treatment"]
            condition = batch["condition"]
            condition_mask = batch["condition_mask"]
            lengths = batch["lengths"]

            factual_prediction, _ = generator(
                clinical * clinical_mask,
                clinical_mask,
                condition * condition_mask,
                condition_mask,
                lengths,
            )
            accumulated["factual_treatment"].append(
                treatment[:, :, treatment_index].cpu().numpy()
            )
            accumulated["factual_outcome"].append(
                treatment[:, :, outcome_index].cpu().numpy()
            )
            accumulated["pred_factual_treatment"].append(
                factual_prediction[:, :, treatment_index].cpu().numpy()
            )
            accumulated["pred_factual_outcome"].append(
                factual_prediction[:, :, outcome_index].cpu().numpy()
            )

            batch_y0, batch_y1 = load_oracle_outcomes(
                dataset, batch_indices, truth_by_patient
            )
            accumulated["truth_y0"].append(batch_y0)
            accumulated["truth_y1"].append(batch_y1)

            predictions = generate_interventions(
                generator,
                batch,
                dataset,
                len(batch_indices),
                treatment_index,
                outcome_index,
                time_local_condition,
                regimen_indices,
                intervention_chunk_size,
            )
            for key, value in predictions.items():
                accumulated[key].append(value)

    arrays = combine_batches(accumulated, evaluation_start)
    return summarize_evaluation(
        name, indices, dataset, arrays, evaluation_start
    )


def history_summary(history) -> dict:
    if not isinstance(history, list) or not history:
        return {"available": False, "epochs_recorded": 0}
    result: dict = {
        "available": True,
        "epochs_recorded": len(history),
        "first": history[0],
        "last": history[-1],
    }
    if len(history) >= 6:
        recent = history[-5:]
        previous = history[-6:-1]
        for metric in ("g_loss", "d_loss", "cycle_loss", "identity_loss"):
            recent_mean = float(np.mean([row["validation"][metric] for row in recent]))
            previous_mean = float(np.mean([row["validation"][metric] for row in previous]))
            result[f"recent_validation_{metric}_relative_change"] = (
                (recent_mean - previous_mean) / max(abs(previous_mean), 1e-8)
            )
    return result


def write_csv(path: Path, rows: list) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_plots(
    output_dir: Path,
    arrays: dict[str, np.ndarray],
    timestep_rows: list,
    history: list,
) -> list[str]:
    written: list[str] = []
    rng = np.random.default_rng(42)
    factual_truth = arrays["factual_outcome"].ravel()
    factual_prediction = arrays["pred_factual_outcome"].ravel()
    ite_truth = arrays["truth_ite"].ravel()
    ite_prediction = arrays["predicted_ite"].ravel()
    selected = rng.choice(
        len(factual_truth), size=min(3000, len(factual_truth)), replace=False
    )
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(factual_truth[selected], factual_prediction[selected], s=5, alpha=0.25)
    axes[0].set(title="Factual outcome", xlabel="Ground truth", ylabel="Prediction")
    axes[1].scatter(ite_truth[selected], ite_prediction[selected], s=5, alpha=0.25)
    axes[1].set(title="Conditional ITE", xlabel="Ground truth", ylabel="Prediction")
    figure.tight_layout()
    path = output_dir.joinpath("prediction_diagnostics.png")
    figure.savefig(path, dpi=160)
    plt.close(figure)
    written.append(str(path))

    primary_split = "test" if any(row["split"] == "test" for row in timestep_rows) else "validation"
    validation_rows = [row for row in timestep_rows if row["split"] == primary_split]
    if validation_rows:
        figure, axis = plt.subplots(figsize=(7, 4.5))
        times = [row["timestep"] for row in validation_rows]
        axis.plot(times, [row["factual_outcome_rmse"] for row in validation_rows], marker="o", label="Factual RMSE")
        axis.plot(times, [row["pehe"] for row in validation_rows], marker="o", label="PEHE")
        axis.set(xlabel="Timestamp", ylabel="Error", title="Held-out error by timestamp")
        axis.legend()
        figure.tight_layout()
        path = output_dir.joinpath("metrics_by_timestep.png")
        figure.savefig(path, dpi=160)
        plt.close(figure)
        written.append(str(path))

    if history:
        figure, axis = plt.subplots(figsize=(7, 4.5))
        epochs = [row["epoch"] for row in history]
        for metric in ("g_loss", "d_loss", "cycle_loss", "identity_loss"):
            axis.plot(
                epochs,
                [row["validation"][metric] for row in history],
                label=metric,
            )
        axis.set(xlabel="Epoch", ylabel="Validation loss", title="Training history")
        axis.legend()
        figure.tight_layout()
        path = output_dir.joinpath("training_history.png")
        figure.savefig(path, dpi=160)
        plt.close(figure)
        written.append(str(path))
    return written


def resolve_split_indices(
    dataset: SyntheticSequenceDataset,
    metadata: dict,
    require_explicit_splits: bool,
    max_patients=None,
) -> dict:
    validation_ids = {
        str(value) for value in metadata.get("validation_patient_ids", [])
    }
    test_ids = {str(value) for value in metadata.get("test_patient_ids", [])}
    has_explicit_splits = all(
        patient.get("split") in {"train", "validation", "test"}
        for patient in dataset.patients
    )
    if has_explicit_splits:
        splits = {
            name: [
                index
                for index, patient in enumerate(dataset.patients)
                if patient["split"] == name
            ]
            for name in ("train", "validation", "test")
        }
        observed_validation_ids = {
            dataset.patient_ids[index] for index in splits["validation"]
        }
        observed_test_ids = {dataset.patient_ids[index] for index in splits["test"]}
        if observed_validation_ids != validation_ids:
            raise ValueError(
                "Checkpoint validation IDs do not match explicit dataset split"
            )
        if observed_test_ids != test_ids:
            raise ValueError("Checkpoint test IDs do not match explicit dataset split")
    else:
        splits = {
            "validation": [
                index
                for index, patient_id in enumerate(dataset.patient_ids)
                if patient_id in validation_ids
            ],
            "train": [
                index
                for index, patient_id in enumerate(dataset.patient_ids)
                if patient_id not in validation_ids
            ],
            "test": [],
        }
    if require_explicit_splits and not splits["test"]:
        raise ValueError("Leakage-safe evaluation requires an untouched test split")
    if max_patients is not None:
        splits = {
            name: indices[:max_patients] for name, indices in splits.items()
        }
    return splits


def build_report(
    paths: dict,
    device: torch.device,
    generator: torch.nn.Module,
    config: Config,
    dataset: SyntheticSequenceDataset,
    history: dict,
    split_metrics: dict,
    methodology: dict,
) -> dict:
    model = build_model_report(config, dataset, generator)

    return {
        "checkpoint": paths["checkpoint"],
        "dataset": paths["dataset"],
        "oracle_truth": paths["oracle_truth"],
        "device": str(device),
        "model": model,
        "training_history": history,
        "splits": split_metrics,
        "methodology": methodology,
    }


def build_model_report(
    config: Config,
    dataset: SyntheticSequenceDataset,
    generator: torch.nn.Module,
) -> dict:
    dimensions = {
        "clinical": dataset.clin_dim,
        "treatment": dataset.treat_dim,
        "conditioning": dataset.cond_dim,
        "sequence_length": dataset.seq_len,
    }

    return {
        "generator_parameters": sum(
            parameter.numel() for parameter in generator.parameters()
        ),
        "config": vars(config),
        "dimensions": dimensions,
        "feature_contract": build_feature_contract(config, dataset),
    }


def split_metric_row(split_name: str, metrics: dict) -> dict:
    outcome = metrics["factual_outcome"]
    treatment = metrics["factual_treatment"]
    causal = metrics["causal_effect"]
    conditioning = metrics["conditioning"]
    temporal = metrics["temporal_fidelity"]
    leakage = metrics["leakage_audit"]

    return {
        "split": split_name,
        "n_patients": metrics["n_patients"],
        "factual_outcome_rmse": outcome["rmse"],
        "factual_outcome_nrmse": outcome["nrmse"],
        "factual_outcome_r2": outcome["r2"],
        "factual_treatment_accuracy": treatment["accuracy"],
        "pehe": causal["pehe"],
        "normalized_pehe": causal["normalized_pehe"],
        "ate_absolute_error": causal["ate_absolute_error"],
        "effect_sign_accuracy": causal["effect_sign_accuracy"],
        "conditioning_adherence": conditioning["balanced_adherence"],
        "temporal_lag1_error": temporal["lag1_correlation_absolute_error"],
        "future_treatment_prediction_mae": leakage[
            "future_treatment_prediction_mae"
        ],
        "future_treatment_ite_mae": leakage["future_treatment_ite_mae"],
        "passes_no_anticipation": leakage["passes_no_anticipation"],
    }


def feature_fidelity_rows(split_name: str, metrics: dict) -> list:
    outcome = metrics["factual_outcome"]
    treatment = metrics["factual_treatment"]
    potential = metrics["potential_outcomes"]

    outcome_row = {
        "split": split_name,
        "feature": "outcome_factual",
        "wasserstein": outcome["wasserstein"],
        "truth_mean": outcome["truth_mean"],
        "prediction_mean": outcome["prediction_mean"],
        "truth_std": outcome["truth_std"],
        "prediction_std": outcome["prediction_std"],
    }
    treatment_row = {
        "split": split_name,
        "feature": "temporal_treatment",
        "wasserstein": treatment["wasserstein"],
        "truth_mean": treatment["truth_rate"],
        "prediction_mean": treatment["prediction_mean"],
        "truth_std": float("nan"),
        "prediction_std": float("nan"),
    }
    potential_row = {
        "split": split_name,
        "feature": "potential_outcomes_y0_y1",
        "wasserstein": potential["wasserstein"],
        "truth_mean": potential["truth_mean"],
        "prediction_mean": potential["prediction_mean"],
        "truth_std": potential["truth_std"],
        "prediction_std": potential["prediction_std"],
    }
    return [outcome_row, treatment_row, potential_row]


def write_report_files(
    destination: Path,
    report: dict,
    split_metrics: dict,
    timestep_rows: list,
    primary_arrays,
    history_raw,
) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    destination.joinpath("report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )

    split_rows = [
        split_metric_row(split_name, metrics)
        for split_name, metrics in split_metrics.items()
    ]
    write_csv(destination.joinpath("metrics_by_split.csv"), split_rows)
    write_csv(destination.joinpath("metrics_by_timestep.csv"), timestep_rows)

    feature_rows = []
    for split_name, metrics in split_metrics.items():
        feature_rows.extend(feature_fidelity_rows(split_name, metrics))
    write_csv(destination.joinpath("feature_fidelity.csv"), feature_rows)

    if primary_arrays is not None:
        report["plots"] = write_plots(
            destination,
            primary_arrays,
            timestep_rows,
            history_raw if isinstance(history_raw, list) else None,
        )
        destination.joinpath("report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )


def build_methodology(
    primary_name: str,
    test_indices: list[int],
    evaluate_test: bool,
    embedded_truth_count: int,
    intervention_chunk_size: int,
    evaluation_start: int,
    payload: dict,
    metadata: dict,
) -> dict:
    return {
        "primary_split": primary_name,
        "untouched_test_for_primary_conclusions": bool(
            test_indices and evaluate_test
        ),
        "counterfactual_truth_used_during_training": False,
        "training_dataset_truth_field_count": embedded_truth_count,
        "patient_split_overlap": 0,
        "estimand": (
            "conditional point-treatment effect Y_t(1)-Y_t(0) "
            "at observed history"
        ),
        "intervention_chunk_size": intervention_chunk_size,
        "evaluation_start": evaluation_start,
        "forecast_alignment": payload.get("metadata", {}).get(
            "forecast_alignment"
        ),
        "causal_weighting": metadata.get("causal_weighting", {}),
    }


def run_postprocess(
    dataset_path: str,
    output_dir: str,
    checkpoint_path: str,
    batch_size: int = 128,
    max_patients: int = None,
    device: str = None,
    truth_path: Path = None,
    evaluate_test: bool = False,
    intervention_chunk_size: int = 1,
    evaluation_start: int = 0,
) -> dict:
    resolved_checkpoint = resolve_checkpoint(checkpoint_path)
    payload = load_payload(dataset_path)
    config, metadata, checkpoint, dataset, generator, target_device = load_bundle(
        resolved_checkpoint, payload, device
    )
    truth_by_patient = (
        load_external_truth(truth_path) if truth_path is not None else None
    )
    if truth_by_patient is not None:
        validate_oracle_truth(truth_by_patient, dataset)

    embedded_truth_count = sum(
        "counterfactual_truth" in patient for patient in payload["patients"]
    )
    if config.require_explicit_splits:
        if truth_by_patient is None:
            raise ValueError("Leakage-safe evaluation requires --truth")
        if embedded_truth_count:
            raise ValueError(
                "Leakage-safe training dataset must not embed counterfactual truth"
            )

    split_indices = resolve_split_indices(
        dataset, metadata, config.require_explicit_splits, max_patients
    )
    train_indices = split_indices["train"]
    validation_indices = split_indices["validation"]
    test_indices = split_indices["test"]
    split_metrics: dict = {}
    timestep_rows: list = []
    primary_arrays: dict[str, np.ndarray] = None
    split_definitions = [
        ("train", train_indices),
        ("validation", validation_indices),
    ]
    if test_indices and evaluate_test:
        split_definitions.append(("test", test_indices))

    primary_name = "test" if test_indices and evaluate_test else "validation"
    for split_name, indices in split_definitions:
        metrics, rows, arrays = evaluate_split(
            split_name,
            indices,
            dataset,
            generator,
            target_device,
            batch_size=batch_size,
            truth_by_patient=truth_by_patient,
            intervention_chunk_size=intervention_chunk_size,
            evaluation_start=evaluation_start,
        )
        split_metrics[split_name] = metrics
        timestep_rows.extend(rows)
        if split_name == primary_name:
            primary_arrays = arrays

    history_raw = checkpoint.get("training_history")
    history = history_summary(history_raw)

    paths = {
        "checkpoint": str(resolved_checkpoint.resolve()),
        "dataset": str(Path(dataset_path).resolve()),
        "oracle_truth": str(Path(truth_path).resolve()) if truth_path else None,
    }
    methodology = build_methodology(
        primary_name,
        test_indices,
        evaluate_test,
        embedded_truth_count,
        intervention_chunk_size,
        evaluation_start,
        payload,
        metadata,
    )

    report = build_report(
        paths,
        target_device,
        generator,
        config,
        dataset,
        history,
        split_metrics,
        methodology,
    )

    write_report_files(
        Path(output_dir),
        report,
        split_metrics,
        timestep_rows,
        primary_arrays,
        history_raw,
    )
    return report


