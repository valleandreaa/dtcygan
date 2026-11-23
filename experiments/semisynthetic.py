#!/usr/bin/env python3
"""Reproduce the aligned MIMIC-III semi-synthetic paper results."""

import argparse
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
import yaml


project = Path.cwd()
here = project.joinpath("experiments", "semisynthetic")
config_path = project.joinpath("config", "semisynthetic.yaml")

sys.path.insert(0, str(here))
sys.path.insert(0, str(project.joinpath("experiments")))
sys.path.insert(0, str(project))

from align import write_aligned_dataset  # noqa: E402
from export import export_files  # noqa: E402
from generate import simulate_mimic  # noqa: E402
from weights import write_weights  # noqa: E402
from gcomp import run as run_g_computation  # noqa: E402
from ablation import run_ablation  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-dir", required=True, type=Path)
    args = parser.parse_args()
    settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output = project.joinpath(settings["paper_output"])

    header = args.cohort_dir.joinpath("t4_paper_header.pkl")
    output.mkdir(parents=True, exist_ok=True)

    # Generate factual outcomes and keep oracle outcomes in a separate file.
    simulated = output.joinpath("cohort.pkl")
    local_header = output.joinpath("header.pkl")
    source_truth = output.joinpath("source_truth.json")
    split = output.joinpath("split.json")
    simulate_mimic(
        args.cohort_dir,
        "t4_paper_mimic3",
        simulated,
        seed=settings["data_seed"],
        header_path=header,
        truth_output=source_truth,
        split_output=split,
        split_seed=settings["split_seed"],
    )
    shutil.copyfile(header, local_header)

    # Convert the cohort to the DTCyGAN sequence format.
    dataset = output.joinpath("dtcygan.json")
    config = output.joinpath("config.yaml")
    truth = output.joinpath("truth.json")
    export_files(
        simulated,
        header,
        dataset,
        config,
        timesteps=settings["timesteps"],
        seed=settings["training_seed"],
        split_seed=settings["split_seed"],
        truth_output_path=truth,
        batch_size=settings["training"]["batch_size"],
        source_truth_path=source_truth,
        split_manifest_path=split,
    )

    # Match the baseline and forecast windows used by T4.
    aligned = output.joinpath("dtcygan_aligned.json")
    write_aligned_dataset(
        dataset,
        aligned,
        baseline_end=settings["baseline_end"],
        evaluation_start=settings["evaluation_start"],
        evaluation_end=settings["evaluation_end"],
        overwrite=True,
    )

    # Estimate longitudinal weights on the aligned training data.
    weights = output.joinpath("weights.csv")
    weight_metadata = output.joinpath("weights.json")
    write_weights(
        aligned,
        weights,
        weight_metadata,
        baseline_end=settings["baseline_end"],
        evaluation_start=settings["evaluation_start"],
        evaluation_end=settings["evaluation_end"],
        probability_clip=settings["weighting"]["probability_clip"],
        lower_quantile=settings["weighting"]["lower_quantile"],
        upper_quantile=settings["weighting"]["upper_quantile"],
    )

    training = settings["training"]
    model_config = {
        "seq_len": settings["timesteps"],
        "batch_size": training["batch_size"],
        "epochs": training["epochs"],
        "generator_lr": training["generator_lr"],
        "discriminator_lr": training["discriminator_lr"],
        "beta1": training["beta1"],
        "beta2": training["beta2"],
        "cycle_weight": training["cycle_weight"],
        "identity_weight": training["identity_weight"],
        "factual_weight": training["factual_weight"],
        "condition_weight": training["condition_weight"],
        "generator_hidden": training["generator_hidden"],
        "discriminator_hidden": training["discriminator_hidden"],
        "layers": training["layers"],
        "seed": settings["training_seed"],
        "counterfactual_mode": "temporal_step_flip",
        "conditioning_feature": "temporal_treatment",
        "conditioning_contract": "time_local",
        "broadcast_actual_treatment": False,
        "require_explicit_splits": True,
        "include_missingness_indicators": training["missingness_indicators"],
        "causal_weighting": {
            "enabled": True,
            "method": settings["weighting"]["method"],
            "stage": "timestamps_9_15",
            "target_population": "paper_aligned_mimic3",
            "ineligible_policy": "exclude",
            "normalization": "mean_one",
            "require_supported": False,
            "apply_to": ["discriminator", "generator_adversarial", "cycle", "identity"],
        },
        "temporal_alignment": {
            "contract_version": 1,
            "contract": "t4_baseline_forecast",
            "baseline_end": settings["baseline_end"],
            "evaluation_start": settings["evaluation_start"],
            "evaluation_end": settings["evaluation_end"],
        },
        "clinical_features": {
            "numeric": settings["features"]["clinical"],
            "one_hot": [],
            "ordinal": {},
        },
        "treatment_features": {
            "numeric": settings["features"]["treatment"],
            "one_hot": [],
            "ordinal": {},
        },
    }
    config.write_text(yaml.safe_dump(model_config, sort_keys=False))

    # Train the paper model and its fixed ablations.
    run_ablation(
        aligned,
        truth,
        config,
        {
            "seeds": [settings["training_seed"]],
            "variants": settings["ablations"],
        },
        output.joinpath("ablation"),
        epochs=training["epochs"],
        evaluate_test=True,
        longitudinal_weights=weights,
        longitudinal_weight_metadata=weight_metadata,
        evaluation_start=settings["evaluation_start"],
    )

    # Fit the g-computation benchmark on the same split.
    run_g_computation(
        SimpleNamespace(
            input=str(simulated),
            header=str(header),
            truth=str(source_truth),
            split_manifest=str(split),
            output_dir=str(output.joinpath("g_computation")),
            split="test",
            baseline_end=settings["baseline_end"],
            evaluation_start=settings["evaluation_start"],
            evaluation_end=settings["evaluation_end"],
            history_mode=settings["g_computation"]["history_mode"],
            estimators=settings["g_computation"]["estimators"],
            min_samples_leaf=settings["g_computation"]["min_samples_leaf"],
            n_jobs=settings["g_computation"]["n_jobs"],
            seed=settings["data_seed"],
            static_features=settings["features"]["static"],
        )
    )


if __name__ == "__main__":
    main()
