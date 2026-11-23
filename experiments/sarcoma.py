#!/usr/bin/env python3
"""Reproduce the preoperative-RT versus surgery sarcoma experiment."""

import argparse
from pathlib import Path
import sys

import yaml


project = Path.cwd()
here = project.joinpath("experiments", "sarcoma")
config_path = project.joinpath("config", "sarcoma.yaml")
sys.path.insert(0, str(here))
sys.path.insert(0, str(project))

from all_patients import run_analysis  # noqa: E402
from missingness import prepare as prepare_missingness  # noqa: E402
from report import run as write_report  # noqa: E402
from training import run_study  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    args = parser.parse_args()
    settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output = project.joinpath(settings["cohort_contract"]["paper_output"])
    rates = settings["cohort_contract"]["missingness"]["rates"]

    person_period = args.data_dir.joinpath("cohort", "person_period.csv")
    weights = args.data_dir.joinpath("weights")
    config = weights.joinpath("config.yaml")
    longitudinal_weights = weights.joinpath("training_weights.csv")
    longitudinal_metadata = weights.joinpath("training_weights_metadata.json")
    postprocess = args.data_dir.joinpath("postprocess_weights")
    patient_weights = postprocess.joinpath("preop_two_arm_overlap_weights.csv")
    patient_metadata = postprocess.joinpath("preop_two_arm_overlap_weights_metadata.json")

    # Train the selected preoperative-RT model.
    reference = output.joinpath("reference")
    rows = run_study(
        person_period,
        config,
        reference,
        longitudinal_weights,
        longitudinal_metadata,
        patient_weights,
        patient_metadata,
        epochs=settings["epochs"],
    )
    if len(rows) != 1:
        raise RuntimeError("Sarcoma training did not produce exactly one result")

    # Repeat the model after injecting 10% and 30% missing values.
    missing_data = output.joinpath("missingness_data")
    prepare_missingness(
        person_period,
        config,
        missing_data,
        rates=rates,
        seed=settings["seed"],
    )
    for rate in rates:
        label = f"missing_{int(rate * 100)}pct"
        run_study(
            missing_data.joinpath(label, "person_period.csv"),
            config,
            output.joinpath(label),
            longitudinal_weights,
            longitudinal_metadata,
            patient_weights,
            patient_metadata,
            epochs=settings["epochs"],
            result_label=label,
            comparison_summary=output.joinpath("missingness_summary.csv"),
        )

    # Create the final all-patient diagnostics and paper figures.
    run_dir = reference.joinpath("full", f"seed_{settings['seed']}")
    checkpoint_dir = run_dir.joinpath("checkpoints")
    report_dir = run_dir.joinpath("postprocessing")
    all_patients = output.joinpath("all_patient_diagnostics")
    run_analysis(
        checkpoint=checkpoint_dir,
        person_period_data=person_period,
        causal_weights=patient_weights,
        causal_weight_metadata=patient_metadata,
        output_dir=all_patients,
        device=None,
        make_figures=True,
    )
    write_report(report_dir, all_patients, person_period, output.joinpath("report"))


if __name__ == "__main__":
    main()
