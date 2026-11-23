#!/usr/bin/env python3
"""Reproduce the fully synthetic results reported in the paper."""

from pathlib import Path
import sys

import yaml


project = Path.cwd()
here = project.joinpath("experiments", "synthetic")
config_path = project.joinpath("config", "synthetic.yaml")

sys.path.insert(0, str(here))
sys.path.insert(0, str(project.joinpath("experiments")))
sys.path.insert(0, str(project))

from pipeline import run_grid  # noqa: E402
from ablation import run_ablation  # noqa: E402


def main():
    settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output = project.joinpath(settings["paper_output"])

    # Run every synthetic scenario used in the paper.
    run_grid(
        config_path,
        output,
        run_dtcygan=True,
        epochs=settings["training"]["epochs"],
        max_runs=None,
        scenario_names=set(settings["scenarios"]),
        seeds={settings["seed"]},
    )

    # Ablations reuse the reference dataset and its external oracle truth.
    reference = output.joinpath("reference", f"seed_{settings['seed']}")
    required = (
        reference.joinpath("dtcygan.json"),
        reference.joinpath("oracle_truth.json"),
        reference.joinpath("dtcygan.yaml"),
    )
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Synthetic preparation is incomplete: {missing}")

    run_ablation(
        required[0],
        required[1],
        required[2],
        {
            "seeds": [settings["seed"]],
            "variants": settings["ablations"],
        },
        output.joinpath("ablation"),
        epochs=settings["training"]["epochs"],
        evaluate_test=True,
        evaluation_start=settings["evaluation_start"],
    )


if __name__ == "__main__":
    main()
