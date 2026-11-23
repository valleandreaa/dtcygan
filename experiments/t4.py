#!/usr/bin/env python3
"""Run the unmodified upstream T4 workflow independently of DTCyGAN."""

import argparse
from pathlib import Path
import subprocess

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Check the upstream checkout and inputs without starting training.",
    )
    args = parser.parse_args()

    project = Path.cwd()
    config_path = project.joinpath("config", "t4.yaml")
    settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    t4_dir = project.joinpath(settings["directory"])

    if not t4_dir.is_dir():
        raise FileNotFoundError(
            f"T4 checkout not found: {t4_dir}. Clone {settings['repository']} first."
        )

    revision = subprocess.run(
        ["git", "-C", str(t4_dir), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if revision != settings["commit"]:
        raise ValueError(
            f"T4 revision is {revision}; expected {settings['commit']}. "
            "Check out the pinned commit before running."
        )

    missing = [
        name for name in settings["required_files"]
        if not t4_dir.joinpath(name).is_file()
    ]
    if missing:
        raise FileNotFoundError(f"T4 is missing required files: {', '.join(missing)}")

    if args.check_only:
        print(f"T4 checkout and inputs are ready: {t4_dir}")
        return

    subprocess.run(
        ["bash", "../run.sh", str(settings["follow_up_steps"])],
        cwd=t4_dir.joinpath("model"),
        check=True,
    )


if __name__ == "__main__":
    main()
