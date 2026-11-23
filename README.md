# DTCyGAN

This repository contains the workflows used to reproduce the final
experiments in the associated study.

## Install

Python 3.12 is supported.
Install `uv`, then create the environment and install the dependencies:

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

Run all commands from the `dtcygan/` directory. Python entry points and
modules resolve `config/` relative to the current working directory; running
them from another directory is not supported.

## Fully synthetic

This workflow uses the fully synthetic dataset generated following the
instructions from the [T4 repository](https://github.com/ruoqi-liu/T4).
The experiments cover 10%, 30%, 50%, and 70% missingness, ablation studies,
and g-computation.

```bash
python experiments/synthetic.py
```

Output: `output/paper/synthetic/`.

T4 can run independently from the DTCyGAN experiment, using the original
upstream code. Clone it separately and check out the revision in
`config/t4.yaml`:

```bash
git clone https://github.com/ruoqi-liu/T4.git external/T4
git -C external/T4 checkout bf2b2b4235921ffc0ab30c85bf0064fdb9160aaf
```

If `external/T4` already exists, check out that pinned revision instead of
pulling the latest commit. Prepare T4's own `data/header.pkl`, `data/mimic3.pkl`,
and `data/amsterdamdb.pkl` in the checkout. Use a separate environment suitable
for upstream T4, with PyYAML available for the launcher; upstream documents
Python 3.6 and PyTorch 1.4. Its `run.sh` selects CUDA device 1.

From `dtcygan/`, check the inputs and then start the independent upstream run:

```bash
python experiments/t4.py --check-only
python experiments/t4.py
```

This uses T4's own training and results under `external/T4/model/`. It does
not use the DTCyGAN split, evaluation artifacts, or a patch, so its outputs
are not a matched comparison with the DTCyGAN results.

## MIMIC-III semi-synthetic

MIMIC-III is restricted and is not distributed here. Build the fixed cohort
from your local MIMIC-III installation and the official MIMIC code repository:

```bash
python experiments/mimic.py \
  --mimic-dir /path/to/mimic-iii-clinical-database \
  --mimic-code-dir /path/to/mimic-code \
  --output-dir data/paper/mimic

python experiments/semisynthetic.py \
  --cohort-dir data/paper/mimic
```

Output: `output/paper/semisynthetic/`.

The upstream T4 run above is separate from this MIMIC-III workflow.

## Sarcoma

The clinical timeline is controlled data and is not distributed. Authorized
users can build the 433-patient cohort and selected training weights, then run
the preoperative RT plus surgery versus surgery model and its 10% and 30%
missingness analyses:

```bash
python experiments/sarcoma_data.py \
  --timeline /path/to/sarcoma_timeline.csv \
  --output-dir data/paper/sarcoma

python experiments/sarcoma.py --data-dir data/paper/sarcoma
```

Output: `output/paper/sarcoma/`.

The reproduction commands expose only paths for restricted inputs. All model
and experiment settings are stored under `config/` so scientific changes stay
visible and version controlled. The optional upstream T4 checkout is kept
separate under `external/T4` and is not modified by this repository.
