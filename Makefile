# Offline pipeline entry points. The simulator steps are not part of these targets (see INSTALLATION.md).
#
#   make setup            install the package + dev tools into the active / .venv python
#   make all              offline end-to-end on the NVIDIA human-demo profile (CPU, no simulator)
#   make integration      short CI-style run: download -> process -> validate -> train --fast -> eval --fast
#   make help             list targets

# ROS 2 setup scripts export a PYTHONPATH that shadows the venv's packages; the pipeline does not need it.
export PYTHONPATH :=
# Repo-local Hugging Face datasets cache (git-ignored). A shared ~/.cache copy with files owned by
# another user breaks LeRobot's file locks (PermissionError). Override by setting the variable.
export HF_DATASETS_CACHE ?= $(CURDIR)/.cache/huggingface/datasets

PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
PROFILE ?= nvidia_stack_human
NVIDIA_HDF5 ?= data/raw/nvidia_franka_stack_human_demos.hdf5

.DEFAULT_GOAL := help
.PHONY: help setup lock test lint format data-nvidia data-synthetic process validate visualize \
        train train-fast eval eval-fast integration all clean

help:  ## show targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "} {printf "  %-16s %s\n", $$1, $$2}'

setup:  ## install the package with dev tools (install torch first for a CPU-only machine)
	$(PYTHON) -m pip install -e ".[dev]"
	pre-commit install

lock:  ## regenerate requirements.txt (pinned lock export) from pyproject.toml
	$(PYTHON) -m uv pip compile pyproject.toml --extra dev --python-version 3.12 -o requirements.txt

test:  ## unit tests (no simulator needed; Isaac Lab tests skip)
	$(PYTHON) -m pytest tests -q

lint:  ## ruff lint + format check, mypy
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .
	$(PYTHON) -m mypy -p dataset -p policy -p simulation -p tests

format:  ## apply ruff fixes and formatting
	$(PYTHON) -m ruff check --fix .
	$(PYTHON) -m ruff format .

data-nvidia:  ## download NVIDIA human stacking demos (skipped if present) and convert to LeRobot
	bash scripts/download_nvidia_demos.sh $(NVIDIA_HDF5)
	$(PYTHON) dataset/process_dataset.py --profile nvidia_stack_human --overwrite

data-synthetic:  ## generate SYNTHETIC pipeline-test data and convert it (not robot demonstrations)
	$(PYTHON) dataset/synthetic_data.py --output data/raw/synthetic_lift_demos.hdf5 --episodes 20
	$(PYTHON) dataset/process_dataset.py --profile synthetic_lift --overwrite

process:  ## HDF5 -> LeRobot dataset for PROFILE
	$(PYTHON) dataset/process_dataset.py --profile $(PROFILE) --overwrite

validate:  ## dataset consistency checks for PROFILE
	$(PYTHON) dataset/validate_dataset.py --profile $(PROFILE)

visualize:  ## trajectory plots and example frames for PROFILE
	$(PYTHON) dataset/visualize_dataset.py --profile $(PROFILE)

train:  ## train ACT for PROFILE (outputs/checkpoints, outputs/metrics, outputs/figures)
	$(PYTHON) policy/train.py --profile $(PROFILE)

train-fast:  ## smoke-train (<= 200 steps); writes *_fast outputs only
	$(PYTHON) policy/train.py --profile $(PROFILE) --fast

eval:  ## offline evaluation of the best checkpoint for PROFILE
	$(PYTHON) policy/evaluate.py --profile $(PROFILE)

eval-fast:  ## evaluate the --fast checkpoint; writes *_fast outputs only
	$(PYTHON) policy/evaluate.py --profile $(PROFILE) --fast

integration: data-nvidia validate train-fast eval-fast  ## CI integration path (NVIDIA profile, short training)

all: test data-nvidia validate visualize train eval  ## offline end-to-end on the NVIDIA profile

clean:  ## remove caches and regenerable LeRobot datasets (raw HDF5, checkpoints and committed results are kept)
	rm -rf .pytest_cache .ruff_cache .mypy_cache build dist .cache *.egg-info data/lerobot
	find dataset policy simulation tests configs -name __pycache__ -type d -prune -exec rm -rf {} +
