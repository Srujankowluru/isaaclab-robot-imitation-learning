# Installation

Two independent Python environments are used:

| Environment | Purpose | Needs Isaac Sim |
|---|---|---|
| `.venv` | dataset processing, ACT training/evaluation, unit tests | no |
| `env_isaaclab` | Isaac Lab 3.0 + Isaac Sim 6.2: demo collection, smoke test, closed-loop rollout | yes |

Versions were selected from the official Isaac Lab compatibility table
([README](https://github.com/isaac-sim/IsaacLab), `docs/source/isaaclab/installation.rst` of tag `v3.0.0`):
**Isaac Lab 3.0.0 ↔ Isaac Sim 6.2, Python 3.12, PyTorch CUDA 13.0 build, NVIDIA driver ≥ 580.65 (Linux)**.
Isaac Sim 5.1 and older are unsupported by Isaac Lab 3.0.

## 1. Offline pipeline (`.venv`) - verified on this machine

```bash
cd isaaclab-robot-imitation-learning
python3.12 -m venv .venv && source .venv/bin/activate
pip install uv
uv pip install -r requirements.txt     # torch 2.15 + lerobot[dataset]==0.7.0 + h5py ...
```

`uv` is used because `download.pytorch.org` was extremely slow from this network (~26 kB/s); PyPI's
default Linux torch wheels already ship CUDA (this machine got `torch 2.15.0+cu132`).

If ROS 2 is sourced in your shell, its `PYTHONPATH` injects a broken pytest plugin. Run Python/pytest
with `env -u PYTHONPATH ...` (or open a shell without sourcing ROS).

```bash
env -u PYTHONPATH python -m pytest tests -q
```

## 2. Simulator (`env_isaaclab`) - INSTALLATION_REQUIRED (manual, not done automatically)

Not performed automatically because:

1. Isaac Sim requires **accepting the NVIDIA Omniverse EULA** (interactive prompt on first launch,
   or `OMNI_KIT_ACCEPT_EULA=yes`). That is a license decision for you, not for an agent.
2. This laptop's GPU (**RTX PRO 2000 Blackwell Laptop, 8 GB VRAM**) is **below Isaac Sim's minimum spec
   (16 GB VRAM, RTX 4080 class)**. Small scenes (1 env, one 128x128 camera) may still run - this is
   untested. If it does not, use a cloud GPU (see `CLOUD_SETUP.md`).

Prerequisites already satisfied here: Ubuntu 24.04, GLIBC 2.39 (≥ 2.35), driver 595.99 (≥ the
595.58 Isaac Sim was tested on), 62 GB RAM, ~686 GB free disk (plan ≥ 50 GB).
Do **not** reinstall or downgrade the NVIDIA driver.

### Exact steps (Linux, uv - the documented Isaac Lab 3.0 "Python environment with Isaac Sim" path)

```bash
# 0) build tools needed by some Isaac Lab dependencies
sudo apt install cmake build-essential

# 1) Isaac Lab source, pinned to the release used by this project
cd ~
git clone https://github.com/isaac-sim/IsaacLab.git --branch v3.0.0
cd IsaacLab

# 2) Python 3.12 environment
curl -LsSf https://astral.sh/uv/install.sh | sh   # if uv is not installed
uv venv --python 3.12 --seed env_isaaclab
source env_isaaclab/bin/activate

# 3) Isaac Sim 6.2 from NVIDIA's PyPI (~15-20 GB incl. extension cache)
uv pip install "isaacsim[all,extscache]==6.2.0.0" \
    --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match --prerelease=allow

# 4) PyTorch build used by Isaac Lab 3.0
uv pip install -U torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130

# 5) Isaac Lab packages (core + mimic + teleop + default RL/visualizer deps)
./isaaclab.sh -i

# 6) First launch: read and accept the NVIDIA Omniverse EULA when prompted.
#    (First start can take >10 min while extensions are downloaded/compiled.)
isaacsim
./isaaclab.sh -p scripts/tutorials/00_sim/create_empty.py --viz kit   # should open a black viewport

# 7) Check that the task used by this project is registered
python -c "import gymnasium as gym, isaaclab_tasks; print(gym.spec('IsaacContrib-Lift-Cube-Franka-IK-Abs'))"

# 8) Project deps inside the same env (for collection/rollout scripts)
cd /path/to/isaaclab-robot-imitation-learning
uv pip install "lerobot[dataset]==0.7.0" pyyaml
```

If `import omni.client` / `torch` fails with *"libcarb.so cannot allocate static TLS block"*, use
`./isaaclab.sh -p <script>` instead of `python <script>` (it preloads `libcarb.so`).

### Then run, from this repository (inside `env_isaaclab`)

Isaac Lab 3.0 runs headless by default (`--headless` no longer exists); add `--visualizer kit` for a viewport.

```bash
python simulation/launch_simulation.py --mode smoke          # env + camera sanity check
python simulation/collect_demonstrations.py --num_episodes 50
python dataset/process_dataset.py --profile sim_lift_scripted --overwrite
python dataset/validate_dataset.py --profile sim_lift_scripted
python dataset/visualize_dataset.py --profile sim_lift_scripted
python policy/train.py --profile sim_lift_scripted
python simulation/launch_simulation.py --mode rollout \
       --checkpoint outputs/checkpoints/act_sim_lift_scripted/best --episodes 20
python policy/evaluate.py --profile sim_lift_scripted                   # now includes the rollout success rate
```

Human teleoperation instead of the scripted policy: use Isaac Lab's own recorder. The Lift tasks define
no teleop devices and no success termination (so `record_demos.py` would export nothing); the officially
supported teleop task is the Franka cube stack, which writes exactly the layout of the
`nvidia_stack_human` profile:

```bash
cd ~/IsaacLab
./isaaclab.sh -p scripts/tools/record_demos.py --task IsaacContrib-Stack-Cube-Franka-IK-Rel \
    --teleop_device keyboard --dataset_file /path/to/repo/data/raw/my_stack_teleop.hdf5 --num_demos 10
```

Then copy the `nvidia_stack_human` profile in `configs/training.yaml`, point `raw_hdf5` at your file,
and run the same process/validate/train/evaluate commands with `--profile <your_profile>`.
Converted files without a `source` attribute are labelled `isaaclab_teleop`.

## 3. Kit-less Isaac Lab (optional, what was verified here)

Isaac Lab 3.0 installs and imports **without** Isaac Sim (Newton physics, open-source licenses, no EULA).
This was used on this machine only to verify that `simulation/environment_config.py` builds a valid
env config against the real 3.0 API. It cannot render the RTX camera or run the PhysX lift task:

```bash
uv venv --python 3.12 env_isaaclab
# root dependency list of IsaacLab/pyproject.toml (without the isaaclab-* members) installed from PyPI,
# then the source packages without deps:
uv pip install --python env_isaaclab/bin/python -r isaaclab_deps.txt \
    --index-url https://pypi.org/simple --extra-index-url https://pypi.nvidia.com \
    --index-strategy unsafe-best-match --prerelease allow
cd ~/IsaacLab && uv pip install --python <repo>/env_isaaclab/bin/python --no-deps \
    -e source/isaaclab -e source/isaaclab_assets -e source/isaaclab_tasks -e source/isaaclab_physx \
    -e source/isaaclab_newton -e source/isaaclab_contrib -e source/isaaclab_rl -e source/isaaclab_visualizers \
    -e source/isaaclab_ov -e source/isaaclab_experimental -e source/isaaclab_tasks_experimental -e source/isaaclab_ppisp
```
