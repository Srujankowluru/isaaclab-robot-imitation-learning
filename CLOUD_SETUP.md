# Cloud setup (compatible RTX GPU for Isaac Sim)

Use this if the local laptop GPU (8 GB VRAM, below the 16 GB minimum) cannot run Isaac Sim 6.2.
Nothing here is provisioned automatically - choosing a provider and paying for it is your decision.

## GPU requirements

* **RTX-class GPU with RT cores.** Data-center GPUs without RT cores (A100, H100) are **not supported**
  by Isaac Sim, even headless, because camera sensors use the RTX renderer.
* Suitable cloud GPUs: NVIDIA **L4** (24 GB), **L40 / L40S** (48 GB), **A10G** (24 GB), RTX A6000 / RTX 6000 Ada,
  RTX PRO 6000 Blackwell. ≥ 16 GB VRAM; 24 GB+ is comfortable for one env with a camera plus ACT training.
* Driver: Linux **≥ 580.65** for the Isaac Lab 3.0 CUDA 13 stack (Isaac Sim 6.2 was tested on 595.58.03).
  Prefer images with the driver pre-installed (e.g. NVIDIA-provided or "Deep Learning" images).
* CPU/RAM/disk: ≥ 8 vCPU, ≥ 32 GB RAM (64 GB recommended), ≥ 100 GB SSD (Isaac Sim pip install + extension
  cache ≈ 20 GB, asset cache, datasets, checkpoints).
* OS: Ubuntu 22.04 or 24.04 x86_64 (GLIBC ≥ 2.35).
* Network: outbound HTTPS to `pypi.nvidia.com`, `pypi.org`, `download.pytorch.org` and
  `omniverse-content-production.s3-us-west-2.amazonaws.com` (default asset root for robot/table USDs).

The Isaac Lab docs list provider-specific instructions (AWS, GCP, Azure, Alibaba) under
"Cloud workstations" (`docs/source/isaaclab/installation.rst`, section *installation-method-cloud*).

## Headless vs remote desktop

* **Headless (recommended for this project).** In Isaac Lab 3.0 scripts run headless by default (there is
  no `--headless` flag; pass `--visualizer kit` only if you want a viewport). Cameras still render
  offscreen (RTX), so a GPU with RT cores is still required, but no display is needed:
  ```bash
  python simulation/collect_demonstrations.py --num_episodes 50
  python simulation/launch_simulation.py --mode rollout --checkpoint outputs/checkpoints/act_sim_lift_scripted/best
  ```
* **Remote desktop / viewport** (only needed for interactive teleoperation with `record_demos.py`):
  * Isaac Sim livestreaming (WebRTC client) - see Isaac Sim docs "Livestream clients"; open the required
    ports in the instance firewall/security group only to your own IP.
  * Or a VNC/NICE DCV/Parsec-style desktop on the instance with the NVIDIA driver's X server.
  Keyboard teleop over a remote desktop works but is laggy; SpaceMouse needs USB forwarding.

## Container option

Isaac Lab ships Docker tooling (`docker/` in the Isaac Lab repo; `ACCEPT_EULA=Y` is required for the
Isaac Sim image - that is you accepting the EULA). Requires the NVIDIA Container Toolkit on the host:
```bash
docker run --gpus all -e "ACCEPT_EULA=Y" --rm -it --network=host -v $PWD:/workspace/project <isaac-lab-image> bash
```

## Persistent storage

* Put the repository, `data/` and `outputs/` on a **persistent volume** (EBS / Persistent Disk / Managed Disk),
  not the instance's ephemeral disk; stop (not terminate) the instance between sessions.
* Also persist the caches to avoid re-downloading ~20 GB on each boot:
  `~/.cache/ov`, `~/.cache/pip`, `~/.cache/uv`, `~/.local/share/ov`, `~/.nvidia-omniverse`, and
  `~/.cache/huggingface` (LeRobot).

## Moving data and checkpoints

Datasets and checkpoints are git-ignored on purpose. Transfer them out-of-band:

```bash
# laptop -> cloud (code goes via git; raw data via rsync)
git clone <your-repo-url> && cd isaaclab-robot-imitation-learning
rsync -avP data/raw/ user@CLOUD_HOST:~/isaaclab-robot-imitation-learning/data/raw/

# cloud -> laptop: collected demos, converted dataset, best checkpoint, metrics/figures
rsync -avP user@CLOUD_HOST:~/isaaclab-robot-imitation-learning/data/raw/sim_lift_scripted_demos.hdf5 data/raw/
rsync -avP user@CLOUD_HOST:~/isaaclab-robot-imitation-learning/outputs/checkpoints/act_sim_lift_scripted/best \
      outputs/checkpoints/act_sim_lift_scripted/
rsync -avP user@CLOUD_HOST:~/isaaclab-robot-imitation-learning/outputs/{metrics,figures} outputs/
```

A checkpoint directory (`pretrained_model/` + `training_state.pt` + `metadata.json`) is self-contained;
`policy/inference.py` and `policy/evaluate.py` only need it plus the matching converted dataset.
For larger artifacts use object storage (`aws s3 cp`, `gsutil cp`) or a private Hugging Face dataset/model
repo - never commit them to git and never put credentials in the repository.

## Suggested cloud session

```bash
# on the instance, after INSTALLATION.md section 2
python simulation/launch_simulation.py --mode smoke
python simulation/collect_demonstrations.py --num_episodes 50
python dataset/process_dataset.py --profile sim_lift_scripted --overwrite
python dataset/validate_dataset.py --profile sim_lift_scripted
python policy/train.py --profile sim_lift_scripted
python simulation/launch_simulation.py --mode rollout --checkpoint outputs/checkpoints/act_sim_lift_scripted/best
python policy/evaluate.py --profile sim_lift_scripted
# then rsync outputs/ and the best checkpoint back, and stop the instance
```
