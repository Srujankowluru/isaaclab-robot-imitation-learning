# Implementation

- `simulation/environment_config.py` builds the Isaac Lab env config and reads per-step observations, including the table camera.
- `simulation/collect_demonstrations.py` runs a scripted task-space state machine (based on Isaac Lab's lift cube state machine) and writes successful episodes to HDF5. It does not record a human teleoperator.
- `dataset/demo_io.py` is the raw HDF5 interface. Every file carries `source` and `synthetic` attributes.
- `dataset/process_dataset.py` converts HDF5 to a LeRobot v3.0 dataset, writes `provenance.json` and `split.json`, and, when `action_xy_relative_to: object_pos`, subtracts cube xy from the action. `vertical_lift_when_grasped` replaces the post-grasp xy with a vertical lift.
- `policy/act_model.py`, `policy/train.py`, and `policy/evaluate.py` wrap LeRobot's ACT: chunk size 20, `dim_model` 256, CVAE latent 32. Image profiles use a ResNet-18 backbone.
- `policy/inference.py` loads a checkpoint and, for the object-relative profiles, adds the measured cube xy back before the command is sent to Isaac Lab.
- `dataset/synthetic_data.py` builds kinematic placeholders for pipeline tests. Those episodes are marked `synthetic`.

Profiles are selected with `--profile` and defined in `configs/training.yaml`. Raw data and checkpoints are git-ignored. Regenerate the NVIDIA file with the curl command in the README. Regenerate scripted demos only with Isaac Sim.
