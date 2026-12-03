# Limitations

- All closed-loop numbers are simulation. No physical Franka was used.
- The 20 lift episodes were produced by a scripted state machine. They are not human teleoperation. The NVIDIA stack file is human teleoperation recorded by NVIDIA, not by this project, and it was not rolled out here.
- The 8 GB GPU is below Isaac Sim's stated 16 GB minimum. The single-env lift scene ran; heavier scenes may not.
- Validation is 4 episodes. Open-loop MAE is not a task success rate. The success rates are the 10-episode rollouts in `outputs/metrics/rollout_results_sim_lift_*.json`.
- **The 10/10 (`sim_lift_state`) and 9/10 (`sim_lift_vision`) lifts are privileged-assisted.** Both policies are given the simulator's cube position and predict the hand's xy as an offset from it. The camera in `sim_lift_vision` does not localise anything; a swapped or black image does not move the horizontal target. With 10 episodes the Wilson 95% intervals are 72%-100% and 60%-98%. They are not evidence of visual policy learning.
- Visual policy learning is implemented (`lift_vis_*` profiles, `configs/experiments.yaml`) but no visual rollout has been run: every number in `docs/visual_policy_experiments.md` is a plan until `outputs/metrics/experiments/` contains files.
- The wrist-camera mount (`configs/simulation.yaml: wrist_camera`) builds a valid Isaac Lab config but has not been rendered in Isaac Sim from this repository.
- The scripted teacher knows the cube position by construction. Its demonstrations are not human teleoperation, and a policy trained on them can at best imitate the teacher.
- Image augmentation approximates lighting and camera changes in 2D. The simulator is not randomised per episode (lighting, textures, camera pose); only a per-launch light intensity and table-camera shift are available for evaluation. Background / texture variation is not implemented.
- `sim_lift_scripted` (absolute pose from the image) scored 0/1 in the saved rollout file (`rollout_results_sim_lift_scripted.json` has one episode). Earlier notes said 0/10; the file does not support ten. The result is kept as a single failed episode, not a rate.
- Synthetic images are toy renders for the data pipeline. They are not camera frames and have no closed-loop score.

- **Stale first frame in older visual data.** Data collected before `num_rerenders_on_reset = 1` has one stale image per episode after the first. The old 20-demo file, its LeRobot datasets and the checkpoints trained on them must not be used for visual-policy training. Rule-v2 vertical-lift smoke data (5 attempts, `data/raw/smoke_vertical_lift_v2`) is clean at all 4 boundaries but is smoke evidence, not a success rate. See `docs/phase2_stage_reports.md`.
