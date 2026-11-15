# Limitations

- All closed-loop numbers are simulation. No physical Franka was used.
- The 20 lift episodes were produced by a scripted state machine. They are not human teleoperation. The NVIDIA stack file is human teleoperation recorded by NVIDIA, not by this project, and it was not rolled out here.
- The 8 GB GPU is below Isaac Sim's stated 16 GB minimum. The single-env lift scene ran; heavier scenes may not.
- Validation is 4 episodes. Open-loop MAE is not a task success rate. The success rates are the 10-episode rollouts in `outputs/metrics/rollout_results_sim_lift_*.json`.
- The vision policy's horizontal target is still the measured cube position. The camera does not localise the cube by itself. A swapped or black image does not move that horizontal target.
- `sim_lift_scripted` (absolute pose from the image) scored 0/10. That result is kept.
- Synthetic images are toy renders for the data pipeline. They are not camera frames and have no closed-loop score.
