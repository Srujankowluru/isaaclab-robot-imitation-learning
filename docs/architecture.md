# Architecture

Ubuntu 24.04, Python 3.12, Isaac Sim 6.2, Isaac Lab 3.0, PyTorch, LeRobot 0.7.0 `ACTPolicy`.

The simulated task is `IsaacContrib-Lift-Cube-Franka-IK-Abs`: a Franka arm, a table, one cube, inverse-kinematics absolute end-effector control, 50 Hz. The action is 8-dimensional: end-effector position (3), quaternion xyzw (4), and gripper command (1). One fixed 128×128 RGB camera looks at the table.

```text
simulation/collect_demonstrations.py   scripted state machine -> data/raw/*.hdf5
dataset/process_dataset.py             HDF5 -> LeRobot v3.0, 80/20 split
policy/train.py                        ACTPolicy
policy/evaluate.py                     open-loop chunk error
simulation/launch_simulation.py        closed-loop rollout in Isaac Lab
```

`sim_lift_state` and `sim_lift_vision` train on xy offsets from the measured cube and convert back to an absolute IK target at inference. `sim_lift_scripted` trained on absolute pose and did not lift in closed loop.
