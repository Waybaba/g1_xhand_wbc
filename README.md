# G1 XHand WBC Controller

IsaacLab environment for training a unified 29-DOF WBC (Whole Body Control) policy
on the Unitree G1 with XHands. The policy maintains upright stance while tracking
arbitrary body joint position commands, and can walk with bipedal gait when velocity
commands are given.

## Key Features

- **29-DOF action space** — legs + waist + arms (no hand joints)
- **FK command mode** — BodyPoseCommand generates random target joint positions
  with per-group offset ranges and OpenHomie arm curriculum
- **Velocity commands** — Linear + angular velocity tracking with gait rewards
- **Mode switching** — Body pose freezes when velocity command is active
- **XHand mass randomization** — 0.1 to 3 kg on wrist links for payload adaptation
- **Dark sky scene** — flat ground with uniform dome lighting
- **EE visualization** — colored sphere markers at wrist target positions + velocity arrows

## Quick Start

```bash
# Install the package
cd locomotion/g1_xhand_wbc
conda activate mimic
pip install -e source/custom_wbc

# Test training (16 envs, GUI)
cd locomotion/g1_xhand_wbc
python scripts/rsl_rl/train.py --task Custom-WBC-G1-v0 --num_envs 16 --run_name wbc_v1_test

# Full training (4096 envs, headless + wandb)
python scripts/rsl_rl/train.py --task Custom-WBC-G1-v0 --headless --num_envs 4096 --run_name wbc_v1_full --logger wandb --wandb_project g1_wbc

# Play / evaluate
python scripts/rsl_rl/play.py --task Custom-WBC-G1-Play-v0 --num_envs 16
```

## Observation Space (111 policy / 114 critic dims)

| Term | Dimensions | Description |
|------|-----------|-------------|
| base_ang_vel | 3 | IMU angular velocity |
| projected_gravity | 3 | Gravity in body frame |
| velocity_commands | 3 | Linear + angular velocity targets |
| body_pose_commands | 15 | Target arm (14) + waist_yaw (1) positions |
| joint_pos | 29 | Current joint positions (relative) |
| joint_vel | 29 | Current joint velocities (relative) |
| last_action | 29 | Previous policy output |
