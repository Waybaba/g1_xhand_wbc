"""Custom reward functions for the unified WBC controller.

Combines standby (body pose tracking + balance) rewards with locomotion
(velocity tracking + gait) rewards.  The ``base_xy_vel_penalty`` is
conditioned on standing mode (velocity command near zero).
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

try:
    from isaaclab.utils.math import quat_apply_inverse, yaw_quat
except ImportError:
    from isaaclab.utils.math import quat_rotate_inverse as quat_apply_inverse
    from isaaclab.utils.math import yaw_quat

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


# ===================================================================
# Body pose tracking (from standby)
# ===================================================================


def body_target_tracking(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Penalize deviation of commanded joints from their targets.

    Only compares the 15 actively commanded joints (arms + waist_yaw),
    not all 29.  Leg joints must swing freely for walking and are
    regularized by separate ``joint_deviation_*`` terms instead.

    Args:
        env: The RL environment instance.
        command_name: Name of the body pose command term.
        asset_cfg: Scene entity config with the 29 body joint IDs.

    Returns:
        torch.Tensor: Per-environment L1 tracking error.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    cmd_term = env.command_manager.get_term(command_name)
    # Reason: _cmd_local contains the 15 indices (14 arm + 1 waist_yaw)
    # within the 29-joint buffer that have active commands.
    cmd_idx = cmd_term._cmd_local
    targets = cmd_term.full_body_command[:, cmd_idx]
    actual_pos = asset.data.joint_pos[:, asset_cfg.joint_ids][:, cmd_idx]
    return torch.sum(torch.abs(actual_pos - targets), dim=1)


def body_target_tracking_tanh(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    std: float = 0.5,
) -> torch.Tensor:
    """Fine-grained tanh reward for body pose tracking.

    Returns ``1 - tanh(error / std)`` for shaped gradient near target.
    Only compares the 15 actively commanded joints (arms + waist_yaw).

    Args:
        env: The RL environment instance.
        command_name: Name of the body pose command term.
        asset_cfg: Scene entity config with the 29 body joint IDs.
        std: Standard deviation for the tanh kernel.

    Returns:
        torch.Tensor: Per-environment reward in [0, 1].
    """
    asset: Articulation = env.scene[asset_cfg.name]
    cmd_term = env.command_manager.get_term(command_name)
    cmd_idx = cmd_term._cmd_local
    targets = cmd_term.full_body_command[:, cmd_idx]
    actual_pos = asset.data.joint_pos[:, asset_cfg.joint_ids][:, cmd_idx]
    error = torch.sum(torch.abs(actual_pos - targets), dim=1)
    return 1.0 - torch.tanh(error / std)


# ===================================================================
# Balance and stillness (from standby)
# ===================================================================


def base_xy_vel_penalty(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize lateral base velocity, gated on standing (vel cmd < 0.1).

    When velocity command is active the policy should be free to move;
    penalty only applies when standing still is intended.

    Args:
        env: The RL environment instance.
        command_name: Name of the velocity command term.
        asset_cfg: Scene entity configuration for the robot.

    Returns:
        torch.Tensor: Per-environment L2 squared xy velocity (zeroed when walking).
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    vel_sq = torch.sum(
        torch.square(asset.data.root_lin_vel_b[:, :2]), dim=1
    )
    cmd_norm = torch.norm(
        env.command_manager.get_command(command_name), dim=1
    )
    return vel_sq * (cmd_norm < 0.1)


def upward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize deviation from upright orientation.

    Args:
        env: The RL environment instance.
        asset_cfg: Scene entity configuration for the robot.

    Returns:
        torch.Tensor: Per-environment upward penalty (0 when upright).
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.square(1 + asset.data.projected_gravity_b[:, 2])


# ===================================================================
# Velocity-gated reward variants (different weights for standing/walking)
# ===================================================================


def is_alive_gated(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    mode: str = "standing",
) -> torch.Tensor:
    """Alive reward gated on velocity command mode.

    Args:
        env: The RL environment instance.
        command_name: Velocity command term name.
        mode: ``"standing"`` (vel < 0.1) or ``"walking"`` (vel >= 0.1).

    Returns:
        torch.Tensor: 1.0 for envs matching the mode, 0.0 otherwise.
    """
    cmd_norm = torch.norm(
        env.command_manager.get_command(command_name), dim=1
    )
    if mode == "standing":
        return (cmd_norm < 0.1).float()
    return (cmd_norm >= 0.1).float()


def upward_gated(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    mode: str = "standing",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Upright penalty gated on velocity command mode.

    Args:
        env: The RL environment instance.
        command_name: Velocity command term name.
        mode: ``"standing"`` (vel < 0.1) or ``"walking"`` (vel >= 0.1).
        asset_cfg: Scene entity configuration for the robot.

    Returns:
        torch.Tensor: Upright penalty, zeroed for non-matching mode.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    raw = torch.square(1 + asset.data.projected_gravity_b[:, 2])
    cmd_norm = torch.norm(
        env.command_manager.get_command(command_name), dim=1
    )
    if mode == "standing":
        return raw * (cmd_norm < 0.1).float()
    return raw * (cmd_norm >= 0.1).float()


def ang_vel_xy_l2_gated(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    mode: str = "standing",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Angular velocity XY L2 penalty gated on velocity command mode.

    Args:
        env: The RL environment instance.
        command_name: Velocity command term name.
        mode: ``"standing"`` (vel < 0.1) or ``"walking"`` (vel >= 0.1).
        asset_cfg: Scene entity configuration for the robot.

    Returns:
        torch.Tensor: Ang vel XY penalty, zeroed for non-matching mode.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    raw = torch.sum(torch.square(asset.data.root_ang_vel_b[:, :2]), dim=1)
    cmd_norm = torch.norm(
        env.command_manager.get_command(command_name), dim=1
    )
    if mode == "standing":
        return raw * (cmd_norm < 0.1).float()
    return raw * (cmd_norm >= 0.1).float()


def upright_exp(
    env: ManagerBasedRLEnv,
    std: float = 0.25,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Continuous positive reward for being upright (exponential kernel).

    Args:
        env: The RL environment instance.
        std: Width of the exponential kernel.
        asset_cfg: Scene entity configuration for the robot.

    Returns:
        torch.Tensor: Per-environment reward in (0, 1].
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    grav_xy_sq = torch.sum(
        torch.square(asset.data.projected_gravity_b[:, :2]), dim=1
    )
    return torch.exp(-grav_xy_sq / (std * std))


def stillness_exp(
    env: ManagerBasedRLEnv,
    std: float = 0.25,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Continuous positive reward for near-zero base xy velocity.

    Args:
        env: The RL environment instance.
        std: Width of the exponential kernel.
        asset_cfg: Scene entity configuration for the robot.

    Returns:
        torch.Tensor: Per-environment reward in (0, 1].
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    vel_xy_sq = torch.sum(
        torch.square(asset.data.root_lin_vel_b[:, :2]), dim=1
    )
    return torch.exp(-vel_xy_sq / (std * std))


def energy(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize mechanical energy (|torque * velocity|) across joints.

    Args:
        env: The RL environment instance.
        asset_cfg: Scene entity configuration for the robot.

    Returns:
        torch.Tensor: Per-environment scalar energy penalty.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    qvel = asset.data.joint_vel[:, asset_cfg.joint_ids]
    qfrc = asset.data.applied_torque[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(qvel) * torch.abs(qfrc), dim=-1)


def feet_contact_reward(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """Reward both feet being in contact -- only when standing (vel cmd < 0.1).

    During walking the gait reward handles foot contact timing; this reward
    would conflict by encouraging both feet down simultaneously.

    Args:
        env: The RL environment instance.
        sensor_cfg: Contact sensor configuration for feet.
        command_name: Velocity command term used for standing/walking gating.

    Returns:
        torch.Tensor: Number of feet in contact (zeroed when walking).
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    is_contact = (
        contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0
    )
    reward = torch.sum(is_contact, dim=-1).float()
    # Reason: only reward double-contact when standing; during walking the
    # gait clock handles contact timing and this would fight it.
    cmd_norm = torch.norm(
        env.command_manager.get_command(command_name), dim=1
    )
    return reward * (cmd_norm < 0.1)


# ===================================================================
# Locomotion rewards (from g1_xhand_locomotion)
# ===================================================================


def track_lin_vel_xy_yaw_frame_exp(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward tracking linear velocity commands (xy) in yaw-aligned frame.

    Args:
        env: The RL environment instance.
        std: Standard deviation for exponential kernel.
        command_name: Name of the velocity command term.
        asset_cfg: Scene entity configuration for the robot.

    Returns:
        torch.Tensor: Per-environment velocity tracking reward in (0, 1].
    """
    asset = env.scene[asset_cfg.name]
    vel_yaw = quat_apply_inverse(
        yaw_quat(asset.data.root_quat_w),
        asset.data.root_lin_vel_w[:, :3],
    )
    lin_vel_error = torch.sum(
        torch.square(
            env.command_manager.get_command(command_name)[:, :2]
            - vel_yaw[:, :2]
        ),
        dim=1,
    )
    return torch.exp(-lin_vel_error / std**2)


def track_ang_vel_z_world_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward tracking angular velocity commands (yaw) in world frame.

    Args:
        env: The RL environment instance.
        command_name: Name of the velocity command term.
        std: Standard deviation for exponential kernel.
        asset_cfg: Scene entity configuration for the robot.

    Returns:
        torch.Tensor: Per-environment angular velocity tracking reward.
    """
    asset = env.scene[asset_cfg.name]
    ang_vel_error = torch.square(
        env.command_manager.get_command(command_name)[:, 2]
        - asset.data.root_ang_vel_w[:, 2]
    )
    return torch.exp(-ang_vel_error / std**2)


def feet_gait(
    env: ManagerBasedRLEnv,
    period: float,
    offset: list[float],
    sensor_cfg: SceneEntityCfg,
    threshold: float = 0.5,
    command_name: str | None = None,
) -> torch.Tensor:
    """Reward adherence to a clock-based gait phase pattern.

    Uses a global phase clock to determine which feet should be in
    stance vs. swing, and rewards matching the actual contact state.

    Args:
        env: The RL environment instance.
        period: Gait cycle period in seconds.
        offset: Phase offsets per foot (e.g. [0.0, 0.5] for bipedal).
        sensor_cfg: Contact sensor configuration for feet.
        threshold: Fraction of cycle considered stance phase.
        command_name: If provided, reward is zeroed when command < 0.1.

    Returns:
        torch.Tensor: Per-environment gait matching reward.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    is_contact = (
        contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0
    )

    global_phase = (
        (env.episode_length_buf * env.step_dt) % period / period
    ).unsqueeze(1)
    phases = []
    for offset_ in offset:
        phase = (global_phase + offset_) % 1.0
        phases.append(phase)
    leg_phase = torch.cat(phases, dim=-1)

    reward = torch.zeros(env.num_envs, dtype=torch.float, device=env.device)
    for i in range(len(sensor_cfg.body_ids)):
        is_stance = leg_phase[:, i] < threshold
        reward += ~(is_stance ^ is_contact[:, i])

    if command_name is not None:
        cmd_norm = torch.norm(
            env.command_manager.get_command(command_name), dim=1
        )
        reward *= cmd_norm > 0.1
    return reward


def foot_clearance_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_height: float,
    std: float,
    tanh_mult: float,
) -> torch.Tensor:
    """Exponential reward for foot clearance during swing phase.

    Args:
        env: The RL environment instance.
        asset_cfg: Scene entity configuration with foot body IDs.
        target_height: Desired foot clearance height (m).
        std: Standard deviation for the exponential kernel.
        tanh_mult: Multiplier for tanh velocity gating.

    Returns:
        torch.Tensor: Per-environment foot clearance reward.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    foot_z_target_error = torch.square(
        asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - target_height
    )
    foot_velocity_tanh = torch.tanh(
        tanh_mult
        * torch.norm(
            asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=2
        )
    )
    reward = foot_z_target_error * foot_velocity_tanh
    return torch.exp(-torch.sum(reward, dim=1) / std)


def feet_slide(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize feet sliding on the ground while in contact.

    Args:
        env: The RL environment instance.
        sensor_cfg: Contact sensor configuration for feet.
        asset_cfg: Scene entity configuration with foot body IDs.

    Returns:
        torch.Tensor: Per-environment foot slide penalty.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = (
        contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
        .norm(dim=-1)
        .max(dim=1)[0]
        > 1.0
    )
    asset = env.scene[asset_cfg.name]
    body_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    reward = torch.sum(body_vel.norm(dim=-1) * contacts, dim=1)
    return reward
