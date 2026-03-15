"""Curriculum terms for the unified WBC controller.

Two curricula:
1. ``arm_cmd_levels`` -- adaptive ramp for arm + waist_yaw perturbation.
   Advances when the robot is stable (alive reward above threshold),
   retreats when it crashes.  Self-corrects to the robot's capability.
2. ``lin_vel_cmd_levels`` -- widens linear velocity range once the robot
   shows minimal tracking ability (threshold = 10% of weight).
"""

from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

try:
    from isaaclab.utils.math import quat_apply_inverse, yaw_quat
except ImportError:
    from isaaclab.utils.math import quat_rotate_inverse as quat_apply_inverse
    from isaaclab.utils.math import yaw_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


_LAST_PRINTED_RATIO: float = -1.0
_LAST_PRINTED_VEL: float = -1.0


def _get_logged_reward(env: ManagerBasedRLEnv, reward_term_name: str) -> float:
    """Read the mean episode reward from extras log.

    IsaacLab's RewardManager zeros ``_episode_sums`` before the
    CurriculumManager runs, so reading sums directly always returns 0.
    The extras log is populated *before* zeroing and already normalized
    by ``max_episode_length_s`` (which cancels the per-step ``dt``
    factor), giving a value in [0, weight].

    Args:
        env: The RL environment instance.
        reward_term_name: Name of the reward term to read.

    Returns:
        float: Mean episode reward, normalized to [0, weight].
    """
    log_key = f"Episode_Reward/{reward_term_name}"
    return env.extras.get("log", {}).get(log_key, 0.0)


def arm_cmd_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    advance_size: float = 0.01,
    retreat_size: float = 0.02,
    ramp_interval: int = 3000,
    alive_advance_threshold: float = 0.015,
    alive_retreat_threshold: float = 0.005,
) -> torch.Tensor:
    """Adaptive arm + waist_yaw curriculum: advance when stable, retreat when crashing.

    Uses the ``alive`` reward as a proxy for episode survival.  When the
    robot is surviving well (alive > advance threshold, ~100 step
    episodes), the perturbation ratio increases.  When it crashes
    (alive < retreat threshold, ~33 step episodes), the ratio decreases
    to let the policy recover.  A neutral zone between the thresholds
    holds the ratio steady.

    Args:
        env: The RL environment instance.
        env_ids: Indices of environments being reset.
        advance_size: Ratio increment when stable.
        retreat_size: Ratio decrement when crashing.
        ramp_interval: Check every this many global env steps.
        alive_advance_threshold: Alive reward above which to advance.
        alive_retreat_threshold: Alive reward below which to retreat.

    Returns:
        torch.Tensor: Current arm curriculum ratio in [0, 1].
    """
    global _LAST_PRINTED_RATIO
    command_term = env.command_manager.get_term("body_targets")

    if (
        env.common_step_counter > 0
        and env.common_step_counter % ramp_interval == 0
    ):
        alive = _get_logged_reward(env, "alive")
        ratio = command_term._curriculum_ratio

        if alive > alive_advance_threshold:
            command_term._curriculum_ratio = min(ratio + advance_size, 1.0)
        elif alive < alive_retreat_threshold:
            command_term._curriculum_ratio = max(ratio - retreat_size, 0.0)

    ratio = command_term._curriculum_ratio

    if abs(ratio - _LAST_PRINTED_RATIO) > 0.005:
        _LAST_PRINTED_RATIO = ratio
        alive = _get_logged_reward(env, "alive")
        print(
            f"[Curriculum] arm_cmd_levels={ratio:.3f}"
            f"  alive={alive:.4f}"
            f"  step={env.common_step_counter}"
        )

    return torch.tensor(ratio, device=env.device)


def _compute_walking_vel_tracking(
    env: ManagerBasedRLEnv,
    vel_cmd_gate: float = 0.1,
    std: float = 0.5,
) -> tuple[float, int]:
    """Compute velocity tracking reward for walking envs only.

    Directly evaluates ``exp(-error/std^2)`` for environments whose
    velocity command norm exceeds ``vel_cmd_gate``, bypassing the
    logged reward which averages standing + walking together.

    Args:
        env: The RL environment instance.
        vel_cmd_gate: Minimum command norm to count as walking.
        std: Standard deviation for the exponential kernel (must match
             the reward term's ``std`` parameter).

    Returns:
        tuple: (mean_tracking_reward, n_walking_envs).
    """
    vel_cmds = env.command_manager.get_command("base_velocity")
    cmd_norms = torch.norm(vel_cmds[:, :2], dim=1)
    walking_mask = cmd_norms > vel_cmd_gate
    n_walking = int(walking_mask.sum().item())

    if n_walking == 0:
        return 0.0, 0

    asset = env.scene["robot"]
    vel_yaw = quat_apply_inverse(
        yaw_quat(asset.data.root_quat_w),
        asset.data.root_lin_vel_w[:, :3],
    )
    lin_vel_error = torch.sum(
        torch.square(vel_cmds[:, :2] - vel_yaw[:, :2]), dim=1
    )
    tracking = torch.exp(-lin_vel_error / (std ** 2))
    mean_reward = tracking[walking_mask].mean().item()
    return mean_reward, n_walking


def lin_vel_cmd_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    reward_term_name: str = "track_lin_vel_xy",
    ramp_interval: int = 2000,
    vel_cmd_gate: float = 0.1,
    tracking_threshold: float = 0.7,
    alive_gate_threshold: float = 0.04,
) -> torch.Tensor:
    """Widen linear velocity command range when walking envs track well.

    Expands ``lin_vel_x`` and ``lin_vel_y`` by +/-0.05 m/s when **both**
    conditions are met:

    1. The robot is surviving (alive reward > ``alive_gate_threshold``).
    2. Walking envs track velocity well (mean tracking > ``tracking_threshold``).

    Args:
        env: The RL environment instance.
        env_ids: Indices of environments being evaluated.
        reward_term_name: Reward term whose weight sets the threshold.
        ramp_interval: Check every this many global env steps.
        vel_cmd_gate: Minimum velocity command norm to count as walking.
        tracking_threshold: Min instantaneous tracking reward to advance.
        alive_gate_threshold: Min alive reward to allow advancement.

    Returns:
        torch.Tensor: Current upper bound of lin_vel_x range.
    """
    global _LAST_PRINTED_VEL
    command_term = env.command_manager.get_term("base_velocity")
    ranges = command_term.cfg.ranges
    limit_ranges = command_term.cfg.limit_ranges

    if (
        env.common_step_counter > 0
        and env.common_step_counter % ramp_interval == 0
    ):
        alive = _get_logged_reward(env, "alive")
        # Reason: don't expand velocity if the robot is dying — it needs
        # to learn to stay upright first before getting harder commands.
        if alive >= alive_gate_threshold:
            reward, n_walking = _compute_walking_vel_tracking(
                env, vel_cmd_gate=vel_cmd_gate
            )
            if n_walking > 0 and reward > tracking_threshold:
                delta_command = torch.tensor(
                    [-0.05, 0.05], device=env.device
                )
                ranges.lin_vel_x = torch.clamp(
                    torch.tensor(ranges.lin_vel_x, device=env.device)
                    + delta_command,
                    limit_ranges.lin_vel_x[0],
                    limit_ranges.lin_vel_x[1],
                ).tolist()
                ranges.lin_vel_y = torch.clamp(
                    torch.tensor(ranges.lin_vel_y, device=env.device)
                    + delta_command,
                    limit_ranges.lin_vel_y[0],
                    limit_ranges.lin_vel_y[1],
                ).tolist()

    cur_vel = ranges.lin_vel_x[1]
    if abs(cur_vel - _LAST_PRINTED_VEL) > 0.01:
        _LAST_PRINTED_VEL = cur_vel
        alive = _get_logged_reward(env, "alive")
        reward, n_walking = _compute_walking_vel_tracking(
            env, vel_cmd_gate=vel_cmd_gate
        )
        print(
            f"[Curriculum] lin_vel expanded: "
            f"x={ranges.lin_vel_x}, y={ranges.lin_vel_y}"
            f"  walking_track={reward:.4f}  threshold={tracking_threshold:.4f}"
            f"  alive={alive:.4f}  alive_gate={alive_gate_threshold:.4f}"
            f"  n_walking={n_walking}"
        )

    return torch.tensor(cur_vel, device=env.device)
