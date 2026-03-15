"""Curriculum terms for the unified WBC controller.

Two curricula:
1. ``arm_cmd_levels`` -- ramps arm + waist_yaw perturbation range on a
   steady time-based schedule (every 2000 global steps, +0.01).
   Reaches full perturbation after ~200K steps (~3-4 h on 4096 envs).
2. ``lin_vel_cmd_levels`` -- widens linear velocity range once the robot
   shows minimal tracking ability (threshold = 10% of weight).
"""

from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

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
    step_size: float = 0.01,
    ramp_interval: int = 2000,
) -> torch.Tensor:
    """Advance arm + waist_yaw curriculum on a steady time-based ramp.

    Increments by ``step_size`` every ``ramp_interval`` global steps,
    starting from the very beginning of training.  This gives the robot
    gradual exposure to arm perturbations without waiting for a reward
    threshold that may never be crossed.

    Args:
        env: The RL environment instance.
        env_ids: Indices of environments being reset.
        step_size: How much to increase the ratio per advancement.
        ramp_interval: Advance every this many global env steps.

    Returns:
        torch.Tensor: Current arm curriculum ratio in [0, 1].
    """
    global _LAST_PRINTED_RATIO
    command_term = env.command_manager.get_term("body_targets")

    if (
        env.common_step_counter > 0
        and env.common_step_counter % ramp_interval == 0
    ):
        command_term._curriculum_ratio = min(
            command_term._curriculum_ratio + step_size, 1.0
        )

    ratio = command_term._curriculum_ratio

    if abs(ratio - _LAST_PRINTED_RATIO) > 0.005:
        _LAST_PRINTED_RATIO = ratio
        print(
            f"[Curriculum] arm_cmd_levels={ratio:.3f}"
            f"  step={env.common_step_counter}"
        )

    return torch.tensor(ratio, device=env.device)


def lin_vel_cmd_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    reward_term_name: str = "track_lin_vel_xy",
    ramp_interval: int = 2000,
) -> torch.Tensor:
    """Widen linear velocity command range when tracking is minimally ok.

    Expands ``lin_vel_x`` and ``lin_vel_y`` by +/-0.05 m/s when the
    mean episode reward exceeds 10% of its weight, checked every
    ``ramp_interval`` global steps.

    Args:
        env: The RL environment instance.
        env_ids: Indices of environments being evaluated.
        reward_term_name: Reward term to monitor for progression.
        ramp_interval: Check every this many global env steps.

    Returns:
        torch.Tensor: Current upper bound of lin_vel_x range.
    """
    global _LAST_PRINTED_VEL
    command_term = env.command_manager.get_term("base_velocity")
    ranges = command_term.cfg.ranges
    limit_ranges = command_term.cfg.limit_ranges

    reward_term = env.reward_manager.get_term_cfg(reward_term_name)
    reward = _get_logged_reward(env, reward_term_name)
    # Reason: 10% of weight is easily reachable at ~100 step episodes
    threshold = reward_term.weight * 0.1

    if (
        env.common_step_counter > 0
        and env.common_step_counter % ramp_interval == 0
    ):
        if reward > threshold:
            delta_command = torch.tensor([-0.05, 0.05], device=env.device)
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
        print(
            f"[Curriculum] lin_vel expanded: "
            f"x={ranges.lin_vel_x}, y={ranges.lin_vel_y}"
            f"  reward={reward:.4f}  threshold={threshold:.4f}"
        )

    return torch.tensor(cur_vel, device=env.device)
