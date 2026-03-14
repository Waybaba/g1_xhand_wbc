"""Curriculum terms for the unified WBC controller.

Two curricula:
1. ``lin_vel_cmd_levels`` -- widens linear velocity range as tracking
   improves.  Angular velocity is at full range from the start.
2. ``arm_cmd_levels`` -- ramps arm + waist_yaw perturbation range,
   gated on velocity tracking quality.
"""

from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


_LAST_PRINTED_RATIO: float = -1.0


def arm_cmd_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    step_size: float = 0.05,
    reward_term_name: str = "track_lin_vel_xy",
) -> torch.Tensor:
    """Advance arm + waist_yaw curriculum when velocity tracking is good.

    Gated on locomotion quality: the arm perturbation range only increases
    when the mean ``track_lin_vel_xy`` reward exceeds 80% of its weight.
    This ensures the robot learns to walk before arm targets are introduced.

    Args:
        env: The RL environment instance.
        env_ids: Indices of environments being reset.
        step_size: How much to increase the ratio per advancement.
        reward_term_name: Reward term that gates progression.

    Returns:
        torch.Tensor: Current arm curriculum ratio in [0, 1].
    """
    global _LAST_PRINTED_RATIO
    command_term = env.command_manager.get_term("body_targets")

    reward_cfg = env.reward_manager.get_term_cfg(reward_term_name)
    # Reason: normalize by max_episode_length (steps), matching OpenHomie's
    # curriculum check: episode_sum / max_episode_length > 0.8 * weight.
    reward = (
        torch.mean(
            env.reward_manager._episode_sums[reward_term_name][env_ids]
        )
        / env.max_episode_length
    )

    if env.common_step_counter % env.max_episode_length == 0:
        if reward > reward_cfg.weight * 0.8:
            command_term._curriculum_ratio = min(
                command_term._curriculum_ratio + step_size, 1.0
            )

    ratio = command_term._curriculum_ratio

    if abs(ratio - _LAST_PRINTED_RATIO) > 0.005:
        _LAST_PRINTED_RATIO = ratio
        print(
            f"[Curriculum] arm_cmd_levels={ratio:.3f}"
            f"  reward={reward:.4f}"
            f"  threshold={reward_cfg.weight * 0.8:.4f}"
        )

    return torch.tensor(ratio, device=env.device)


def lin_vel_cmd_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    reward_term_name: str = "track_lin_vel_xy",
) -> torch.Tensor:
    """Widen linear velocity command range when tracking reward is high.

    Expands ``lin_vel_x`` and ``lin_vel_y`` by +/-0.1 m/s when the
    mean episode reward exceeds 80% of its weight, clamped to limits.

    Args:
        env: The RL environment instance.
        env_ids: Indices of environments being evaluated.
        reward_term_name: Reward term to monitor for progression.

    Returns:
        torch.Tensor: Current upper bound of lin_vel_x range.
    """
    command_term = env.command_manager.get_term("base_velocity")
    ranges = command_term.cfg.ranges
    limit_ranges = command_term.cfg.limit_ranges

    reward_term = env.reward_manager.get_term_cfg(reward_term_name)
    reward = (
        torch.mean(
            env.reward_manager._episode_sums[reward_term_name][env_ids]
        )
        / env.max_episode_length
    )

    if env.common_step_counter % env.max_episode_length == 0:
        if reward > reward_term.weight * 0.8:
            delta_command = torch.tensor([-0.1, 0.1], device=env.device)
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
            print(
                f"[Curriculum] lin_vel expanded: "
                f"x={ranges.lin_vel_x}, y={ranges.lin_vel_y}"
            )

    return torch.tensor(ranges.lin_vel_x[1], device=env.device)
