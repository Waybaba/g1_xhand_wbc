"""Curriculum terms for the unified WBC controller.

Single curriculum: ``arm_cmd_levels`` ramps arm + waist_yaw perturbation
range, gated on velocity tracking quality.  No velocity curriculum --
full velocity range is available from the start (OpenHomie-aligned).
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
    reward = (
        torch.mean(
            env.reward_manager._episode_sums[reward_term_name][env_ids]
        )
        / env.max_episode_length_s
    )

    # Reason: only check at episode boundaries to avoid noisy per-step updates.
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
