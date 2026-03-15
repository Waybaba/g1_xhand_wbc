"""Unit tests for WBC curriculum functions.

Tests ``arm_cmd_levels`` threshold changes and ``lin_vel_cmd_levels``
walking-env gating logic.

Imports curriculum module file directly to avoid triggering the
package __init__.py which star-imports from isaaclab.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

# ---------------------------------------------------------------------------
# Direct-import curriculums.py bypassing __init__.py
# ---------------------------------------------------------------------------

_CURR_PATH = (
    Path(__file__).resolve().parents[1]
    / "source"
    / "custom_wbc"
    / "custom_wbc"
    / "tasks"
    / "wbc"
    / "mdp"
    / "curriculums.py"
)


def _yaw_quat(quat):
    """Simplified yaw_quat for unit-testing (identity rotation)."""
    quat_yaw = quat.clone()
    quat_yaw[:, :2] = 0.0
    norm = torch.norm(quat_yaw[:, 2:], dim=1, keepdim=True).clamp(min=1e-8)
    quat_yaw[:, 2:] /= norm
    return quat_yaw


def _quat_apply_inverse(q, v):
    """Simplified quat_apply_inverse (identity rotation)."""
    return v


@pytest.fixture(autouse=True)
def _patch_isaaclab(monkeypatch):
    """Patch isaaclab imports so tests run without IsaacLab."""
    fake = MagicMock()
    for mod_name in [
        "isaaclab", "isaaclab.utils", "isaaclab.assets",
        "isaaclab.managers", "isaaclab.sensors", "isaaclab.envs",
    ]:
        monkeypatch.setitem(sys.modules, mod_name, fake)

    math_mod = MagicMock()
    math_mod.quat_apply_inverse = _quat_apply_inverse
    math_mod.yaw_quat = _yaw_quat
    monkeypatch.setitem(sys.modules, "isaaclab.utils.math", math_mod)


def _load_curriculums():
    """Load the curriculums module from file path."""
    spec = importlib.util.spec_from_file_location("wbc_curr", _CURR_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_vel_curriculum_env(
    num_envs: int = 100,
    step: int = 2000,
    vel_cmds: torch.Tensor | None = None,
    root_quat_w: torch.Tensor | None = None,
    root_lin_vel_w: torch.Tensor | None = None,
    reward_weight: float = 1.5,
    lin_vel_x: tuple = (0.0, 0.5),
    lin_vel_y: tuple = (-0.1, 0.1),
    limit_lin_vel_x: tuple = (-0.8, 1.2),
    limit_lin_vel_y: tuple = (-0.5, 0.5),
) -> MagicMock:
    """Build a mock env for lin_vel_cmd_levels testing.

    Args:
        num_envs: Number of environments.
        step: Current global step counter.
        vel_cmds: Velocity command tensor (num_envs, 3).
        root_quat_w: Root quaternion in world frame (num_envs, 4).
        root_lin_vel_w: Root linear velocity in world frame (num_envs, 3).
        reward_weight: Weight of the tracking reward term.
        lin_vel_x: Current lin_vel_x range.
        lin_vel_y: Current lin_vel_y range.
        limit_lin_vel_x: Limit lin_vel_x range.
        limit_lin_vel_y: Limit lin_vel_y range.

    Returns:
        MagicMock: A mock environment.
    """
    if vel_cmds is None:
        vel_cmds = torch.zeros(num_envs, 3)
    if root_quat_w is None:
        root_quat_w = torch.tensor([[0, 0, 0, 1.0]]).expand(num_envs, -1).clone()
    if root_lin_vel_w is None:
        root_lin_vel_w = torch.zeros(num_envs, 3)

    env = MagicMock()
    env.num_envs = num_envs
    env.device = "cpu"
    env.common_step_counter = step

    env.command_manager.get_command.return_value = vel_cmds

    ranges_obj = SimpleNamespace(
        lin_vel_x=list(lin_vel_x),
        lin_vel_y=list(lin_vel_y),
    )
    limit_obj = SimpleNamespace(
        lin_vel_x=list(limit_lin_vel_x),
        lin_vel_y=list(limit_lin_vel_y),
    )
    cmd_term = MagicMock()
    cmd_term.cfg.ranges = ranges_obj
    cmd_term.cfg.limit_ranges = limit_obj
    env.command_manager.get_term.return_value = cmd_term

    reward_cfg = MagicMock()
    reward_cfg.weight = reward_weight
    env.reward_manager.get_term_cfg.return_value = reward_cfg

    asset = MagicMock()
    asset.data.root_quat_w = root_quat_w
    asset.data.root_lin_vel_w = root_lin_vel_w
    env.scene.__getitem__ = MagicMock(return_value=asset)

    log = {"Episode_Reward/track_lin_vel_xy": 0.0}
    env.extras = {"log": log}

    return env


# ---------------------------------------------------------------------------
# Tests: lin_vel_cmd_levels gating
# ---------------------------------------------------------------------------


class TestLinVelCmdLevelsGating:
    """Tests for walking-env gating in lin_vel_cmd_levels."""

    def test_all_standing_no_expansion(self):
        """When all envs are standing (vel_cmd=0), range should NOT expand."""
        env = _make_vel_curriculum_env(
            num_envs=100,
            step=2000,
            vel_cmds=torch.zeros(100, 3),
        )
        env.extras = {"log": {"Episode_Reward/alive": 0.12}}
        mod = _load_curriculums()

        initial_x_max = env.command_manager.get_term("base_velocity").cfg.ranges.lin_vel_x[1]
        mod.lin_vel_cmd_levels(env, list(range(100)))
        final_x_max = env.command_manager.get_term("base_velocity").cfg.ranges.lin_vel_x[1]

        assert final_x_max == initial_x_max, (
            "Range should not expand when all envs are standing"
        )

    def test_walking_envs_with_good_tracking_expands(self):
        """Walking envs with good velocity tracking should trigger expansion."""
        num_envs = 100
        vel_cmds = torch.zeros(num_envs, 3)
        vel_cmds[50:, 0] = 0.5

        root_vel = torch.zeros(num_envs, 3)
        root_vel[50:, 0] = 0.5  # perfectly tracking

        root_quat = torch.tensor([[0, 0, 0, 1.0]]).expand(num_envs, -1).clone()

        env = _make_vel_curriculum_env(
            num_envs=num_envs,
            step=2000,
            vel_cmds=vel_cmds,
            root_quat_w=root_quat,
            root_lin_vel_w=root_vel,
        )
        # alive must be above gate threshold for expansion
        env.extras = {"log": {"Episode_Reward/alive": 0.12}}
        mod = _load_curriculums()

        initial_x_max = env.command_manager.get_term("base_velocity").cfg.ranges.lin_vel_x[1]
        mod.lin_vel_cmd_levels(env, list(range(num_envs)))
        final_x_max = env.command_manager.get_term("base_velocity").cfg.ranges.lin_vel_x[1]

        assert final_x_max > initial_x_max, (
            "Range should expand when walking envs track velocity well"
        )

    def test_walking_envs_with_poor_tracking_no_expansion(self):
        """Walking envs with bad tracking should NOT trigger expansion."""
        num_envs = 100
        vel_cmds = torch.zeros(num_envs, 3)
        vel_cmds[50:, 0] = 0.5

        root_vel = torch.zeros(num_envs, 3)
        # walking envs have zero actual velocity -- terrible tracking

        root_quat = torch.tensor([[0, 0, 0, 1.0]]).expand(num_envs, -1).clone()

        env = _make_vel_curriculum_env(
            num_envs=num_envs,
            step=2000,
            vel_cmds=vel_cmds,
            root_quat_w=root_quat,
            root_lin_vel_w=root_vel,
        )
        # alive is fine but tracking is bad
        env.extras = {"log": {"Episode_Reward/alive": 0.12}}
        mod = _load_curriculums()

        initial_x_max = env.command_manager.get_term("base_velocity").cfg.ranges.lin_vel_x[1]
        mod.lin_vel_cmd_levels(env, list(range(num_envs)))
        final_x_max = env.command_manager.get_term("base_velocity").cfg.ranges.lin_vel_x[1]

        assert final_x_max == initial_x_max, (
            "Range should NOT expand when walking envs track poorly"
        )

    def test_low_alive_blocks_expansion(self):
        """Even with good tracking, low alive should block expansion."""
        num_envs = 100
        vel_cmds = torch.zeros(num_envs, 3)
        vel_cmds[50:, 0] = 0.5

        root_vel = torch.zeros(num_envs, 3)
        root_vel[50:, 0] = 0.5  # perfectly tracking

        root_quat = torch.tensor([[0, 0, 0, 1.0]]).expand(num_envs, -1).clone()

        env = _make_vel_curriculum_env(
            num_envs=num_envs,
            step=2000,
            vel_cmds=vel_cmds,
            root_quat_w=root_quat,
            root_lin_vel_w=root_vel,
        )
        # alive is too low — robot is dying
        env.extras = {"log": {"Episode_Reward/alive": 0.03}}
        mod = _load_curriculums()

        initial_x_max = env.command_manager.get_term("base_velocity").cfg.ranges.lin_vel_x[1]
        mod.lin_vel_cmd_levels(env, list(range(num_envs)))
        final_x_max = env.command_manager.get_term("base_velocity").cfg.ranges.lin_vel_x[1]

        assert final_x_max == initial_x_max, (
            "Range should NOT expand when alive reward is below gate"
        )


# ---------------------------------------------------------------------------
# Tests: arm_cmd_levels thresholds
# ---------------------------------------------------------------------------


class TestArmCmdLevelsThresholds:
    """Tests for arm_cmd_levels with updated thresholds."""

    def _make_arm_env(self, step: int, alive_reward: float):
        """Build mock env for arm_cmd_levels.

        Args:
            step: Global step counter.
            alive_reward: Alive reward value in log.

        Returns:
            MagicMock env.
        """
        env = MagicMock()
        env.device = "cpu"
        env.common_step_counter = step

        cmd_term = MagicMock()
        cmd_term._curriculum_ratio = 0.5
        env.command_manager.get_term.return_value = cmd_term

        env.extras = {"log": {"Episode_Reward/alive": alive_reward}}
        return env

    def test_advance_at_high_alive(self):
        """With alive=0.12 (> 0.10 threshold), ratio should advance."""
        env = self._make_arm_env(step=5000, alive_reward=0.12)
        mod = _load_curriculums()

        mod.arm_cmd_levels(
            env, [],
            advance_size=0.01,
            retreat_size=0.02,
            ramp_interval=5000,
            alive_advance_threshold=0.10,
            alive_retreat_threshold=0.03,
        )
        cmd_term = env.command_manager.get_term("body_targets")
        assert cmd_term._curriculum_ratio == 0.51

    def test_retreat_at_low_alive(self):
        """With alive=0.02 (< 0.03 threshold), ratio should retreat."""
        env = self._make_arm_env(step=5000, alive_reward=0.02)
        mod = _load_curriculums()

        mod.arm_cmd_levels(
            env, [],
            advance_size=0.01,
            retreat_size=0.02,
            ramp_interval=5000,
            alive_advance_threshold=0.10,
            alive_retreat_threshold=0.03,
        )
        cmd_term = env.command_manager.get_term("body_targets")
        assert cmd_term._curriculum_ratio == 0.48

    def test_hold_in_dead_zone(self):
        """With alive=0.06 (between 0.03 and 0.10), ratio should hold."""
        env = self._make_arm_env(step=5000, alive_reward=0.06)
        mod = _load_curriculums()

        mod.arm_cmd_levels(
            env, [],
            advance_size=0.01,
            retreat_size=0.02,
            ramp_interval=5000,
            alive_advance_threshold=0.10,
            alive_retreat_threshold=0.03,
        )
        cmd_term = env.command_manager.get_term("body_targets")
        assert cmd_term._curriculum_ratio == 0.5
