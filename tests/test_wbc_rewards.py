"""Unit tests for WBC reward functions.

Tests ``body_target_tracking`` and ``body_target_tracking_tanh`` to
verify they only compare the 15 commanded joints (arms + waist_yaw),
not all 29.

Imports the reward module file directly to avoid triggering the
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
# Direct-import rewards.py bypassing __init__.py (avoids isaaclab deps)
# ---------------------------------------------------------------------------

_REWARDS_PATH = (
    Path(__file__).resolve().parents[1]
    / "source"
    / "custom_wbc"
    / "custom_wbc"
    / "tasks"
    / "wbc"
    / "mdp"
    / "rewards.py"
)


@pytest.fixture(autouse=True)
def _patch_and_import(monkeypatch):
    """Mock isaaclab imports and load rewards.py directly."""
    fake = MagicMock()
    for mod_name in [
        "isaaclab", "isaaclab.utils", "isaaclab.utils.math",
        "isaaclab.assets", "isaaclab.managers", "isaaclab.sensors",
        "isaaclab.envs",
    ]:
        monkeypatch.setitem(sys.modules, mod_name, fake)


def _load_rewards():
    """Load the rewards module from file path."""
    spec = importlib.util.spec_from_file_location("wbc_rewards", _REWARDS_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_mock_env(
    num_envs: int = 4,
    num_joints: int = 29,
    cmd_indices: list[int] | None = None,
    joint_pos: torch.Tensor | None = None,
    full_body_cmd: torch.Tensor | None = None,
) -> MagicMock:
    """Build a mock ManagerBasedRLEnv with the minimum needed attrs.

    Args:
        num_envs: Number of environments.
        num_joints: Total joint count.
        cmd_indices: Indices of commanded joints (default: 15 arm+waist).
        joint_pos: Current joint positions (num_envs, num_joints).
        full_body_cmd: Full body command tensor (num_envs, num_joints).

    Returns:
        MagicMock: A mock environment.
    """
    if cmd_indices is None:
        cmd_indices = list(range(9, 24))

    if joint_pos is None:
        joint_pos = torch.zeros(num_envs, num_joints)

    if full_body_cmd is None:
        full_body_cmd = torch.zeros(num_envs, num_joints)

    cmd_term = MagicMock()
    cmd_term.full_body_command = full_body_cmd
    cmd_term._cmd_local = cmd_indices

    asset = MagicMock()
    asset.data.joint_pos = joint_pos

    env = MagicMock()
    env.scene.__getitem__ = MagicMock(return_value=asset)
    env.command_manager.get_term.return_value = cmd_term

    return env


def _asset_cfg(joint_ids: list[int] | None = None, num_joints: int = 29):
    """Build a minimal SceneEntityCfg-like object.

    Args:
        joint_ids: Joint ID list (default: range(num_joints)).
        num_joints: Number of joints.

    Returns:
        SimpleNamespace with name and joint_ids.
    """
    if joint_ids is None:
        joint_ids = list(range(num_joints))
    return SimpleNamespace(name="robot", joint_ids=joint_ids)


# ---------------------------------------------------------------------------
# Tests: body_target_tracking
# ---------------------------------------------------------------------------


class TestBodyTargetTracking:
    """Tests for body_target_tracking (L1 penalty, 15 joints only)."""

    def test_zero_error_returns_zero(self):
        """All commanded joints at target -> error = 0."""
        cmd_idx = [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
        pos = torch.zeros(4, 29)
        cmd = torch.zeros(4, 29)
        env = _make_mock_env(cmd_indices=cmd_idx, joint_pos=pos, full_body_cmd=cmd)

        mod = _load_rewards()
        result = mod.body_target_tracking(env, "body_targets", _asset_cfg())
        assert torch.allclose(result, torch.zeros(4))

    def test_only_commanded_joints_contribute(self):
        """Deviation in non-commanded joints (legs) should NOT affect reward."""
        cmd_idx = [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
        pos = torch.zeros(4, 29)
        cmd = torch.zeros(4, 29)
        pos[:, :9] = 5.0  # large leg deviation

        env = _make_mock_env(cmd_indices=cmd_idx, joint_pos=pos, full_body_cmd=cmd)

        mod = _load_rewards()
        result = mod.body_target_tracking(env, "body_targets", _asset_cfg())
        assert torch.allclose(result, torch.zeros(4)), (
            "Leg joint deviation should not contribute to tracking error"
        )

    def test_commanded_joint_deviation_produces_error(self):
        """Deviation in commanded joints produces positive L1 error."""
        cmd_idx = [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
        pos = torch.zeros(2, 29)
        cmd = torch.zeros(2, 29)
        for idx in cmd_idx:
            pos[:, idx] = 0.1
        expected_error = 0.1 * len(cmd_idx)

        env = _make_mock_env(
            num_envs=2, cmd_indices=cmd_idx, joint_pos=pos, full_body_cmd=cmd
        )

        mod = _load_rewards()
        result = mod.body_target_tracking(env, "body_targets", _asset_cfg())
        assert torch.allclose(result, torch.full((2,), expected_error), atol=1e-5)


# ---------------------------------------------------------------------------
# Tests: body_target_tracking_tanh
# ---------------------------------------------------------------------------


class TestBodyTargetTrackingTanh:
    """Tests for body_target_tracking_tanh (tanh reward, 15 joints only)."""

    def test_perfect_tracking_returns_one(self):
        """Zero error -> tanh reward = 1.0."""
        cmd_idx = list(range(14, 29))
        pos = torch.ones(3, 29) * 0.5
        cmd = torch.ones(3, 29) * 0.5
        env = _make_mock_env(
            num_envs=3, cmd_indices=cmd_idx, joint_pos=pos, full_body_cmd=cmd
        )

        mod = _load_rewards()
        result = mod.body_target_tracking_tanh(env, "body_targets", _asset_cfg())
        assert torch.allclose(result, torch.ones(3), atol=1e-5)

    def test_leg_deviation_does_not_reduce_reward(self):
        """Deviation only in legs -> tanh reward should still be ~1.0."""
        cmd_idx = list(range(14, 29))
        pos = torch.zeros(2, 29)
        cmd = torch.zeros(2, 29)
        pos[:, :14] = 10.0  # huge leg deviation

        env = _make_mock_env(
            num_envs=2, cmd_indices=cmd_idx, joint_pos=pos, full_body_cmd=cmd
        )

        mod = _load_rewards()
        result = mod.body_target_tracking_tanh(env, "body_targets", _asset_cfg())
        assert torch.allclose(result, torch.ones(2), atol=1e-5), (
            "Leg joint deviation should not reduce tanh reward"
        )

    def test_large_commanded_error_gives_low_reward(self):
        """Large deviation in commanded joints -> reward near 0."""
        cmd_idx = list(range(14, 29))
        pos = torch.zeros(2, 29)
        cmd = torch.zeros(2, 29)
        for idx in cmd_idx:
            pos[:, idx] = 5.0

        env = _make_mock_env(
            num_envs=2, cmd_indices=cmd_idx, joint_pos=pos, full_body_cmd=cmd
        )

        mod = _load_rewards()
        result = mod.body_target_tracking_tanh(
            env, "body_targets", _asset_cfg(), std=0.5
        )
        assert (result < 0.01).all(), (
            "Large commanded joint error should give reward near 0"
        )
