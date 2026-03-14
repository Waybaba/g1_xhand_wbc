"""Velocity command with curriculum-compatible limit ranges.

Extends the stock ``UniformVelocityCommandCfg`` with a ``limit_ranges``
field that curriculum terms use to cap progressive range expansion.
"""

from __future__ import annotations

from dataclasses import MISSING

from isaaclab.envs.mdp import UniformVelocityCommandCfg
from isaaclab.utils import configclass


@configclass
class UniformLevelVelocityCommandCfg(UniformVelocityCommandCfg):
    """Velocity command config with upper-bound ``limit_ranges`` for curriculum.

    Attributes:
        limit_ranges: Hard limits that the curriculum will not exceed.
    """

    limit_ranges: UniformVelocityCommandCfg.Ranges = MISSING
