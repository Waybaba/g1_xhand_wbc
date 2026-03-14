"""Unified WBC environment configuration (merged standby + locomotion).

Trains a 29-DOF policy that can:
1. Track arbitrary arm (14) + waist_yaw (1) joint pose commands while
   standing -- with OpenHomie exponential curriculum.
2. Track velocity commands (vx, vy, wz) with bipedal gait when walking.
3. Mode-switch: when velocity > 0.1, body pose resampling freezes and
   the policy holds its last commanded arm/waist_yaw pose while walking.

Observation layout (111 dims):
  base_ang_vel(3) + projected_gravity(3) + velocity_commands(3)
  + body_pose_commands(15) + joint_pos(29) + joint_vel(29)
  + actions(29) = 111.
Critic obs: above + base_lin_vel(3) = 114.

Reward structure aligned with OpenHomie: high tracking weights, low
stability penalties, small alive reward.  Standing/walking differentiation
via gated feet_contact, base_xy_vel, and gait rewards only.

Two curricula: lin_vel_cmd_levels widens linear velocity range as
tracking improves; arm_cmd_levels gates arm perturbation on velocity
tracking quality.  Angular velocity at full range from start.
"""

import math

import isaaclab.sim as sim_utils
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from custom_wbc.tasks.wbc import mdp
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import (
    ActionsCfg as BaseActionsCfg,
    LocomotionVelocityRoughEnvCfg,
    ObservationsCfg as BaseObservationsCfg,
    RewardsCfg,
)
from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.terrains.trimesh import MeshPlaneTerrainCfg

from custom_wbc.robots.g1 import G1_CYLINDER_CFG, G1_BODY_ACTION_SCALE

# All 29 G1 body joints (legs + waist + arms, no hands)
G1_WBC_TERRAIN_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=9,
    num_cols=21,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    sub_terrains={
        "flat": MeshPlaneTerrainCfg(proportion=0.5),
    },
)

# All 29 G1 body joints (legs + waist + arms, no hands)
G1_BODY_JOINT_NAMES = [
    ".*_hip_pitch_joint", ".*_hip_roll_joint", ".*_hip_yaw_joint",
    ".*_knee_joint", ".*_ankle_pitch_joint", ".*_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    ".*_shoulder_pitch_joint", ".*_shoulder_roll_joint", ".*_shoulder_yaw_joint",
    ".*_elbow_joint",
    ".*_wrist_roll_joint", ".*_wrist_pitch_joint", ".*_wrist_yaw_joint",
]


@configclass
class WBCObservationsCfg(BaseObservationsCfg):
    """Unified WBC observations -- velocity commands + body pose commands.

    Policy obs: 3+3+3+15+29+29+29 = 111 dims.
    Critic obs: above + 3 (base_lin_vel) = 114 dims.
    """

    @configclass
    class WBCPolicyCfg(ObsGroup):
        """Policy observations for the unified WBC controller."""

        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel,
            noise=Unoise(n_min=-0.2, n_max=0.2),
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        velocity_commands = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "base_velocity"},
        )
        body_pose_commands = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "body_targets"},
        )
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=G1_BODY_JOINT_NAMES
                ),
            },
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=G1_BODY_JOINT_NAMES
                ),
            },
            noise=Unoise(n_min=-1.5, n_max=1.5),
        )
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class WBCCriticCfg(ObsGroup):
        """Critic observations: includes base_lin_vel as privileged info."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "base_velocity"},
        )
        body_pose_commands = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "body_targets"},
        )
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=G1_BODY_JOINT_NAMES
                ),
            },
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=G1_BODY_JOINT_NAMES
                ),
            },
        )
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.concatenate_terms = True

    policy: WBCPolicyCfg = WBCPolicyCfg()
    critic: WBCCriticCfg = WBCCriticCfg()


@configclass
class WBCActionsCfg(BaseActionsCfg):
    """Full 29-DOF G1 body (legs + waist + arms, no hands)."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=G1_BODY_JOINT_NAMES,
        scale=G1_BODY_ACTION_SCALE,
        use_default_offset=True,
    )


@configclass
class WBCRewards(RewardsCfg):
    """OpenHomie-aligned rewards: body pose tracking + locomotion.

    High tracking weights, low stability penalties, small alive reward.
    Gating is minimal: ``base_xy_vel`` and ``feet_contact`` are
    standing-only; ``gait`` is walking-only.
    """

    # -- task: body pose tracking (L1 penalty + tanh bonus) --
    joint_target_tracking = RewTerm(
        func=mdp.body_target_tracking,
        weight=-2.0,
        params={
            "command_name": "body_targets",
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=G1_BODY_JOINT_NAMES,
            ),
        },
    )
    joint_target_tracking_fine = RewTerm(
        func=mdp.body_target_tracking_tanh,
        weight=1.0,
        params={
            "command_name": "body_targets",
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=G1_BODY_JOINT_NAMES,
            ),
            "std": 0.5,
        },
    )

    # -- alive (matching locomotion env) --
    alive = RewTerm(func=mdp.is_alive, weight=0.15)

    # -- base stability (OpenHomie-aligned, ungated) --
    upright = RewTerm(func=mdp.upward, weight=-1.5)
    base_height = RewTerm(
        func=mdp.base_height_l2,
        weight=-10.0,
        params={"target_height": 0.78},
    )
    base_lin_vel_z = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    base_xy_vel = RewTerm(
        func=mdp.base_xy_vel_penalty,
        weight=-2.0,
        params={"command_name": "base_velocity"},
    )
    base_angular_velocity = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.025)

    # -- velocity tracking (OpenHomie-aligned weights) --
    track_lin_vel_xy = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp,
        weight=1.5,
        params={
            "std": math.sqrt(0.25),
            "command_name": "base_velocity",
        },
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_world_exp,
        weight=2.0,
        params={
            "std": math.sqrt(0.25),
            "command_name": "base_velocity",
        },
    )

    # -- gait (from locomotion, gated on velocity > 0.1) --
    gait = RewTerm(
        func=mdp.feet_gait,
        weight=0.5,
        params={
            "period": 0.8,
            "offset": [0.0, 0.5],
            "threshold": 0.55,
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=".*ankle_roll.*"
            ),
        },
    )
    feet_slide_penalty = RewTerm(
        func=mdp.feet_slide,
        weight=-0.2,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", body_names=".*ankle_roll.*"
            ),
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=".*ankle_roll.*"
            ),
        },
    )
    feet_clearance = RewTerm(
        func=mdp.foot_clearance_reward,
        weight=1.0,
        params={
            "std": 0.05,
            "tanh_mult": 2.0,
            "target_height": 0.1,
            "asset_cfg": SceneEntityCfg(
                "robot", body_names=".*ankle_roll.*"
            ),
        },
    )

    # -- joint regularization --
    joint_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-0.001,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    ".*_hip_.*", ".*_knee_joint", ".*_ankle_.*",
                    "waist_.*", ".*_shoulder_.*", ".*_elbow_joint",
                    ".*_wrist_.*",
                ],
            ),
        },
    )
    joint_acc = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-2.5e-7,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    ".*_hip_.*", ".*_knee_joint", ".*_ankle_.*",
                    "waist_.*", ".*_shoulder_.*", ".*_elbow_joint",
                    ".*_wrist_.*",
                ],
            ),
        },
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-5.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    ".*_hip_.*", ".*_knee_joint", ".*_ankle_.*",
                    "waist_.*", ".*_shoulder_.*", ".*_elbow_joint",
                    ".*_wrist_.*",
                ],
            ),
        },
    )
    energy_penalty = RewTerm(func=mdp.energy, weight=-2e-5)

    # -- feet --
    feet_contact = RewTerm(
        func=mdp.feet_contact_reward,
        weight=0.75,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=".*ankle_roll.*"
            ),
            "command_name": "base_velocity",
        },
    )

    # -- contacts --
    undesired_contacts_penalty = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1,
        params={
            "threshold": 1,
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["(?!.*ankle.*|.*_hand_.*).*"],
            ),
        },
    )

    # -- disable stock rewards (replaced above) --
    track_lin_vel_xy_exp = None
    track_ang_vel_z_exp = None
    lin_vel_z_l2 = None
    ang_vel_xy_l2 = None
    dof_torques_l2 = None
    dof_acc_l2 = None
    action_rate_l2 = None
    feet_air_time = None
    undesired_contacts = None
    flat_orientation_l2 = None


@configclass
class G1WBCEnvCfg(LocomotionVelocityRoughEnvCfg):
    """Unified WBC environment: standby + locomotion merged.

    Locomotion terrain grid, dark sky.  OpenHomie-aligned reward weights.
    Velocity-gated disturbances: gentle pushes when standing, aggressive
    when walking.  Body pose command with arm/waist_yaw curriculum gated
    on velocity tracking.  Linear velocity curriculum widens range as
    tracking improves; angular velocity at full range from start.
    50/50 standing/walking ratio.  Mode-switching freezes body commands
    during walking.
    """

    observations: WBCObservationsCfg = WBCObservationsCfg()
    actions: WBCActionsCfg = WBCActionsCfg()
    rewards: WBCRewards = WBCRewards()

    def __post_init__(self):
        """Finalize the environment configuration."""
        super().__post_init__()

        self.scene.num_envs = 4096
        self.scene.robot = G1_CYLINDER_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot"
        )
        self.scene.height_scanner = None

        # Flat terrain grid (same layout as locomotion for visual spacing)
        self.scene.terrain.terrain_generator = G1_WBC_TERRAIN_CFG
        self.scene.terrain.max_init_terrain_level = (
            G1_WBC_TERRAIN_CFG.num_rows - 1
        )

        # Dark sky: uniform dome light with no HDR texture
        from isaaclab.assets import AssetBaseCfg
        self.scene.sky_light = AssetBaseCfg(
            prim_path="/World/skyLight",
            spawn=sim_utils.DomeLightCfg(
                color=(0.75, 0.75, 0.75),
                intensity=3000.0,
            ),
        )

        self.sim.physx.gpu_max_rigid_contact_count = 2**24
        self.sim.physx.gpu_max_rigid_patch_count = 2**24

        # =============================================================
        # Domain randomization (velocity-gated: gentle standing, strong walking)
        # =============================================================

        # Friction
        self.events.physics_material = EventTerm(
            func=mdp.randomize_rigid_body_material,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                "static_friction_range": (0.1, 1.6),
                "dynamic_friction_range": (0.1, 1.2),
                "restitution_range": (0.0, 0.5),
                "num_buckets": 64,
            },
        )

        # Payload on torso (-1 to 5 kg)
        self.events.add_base_mass.params["asset_cfg"].body_names = [
            "torso_link"
        ]
        self.events.add_base_mass.params["mass_distribution_params"] = (
            -1.0,
            5.0,
        )
        self.events.add_base_mass.params["operation"] = "add"

        # Wrist mass randomization
        self.events.randomize_xhand_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", body_names=[".*_wrist_yaw_link"]
                ),
                "mass_distribution_params": (0.1, 3.0),
                "operation": "abs",
                "recompute_inertia": True,
            },
        )

        # CoM shift
        self.events.base_com = EventTerm(
            func=mdp.randomize_rigid_body_com,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", body_names="torso_link"
                ),
                "com_range": {
                    "x": (-0.05, 0.05),
                    "y": (-0.1, 0.1),
                    "z": (-0.1, 0.1),
                },
            },
        )

        # Joint calibration error
        self.events.add_joint_default_pos = EventTerm(
            func=mdp.randomize_joint_default_pos,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=[".*"]
                ),
                "pos_distribution_params": (-0.01, 0.01),
                "operation": "add",
            },
        )

        # Reason: velocity-gated forces -- gentle when standing, strong
        # when walking.  Standing uses standby-level disturbances for
        # stable balance learning; walking uses locomotion-level for
        # robust gait training.
        self.events.base_external_force_torque = EventTerm(
            func=mdp.velocity_gated_external_force,
            mode="interval",
            interval_range_s=(0.0, 0.0),
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", body_names=["torso_link"]
                ),
                "command_name": "base_velocity",
                "standing_force_range": (-2.0, 2.0),
                "standing_torque_range": (-1.0, 1.0),
                "walking_force_range": (-10.0, 10.0),
                "walking_torque_range": (-5.0, 5.0),
            },
        )

        # Reason: velocity-gated pushes -- standby-strength when standing,
        # locomotion-strength when walking.
        self.events.push_robot = EventTerm(
            func=mdp.velocity_gated_push,
            mode="interval",
            interval_range_s=(1.0, 3.0),
            params={
                "command_name": "base_velocity",
                "standing_velocity_range": {
                    "x": (-0.3, 0.3),
                    "y": (-0.3, 0.3),
                    "z": (-0.1, 0.1),
                    "roll": (-0.15, 0.15),
                    "pitch": (-0.15, 0.15),
                    "yaw": (-0.3, 0.3),
                },
                "walking_velocity_range": {
                    "x": (-1.0, 1.0),
                    "y": (-1.0, 1.0),
                    "z": (-0.3, 0.3),
                    "roll": (-0.5, 0.5),
                    "pitch": (-0.5, 0.5),
                    "yaw": (-1.0, 1.0),
                },
            },
        )

        # Disable wrist forces initially
        self.events.left_hand_force = None
        self.events.right_hand_force = None

        # Reset with perturbations
        self.events.reset_robot_joints.params["position_range"] = (
            0.95,
            1.05,
        )
        self.events.reset_base.params = {
            "pose_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "yaw": (-3.14, 3.14),
            },
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.3, 0.3),
                "z": (-0.1, 0.1),
                "roll": (-0.1, 0.1),
                "pitch": (-0.15, 0.15),
                "yaw": (-0.3, 0.3),
            },
        }

        # =============================================================
        # Commands: velocity + body pose with mode-switching
        # =============================================================

        # Velocity command (50/50 standing/walking, lin_vel curriculum)
        self.commands.base_velocity = mdp.UniformLevelVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(4.0, 4.0),
            heading_command=False,
            debug_vis=True,
            rel_standing_envs=0.5,
            ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
                lin_vel_x=(0.0, 0.5),
                lin_vel_y=(-0.1, 0.1),
                ang_vel_z=(-0.8, 0.8),
            ),
            limit_ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
                lin_vel_x=(-0.8, 1.2),
                lin_vel_y=(-0.5, 0.5),
                ang_vel_z=(-0.8, 0.8),
            ),
        )

        # Body pose command (arm + waist_yaw curriculum, freeze during walking)
        self.commands.body_targets = mdp.BodyPoseCommandCfg(
            asset_name="robot",
            resampling_time_range=(1.0, 3.0),
            joint_names=G1_BODY_JOINT_NAMES,
            leg_offset_range=(-0.05, 0.05),
            waist_offset_range=(-0.2, 0.2),
            waist_yaw_offset_range=(-1.0, 1.0),
            arm_offset_range=(-0.8, 0.8),
            initial_ratio=0.0,
            interpolation_duration=1.0,
            velocity_command_name="base_velocity",
            debug_vis=True,
        )

        # =============================================================
        # Curriculum: arm perturbation + linear velocity expansion
        # =============================================================
        self.curriculum.terrain_levels = None
        self.curriculum.arm_cmd_levels = CurrTerm(
            func=mdp.arm_cmd_levels,
            params={
                "step_size": 0.05,
                "reward_term_name": "track_lin_vel_xy",
            },
        )
        self.curriculum.lin_vel_cmd_levels = CurrTerm(
            func=mdp.lin_vel_cmd_levels,
        )
        self.curriculum.ang_vel_cmd_levels = None

        # =============================================================
        # Terminations
        # =============================================================
        self.terminations.base_contact.params[
            "sensor_cfg"
        ].body_names = "torso_link"
        self.terminations.bad_orientation = DoneTerm(
            func=mdp.bad_orientation, params={"limit_angle": 0.8}
        )
        self.terminations.base_height = DoneTerm(
            func=mdp.root_height_below_minimum,
            params={"minimum_height": 0.2},
        )


@configclass
class G1WBCEnvCfg_PLAY(G1WBCEnvCfg):
    """Play configuration for the unified WBC task."""

    def __post_init__(self):
        """Reduce scene size and disable most randomization."""
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.episode_length_s = 40.0
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None

        # Smaller terrain grid for play
        self.scene.terrain.max_init_terrain_level = None
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False

        # Full arm range for play
        self.commands.body_targets.initial_ratio = 1.0
