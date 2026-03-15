"""Export a WBC checkpoint as ONNX for deployment (no Isaac Sim needed).

Usage:
    conda activate wbc
    cd ~/Desktop/xhand_manip_ws/locomotion/g1_xhand_wbc
    python scripts/export_deploy.py --run wbc_v10_local --checkpoint model_7000.pt
"""

import argparse
import os
import shutil

import onnx
import torch
import torch.nn as nn


BODY_JOINT_NAMES = [
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
    "left_hip_roll_joint", "right_hip_roll_joint", "waist_roll_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_pitch_joint",
    "left_knee_joint", "right_knee_joint",
    "left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint", "right_ankle_pitch_joint",
    "left_shoulder_roll_joint", "right_shoulder_roll_joint",
    "left_ankle_roll_joint", "right_ankle_roll_joint",
    "left_shoulder_yaw_joint", "right_shoulder_yaw_joint",
    "left_elbow_joint", "right_elbow_joint",
    "left_wrist_roll_joint", "right_wrist_roll_joint",
    "left_wrist_pitch_joint", "right_wrist_pitch_joint",
    "left_wrist_yaw_joint", "right_wrist_yaw_joint",
]

# Reason: training BodyPoseCommand outputs arms (14) then waist_yaw (1).
# Order: _cmd_local = _arm_local + _waist_yaw_local.
BODY_POSE_CMD_INDICES = [
    11, 12,  # shoulder_pitch L/R
    15, 16,  # shoulder_roll L/R
    19, 20,  # shoulder_yaw L/R
    21, 22,  # elbow L/R
    23, 24,  # wrist_roll L/R
    25, 26,  # wrist_pitch L/R
    27, 28,  # wrist_yaw L/R
    2,       # waist_yaw (LAST)
]

N_JOINTS = 29
N_BODY_CMD = 15
N_VEL_CMD = 3
EXPECTED_OBS = 3 + 3 + N_VEL_CMD + N_BODY_CMD + N_JOINTS + N_JOINTS + N_JOINTS  # 111

_DEFAULT_POS = {
    "left_hip_pitch_joint": -0.312, "right_hip_pitch_joint": -0.312,
    "left_knee_joint": 0.669, "right_knee_joint": 0.669,
    "left_ankle_pitch_joint": -0.363, "right_ankle_pitch_joint": -0.363,
    "left_elbow_joint": 0.6, "right_elbow_joint": 0.6,
    "left_shoulder_roll_joint": 0.2, "right_shoulder_roll_joint": -0.2,
    "left_shoulder_pitch_joint": 0.2, "right_shoulder_pitch_joint": 0.2,
}

ARMATURE_5020 = 0.003609725
ARMATURE_7520_14 = 0.010177520
ARMATURE_7520_22 = 0.025101925
ARMATURE_4010 = 0.00425

NATURAL_FREQ = 10 * 2.0 * 3.1415926535
DAMPING_RATIO = 2.0

_KP_7520_14 = ARMATURE_7520_14 * NATURAL_FREQ ** 2
_KP_7520_22 = ARMATURE_7520_22 * NATURAL_FREQ ** 2
_KP_5020 = ARMATURE_5020 * NATURAL_FREQ ** 2
_KP_4010 = ARMATURE_4010 * NATURAL_FREQ ** 2

_KD_7520_14 = 2 * DAMPING_RATIO * ARMATURE_7520_14 * NATURAL_FREQ
_KD_7520_22 = 2 * DAMPING_RATIO * ARMATURE_7520_22 * NATURAL_FREQ
_KD_5020 = 2 * DAMPING_RATIO * ARMATURE_5020 * NATURAL_FREQ
_KD_4010 = 2 * DAMPING_RATIO * ARMATURE_4010 * NATURAL_FREQ

_JOINT_PROPS = {
    "hip_pitch": (_KP_7520_14, _KD_7520_14, 88.0),
    "hip_roll":  (_KP_7520_22, _KD_7520_22, 139.0),
    "hip_yaw":   (_KP_7520_14, _KD_7520_14, 88.0),
    "knee":      (_KP_7520_22, _KD_7520_22, 139.0),
    "ankle_pitch": (2 * _KP_5020, 2 * _KD_5020, 50.0),
    "ankle_roll":  (2 * _KP_5020, 2 * _KD_5020, 50.0),
    "waist_yaw":   (_KP_7520_14, _KD_7520_14, 88.0),
    "waist_roll":  (2 * _KP_5020, 2 * _KD_5020, 50.0),
    "waist_pitch": (2 * _KP_5020, 2 * _KD_5020, 50.0),
    "shoulder_pitch": (_KP_5020, _KD_5020, 25.0),
    "shoulder_roll":  (_KP_5020, _KD_5020, 25.0),
    "shoulder_yaw":   (_KP_5020, _KD_5020, 25.0),
    "elbow":          (_KP_5020, _KD_5020, 25.0),
    "wrist_roll":     (_KP_5020, _KD_5020, 25.0),
    "wrist_pitch":    (_KP_4010, _KD_4010, 5.0),
    "wrist_yaw":      (_KP_4010, _KD_4010, 5.0),
}


def _lookup(name: str) -> tuple[float, float, float]:
    """Return (stiffness, damping, effort) for a joint by name."""
    for key, val in _JOINT_PROPS.items():
        if key in name:
            return val
    raise ValueError(f"Unknown joint: {name}")


def _build_arrays() -> dict[str, list[float]]:
    """Build 29-element arrays for stiffness, damping, default_pos, action_scale."""
    kp, kd, default_pos, action_scale = [], [], [], []
    for name in BODY_JOINT_NAMES:
        s, d, effort = _lookup(name)
        kp.append(s)
        kd.append(d)
        default_pos.append(_DEFAULT_POS.get(name, 0.0))
        action_scale.append(round(0.25 * effort / s, 6))
    return {
        "stiffness": kp, "damping": kd,
        "default_pos": default_pos, "action_scale": action_scale,
    }


def list_to_csv(arr, decimals=6):
    """Serialize a list to CSV string."""
    parts = []
    for x in arr:
        if isinstance(x, float):
            parts.append(f"{x:.{decimals}f}")
        else:
            parts.append(str(x))
    return ",".join(parts)


class EmpiricalNormalizer(nn.Module):
    """Running-mean normalizer matching rsl_rl.networks.EmpiricalNormalization."""

    def __init__(self, input_dim: int, eps: float = 1e-2):
        super().__init__()
        self.eps = eps
        self.register_buffer("mean", torch.zeros(input_dim))
        self.register_buffer("var", torch.ones(input_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize observation."""
        return (x - self.mean) / (torch.sqrt(self.var) + self.eps)


class DeployablePolicy(nn.Module):
    """WBC policy wrapper for ONNX export (111-dim obs)."""

    def __init__(self, actor: nn.Sequential, normalizer: EmpiricalNormalizer | None = None):
        super().__init__()
        self.actor = actor
        self.normalizer = normalizer

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Run policy.

        Args:
            obs: [batch, 111].

        Returns:
            torch.Tensor: [batch, 29].
        """
        if self.normalizer is not None:
            obs = self.normalizer(obs)
        return self.actor(obs)


def main():
    """Export WBC checkpoint as ONNX with metadata."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Run name under logs/rsl_rl/custom_g1_wbc/")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint file (default: latest)")
    parser.add_argument("--output", default=None, help="Output path")
    args = parser.parse_args()

    log_dir = os.path.join("logs", "rsl_rl", "custom_g1_wbc", args.run)
    if not os.path.isdir(log_dir):
        raise FileNotFoundError(f"Run not found: {log_dir}")

    if args.checkpoint:
        ckpt_path = os.path.join(log_dir, args.checkpoint)
    else:
        pts = sorted(
            [f for f in os.listdir(log_dir) if f.startswith("model_") and f.endswith(".pt")],
            key=lambda f: int(f.split("_")[1].split(".")[0]),
        )
        ckpt_path = os.path.join(log_dir, pts[-1])

    print(f"Loading: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")

    # rsl-rl 5.x uses actor_state_dict; older uses model_state_dict
    if "actor_state_dict" in ckpt:
        sd = ckpt["actor_state_dict"]
        mlp_prefix = "mlp."
        norm_key = "obs_normalizer._mean"
    elif "model_state_dict" in ckpt:
        sd = ckpt["model_state_dict"]
        mlp_prefix = "actor."
        norm_key = "actor_obs_normalizer._mean"
    elif "state_dict" in ckpt:
        sd = ckpt["state_dict"]
        mlp_prefix = "actor."
        norm_key = "actor_obs_normalizer._mean"
    else:
        keys = list(ckpt.keys())
        raise KeyError(
            f"Checkpoint has neither 'actor_state_dict' nor 'model_state_dict' "
            f"nor 'state_dict'. Available keys: {keys}"
        )

    first_weight = f"{mlp_prefix}0.weight"
    last_weight = f"{mlp_prefix}6.weight"
    in_dim = sd[first_weight].shape[1]
    out_dim = sd[last_weight].shape[0]
    print(f"Actor: {in_dim} -> [512, 256, 128] -> {out_dim}")

    assert in_dim == EXPECTED_OBS, f"Expected {EXPECTED_OBS}, got {in_dim}"
    assert out_dim == N_JOINTS, f"Expected {N_JOINTS}, got {out_dim}"

    actor = nn.Sequential(
        nn.Linear(in_dim, 512), nn.ELU(),
        nn.Linear(512, 256), nn.ELU(),
        nn.Linear(256, 128), nn.ELU(),
        nn.Linear(128, out_dim),
    )
    actor_sd = {k.replace(mlp_prefix, ""): v for k, v in sd.items() if k.startswith(mlp_prefix)}
    actor.load_state_dict(actor_sd)
    actor.eval()

    normalizer = None
    if norm_key in sd:
        normalizer = EmpiricalNormalizer(in_dim)
        normalizer.mean.copy_(sd[norm_key].squeeze())
        normalizer.var.copy_(sd[norm_key.replace("_mean", "_var")].squeeze())
        print("Loaded normalizer")

    arrays = _build_arrays()
    deploy = DeployablePolicy(actor, normalizer)
    deploy.eval()

    onnx_dir = os.path.join(log_dir, "exported")
    os.makedirs(onnx_dir, exist_ok=True)
    onnx_path = os.path.join(onnx_dir, "policy.onnx")

    torch.onnx.export(
        deploy, torch.zeros(1, EXPECTED_OBS), onnx_path,
        export_params=True, opset_version=11,
        input_names=["obs"], output_names=["actions"],
    )
    print(f"Exported: {onnx_path}")

    default_pos_all = arrays["default_pos"]
    body_pose_cmd_defaults = [default_pos_all[i] for i in BODY_POSE_CMD_INDICES]

    metadata = {
        "run_path": ckpt_path,
        "joint_names": list_to_csv(BODY_JOINT_NAMES),
        "joint_stiffness": list_to_csv(arrays["stiffness"]),
        "joint_damping": list_to_csv(arrays["damping"]),
        "default_joint_pos": list_to_csv(arrays["default_pos"]),
        "action_scale": list_to_csv(arrays["action_scale"]),
        "command_names": "base_velocity,body_targets",
        "observation_names": "base_ang_vel,projected_gravity,velocity_commands,body_pose_commands,joint_pos,joint_vel,actions",
        "observation_history_lengths": "1,1,1,1,1,1,1",
        "body_pose_command_indices": list_to_csv(BODY_POSE_CMD_INDICES),
        "body_pose_command_defaults": list_to_csv(body_pose_cmd_defaults),
    }

    model = onnx.load(onnx_path)
    for k, v in metadata.items():
        entry = onnx.StringStringEntryProto()
        entry.key = k
        entry.value = v
        model.metadata_props.append(entry)
    onnx.save(model, onnx_path)
    print(f"Metadata attached")

    ws_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    dest = args.output or os.path.join(ws_root, "src", "xhand_manip_controller", "config", "policies", "wbc_policy.onnx")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    shutil.copy2(onnx_path, dest)
    print(f"Copied to: {dest}")


if __name__ == "__main__":
    main()
