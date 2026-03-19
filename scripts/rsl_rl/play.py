"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
# Limit inference steps to avoid long-running headless sessions.
parser.add_argument("--max_steps", type=int, default=0, help="Max inference steps (0 means unlimited).")
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import os
import torch

from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from importlib.metadata import version as pkg_version

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_rl.rsl_rl.exporter import export_policy_as_onnx
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# `handle_deprecated_rsl_rl_cfg` is not available in some IsaacLab versions.
# Fall back to a no-op so playback remains runnable.
try:
    from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg  # type: ignore
except ImportError:
    def handle_deprecated_rsl_rl_cfg(agent_cfg, *_args, **_kwargs):
        return agent_cfg

# Import extensions to set up environment tasks
import custom_wbc.tasks  # noqa: F401
from custom_wbc.utils.exporter import attach_onnx_metadata


class ObsPadWrapper:
    """Pad observation vectors to match a checkpoint's expected input dims.

    This wrapper assumes observations come from RslRlVecEnvWrapper, represented as a TensorDict
    with top-level keys "policy" and "critic".
    """

    def __init__(self, env: RslRlVecEnvWrapper, pad_policy: int, pad_critic: int) -> None:
        self.env = env
        self.pad_policy = pad_policy
        self.pad_critic = pad_critic

        # Forward commonly used attributes.
        self.unwrapped = env.unwrapped
        self.device = env.device
        self.num_envs = env.num_envs
        self.max_episode_length = env.max_episode_length
        self.num_actions = env.num_actions
        # Some rsl-rl utilities may rely on the action space definitions.
        self.action_space = getattr(env, "action_space", None)
        self.single_action_space = getattr(env, "single_action_space", None)

    def _pad_obs(self, obs):
        if self.pad_policy > 0 and "policy" in obs.keys():
            p = obs["policy"]
            pad = torch.zeros((p.shape[0], self.pad_policy), device=p.device, dtype=p.dtype)
            obs["policy"] = torch.cat([p, pad], dim=-1)
        if self.pad_critic > 0 and "critic" in obs.keys():
            c = obs["critic"]
            pad = torch.zeros((c.shape[0], self.pad_critic), device=c.device, dtype=c.dtype)
            obs["critic"] = torch.cat([c, pad], dim=-1)
        return obs

    def get_observations(self):
        obs = self.env.get_observations()
        return self._pad_obs(obs)

    def step(self, actions):
        obs, rewards, dones, extras = self.env.step(actions)
        obs = self._pad_obs(obs)
        return obs, rewards, dones, extras

    def close(self):
        return self.env.close()

    def __getattr__(self, name: str):
        # Forward missing attributes/properties (e.g., cfg, action_space, etc.)
        return getattr(self.env, name)


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Play with RSL-RL agent."""
    agent_cfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, pkg_version("rsl-rl-lib"))

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)

    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    print(f"[INFO]: Loading model checkpoint from: {resume_path}")

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    log_dir = os.path.dirname(resume_path)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env)

    # Load checkpoint early so we can pad observations before constructing the runner.
    # This avoids input-dim mismatch when loading weights.
    ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)

    # If checkpoint expects larger observation dims, pad "policy"/"critic" with zeros.
    pad_policy = 0
    pad_critic = 0
    try:
        desired_actor_in = ckpt["actor_state_dict"]["mlp.0.weight"].shape[1]
        desired_critic_in = ckpt["critic_state_dict"]["mlp.0.weight"].shape[1]
        obs0 = env.get_observations()
        cur_policy_in = int(obs0["policy"].shape[-1])
        cur_critic_in = int(obs0["critic"].shape[-1])
        pad_policy = int(desired_actor_in - cur_policy_in)
        pad_critic = int(desired_critic_in - cur_critic_in)
    except Exception:
        pad_policy = 0
        pad_critic = 0

    if pad_policy > 0 or pad_critic > 0:
        env = ObsPadWrapper(env, pad_policy=pad_policy, pad_critic=pad_critic)

    # load previously trained model
    ppo_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)

    # Checkpoint compatibility:
    # - Some checkpoints store a combined `model_state_dict`.
    # - Others store separate `actor_state_dict` and `critic_state_dict`.
    if "model_state_dict" in ckpt:
        ppo_runner.load(resume_path)
    else:
        policy_module = ppo_runner.alg.policy
        if "actor_state_dict" in ckpt:
            actor_sd = ckpt["actor_state_dict"]
            actor_target_keys = set(policy_module.actor.state_dict().keys())
            actor_mapped_sd = {}
            for k, v in actor_sd.items():
                if k.startswith("mlp."):
                    k2 = k[len("mlp.") :]
                    if k2 in actor_target_keys:
                        actor_mapped_sd[k2] = v
                elif k in actor_target_keys:
                    actor_mapped_sd[k] = v
            policy_module.actor.load_state_dict(actor_mapped_sd, strict=False)
        if "critic_state_dict" in ckpt:
            critic_sd = ckpt["critic_state_dict"]
            critic_target_keys = set(policy_module.critic.state_dict().keys())
            critic_mapped_sd = {}
            for k, v in critic_sd.items():
                if k.startswith("mlp."):
                    k2 = k[len("mlp.") :]
                    if k2 in critic_target_keys:
                        critic_mapped_sd[k2] = v
                elif k in critic_target_keys:
                    critic_mapped_sd[k] = v
            policy_module.critic.load_state_dict(critic_mapped_sd, strict=False)

    # obtain the trained policy for inference
    policy = ppo_runner.get_inference_policy(device=env.unwrapped.device)

    # export policy to onnx/jit
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")

    export_policy_as_onnx(ppo_runner.alg.policy, export_model_dir, filename="policy.onnx")
    attach_onnx_metadata(env.unwrapped, resume_path, export_model_dir)

    # Copy exported ONNX to deployment location
    import shutil
    ws_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
    deploy_dest = os.path.join(ws_root, "src", "xhand_manip_controller", "config", "policies", "wbc_policy.onnx")
    os.makedirs(os.path.dirname(deploy_dest), exist_ok=True)
    shutil.copy2(os.path.join(export_model_dir, "policy.onnx"), deploy_dest)
    print(f"[INFO] Copied ONNX to deployment: {deploy_dest}")

    # reset environment
    obs = env.get_observations()
    if isinstance(obs, tuple):
        obs = obs[0]
    timestep = 0
    # simulate environment
    while simulation_app.is_running():
        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping
            actions = policy(obs)
            # env stepping
            obs, _, _, _ = env.step(actions)
        timestep += 1
        if args_cli.max_steps > 0 and timestep >= args_cli.max_steps:
            break
        if args_cli.video and timestep == args_cli.video_length:
            break

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()  # type: ignore[call-arg]
    # close sim app
    simulation_app.close()
