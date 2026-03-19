import os

from rsl_rl.runners.on_policy_runner import OnPolicyRunner

from custom_wbc.utils.exporter import attach_onnx_metadata
from isaaclab_rl.rsl_rl.exporter import export_policy_as_onnx


class MyOnPolicyRunner(OnPolicyRunner):
    """Runner that exports an ONNX policy locally on checkpoint save."""

    def save(self, path: str, infos=None):
        """Save the model and export ONNX with metadata."""
        super().save(path, infos)
        policy_path = path.split("model")[0]
        filename = "policy.onnx"
        # Some IsaacLab/rsl-rl versions do not provide `export_policy_to_onnx()` on the base runner.
        # Export ONNX locally via the isaaclab_rl exporter util instead.
        export_policy_as_onnx(self.alg.policy, policy_path, filename=filename)
        attach_onnx_metadata(self.env.unwrapped, path, path=policy_path, filename=filename)
