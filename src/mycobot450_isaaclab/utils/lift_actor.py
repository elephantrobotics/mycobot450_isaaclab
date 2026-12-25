"""Train a carry actor while retaining an independently validated grasp policy."""

import copy

import torch
from rsl_rl.models import MLPModel
from rsl_rl.utils import unpad_trajectories


class FeaturePhaseActor(torch.nn.Module):
    """Exportable actor on the shared 43-feature input."""

    def __init__(self, carry, grasp):
        super().__init__()
        self.carry, self.grasp = carry, grasp

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        weight = ((features[:, 16:17] - 0.08) / 0.04).clamp(0, 1)
        return torch.lerp(self.grasp(features[:, :34]).clamp(-1, 1), self.carry(features).clamp(-1, 1), weight)


class LiftPhaseActor(MLPModel):
    """PPO sees the same blended policy that is executed and exported.

    The carry parameters and distribution are shared with the original actor,
    preserving the optimizer's parameter references. The grasp network is frozen.
    """

    def __init__(self, actor, grasp, *, grasp_source, grasp_hash):
        torch.nn.Module.__init__(self)
        self.obs_groups, self.obs_dim = actor.obs_groups, actor.obs_dim
        self.obs_normalization = actor.obs_normalization
        self.obs_normalizer, self.mlp, self.distribution = actor.obs_normalizer, actor.mlp, actor.distribution
        self.grasp = grasp.eval()
        for parameter in self.grasp.parameters():
            parameter.requires_grad_(False)
        self.grasp_source, self.grasp_hash = grasp_source, grasp_hash

    def train(self, mode=True):
        super().train(mode)
        self.grasp.eval()
        return self

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        obs = unpad_trajectories(obs, masks) if masks is not None else obs
        carry = super().forward(obs, hidden_state=hidden_state).clamp(-1, 1)
        features = torch.cat([obs[group] for group in self.obs_groups], dim=-1)
        with torch.no_grad():
            grasp = self.grasp(features[:, :34]).clamp(-1, 1)
        weight = ((features[:, 16:17] - 0.08) / 0.04).clamp(0, 1)
        mean = torch.lerp(grasp, carry, weight)
        if stochastic_output and self.distribution is not None:
            self.distribution.update(mean)
            return self.distribution.sample()
        return mean

    def as_jit(self):
        return FeaturePhaseActor(super().as_jit(), copy.deepcopy(self.grasp))


def install_phase_actor(algorithm, grasp, *, grasp_source, grasp_hash):
    actor = LiftPhaseActor(algorithm.get_policy(), grasp, grasp_source=grasp_source, grasp_hash=grasp_hash)
    # RSL-RL retains a separate uncompiled handle for inference and checkpoint
    # serialization. Both handles must refer to the policy actually executed.
    algorithm.actor = algorithm._raw_actor = actor
    return actor
