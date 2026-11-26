"""SB3 adapters using CoPT's stable pre-tanh Jacobian; no package patching."""
from stable_baselines3.common.distributions import SquashedDiagGaussianDistribution
from stable_baselines3.sac.policies import Actor, SACPolicy

from .rot import tanh_log_abs_det_jacobian


class StableSquashedGaussian(SquashedDiagGaussianDistribution):
    def log_prob(self, actions, gaussian_actions=None):
        if gaussian_actions is None:
            # Only an external, rounded action is available in this interface.
            # Sampling uses gaussian_actions and never reconstructs it with atanh.
            from stable_baselines3.common.distributions import TanhBijector
            gaussian_actions = TanhBijector.inverse(actions)
        base = self.distribution.log_prob(gaussian_actions).sum(dim=1)
        return base - tanh_log_abs_det_jacobian(gaussian_actions).sum(dim=1)


class StableSACActor(Actor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.use_sde:
            raise ValueError('StableSACActor currently supports Gaussian exploration without gSDE')
        self.action_dist = StableSquashedGaussian(self.action_space.shape[0])


class StableSACPolicy(SACPolicy):
    def make_actor(self, features_extractor=None):
        kwargs = self._update_features_extractor(self.actor_kwargs, features_extractor)
        return StableSACActor(**kwargs).to(self.device)
