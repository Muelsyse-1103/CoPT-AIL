"""Three explicit roles: optimized actor, frozen KL reference, frozen reward."""
from copy import deepcopy
import math

import torch

from csil_reference.learner import ReferenceLearner
from wrappers.fixed_bc_wrapper import module_digest


class DecoupledLearner(ReferenceLearner):
    def __init__(self, initial_actor, kl_reference, reward, cfg):
        if cfg['refine_reward'] or cfg['regularizer'] != 'bc_kl' or not cfg['warm_start']:
            raise ValueError('Isolated comparison requires frozen reward, explicit actor warm start and BC KL')
        devices = {next(m.parameters()).device for m in (initial_actor, kl_reference, reward)}
        dimensions = {(m.settings.obs_dim, m.settings.action_dim) for m in (initial_actor, kl_reference, reward.actor)}
        if len(devices) != 1 or len(dimensions) != 1:
            raise ValueError('Role devices/dimensions differ')
        super().__init__(kl_reference, cfg, reward.prior)
        # The parent's reference, critic normalizer and seeded critic remain fixed across rewards.
        self.actor = deepcopy(initial_actor).learn_variance().train()
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=cfg['actor_lr'])
        self.reward = deepcopy(reward).requires_grad_(False).eval()
        self.initial_reward_digest = module_digest(self.reward)
        self.reward_contract = (self.reward.distribution_settings(), self.reward.scale, self.reward.observation_settings())
        self.reward_optimizer = None
        self.beta_raw = cfg['beta_ratio'] * self.reward.scale
        self.beta_actual = self.beta_raw * cfg['reward_scale']
        self.future_bound = ((-.5 * math.log(self.reward.actor.settings.min_variance) + math.log(2.)) / (1 - cfg['gamma'])
                             if cfg['target_value_bound'] else None)
        self.initial_actor_digest = module_digest(self.actor)
        self.assert_storage_isolated(initial_actor, kl_reference, reward)
        self.verify_frozen()

    def assert_storage_isolated(self, *external):
        groups = [{p.data_ptr() for p in list(m.parameters()) + list(m.buffers()) if p.numel()}
                  for m in (self.actor, self.reference, self.reward, *external)]
        # External objects may alias each other; none may alias an owned role.
        for i in range(3):
            if any(groups[i] & groups[j] for j in range(i + 1, len(groups))):
                raise RuntimeError('Actor, KL and reward roles share tensor storage')
