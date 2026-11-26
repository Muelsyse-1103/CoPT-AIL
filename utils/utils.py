"""Helpers implementing the contracts used by the original CoPT-AIL agents.

These are local replacements, not recovered author files. No model or loss
implementation is supplied here.
"""
import numpy as np
import torch


class eval_mode:
    def __init__(self, *models):
        self.models = models

    def __enter__(self):
        self.states = [model.training for model in self.models]
        for model in self.models:
            model.train(False)
        return self

    def __exit__(self, *exc):
        for model, state in zip(self.models, self.states):
            model.train(state)


@torch.no_grad()
def evaluate(actor, env, num_episodes=10, vis=False):
    returns, lengths = [], []
    with eval_mode(actor):
        for _ in range(int(num_episodes)):
            state, total, length, done = env.reset(), 0.0, 0, False
            while not done:
                state, reward, done, _ = env.step(actor.choose_action(state, sample=False))
                total += float(reward)
                length += 1
            returns.append(total)
            lengths.append(length)
    return returns, lengths


def get_concat_samples(first, second):
    if len(first) != 5 or len(second) != 5:
        raise ValueError('Expected (state, next_state, action, reward, done) batches')
    return tuple(torch.cat((a, b), dim=0) if torch.is_tensor(a)
                 else np.concatenate((a, b), axis=0) for a, b in zip(first, second))


def wd_param_groups(module, weight_decay):
    """Apply decay to matrices; exclude biases and normalization vectors."""
    decay, no_decay = [], []
    for name, parameter in module.named_parameters():
        if parameter.requires_grad:
            (no_decay if parameter.ndim < 2 or name.endswith('.bias') else decay).append(parameter)
    return [{'params': decay, 'weight_decay': weight_decay},
            {'params': no_decay, 'weight_decay': 0.0}]


class LinearSchedule:
    def __init__(self, start, end, duration):
        if duration <= 0:
            raise ValueError('duration must be positive')
        self.start, self.end, self.duration = start, end, duration

    def __call__(self, step):
        fraction = min(1.0, max(0.0, float(step) / self.duration))
        return self.start + (self.end - self.start) * fraction
