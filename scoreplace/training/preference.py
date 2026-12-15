"""Paired denoising losses under the same noise and reference model."""

import numpy as np
import torch
import torch.nn.functional as F

from ..diffusion.objectives import diffuse, example


def preference_loss(costs, reference, utility, beta=2.0):
    """Reward a larger signed denoising margin than the previous model achieved."""
    advantage = (costs[1] - costs[0]) - (reference[1] - reference[0])
    return abs(utility) * F.softplus(-beta * float(np.sign(utility)) * advantage)


def pair_examples(context, graph, pair):
    """Use identical inputs for both networks and both members of one pair."""
    left, right, utility = pair
    layouts = np.stack([left.centers, right.centers])
    condition, clean = example(context, left.base, layouts)
    t, noisy, _, targets = diffuse(condition, clean)
    return [(graph, condition, x, t) for x in noisy], targets, utility


def pair_costs(predictions, targets):
    return torch.stack([F.mse_loss(x.float(), y) for x, y in zip(predictions, targets)])


def pair_loss(model, reference, context, graph, pair):
    inputs, targets, utility = pair_examples(context, graph, pair)
    with torch.no_grad():
        previous = pair_costs([reference(*x) for x in inputs], targets)
    current = pair_costs([model(*x) for x in inputs], targets)
    return preference_loss(current, previous, utility)
