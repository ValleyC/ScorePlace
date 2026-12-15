"""Forward corruption, velocity pretraining and archive-weighted denoising."""

import torch
import torch.nn.functional as F

from .schedule import SCALE, noise_terms


def example(context, base, target):
    condition = context.condition(base)
    clean = (condition.new_tensor(target) - condition[:, :2]) / SCALE
    return condition, clean


def diffuse(condition, clean):
    # Leading layout dimensions share the same time and Gaussian draw.
    t = torch.rand((), device=condition.device)
    alpha, sigma = noise_terms(t)
    eps = torch.randn_like(condition[:, :2])
    noisy = alpha * clean + sigma * eps
    return t, noisy, eps, alpha * eps - sigma * clean


def geometry_example(context, base, target):
    condition, clean = example(context, base, target)
    t, noisy, _, velocity = diffuse(condition, clean)
    return (context.network, condition, noisy, t), velocity


def geometry_loss(model, context, base, target):
    inputs, velocity = geometry_example(context, base, target)
    return F.mse_loss(model(*inputs).float(), velocity)


def archive_example(context, graph, record, correction):
    condition, clean = example(context, record.base, record.centers)
    t, noisy, eps, _ = diffuse(condition, clean)
    return (graph, condition, noisy, t), eps, correction


def noise_error(velocity, inputs, eps, correction):
    """Uniform record sampling with importance factor N_G times archive probability."""
    graph, _, noisy, t = inputs
    alpha, sigma = noise_terms(t)
    prediction = sigma * noisy + alpha * velocity.float()
    return correction * (eps - prediction).square().sum() / (2 * len(graph.x))


def archive_loss(model, context, graph, record, correction):
    item = archive_example(context, graph, record, correction)
    return noise_error(model(*item[0]), *item)
