"""Conditional velocity diffusion on displacements from a legal macro layout."""

import torch

from ..placement.spacing import finish
from .schedule import SCALE, noise_terms


def project_step(x, sizes):
    """Reduce overlaps in the noisy state before final site legalization."""
    limit = 1 - sizes / 2
    x = x.clamp(-limit, limit)
    for _ in range(2):
        correction = torch.zeros_like(x)
        count = x.new_zeros(len(x))
        # Process the upper triangle in blocks to bound pairwise storage.
        for first in range(0, len(x), 256):
            rows = slice(first, first + 256)
            distance = x[rows, None] - x[first:]
            overlap = (sizes[rows, None] + sizes[first:]) / 2 - distance.abs()
            depth, axis = overlap.min(-1)
            a, b = torch.triu(depth > 0, diagonal=1).nonzero(as_tuple=True)
            k = axis[a, b]
            direction = torch.where(distance[a, b, k] < 0, -1.0, 1.0)
            shift = x.new_zeros((len(a), 2))
            shift[torch.arange(len(a), device=x.device), k] = direction * depth[a, b] / 2
            correction.index_add_(0, a + first, shift).index_add_(0, b + first, -shift)
            count.index_add_(0, a + first, torch.ones_like(direction))
            count.index_add_(0, b + first, torch.ones_like(direction))
        x = (x + correction / count.clamp_min(1)[:, None]).clamp(-limit, limit)
    return x


@torch.no_grad()
def sample_pair_member(model, context, base, seed, steps=20, *, graph=None):
    """DDIM rollout with independent initial noise and deterministic transitions."""
    C = context.condition(base)
    dev = C.device
    rng = torch.Generator(device=dev).manual_seed(seed)
    z = torch.randn((len(base), 2), device=dev, generator=rng)
    times = torch.linspace(1, 0, steps + 1, device=dev)
    alpha, sigma = noise_terms(times)
    for i in range(steps):
        v = model(context.network if graph is None else graph, C, z, times[i])
        clean = alpha[i] * z - sigma[i] * v
        eps = sigma[i] * z + alpha[i] * v
        z = alpha[i + 1] * clean + sigma[i + 1] * eps
    return base + SCALE * z.cpu().numpy()


@torch.no_grad()
def reverse(model, context, base, noise_seed, native=None, start_level=0.35):
    """Projected ancestral generation or posterior-mean refinement."""
    h = context.network
    direct = native is None
    steps = 20 if direct else 8
    dev = next(model.parameters()).device
    C = context.condition(base)
    origin = C[:, :2]
    wh = h.x[h.movable, :2]
    rng = torch.Generator(device=dev).manual_seed(noise_seed)

    def normal():
        return torch.randn(origin.shape, device=dev, generator=rng)

    def project(z):
        if not context.projection:
            return z
        return (project_step(origin + SCALE * z, wh) - origin) / SCALE

    t = torch.linspace(
        0.9999 if direct else min(0.999, max(0.0001, start_level)), 0.0001, steps + 1, device=dev
    )
    a, b = noise_terms(t)
    z = normal()
    if not direct:
        start = torch.as_tensor((native - base) / SCALE, dtype=origin.dtype, device=dev)
        z = a[0] * start + b[0] * z
    z = project(z)
    for k in range(steps):
        v = model(h, C, z, t[k])
        clean = a[k] * z - b[k] * v
        if context.projection:
            clean = ((origin + SCALE * clean).clamp(-1 + wh / 2, 1 - wh / 2) - origin) / SCALE
        eps = (z - a[k] * clean) / b[k]
        variance = (b[k + 1] / b[k]) ** 2 * (1 - (a[k] / a[k + 1]) ** 2)
        z = a[k + 1] * clean + (b[k + 1] ** 2 - variance).clamp_min(0).sqrt() * eps
        if direct and k + 1 < steps:
            z += variance.clamp_min(0).sqrt() * normal()
        z = project(z)
    return base + SCALE * z.cpu().numpy()


def sample(model, context, seed, initial=None, *, start_level=0.35):
    """Return the legal layout used for ranking and its final spaced placement."""
    p = context.project
    base = context.start(seed) if initial is None else finish(p, p(initial))
    raw = reverse(model, context, base, seed + 1_000_000, initial, start_level)
    legal = p(raw)
    return legal, finish(p, legal)
