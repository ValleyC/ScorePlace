"""Minibatch updates with one vote per record regardless of graph size."""

import torch
from torch.nn import functional as F

from ..diffusion.objectives import archive_example, geometry_example, noise_error
from ..models.batch import predict_batch
from .preference import pair_costs, pair_examples, preference_loss


def training_mode(device, batch_mode, precision):
    packed = batch_mode == "packed" or (batch_mode == "auto" and device.type == "cuda")
    bf16 = precision == "bf16"
    if bf16:
        if not packed or device.type != "cuda":
            raise ValueError("BF16 requires packed CUDA training")
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise ValueError("The selected GPU does not support BF16")
    return packed, bf16


def geometry_batch(model, records, bf16=False):
    inputs, targets = zip(*(geometry_example(*r) for r in records))
    velocities = predict_batch(model, inputs, bf16)
    return torch.stack([F.mse_loss(v, y) for v, y in zip(velocities, targets)]).mean()


def feedback_batch(model, reference, records, pair=None, bf16=False):
    replay = [archive_example(*r) for r in records]
    inputs = [item[0] for item in replay]
    if pair is not None:
        members, targets, utility = pair_examples(*pair)
        inputs.extend(members)
        with torch.no_grad():
            previous = pair_costs(predict_batch(reference, members, bf16), targets)

    velocities = predict_batch(model, inputs, bf16)
    loss = torch.stack([noise_error(v, *r) for v, r in zip(velocities, replay)]).mean()
    if pair is not None:
        current = pair_costs(velocities[-2:], targets)
        loss = loss + preference_loss(current, previous, utility)
    return loss
