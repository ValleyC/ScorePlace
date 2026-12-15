"""Cosine noise schedule and macro displacement scale."""

import math

import torch

SCALE = 0.20


def noise_terms(t):
    return torch.cos(t * math.pi / 2), torch.sin(t * math.pi / 2)
