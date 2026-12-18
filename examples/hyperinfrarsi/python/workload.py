"""Train a linear readout to recover one input feature from a gated projection."""

import torch


def inputs(seed):
    """Create a reproducible batch and initial readout without changing global RNG state."""
    width = 512
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def sample(columns):
        return torch.randn(width, columns, generator=generator, device="cpu", dtype=torch.float32)

    weight = sample(1) / width**0.5
    a = sample(width)
    b = sample(width) / width**0.5
    return weight, a, b


def loss(weight, a, b):
    """The feature and hard-gate branches intentionally compute their own projections."""
    features = torch.tanh(torch.mm(a, b))
    active = torch.mm(a, b) > 0.25
    prediction = torch.mm(features * active, weight)
    return (prediction - a[:, :1]).square().mean()
