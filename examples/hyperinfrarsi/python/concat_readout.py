"""Two feature streams and a learned readout, for testing prof-driven cat fusion."""
import torch


def inputs(seed):
    rng = torch.Generator(device="cpu").manual_seed(seed)
    width = 384
    weight = torch.randn(width * 4, 1, generator=rng) / (width * 4) ** .5
    a = torch.randn(1024, width, generator=rng)
    b = torch.randn(1024, width, generator=rng)
    return weight, a, b


def loss(weight, a, b):
    forward = torch.cat((a, b), dim=1)
    reverse = torch.cat((b, a), dim=1)
    features = torch.cat((forward, reverse), dim=1)
    return (torch.mm(features, weight) - a[:, :1]).square().mean()
