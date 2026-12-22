"""A reverse-order producer feeds a feature-order adapter and a linear readout."""
import torch


def inputs(seed):
    rng = torch.Generator(device="cpu").manual_seed(seed)
    width = 512
    weight = torch.randn(width, 1, generator=rng) / width**.5
    a = torch.randn(1024, width, generator=rng)
    b = torch.randn(1024, 1, generator=rng)
    return weight, a, b


def loss(weight, a, b):
    reverse_order = torch.flip(a, dims=[1])
    aligned = torch.flip(reverse_order, dims=[1])
    return (torch.mm(aligned, weight) - b).square().mean()
