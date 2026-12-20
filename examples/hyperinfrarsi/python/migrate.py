"""A second projection workload for checking transfer to a different feature shape."""
import torch


def inputs(seed):
    rng = torch.Generator(device="cpu").manual_seed(seed)

    def normal(*shape):
        return torch.randn(*shape, generator=rng, device="cpu", dtype=torch.float32)

    return normal(448, 1) / 448**0.5, normal(384, 640), normal(640, 448) / 640**0.5


def loss(weight, a, b):
    feature = torch.tanh(torch.mm(a, b))
    active = torch.mm(a, b) > 0.25
    return (torch.mm(feature * active, weight) - a[:, :1]).square().mean()
