"""Eight-rank hardware smoke test. This is never a task acceptance test."""
import json
import os
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401


def main():
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == torch.npu.device_count() == 8
    torch.npu.set_device(rank)
    device = torch.device("npu", rank)
    dist.init_process_group("hccl", timeout=timedelta(seconds=120))
    try:
        layer = torch.nn.Linear(16, 1, bias=False, device=device)
        with torch.no_grad():
            layer.weight.fill_(0.125)
        opt = torch.optim.SGD(layer.parameters(), lr=0.001, foreach=False)
        x = torch.full((4, 16), (rank + 1) / 8.0, device=device)
        initial = layer.weight.detach().clone()
        losses = []
        for _ in range(3):
            opt.zero_grad()
            loss = layer(x).square().mean()
            loss.backward()
            dist.all_reduce(layer.weight.grad)
            layer.weight.grad.div_(8)
            opt.step()
            losses.append(loss.item())
        torch.npu.synchronize()
        value = layer.weight.detach()
        # grad = 2 * 16 * weight * mean((rank+1)^2/64)
        expected = initial * (1 - 0.001 * 32 * 204 / 512) ** 3
        torch.testing.assert_close(value, expected, rtol=1e-5, atol=1e-6)
        assert losses[-1] < losses[0]
        record = dict(rank=rank, device=str(device), steps=3, backend=dist.get_backend(),
                      losses=losses, weight=value[0, 0].item(), updated=not torch.equal(initial, value))
        path = Path(os.environ["RSI_OUTPUT"]) / f"rank-{rank}.json"
        path.write_text(json.dumps(record, allow_nan=False))
        dist.barrier()
        print(json.dumps(record), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
