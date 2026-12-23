"""Entrypoint for one torchrun rank. Never changes a controller or peer's affinity."""
import json
import os
from pathlib import Path


def main():
    from graph_rsi.backends.npu.affinity import plan
    from graph_rsi.experiment.records import save
    rank = int(os.environ["LOCAL_RANK"])
    masks = json.loads(os.environ.pop("RSI_SCREEN_CPU_MAP"))
    if not 0 <= rank < 8 or masks != plan() or int(os.environ["WORLD_SIZE"]) != 8:
        raise ValueError("CPU mask or rank assignment changed")
    cpus = set(masks[rank])
    os.sched_setaffinity(0, cpus)
    if os.sched_getaffinity(0) != cpus:
        raise RuntimeError("CPU affinity was not applied")
    from graph_rsi.backends.npu import pass_worker
    pass_worker.main()
    observed = sorted(os.sched_getaffinity(0))
    if observed != masks[rank]:
        raise RuntimeError("CPU affinity changed during training")
    save(Path(os.environ["RSI_TRIAL_DIR"]) / f"affinity-{rank}.json", dict(rank=rank, cpus=observed))


if __name__ == "__main__":
    main()
