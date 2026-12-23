"""Process-local CPU partitioning for a paired diagnostic on a disposable model."""
import json
import os
from pathlib import Path

from graph_rsi.experiment.records import load, read_source, save


def _partition(nodes, ranks=8, width=8):
    # No reliable device affinity is implied by numbering. Distribute the work
    # across host NUMA nodes before taking a second block on the same node.
    pools = [sorted(set(pool)) for pool in nodes]
    result = []
    while len(result) < ranks:
        count = len(result)
        for pool in pools:
            if len(pool) >= width:
                result.append(pool[-width:])
                del pool[-width:]
            if len(result) == ranks:
                break
        if len(result) == count:
            raise ValueError("Not enough distinct physical cores for a paired CPU experiment")
    if len(set().union(*map(set, result))) != ranks * width:
        raise ValueError("CPU groups intersect")
    return result


def plan():
    """Eight disjoint masks of eight cores within this process's allowed CPUs."""
    nodes, seen = {}, set()
    for cpu in sorted(os.sched_getaffinity(0)):
        base = Path("/sys/devices/system/cpu") / f"cpu{cpu}"
        siblings = (base / "topology/thread_siblings_list").read_text().strip()
        if not siblings or siblings in seen:
            continue
        seen.add(siblings)
        node, = base.glob("node[0-9]*")
        nodes.setdefault(int(node.name[4:]), []).append(cpu)
    return _partition([nodes[k] for k in sorted(nodes)])


def diagnose(tools):
    """One optional matched pair on the accepted chain, under the caller's session lock."""
    from graph_rsi.backends.npu import screening, transport

    out, spec = tools.out, tools.spec
    state = load(out / "campaign.json")
    tools._check_archive(state)
    current = tools._status(state)
    if (state.get("pending") or state["closed"] or current["next_action"] != "trial"
            or not current["best_id"] or current["best_sha256"] != current["analysis_parent"]):
        raise ValueError("Affinity comparison needs an idle, measured parent")
    digest = current["best_sha256"]
    snapshot = read_source(out / (current["best_id"] + ".py"), digest)
    masks = plan()
    if not transport.wait_idle(spec["device"], spec.get("wait_devices_s", 0), spec["deadline"]):
        return None
    if load(out / "campaign.json") != state or load(out / "mission.json") != spec:
        raise ValueError("Changed campaign while waiting for affinity comparison")
    return screening.run(out, spec, snapshot, snapshot, [], "cpu_affinity", cpu_map=masks)


def main():
    """Apply affinity to this rank before importing the training stack."""
    rank = int(os.environ["LOCAL_RANK"])
    masks = json.loads(os.environ.pop("RSI_SCREEN_CPU_MAP"))
    if not 0 <= rank < 8 or masks != plan() or int(os.environ["WORLD_SIZE"]) != 8:
        raise ValueError("CPU mask or rank assignment changed")
    cpus = set(masks[rank])
    os.sched_setaffinity(0, cpus)
    if os.sched_getaffinity(0) != cpus:
        raise RuntimeError("CPU affinity was not applied")
    from graph_rsi.backends.npu.worker import run_pass
    run_pass()
    observed = sorted(os.sched_getaffinity(0))
    if observed != masks[rank]:
        raise RuntimeError("CPU affinity changed during training")
    save(Path(os.environ["RSI_TRIAL_DIR"]) / f"affinity-{rank}.json", dict(rank=rank, cpus=observed))


if __name__ == "__main__":
    main()
