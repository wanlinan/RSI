"""Default experiment limits and the unchanged training configuration."""

DEFAULT = dict(world_size=8, tp_size=2, steps=30, warmup=8, atol=1e-5, rtol=1e-4,
               memory_slack=.03, memory_mib=1024., min_gain=.02, candidates=8,
               timeout_s=1800, budget_s=14400)

DSV41_PARALLELISM = {
    "accelerator": {"tp_size": DEFAULT["tp_size"], "ep_size": 2, "pp_size": 1, "cp_size": 1,
                    "sequence_parallel": True},
    "fsdp_config": {"dp_shard_size": 4, "edp_shard_size": 4},
}


def baseline():
    return dict(fsdp_allgather_prefetch=False, fsdp_overlap_grad_reduce=False,
                max_in_flight_gb=0.25, fsdp_bucketing=False,
                aclgraph_mode="off", aclgraph_min_capture_nodes=0, rules=[])
