def rewrite(gm):
    views = ("aten.view.default", "aten.unsqueeze.default", "aten.expand.default")
    pure = ("aten._to_copy.default", "aten.mul.Tensor", "aten.mul.Scalar",
            "aten.add.Tensor", "aten.pow.Tensor_Scalar", "aten.rsqrt.default",
            "aten.mean.dim", "aten.sum.dim_IntList", "aten.div.Tensor",
            "aten.div.Scalar", "aten.cat.default", "aten.neg.default",
            "aten.silu.default", "aten.clamp.default", "aten.stack.default")
    for launch in list(gm.graph.nodes):
        if launch.meta.get("comm_type") not in ("fsdp_all_gather", "fsdp_all_gather_backward"):
            continue
        if str(launch.target) not in ("_c10d_functional.all_gather_into_tensor", "_c10d_functional.all_gather_into_tensor.default"):
            continue
        if len(launch.all_input_nodes) != 1 or launch.all_input_nodes[0].op != "placeholder":
            continue
        wait = launch.next
        if len(launch.users) != 1 or wait not in launch.users or str(wait.target) not in ("_c10d_functional.wait_tensor", "_c10d_functional.wait_tensor.default"):
            continue
        if wait.next not in wait.users or str(wait.next.target) not in ("aten.t.default", "aten.mul.Tensor", "aten.view.default", "aten.transpose.int"):
            continue
        anchor = launch
        work = 0
        for i in range(18):
            p = anchor.prev
            if p.op != "call_function" or p.meta.get("comm_type") or p in launch.all_input_nodes:
                break
            if bool(p.meta.get("autograd_backward")) != bool(launch.meta.get("autograd_backward")):
                break
            if bool(p.meta.get("ac_recomputed")) != bool(launch.meta.get("ac_recomputed")):
                break
            op = str(p.target)
            if op in pure:
                work += 1
            elif op not in views:
                break
            anchor = p
        if work >= 4:
            anchor.prepend(launch)
