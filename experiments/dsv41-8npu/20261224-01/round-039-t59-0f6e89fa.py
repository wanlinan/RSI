# launches: all_gather_into_tensor_76 all_gather_into_tensor_79

def rewrite(gm):
    """Prefetch attention parameters within forward computation."""
    windows = (
        ("all_gather_into_tensor_76", "getitem_137"),
        ("all_gather_into_tensor_79", "getitem_145"),
    )
    pure = (
        "<built-in function getitem>",
        "_operator.getitem",
        "aten._to_copy.default",
        "aten.add.Tensor",
        "aten.alias.default",
        "aten.cat.default",
        "aten.detach.default",
        "aten.mul.Tensor",
        "aten.neg.default",
        "aten.split_with_sizes.default",
        "aten.squeeze.dim",
        "aten.stack.default",
        "aten.transpose.int",
        "aten.unbind.int",
        "aten.view.default",
    )
    nodes = list(gm.graph.nodes)
    positions = {node.name: i for i, node in enumerate(nodes)}
    moves = []
    for launch_name, anchor_name in windows:
        start, end = positions[anchor_name], positions[launch_name]
        launch = nodes[end]
        if not (
            str(launch.target) in (
                "_c10d_functional.all_gather_into_tensor",
                "_c10d_functional.all_gather_into_tensor.default",
            )
            and len(launch.args) == 3
            and launch.args[1:] == (4, "fsdp_unit_0")
            and launch.args[0].op == "placeholder"
            and positions[launch.args[0].name] < min(start, end)
            and len(launch.users) == 1
            and str(next(iter(launch.users)).target) in (
                "_c10d_functional.wait_tensor",
                "_c10d_functional.wait_tensor.default",
            )
        ):
            raise ValueError(f"Unexpected collective for {launch_name}")
        if end + 1 == start:
            continue
        if end - start != 18 or any(str(node.target) not in pure for node in nodes[start:end]):
            raise ValueError(f"Unexpected forward attention window for {launch_name}")
        moves.append((nodes[start], launch))
    for anchor, launch in moves:
        anchor.prepend(launch)
    gm.graph.lint()
    return gm
