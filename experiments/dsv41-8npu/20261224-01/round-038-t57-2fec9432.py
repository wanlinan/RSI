# launches: all_gather_into_tensor_26 all_gather_into_tensor_48 all_gather_into_tensor_76 all_gather_into_tensor_79 all_gather_into_tensor_74 all_gather_into_tensor_103

def rewrite(gm):
    """Prefetch attention parameters within forward computation."""
    windows = (
        ("all_gather_into_tensor_26", "split_with_sizes_4"),
        ("all_gather_into_tensor_48", "split_with_sizes_12"),
        ("all_gather_into_tensor_76", "getitem_137"),
        ("all_gather_into_tensor_79", "getitem_145"),
        ("all_gather_into_tensor_74", "split_with_sizes_22"),
        ("all_gather_into_tensor_103", "split_with_sizes_29"),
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
        if end + 1 == start:
            continue
        launch = nodes[end]
        if not (
            end - start == 18
            and "_c10d_functional.all_gather_into_tensor" in str(launch.target)
            and len(launch.args) == 3
            and launch.args[1:] == (4, "fsdp_unit_0")
            and launch.args[0].op == "placeholder"
            and positions[launch.args[0].name] < start
            and len(launch.users) == 1
            and "_c10d_functional.wait_tensor" in str(next(iter(launch.users)).target)
            and all(str(node.target) in pure for node in nodes[start:end])
        ):
            raise ValueError(f"Unexpected forward attention window for {launch_name}")
        moves.append((nodes[start], launch))
    for anchor, launch in moves:
        anchor.prepend(launch)
    gm.graph.lint()
    return gm
