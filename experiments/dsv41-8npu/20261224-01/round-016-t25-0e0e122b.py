# launches: all_gather_into_tensor_21 all_gather_into_tensor_26 all_gather_into_tensor_33 all_gather_into_tensor_43 all_gather_into_tensor_48 all_gather_into_tensor_55 all_gather_into_tensor_69 all_gather_into_tensor_74 all_gather_into_tensor_88 all_gather_into_tensor_98 all_gather_into_tensor_103 all_gather_into_tensor_110

def rewrite(gm):
    """Launch parameter gathers during the preceding computation."""
    # Query, output-group, and shared-expert down projections in forward order.
    windows = (
        ("all_gather_into_tensor_21", "getitem_13"),
        ("all_gather_into_tensor_26", "getitem_22"),
        ("all_gather_into_tensor_33", "split_3"),
        ("all_gather_into_tensor_43", "getitem_78"),
        ("all_gather_into_tensor_48", "getitem_87"),
        ("all_gather_into_tensor_55", "split_7"),
        ("all_gather_into_tensor_69", "getitem_135"),
        ("all_gather_into_tensor_74", "getitem_192"),
        ("all_gather_into_tensor_88", "split_11"),
        ("all_gather_into_tensor_98", "getitem_240"),
        ("all_gather_into_tensor_103", "getitem_249"),
        ("all_gather_into_tensor_110", "split_15"),
    )
    pure_targets = (
        "_operator.getitem",
        "aten.neg.default",
        "aten.stack.default",
        "aten.view.default",
        "aten._to_copy.default",
        "aten.mul.Tensor",
        "aten.add.Tensor",
        "aten.cat.default",
        "aten.split.Tensor",
        "aten.clamp.default",
        "aten.silu.default",
        "<built-in function getitem>",
    )
    nodes = list(gm.graph.nodes)
    indices = {node.name: index for index, node in enumerate(nodes)}
    moves = []
    for launch_name, anchor_name in windows:
        start, end = indices[anchor_name], indices[launch_name]
        launch = nodes[end]
        if end + 1 == start:
            # The launch already immediately precedes its destination.
            continue
        if not (
            end - start == 10
            and "_c10d_functional.all_gather_into_tensor" in str(launch.target)
            and len(launch.args) == 3
            and launch.args[1:] == (4, "fsdp_unit_0")
            and launch.args[0].op == "placeholder"
            and all(indices[node.name] < start for node in launch.all_input_nodes)
            and len(launch.users) == 1
            and "_c10d_functional.wait_tensor" in str(next(iter(launch.users)).target)
            and all(
                str(node.target) in pure_targets
                or (str(node.target) == "<built-in function getitem>")
                for node in nodes[start:end]
            )
        ):
            raise ValueError(f"Unexpected FSDP prefetch window for {launch_name}")
        moves.append((nodes[start], launch))

    # Waits and consumers keep their existing order.
    for anchor, launch in moves:
        anchor.prepend(launch)
    gm.graph.lint()
    return gm
