import torch

def rewrite(gm):
    names = (
        "all_gather_into_tensor_26",
        "all_gather_into_tensor_48",
        "all_gather_into_tensor_74",
        "all_gather_into_tensor_103",
    )
    expected = (
        torch.ops.aten.view.default,
        torch.ops.aten.cat.default,
        torch.ops.aten._to_copy.default,
    )
    moves = []
    for launch in list(gm.graph.nodes):
        if launch.name not in names:
            continue
        start = launch
        for target in expected:
            previous = start.prev
            if previous.target != target or previous in launch.all_input_nodes:
                break
            start = previous
        if start is not launch:
            moves.append((start, launch))
    if len(moves) == len(names):
        for start, launch in moves:
            start.prepend(launch)
    return gm
