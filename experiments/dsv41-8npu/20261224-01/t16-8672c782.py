import torch

def rewrite(gm):
    names = (
        "all_gather_into_tensor_30", "all_gather_into_tensor_52",
        "all_gather_into_tensor_85", "all_gather_into_tensor_107",
    )
    expected = (
        torch.ops.aten._to_copy.default,
        torch.ops.aten.mul.Tensor,
        torch.ops.aten.silu.default,
        torch.ops.aten.clamp.default,
        torch.ops.aten.clamp.default,
    )
    moves = []
    for launch in gm.graph.nodes:
        if launch.name not in names:
            continue
        start = launch
        for target in expected:
            previous = start.prev
            if previous.target != target or previous in launch.all_input_nodes:
                break
            start = previous
        else:
            moves.append((start, launch))
    if len(moves) == len(names):
        for start, launch in moves:
            start.prepend(launch)
    return gm
