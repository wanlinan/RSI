def rewrite(gm):
    graph = gm.graph
    nodes = {node.name: node for node in graph.nodes}
    backward = nodes["matmul_backward"]
    weight_view = nodes["t_default"]
    input_grad = nodes["getitem_290"]
    weight_grad = nodes["t_47"]
    grad, hidden, transposed, mask = backward.args
    if transposed is not weight_view or tuple(mask) != (True, True):
        raise RuntimeError("Unexpected LM head gradient signature")
    weight = weight_view.args[0]
    with graph.inserting_before(backward):
        new_input_grad = graph.call_function(torch.ops.aten.matmul.default, (grad, weight))
        grad_matrix = graph.call_function(torch.ops.aten.squeeze.dim, (grad, 0))
        hidden_matrix = graph.call_function(torch.ops.aten.squeeze.dim, (hidden, 0))
        grad_transpose = graph.call_function(torch.ops.aten.transpose.int, (grad_matrix, 0, 1))
        new_weight_grad = graph.call_function(torch.ops.aten.mm.default, (grad_transpose, hidden_matrix))
    new_input_grad.meta.update(input_grad.meta)
    new_weight_grad.meta.update(weight_grad.meta)
    old_value = weight_grad.meta["val"]
    new_value = old_value.new_empty(old_value.shape)
    new_weight_grad.meta["val"] = new_value
    input_grad.replace_all_uses_with(new_input_grad)
    weight_grad.replace_all_uses_with(new_weight_grad)
    graph.erase_node(weight_grad)
    graph.erase_node(nodes["getitem_291"])
    graph.erase_node(input_grad)
    graph.erase_node(backward)
    graph.erase_node(weight_view)
    graph.lint()
    gm.recompile()
    return 1
