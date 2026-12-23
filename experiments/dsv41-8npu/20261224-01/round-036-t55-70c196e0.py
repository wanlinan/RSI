# anchor: div_363

def rewrite(gm):
    """Reuse the identical FP32 quotient already computed by Sinkhorn."""
    quotients = {}
    for node in list(gm.graph.nodes):
        if str(node.target) != "aten.div.Tensor" or len(node.args) != 2 or node.kwargs:
            continue
        numerator, denominator = node.args
        value = node.meta.get("val")
        if value is None or tuple(value.shape) != (1, 1152, 4, 4) or str(value.dtype) != "torch.float32":
            continue
        if len(node.users) == 1:
            consumer = next(iter(node.users))
            if (
                (numerator, denominator) in quotients
                and str(consumer.target) == "aten.div.Tensor"
                and consumer.args == (node, denominator)
            ):
                node.replace_all_uses_with(quotients[numerator, denominator])
                gm.graph.erase_node(node)
                continue
        quotients[numerator, denominator] = node
    gm.graph.lint()
    return gm
