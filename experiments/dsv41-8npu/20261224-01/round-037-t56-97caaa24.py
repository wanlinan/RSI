hp_edits = (
    ('hyper_parallel/core/optimizer/muon.py', '    mat_x = mat_x / (mat_x.norm(dim=(-2, -1), keepdim=True) + epsilon)\n\n', '    mat_x = mat_x / (mat_x.norm(dim=(-2, -1), keepdim=True) + epsilon)\n    if (\n        mat_x.device.type == "npu" and mat_x.dtype == torch.bfloat16\n        and mat_x.shape == (5120, 8192) and not mat_x.is_contiguous()\n    ):\n        # Reuse one row-major materialization across the large NS matmuls.\n        mat_x = mat_x.contiguous()\n\n'),
)
