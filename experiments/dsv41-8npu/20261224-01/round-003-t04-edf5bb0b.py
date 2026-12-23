hp_edits = (
    ("hyper_parallel/components/modules/attention/compressed_sparse_attention2/indexer_kl_loss.py", "        with torch.no_grad(), torch.autocast(device_type=index_query.device.type, enabled=False):\n            for start", "        with torch.no_grad(), torch.autocast(device_type=index_query.device.type, enabled=False):\n            index_key_fp32 = index_key.float()\n            compressed_key_fp32 = compressed_key.float()\n            for start"),
    ("hyper_parallel/components/modules/attention/compressed_sparse_attention2/indexer_kl_loss.py", "gather_selected_keys(index_key, safe_indices).float()", "gather_selected_keys(index_key_fp32, safe_indices)"),
    ("hyper_parallel/components/modules/attention/compressed_sparse_attention2/indexer_kl_loss.py", "gather_selected_keys(compressed_key, safe_indices).float()", "gather_selected_keys(compressed_key_fp32, safe_indices)"),
)
