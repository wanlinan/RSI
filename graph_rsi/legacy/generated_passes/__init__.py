"""Reviewed FX extensions. Proposals select a key, never a module path."""

from graph_rsi.legacy.generated_passes import inverse_transpose


REGISTRY = {"inverse_transpose": inverse_transpose}
