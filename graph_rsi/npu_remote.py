"""Stable RPC entry point shared with workers deployed before the layout change."""
from .backends.npu.remote import main

if __name__ == "__main__":
    main()
