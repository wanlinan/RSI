"""Read bounded Python Pass snapshots and verify their digests."""
import hashlib
from pathlib import Path


def sha(source):
    return hashlib.sha256(source).hexdigest()


def read(path: Path, expected=None):
    if path.is_symlink() or not path.is_file() or path.suffix != ".py":
        raise ValueError("需要独立的可信 Python 源文件")
    raw = path.read_bytes()
    if not raw.strip() or len(raw) > 256 * 1024 or (expected is not None and sha(raw) != expected):
        raise ValueError("源码为空、超过 256 KiB 或摘要与快照不符")
    raw.decode("utf-8-sig")
    return raw
