"""Shared experiment files and metric helpers, independent of any search policy."""
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


def save(path, data, *, indent=2):
    """Publish a complete snapshot, including under concurrent readers."""
    stream = NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf8")
    tmp = Path(stream.name)
    try:
        with stream:
            json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=indent)
            stream.write("\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def proposal_report(proposal):
    """Read the intact report or distinct parts of a legacy archive."""
    if "report" in proposal:
        return proposal["report"]
    parts = (proposal.get(k) for k in ("observation", "mechanism", "falsifier"))
    return "\n\n".join(dict.fromkeys(s for s in parts if isinstance(s, str) and s.strip()))


def variation(left, right):
    return abs(left - right) / min(left, right)


@contextmanager
def exclusive(out, filename=".npu.lock"):
    # Released by the OS even if the CLI dies in a long poll.
    with (out / filename).open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("Another process is handling this campaign") from exc
        yield


def sha(source):
    return hashlib.sha256(source).hexdigest()


def read_source(path: Path, expected=None):
    if path.is_symlink() or not path.is_file() or path.suffix != ".py":
        raise ValueError("需要独立的可信 Python 源文件")
    raw = path.read_bytes()
    if not raw.strip() or len(raw) > 256 * 1024 or (expected is not None and sha(raw) != expected):
        raise ValueError("源码为空、超过 256 KiB 或摘要与快照不符")
    raw.decode("utf-8-sig")
    return raw


def json_sha(data):
    return sha(json.dumps(data, sort_keys=True, allow_nan=False).encode())
