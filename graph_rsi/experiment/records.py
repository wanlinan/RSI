"""Shared experiment files and metric helpers, independent of any search policy."""
import json
import os
from tempfile import NamedTemporaryFile
from pathlib import Path


def atomic_json(path, data, *, indent=2):
    """Publish an entire memory snapshot under the caller's existing file lock."""
    stream = NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf8")
    tmp = Path(stream.name)
    try:
        with stream:
            json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=indent)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def variation(left, right):
    return abs(left - right) / min(left, right)
