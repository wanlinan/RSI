"""Bind an experiment to one configured SSH host, existing container and trusted recipe."""
import io
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import tarfile
from uuid import uuid4

from .infra.source import sha

ROOT = Path(__file__).resolve().parents[1]
ALIAS = r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}"


def _validate(spec):
    base = spec["recipe"]
    devices = spec["devices"]
    if (not re.fullmatch(ALIAS, spec["host"]) or not re.fullmatch(ALIAS, spec["container"])
            or not re.fullmatch(r"[a-f0-9]{32}", spec["run"])
            or not re.fullmatch(r"/[a-zA-Z0-9_./-]+", base) or ".." in PurePosixPath(base).parts
            or not re.fullmatch(r"(?:[0-9]|1[0-5])(?:,(?:[0-9]|1[0-5])){7}", devices)
            or len(set(devices.split(","))) != 8):
        raise ValueError("需要指定机器、容器内可信绝对路径和 8 个不同的设备编号")
    return base + "/lead-" + spec["run"]


def _ssh(script, payload, *, spec, timeout=55):
    _validate(spec)
    command = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", spec["host"],
               "docker exec -i " + spec["container"] + " bash -c " + shlex.quote("set -e; umask 077; " + script)]
    try:
        done = subprocess.run(command, input=payload, capture_output=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError("设备连接中断，请查询原任务") from exc
    if done.returncode:
        raise RuntimeError(f"设备调用失败，退出码 {done.returncode}。请检查环境、设备占用或查询原任务")
    return done.stdout


def rpc(spec, action, **data):
    path = _validate(spec)
    script = (f"cd {path}; source ../env.sh >&2; export ASCEND_RT_VISIBLE_DEVICES={spec['devices']}; "
              'export PYTHONPATH="$PWD:$PYTHONPATH"; python -B -m graph_rsi.npu_remote')
    result = _ssh(script, json.dumps(dict(action=action, **data), allow_nan=False).encode(), spec=spec)
    return json.loads(result)


def deploy(spec, *, defer_idle=False):
    remote = _validate(spec)
    files = list((ROOT / "graph_rsi").rglob("*.py"))
    files.extend(ROOT / "examples/hyperinfrarsi/dsv41" / (name + ".py")
                 for name in ("experiment", "compare_worker", "pass_worker", "verify"))
    sources = {}
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as bundle:
        for path in files:
            if path.is_symlink():
                raise ValueError("部署包包含符号链接")
            rel = path.relative_to(ROOT).as_posix()
            data = path.read_bytes()
            sources[rel] = sha(data)
            item = tarfile.TarInfo(rel)
            item.size = len(data)
            item.mode = 0o600
            bundle.addfile(item, io.BytesIO(data))
    _ssh(f"mkdir {remote}; cd {remote}; tar -xzf -", buffer.getvalue(), spec=spec)
    return rpc(spec, "init", sources=sources, defer_idle=defer_idle)


def bind(recipe, devices, host, container, *, defer_idle=False):
    spec = dict(host=host, container=container, recipe=recipe.rstrip("/"), run=uuid4().hex, devices=devices)
    _validate(spec)
    identity = deploy(spec, defer_idle=defer_idle)
    scope = sha(json.dumps([host, container, identity], sort_keys=True).encode())
    return dict(spec, identity=identity, scope=scope)
