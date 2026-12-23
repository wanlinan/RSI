"""One sealed experiment protocol for an in-container controller or SSH."""
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import tarfile
import time
from uuid import uuid4

from graph_rsi.backends.npu import local
from graph_rsi.experiment.source import sha

ROOT = Path(__file__).resolve().parents[3]
ALIAS = r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}"


def _validate(spec):
    if spec.get("executor", "ssh") not in ("local", "ssh"):
        raise ValueError("未知 NPU 执行方式")
    base = spec["recipe"]
    devices = spec["devices"]
    if (not re.fullmatch(ALIAS, spec["host"]) or not re.fullmatch(ALIAS, spec["container"])
            or not re.fullmatch(r"[a-f0-9]{32}", spec["run"])
            or not re.fullmatch(r"/[a-zA-Z0-9_./-]+", base) or ".." in PurePosixPath(base).parts
            or not re.fullmatch(r"(?:[0-9]|1[0-5])(?:,(?:[0-9]|1[0-5])){7}", devices)
            or len(set(devices.split(","))) != 8):
        raise ValueError("需要指定机器、容器内可信绝对路径和 8 个不同的设备编号")
    return base + "/lead-" + spec["run"]


class Disconnected(RuntimeError):
    """RPC interrupted. Retry only a read with no device side effects."""


def _ssh(script, payload, *, spec, timeout=55):
    _validate(spec)
    if spec.get("executor") == "local":
        raise ValueError("本机实验不能使用 SSH")
    command = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", spec["host"],
               "docker exec -i " + spec["container"] + " bash -c " + shlex.quote("set -e; umask 077; " + script)]
    try:
        # Even SSH clients configured with SendEnv must not receive role credentials.
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("OPENAI_", "GRAPH_RSI_"))}
        done = subprocess.run(command, input=payload, capture_output=True, timeout=timeout, env=env)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise Disconnected("设备连接中断，请查询原任务") from exc
    if done.returncode:
        error = Disconnected if done.returncode == 255 else RuntimeError
        raise error(f"设备调用失败，退出码 {done.returncode}。请检查环境、设备占用或查询原任务")
    return done.stdout


def _local(spec, payload, timeout, *, smi=False, paired=False):
    folder = Path(_validate(spec))
    try:
        return local.run(folder, spec["devices"], payload, timeout, smi=smi, **({"paired": True} if paired else {}))
    except subprocess.TimeoutExpired as exc:
        raise Disconnected("本机设备调用超时，请查询原任务") from exc


def wait_idle(spec, wait_s, deadline):
    """Avoid spending candidate tickets on the short gaps between shared-host jobs."""
    from graph_rsi.backends.npu.guard import available

    if not wait_s:
        return True
    stop = min(deadline, time.time() + wait_s)
    devices = [int(x) for x in spec["devices"].split(",")]
    # Long campaigns require consecutive quiet samples covering at least one minute.
    quiet = min(60, wait_s // 2)
    since = None
    while time.time() < stop:
        try:
            raw = (_local(spec, b"", 35, smi=True) if spec.get("executor") == "local"
                   else _ssh("npu-smi info", b"", spec=spec, timeout=35))
            free = available(raw.decode(errors="replace"), devices)
        except Disconnected:
            free = False
        now = time.time()
        if free:
            if since is None:
                since = now
            if now < stop and now - since >= quiet:
                return True
        else:
            since = None
        time.sleep(max(0, min(15, stop - now, quiet or 1)))
    return False


def rpc(spec, action, **data):
    path = _validate(spec)
    if action == "start" and spec.get("executor") == "local" and data.pop("paired", False):
        payload = json.dumps(dict(action=action, **data), allow_nan=False).encode()
        # Start exactly once. The ordinary poll and recovery paths own this token.
        return json.loads(_local(spec, payload, 55, paired=True))
    script = (f"cd {path}; source ../env.sh >&2; export ASCEND_RT_VISIBLE_DEVICES={spec['devices']}; "
              'export PYTHONPATH="$PWD:$PYTHONPATH"; python -B -m graph_rsi.backends.npu.remote')
    payload = json.dumps(dict(action=action, **data), allow_nan=False).encode()
    timeout = 180 if action in ("analyze", "window_index") else 55
    for attempt in range(3):
        try:
            raw = (_local(spec, payload, timeout) if spec.get("executor") == "local"
                   else _ssh(script, payload, spec=spec, timeout=timeout))
            return json.loads(raw)
        except Disconnected:
            if action not in ("poll", "inspect", "model", "analyze", "window_index", "hp_source") or attempt == 2:
                raise
            time.sleep(2 ** attempt)


def deploy(spec, *, defer_idle=False, screen_only=False):
    remote = _validate(spec)
    files = {}
    for path in (ROOT / "graph_rsi").rglob("*.py"):
        if path.is_symlink():
            raise ValueError("部署包包含符号链接")
        files[path.relative_to(ROOT).as_posix()] = path.read_bytes()
    if spec.get("executor") == "local":
        local.deploy(Path(remote), files)
    else:
        _deploy_ssh(spec, remote, files)
    sources = {name: sha(data) for name, data in files.items()}
    return rpc(spec, "init", sources=sources, defer_idle=defer_idle,
               **({"screen_only": True} if screen_only else {}))


def _deploy_ssh(spec, remote, files):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as bundle:
        for rel, data in files.items():
            item = tarfile.TarInfo(rel)
            item.size = len(data)
            item.mode = 0o600
            bundle.addfile(item, io.BytesIO(data))
    _ssh(f"mkdir {remote}; cd {remote}; tar -xzf -", buffer.getvalue(), spec=spec)


def bind(recipe, devices, host, container, *, defer_idle=False, executor="ssh", screen_only=False):
    if screen_only and executor != "local":
        raise ValueError("Screening is available only for local paired experiments")
    spec = dict(host=host, container=container, recipe=recipe.rstrip("/"), run=uuid4().hex, devices=devices)
    if executor != "ssh":
        spec["executor"] = executor
    _validate(spec)
    identity = deploy(spec, defer_idle=defer_idle, **({"screen_only": True} if screen_only else {}))
    scope = sha(json.dumps([host, container, identity], sort_keys=True).encode())
    return dict(spec, identity=identity, scope=scope)
