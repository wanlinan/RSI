"""One sealed experiment protocol for an in-container controller or SSH."""
import io
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from uuid import uuid4

from graph_rsi.backends.npu import ascend
from graph_rsi.backends.npu.ascend import ROOT
from graph_rsi.experiment.records import json_sha, sha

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


def _check_local(folder):
    if not sys.platform.startswith("linux") or "LOCAL_RANK" in os.environ:
        raise ValueError("请在 Linux 训练容器中直接运行控制器，不要通过 torchrun 启动")
    if folder.is_symlink() or not all((folder.parent / name).is_file() for name in ("env.sh", "config.yaml")):
        raise ValueError("本机实验需要独立工作目录以及可信配方中的 env.sh 和 config.yaml")


def _deploy_local(folder, files):
    """Freeze each source once. Never merge into an existing work directory."""
    _check_local(folder)
    folder.mkdir(mode=0o700)
    for rel, data in files.items():
        target = folder / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as out:
            os.fchmod(out.fileno(), 0o600)
            out.write(data)


# Fixed commands only. The selected devices are an argument and the JSON request
# stays on stdin, including when sourcing a recipe that reads from its own stdin.
_SETUP = """
set -e
umask 077
readonly _RSI_JOB="$PWD" _RSI_DEVICES="$1"
source ../env.sh </dev/null >&2
cd -- "$_RSI_JOB"
export ASCEND_RT_VISIBLE_DEVICES="$_RSI_DEVICES"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
"""


def _run_local(folder, devices, payload, timeout, *, smi=False, paired=False):
    _check_local(folder)
    # The recipe supplies training dependencies. Never forward controller keys,
    # model configuration, shell startup hooks or inherited distributed ranks.
    keep = {"HOME", "USER", "PATH", "LANG", "LC_ALL", "TMPDIR", "LD_LIBRARY_PATH",
            "CONDA_PREFIX", "VIRTUAL_ENV", "PYTHONPATH"}
    env = {k: v for k, v in os.environ.items()
           if k in keep or k.startswith(("ASCEND_", "CANN_", "HCCL_", "NPU_"))}
    # Workers chdir into HP. A relative tests entry there shadows the installed torch.
    entries = [p for p in env.pop("PYTHONPATH", "").split(os.pathsep) if os.path.isabs(p)]
    if entries:
        env["PYTHONPATH"] = os.pathsep.join(entries)
    command = "exec npu-smi info" if smi else "exec python -B -m graph_rsi.backends.npu.remote"
    extra = []
    if paired:
        # The trusted controller wrapper runs under the unchanged recipe. Import
        # all graph_rsi modules from the original sealed deployment on PYTHONPATH.
        command = 'exec python -B "$2"'
        extra = [str(Path(__file__).resolve().with_name("paired_preflight.py"))]
    done = subprocess.run(["/bin/bash", "--noprofile", "--norc", "-c", _SETUP + command, "graph-rsi", devices, *extra],
                          cwd=folder, env=env, input=payload, capture_output=True, timeout=timeout, close_fds=True)
    if done.returncode:
        raise RuntimeError(f"本机设备调用失败，退出码 {done.returncode}。请检查配方、训练依赖和设备占用")
    return done.stdout


def _local(spec, payload, timeout, *, smi=False, paired=False):
    folder = Path(_validate(spec))
    try:
        return _run_local(folder, spec["devices"], payload, timeout, smi=smi, paired=paired)
    except subprocess.TimeoutExpired as exc:
        raise Disconnected("本机设备调用超时，请查询原任务") from exc


def _idle(spec):
    devices = [int(x) for x in spec["devices"].split(",")]
    try:
        raw = (_local(spec, b"", 35, smi=True) if spec.get("executor") == "local"
               else _ssh("npu-smi info", b"", spec=spec, timeout=35))
    except Disconnected:
        return False
    try:
        return ascend.available(raw.decode(errors="replace"), devices)
    except (IndexError, ValueError):
        return False


class IdleWindow:
    """A run of consecutive samples for one proposal. Never a device reservation."""
    def __init__(self, spec, *, max_gap=20):
        self.spec = dict(spec)
        self.max_gap = max_gap
        self.since = self.last = None

    def sample(self):
        free = _idle(self.spec)
        now = time.monotonic()
        if self.last is None or now - self.last > self.max_gap or not free:
            self.since = None
        self.last = now
        if not free:
            return None
        if self.since is None:
            self.since = now
        return now - self.since

    @contextmanager
    def watch(self, deadline):
        stop = threading.Event()
        observer = threading.Thread(target=self._observe, args=(stop, deadline), daemon=True)
        observer.start()
        try:
            yield self
        finally:
            stop.set()
            observer.join()

    def _observe(self, stop, deadline):
        while not stop.is_set() and time.time() < deadline:
            try:
                self.sample()
            except Exception:
                # A speculative probe cannot authorize a launch or disrupt research.
                self.since = self.last = None
                return
            stop.wait(15)


def wait_idle(spec, wait_s, deadline, *, window=None):
    """Recheck now, then wait only for the missing part of the quiet interval."""
    if not wait_s:
        return True
    stop = min(deadline, time.time() + wait_s)
    quiet = min(60, wait_s // 2)
    if window is None or window.spec != spec:
        window = IdleWindow(spec, max_gap=float("inf"))
    while time.time() < stop:
        elapsed = window.sample()
        now = time.time()
        if now >= stop:
            return False
        if elapsed is not None and elapsed >= quiet:
            return True
        time.sleep(min(15, stop - now, (quiet or 1) - (elapsed or 0)))
    return False


def rpc(spec, action, **data):
    path = _validate(spec)
    local = spec.get("executor") == "local"
    paired = local and action == "start" and data.pop("paired", False)
    payload = json.dumps(dict(action=action, **data), allow_nan=False).encode()
    if not local:
        script = (f"cd {path}; source ../env.sh >&2; export ASCEND_RT_VISIBLE_DEVICES={spec['devices']}; "
                  'export PYTHONPATH="$PWD:$PYTHONPATH"; python -B -m graph_rsi.backends.npu.remote')
    timeout = 180 if action in ("analyze", "window_index") else 55
    for attempt in range(3):
        try:
            raw = (_local(spec, payload, timeout, paired=paired) if local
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
        _deploy_local(Path(remote), files)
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
    scope = json_sha([host, container, identity])
    return dict(spec, identity=identity, scope=scope)
