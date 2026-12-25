"""Developer-initiated jobs. Only the training child executes the submitted argv."""

import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from . import sandbox
from .devices import lease, quick_devices
from .experiment import git, head, scope_error, snapshot
from .quick import compare

MAX_REQUEST = 4 * 1024 * 1024
MAX_COMMAND = 96 * 1024
WORKER = Path(__file__).resolve().with_name("npu_worker.py")


def _save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def _read(path, limit):
    # Only the inbox is writable by the CLI. Never follow a link, FIFO or device.
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("实验请求必须为普通文件")
        raw = stream.read(MAX_REQUEST + 1)
    if len(raw) > MAX_REQUEST:
        raise ValueError("实验请求过大")
    data = json.loads(raw.decode("utf-8"))
    required = {"base", "timeout", "argv", "script"}
    if type(data) is not dict or not required <= data.keys() <= required | {"recipe", "patch", "warmup"}:
        raise ValueError("实验请求字段不完整")
    argv, script, timeout = data["argv"], data["script"], data["timeout"]
    if type(data["base"]) is not bool or type(timeout) is not int or not 0 <= timeout <= limit:
        raise ValueError(f"实验超时必须在 0 到 {limit} 秒之间")
    if (not isinstance(argv, list) or not isinstance(script, str)
            or not all(isinstance(v, str) and "\x00" not in v for v in [script, *argv])
            or not (script or (argv and argv[0]))):
        raise ValueError("需要实验脚本或命令")
    for field in ("recipe", "patch"):
        if field in data and (not isinstance(data[field], str) or not data[field].strip() or "\x00" in data[field]):
            raise ValueError("需要有效的配方或补丁文本")
    if data["base"] and "patch" in data:
        raise ValueError("不能对基线实验应用补丁")
    if not script and argv == ["--check"]:
        if data["base"] or "recipe" not in data or type(data.get("warmup")) is not int or data["warmup"] < 0:
            raise ValueError("四卡对照需要自定配方和非负整数预热步数")
    elif "warmup" in data:
        raise ValueError("预热步数仅用于 --check")
    return data


@contextmanager
def _checkout(out, src, folder, request):
    """An exploratory patch never touches the checkout used for submission."""
    best = out / "best"
    if "patch" not in request:
        yield best if request["base"] else src
        return
    patch = folder / "input.patch"
    patch.write_bytes(request["patch"].encode("utf-8"))
    with tempfile.TemporaryDirectory(prefix=".probe-", dir=out) as root:
        tree = Path(root) / "src"
        git(out, "clone", "--quiet", "--shared", str(best), str(tree))
        if head(tree) != head(best):
            raise RuntimeError("方向工作树与基线不一致")
        subprocess.run(["git", "-C", str(tree), "apply", "--index", "--binary", str(patch)],
                       check=True, capture_output=True)
        error = scope_error(tree)
        if error:
            raise ValueError(error)
        yield tree


def _run(out, src, folder, request, settings):
    # The CLI cannot supply a device list, a recipe path or a measurement executable.
    _save(folder / "request.json", request)
    check = not request["script"] and request["argv"] == ["--check"]
    if check:
        # An interrupted check must invalidate any earlier pass.
        (folder / "check.requested").touch(mode=0o600, exist_ok=False)
        if request["base"] or "recipe" not in request or "warmup" not in request:
            raise ValueError("四卡验证需要候选、配方和预热步数")
    config = out / "recipe.yaml"
    if "recipe" in request:
        config = folder / "recipe.yaml"
        config.write_bytes(request["recipe"].encode("utf-8"))
    ranks = settings["ranks"]
    timeout = request["timeout"] or settings["timeout"]
    with _checkout(out, src, folder, request) as cwd:
        if check:
            result = compare(out, cwd, folder, ranks, timeout, request["warmup"])
            code = 0 if result["passed"] else 124 if result.get("timed_out") else 1
            return code, json.dumps(result, ensure_ascii=False)
        if not request["base"]:
            (folder / "change.patch").write_bytes(snapshot(cwd, head(out / "best")))
        return _probe(out, cwd, folder, config, request, ranks, timeout)


def _probe(out, cwd, folder, config, request, ranks, timeout):
    devices = quick_devices(ranks)
    output = folder / "output"
    output.mkdir(mode=0o700)
    # Attachments stay on disk. The worker needs only the command and script.
    payload = json.dumps(dict(argv=request["argv"], script=request["script"]), ensure_ascii=False,
                         separators=(",", ":"))
    if len(payload.encode("utf-8")) > MAX_COMMAND:
        raise ValueError("实验命令过长")
    cmd = [sys.executable, str(WORKER), str(config), str(output), payload]
    with (folder / "train.log").open("w+b") as log:
        try:
            with lease(devices):
                proc = sandbox.train(cmd, cwd=cwd, config=config, assets_config=out / "recipe.yaml",
                                     output=output, devices=devices,
                                     stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
            code = proc.returncode
            note = f"实验退出码 {code}"
        except subprocess.TimeoutExpired:
            code, note = 124, f"实验已达到 {timeout} 秒超时限制"
        except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
            code, note = 125, f"实验启动或输出检查失败，{exc}"
        log.seek(0, os.SEEK_END)
        log.seek(max(0, log.tell() - 8192))
        tail = log.read().decode("utf-8", errors="replace")
    return code, f"{note}\n{tail}"


def _serve(stop, out, src, trial, inbox, replies, settings):
    count = 0
    while not stop.wait(0.1):
        for path in inbox.iterdir():
            if stop.is_set():
                return
            if not re.fullmatch(r"[0-9a-f]{32}\.json", path.name):
                continue
            response = replies / path.name
            if response.exists():
                continue
            try:
                if settings["runs"] is not None and count >= settings["runs"]:
                    raise ValueError("本次 develop 的实验次数已用完，请根据现有证据总结或送测")
                request = _read(path, settings["timeout"])
                count += 1
                folder = trial / f"run-{count:03d}"
                folder.mkdir(mode=0o700)
                print(f"[开发实验] {folder}", flush=True)
                start = time.monotonic()
                try:
                    code, message = _run(out, src, folder, request, settings)
                except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
                    code, message = 125, f"实验准备或运行失败，{exc}"
                    if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
                        message += "\n" + exc.stderr.decode("utf-8", errors="replace")[-2048:]
                    (folder / "error.log").write_text(message, encoding="utf-8")
                _save(folder / "result.json", dict(base=request["base"], returncode=code,
                                                   ranks=settings["ranks"], check=(folder / "check.requested").exists(),
                                                   seconds=round(time.monotonic() - start, 3)))
                directory = f"/rsi/results/{trial.name}/{folder.name}"
            except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
                code, message, directory = 125, f"拒绝实验请求，{exc}", ""
            _save(response, dict(returncode=code, message=message, directory=directory))


@contextmanager
def experiments(out, src, attempt, stage, settings, args, env):
    """Expose read-only measurements across rounds and one live development channel."""
    if src.parent != out / "work" or not re.fullmatch(r"feature-\d+", src.name):
        raise ValueError("开发实验工作树无效")
    results = out / "developer-npu" / src.name
    results.parent.mkdir(mode=0o700, exist_ok=True)
    args.extend(["--ro-bind", str(results.parent), "/rsi/history"])
    if stage != "develop" or not settings["enabled"]:
        if results.is_dir():
            args.extend(["--ro-bind", str(results), "/rsi/results"])
        yield
        return
    if not attempt or not re.fullmatch(r"try-\d+", attempt):
        raise ValueError("开发实验轮次无效")
    runs = settings["runs"]
    if (settings.get("ranks") not in (2, 4)
            or type(settings["timeout"]) is not int or settings["timeout"] <= 0
            or (runs is not None and (type(runs) is not int or runs <= 0))):
        raise ValueError("开发实验预算无效")
    trial = results / attempt
    trial.mkdir(parents=True, mode=0o700)
    # Keep transport separate from all writable role homes and worktrees.
    with tempfile.TemporaryDirectory(prefix=".npu-", dir=out) as tmp:
        root = Path(tmp)
        inbox, replies = root / "requests", root / "replies"
        inbox.mkdir(mode=0o700)
        replies.mkdir(mode=0o700)
        cli = root / "rsi-npu"
        source = Path(__file__).with_name("npu_client.py").read_text(encoding="utf-8")
        cli.write_text(source, encoding="utf-8")
        cli.chmod(0o555)
        args.extend(["--ro-bind", str(results), "/rsi/results",
                     "--ro-bind", str(cli), "/rsi/bin/rsi-npu",
                     "--ro-bind", str(replies), "/rsi/replies",
                     "--bind", str(inbox), "/tmp/rsi-npu"])
        env.update(PATH="/rsi/bin:" + env["PATH"], RSI_NPU_TIMEOUT=str(settings["timeout"]))
        stop = threading.Event()
        thread = threading.Thread(target=_serve, name="developer-npu",
                                  args=(stop, out, src, trial, inbox, replies, settings))
        thread.start()
        try:
            yield
        finally:
            # Never let a developer job overlap the independent formal measurement.
            stop.set()
            thread.join()
