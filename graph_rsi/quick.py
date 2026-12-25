"""Developer-designed small-network A/B comparisons and read-only admission checks."""

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

from . import sandbox
from .agents import save
from .devices import lease, quick_devices
from .experiment import head, scope_error, snapshot
from .metrics import evaluate_quick, validate_window


def _identity(patch, base, ranks):
    return dict(patch_sha256=hashlib.sha256(patch).hexdigest(), base=base, ranks=ranks)


def _recipe_key(recipe, warmup):
    """Use the exact YAML bytes supplied by the developer for both arms."""
    try:
        steps = yaml.safe_load(recipe)["training"]["max_steps"]
    except (yaml.YAMLError, KeyError, TypeError, ValueError, RecursionError) as exc:
        raise ValueError("小网配方须包含有效的 training.max_steps") from exc
    validate_window(steps, warmup)
    return dict(steps=steps, warmup=warmup, recipe_sha256=hashlib.sha256(recipe).hexdigest())


def compare(out, src, folder, ranks, timeout, warmup):
    config = folder / "recipe.yaml"
    best = out / "best"
    base = head(best)
    patch = snapshot(src, base)
    (folder / "change.patch").write_bytes(patch)
    key = _identity(patch, base, ranks)
    dirs = [folder / "A", folder / "B"]
    start = time.monotonic()
    try:
        recipe = config.read_bytes()
        key.update(_recipe_key(recipe, warmup))
        error = scope_error(src)
        if error:
            raise ValueError(error)
        devices = quick_devices(ranks)
        with lease(devices):
            for repo, arm in zip((best, src), dirs):
                arm.mkdir(mode=0o700)
                cmd = [sys.executable, str(Path(__file__).resolve().with_name("measure.py")),
                       "--quick-ranks", str(ranks), str(config), str(arm)]
                remaining = timeout - (time.monotonic() - start)
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(cmd, timeout)
                print(f"[{ranks} 卡小网] {arm}", flush=True)
                with (arm / "train.log").open("wb") as log:
                    done = sandbox.train(cmd, cwd=repo, config=config, output=arm, devices=devices,
                                         assets_config=out / "recipe.yaml", stdout=log,
                                         stderr=subprocess.STDOUT, timeout=remaining)
                if done.returncode:
                    raise RuntimeError(f"小网 {arm.name} 执行失败，检查 {arm.name}/train.log")
        if snapshot(src, base) != patch or head(best) != base or config.read_bytes() != recipe:
            raise RuntimeError("小网训练时补丁、基线或配方发生变化，结果作废")
        result = evaluate_quick(dirs, ranks, steps=key["steps"], warmup=warmup)
    except subprocess.TimeoutExpired:
        result = dict(passed=False, reason=f"小网对照超过 {timeout} 秒", timed_out=True)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        result = dict(passed=False, reason=str(exc))
    result.update(key)
    save(folder / "quick.json", result)
    return result


def _verify(folder, patch, expected, require_fx):
    request = json.loads((folder / "request.json").read_bytes())
    if (not isinstance(request, dict) or request.get("argv") != ["--check"]
            or request.get("script") != "" or request.get("base") is not False or request.get("patch")):
        raise ValueError("请在送测工作树上重新执行一次不带 --patch 的四卡 --check")
    recipe = (folder / "recipe.yaml").read_bytes()
    if not isinstance(request.get("recipe"), str) or request["recipe"].encode("utf-8") != recipe:
        raise ValueError("小网配方与最后一次四卡 --check 请求不一致")
    expected = dict(expected, **_recipe_key(recipe, request.get("warmup")))
    recorded = json.loads((folder / "quick.json").read_bytes())
    if (not isinstance(recorded, dict) or type(recorded.get("passed")) is not bool
            or not isinstance(recorded.get("reason"), str)):
        raise ValueError("最后一次四卡 --check 记录不完整，请重新验证")
    if ((folder / "change.patch").read_bytes() != patch
            or any(recorded.get(k) != v for k, v in expected.items())):
        raise ValueError("最后一次四卡 --check 与送测版本或实验参数不一致，请重新验证")
    # Do not publish private file paths or exception text from the developer's job.
    if not recorded["passed"] and not recorded.get("times_ms"):
        raise ValueError("最后一次四卡 --check 未完成有效测量，请检查开发私有日志")
    try:
        measured = evaluate_quick([folder / "A", folder / "B"], expected["ranks"],
                                  steps=expected["steps"], warmup=expected["warmup"])
    except (OSError, ValueError) as exc:
        raise ValueError("小网逐卡记录缺失或无效，请重新验证") from exc
    if any(recorded.get(k) != v for k, v in measured.items()):
        raise ValueError("小网摘要和逐卡复算结果不一致")
    if measured["passed"] and require_fx and not measured["fx_changed_ranks"]:
        measured.update(passed=False, reason="开发声明要求改图，但小网未检测到 FX 变化")
    return dict(measured, **expected)


def screen(out, src, trial, patch, base, ranks, require_fx):
    """Only the last check requested during this submission can admit the winner to ABBA."""
    expected = _identity(patch, base, ranks)
    probes = out / "developer-npu" / src.name / trial.name
    latest = max(probes.glob("run-*/check.requested"), key=lambda p: int(p.parent.name[4:]), default=None)
    try:
        if latest is None:
            raise ValueError("本次缺少四卡 --check，请开发自行验证后提交")
        result = _verify(latest.parent, patch, expected, require_fx)
    except (OSError, json.JSONDecodeError, UnicodeError):
        result = dict(**expected, passed=False, reason="最后一次四卡 --check 缺少有效结果，请重新验证")
    except ValueError as exc:
        result = dict(**expected, passed=False, reason=str(exc))
    save(trial / "quick.json", result)
    return result
