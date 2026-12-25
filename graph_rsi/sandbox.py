"""Linux filesystem allowlists for Codex and unreviewed training code."""

import os
import shutil
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path

SKILLS = Path(__file__).resolve().parents[1] / ".agents" / "skills"
_DEVICES = "ASCEND_RT_VISIBLE_DEVICES"
_MEASURE = Path(__file__).resolve().with_name("measure.py")
_DEVELOPER_RUNNERS = (_MEASURE, _MEASURE.with_name("npu_worker.py"))


def _tools():
    cli = shutil.which("codex")
    if not cli:
        raise RuntimeError("未找到 Codex CLI")
    codex = Path(cli).resolve()
    bwrap = shutil.which("bwrap") or codex.parent.parent / "codex-resources/bwrap"
    if not os.access(bwrap, os.X_OK):
        raise RuntimeError("未找到可执行的 bwrap，请安装 bubblewrap。拒绝无隔离运行")
    return codex, str(bwrap)


def _box(bwrap, private, readonly, writable):
    """Start with an empty filesystem. Only named mounts reach the host."""
    args = [bwrap, "--die-with-parent", "--new-session", "--unshare-pid", "--unshare-ipc",
            "--cap-drop", "ALL", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
    system = ["/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc/ld.so.cache", "/etc/localtime",
              "/etc/hosts", "/etc/resolv.conf", "/etc/nsswitch.conf", "/etc/passwd", "/etc/group",
              "/etc/ssl", "/etc/pki", "/etc/ca-certificates", "/etc/ascend_install.info",
              sys.base_prefix, sys.prefix, os.getenv("ASCEND_HOME_PATH")]
    for path in dict.fromkeys(system):
        if path and Path(path).exists() and not path.startswith("/usr/"):
            readonly.append(Path(path))
    protected = (private.resolve(), SKILLS.resolve())
    for path in readonly:
        real = path.resolve(strict=True)
        if any(real.is_relative_to(p) or p.is_relative_to(real) for p in protected):
            raise ValueError(f"共享路径不能与角色私有目录或 Skill 重叠：{path}")
        args.extend(["--ro-bind", str(path), str(path)])
    for path in writable:
        args.extend(["--bind", str(path), str(path)])
    return args


def agent(cmd, *, cwd, env, home, ledger, stage, developer_npu=None, attempt=None, analysis_dir=None, **io):
    """The CLI may persist its own state. Only develop may edit the current checkout."""
    role = home.parent
    private = role.parent
    out = private.parent
    codex, bwrap = _tools()
    readonly = [out / "best", Path(ledger).parent]
    # Expose only the CLI login/config files referenced by the temporary links.
    readonly.extend(p.resolve(strict=True) for p in (home / "auth.json", home / "config.toml")
                    if p.is_symlink())
    if not codex.is_relative_to("/usr"):
        readonly.append(codex)
        for extra in (codex.with_name("codex-code-mode-host"), codex.parent.parent / "codex-resources"):
            if extra.exists():
                readonly.append(extra)
    writable = [role]
    (writable if stage == "develop" and role.name == "developer" else readonly).append(cwd)
    args = _box(bwrap, private, readonly, writable)
    if analysis_dir is not None:
        # The developer's role mount already contains this writable workspace.
        analysis = Path(analysis_dir)
        if (stage != "develop" or role.name != "developer" or analysis != role / cwd.name / "analysis"
                or analysis.resolve(strict=True) != analysis or not analysis.is_dir()):
            raise ValueError("开发分析目录必须属于本轮 Developer")
        # Personal notes are writable, the controller's disposition of each round is not.
        history = role / "knowledge/history.jsonl"
        if history.exists():
            if history.resolve(strict=True) != history or not history.is_file():
                raise ValueError("开发验收记录路径无效")
            args.extend(["--ro-bind", str(history), str(history)])
    # Codex creates a second sandbox for shell commands. Nested UID mapping
    # needs an unprivileged identity inside the outer namespace on root hosts.
    if os.geteuid() == 0:
        args.extend(["--unshare-user", "--uid", "1000", "--gid", "1000"])
    skill = SKILLS / f"rsi-{role.name}" / "SKILL.md"
    args.extend(["--ro-bind", str(skill), str(skill)])
    # Keep the worktree link to best/.git under controller control.
    link = cwd / ".git"
    if link.is_file():
        args.extend(["--ro-bind", str(link), str(link)])
    child_env = dict(env, HOME="/tmp", TMPDIR="/tmp")
    channel = nullcontext()
    if role.name == "developer" and developer_npu:
        from .npu import experiments
        channel = experiments(out, cwd, attempt, stage, developer_npu, args, child_env)
    with channel:
        return subprocess.run([*args, "--chdir", str(cwd), "--", str(codex), *cmd[1:]],
                              env=child_env, **io)


def _training_devices(devices):
    """The controller may narrow its eight-device allocation, preserving rank order."""
    allocated = tuple(os.environ.get(_DEVICES, "").split(","))
    if (len(allocated) != 8 or len(set(allocated)) != 8
            or any(not i.isascii() or not i.isdecimal() or str(int(i)) != i for i in allocated)):
        raise ValueError(f"{_DEVICES} 必须显式指定 8 个不同的设备号")
    if devices is None:
        return allocated
    if (type(devices) is not tuple or not 1 <= len(devices) <= 7
            or not all(type(i) is str for i in devices)
            or tuple(i for i in allocated if i in devices) != devices):
        raise ValueError("开发实验必须按原分配顺序选择 1 至 7 个不同的设备")
    return devices


def _check_developer_runner(cmd):
    if len(cmd) < 2 or cmd[0] != sys.executable or Path(cmd[1]) not in _DEVELOPER_RUNNERS:
        raise ValueError("少卡实验仅允许控制器的 npu_worker.py 或 measure.py 入口")


def _training_env(source, selected):
    env = {k: v for k, v in source.items() if k in
           ("PATH", "LD_LIBRARY_PATH", "PYTHONPATH", "LANG", "LIBRARY_PATH") or
           k.startswith(("ASCEND_", "HCCL_", "CANN_", "OPP_", "TORCH_NPU_"))}
    if len(selected) < 8:
        for key in ("ASCEND_VISIBLE_DEVICES", "ASCEND_DEVICE_ID", "ASCEND_DEVICE_LIST", "ASCEND_DEVICE_COUNT"):
            env.pop(key, None)
    env[_DEVICES] = ",".join(selected)
    env.update(HOME="/tmp", TMPDIR="/tmp")
    return env


def train(cmd, *, cwd, config, output, devices=None, assets_config=None, **io):
    """Use all eight devices for formal measurements. Only developer probes may narrow them."""
    import yaml

    backend = os.getenv("RSI_TRAIN_BACKEND", "bwrap")
    if devices is not None:
        _check_developer_runner(cmd)
    runner = Path(cmd[1]).resolve()
    # Keep non-measurement CPU probes runnable in the bwrap isolation tests.
    if backend == "bwrap" and devices is None and runner != _MEASURE and not os.getenv(_DEVICES):
        selected = ()
    else:
        selected = _training_devices(devices)
    # A developer-supplied YAML controls training parameters only. Derive host
    # mounts and the protected directory from the controller's original recipe.
    trusted = assets_config if assets_config is not None else config
    try:
        recipe = yaml.safe_load(trusted.read_text(encoding="utf-8"))
        dataset = recipe["dataset"]
        assets = (recipe["model"].get("engram_assets_path"), dataset["data_path"],
                  dataset["model_assets"]["tokenizer"]["pretrained_model_name_or_path"])
    except (yaml.YAMLError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError("请检查 DSV4.1 配方中的 model、dataset 和 tokenizer 路径") from exc
    readonly = [cwd, config, runner, Path("/sys")]
    for value in assets:
        if value:
            path = Path(value)
            if not path.is_absolute():
                raise ValueError(f"训练资源必须使用绝对路径：{path}")
            readonly.append(path)
    _, bwrap = _tools()
    args = _box(bwrap, trusted.parent / "private", readonly, [output])
    if any(path.resolve().is_relative_to("/dev") for path in [*readonly, output]):
        raise ValueError("不能通过训练资源路径挂载设备")
    # Only the requested Ascend devices and their shared driver nodes.
    nodes = ["davinci" + i for i in selected]
    groups = set(os.getgroups())
    for name in ["davinci_manager", "devmm_svm", "hisi_hdc", *nodes]:
        node = Path("/dev") / name
        if node.is_symlink():
            raise RuntimeError(f"训练设备节点不能是符号链接：{node}")
        if node.exists():
            args.extend(["--dev-bind", str(node), str(node)])
            groups.add(node.stat().st_gid)
        elif name in nodes:
            raise RuntimeError(f"训练设备节点缺失：{node}")
    if os.geteuid() == 0:
        io["extra_groups"] = sorted(groups)
    env = _training_env(os.environ, selected)
    env.update(ASCEND_WORK_PATH="/tmp/ascend", ASCEND_CACHE_PATH="/tmp/cache", ASCEND_PROCESS_LOG_PATH="/tmp/logs")
    if backend == "wln":
        from .wln_device import run
        if devices is not None:
            io["devices"] = devices
    elif backend == "bwrap":
        run = subprocess.run
    else:
        raise ValueError(f"未知训练环境 {backend}")
    result = run([*args, "--chdir", str(cwd), "--", *cmd],
                 env=env, stdin=subprocess.DEVNULL, **io)
    # The controller reads logs and measurements outside the sandbox.
    for path in output.rglob("*"):
        if path.is_symlink() and not path.resolve().is_relative_to(output):
            raise ValueError(f"训练输出链接指向本次测量目录之外：{path}")
    return result
