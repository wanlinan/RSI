"""Run the training mount list in a root-owned Linux mount, PID and IPC namespace."""

import ctypes as ct
import errno
import os
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath

_PREFIX = ["--die-with-parent", "--new-session", "--unshare-pid", "--unshare-ipc",
           "--cap-drop", "ALL", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
_DEVICES = "ASCEND_RT_VISIBLE_DEVICES"
_SHARED = {"/dev/davinci_manager", "/dev/devmm_svm", "/dev/hisi_hdc"}
_SEED = "RSI_TORCH_EXTENSIONS_SEED"
_COLLECTIVE = "HYPER_PARALLEL_COLLECTIVE_COMPILE"


def _mount_path(value):
    path = PurePosixPath(value)
    if (path.anchor != "/" or len(path.parts) < 2 or ".." in path.parts
            or path.parts[1] in ("proc", "tmp") or str(path) != value.rstrip("/")):
        raise ValueError(f"训练挂载需使用 /tmp 和 /proc 之外的绝对路径：{value}")
    return path


def _parse(argv, ids):
    """Accept only sandbox.train's same-path mounts and a Python script entry point."""
    if (not 1 <= len(ids) <= 8 or len(set(ids)) != len(ids)
            or any(not i.isascii() or not i.isdecimal() or str(int(i)) != i for i in ids)):
        raise ValueError(f"{_DEVICES} 包含无效或重复的设备号")
    required = {"/dev/davinci" + i for i in ids}
    if argv[:len(_PREFIX)] != _PREFIX:
        raise ValueError("训练沙箱启动参数不匹配")
    mounts, readonly, writable, devices = [], set(), [], set()
    i = len(_PREFIX)
    while i < len(argv) and argv[i] != "--chdir":
        if i + 3 > len(argv):
            raise ValueError("训练挂载参数不完整")
        op, src, dst = argv[i:i + 3]
        i += 3
        path = _mount_path(src)
        if src != dst or (path.parts[1] == "dev") != (op == "--dev-bind"):
            raise ValueError(f"训练挂载类型或目标路径无效：{src}")
        if op == "--ro-bind":
            readonly.add(src)
        elif op == "--bind":
            writable.append(path)
        elif op == "--dev-bind" and src in required | _SHARED and src not in devices:
            devices.add(src)
        else:
            raise ValueError(f"未授权的训练挂载：{op} {src}")
        mounts.append((src, op == "--ro-bind"))
    if not required <= devices:
        raise ValueError("训练沙箱缺少已分配的 NPU 设备节点")
    if len(writable) != 1 or any(writable[0].is_relative_to(p) or PurePosixPath(p).is_relative_to(writable[0])
                                 for p in readonly):
        raise ValueError("训练需要一个独立的可写输出目录")
    if (len(argv) < i + 5 or argv[i + 2:i + 4] != ["--", sys.executable]
            or argv[i + 1] not in readonly or argv[i + 4] not in readonly):
        raise ValueError("训练工作树和 Python 入口必须单独只读挂载")
    return mounts, argv[i + 1], argv[i + 3:]


def run(args, *, devices=None, **io):
    """Translate the controller's training argv, preserving subprocess timeouts and streams."""
    from .sandbox import _check_developer_runner, _training_devices, _training_env

    if sys.platform != "linux" or os.geteuid() != 0:
        raise RuntimeError("wln_device 训练后端要求 Linux root 和挂载命名空间权限")
    argv = list(map(os.fspath, args[1:]))
    selected = _training_devices(devices)
    mounts, _, command = _parse(argv, selected)
    if devices is not None:
        _check_developer_runner(command)
    supplied = io.pop("env", {})
    env = _training_env(supplied, selected)
    if _DEVICES in supplied and supplied[_DEVICES] != env[_DEVICES]:
        raise ValueError("子进程与控制器的 NPU 分配不一致")
    if _COLLECTIVE in supplied or _COLLECTIVE in os.environ:
        env[_COLLECTIVE] = supplied.get(_COLLECTIVE, os.environ.get(_COLLECTIVE))
    seed = os.environ.get(_SEED)
    if seed:
        _mount_path(seed)
        env[_SEED] = seed
    # Keep the controller's login out of mounts and out of the disposable extension cache.
    login = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex").expanduser().resolve()
    for source in [src for src, _ in mounts] + ([seed] if seed else []):
        path = Path(source)
        real = path.resolve()
        if source.startswith("/dev/"):
            if path.is_symlink() or (devices is not None and not path.exists()):
                raise RuntimeError(f"训练设备节点无效或缺失：{source}")
        elif real.is_relative_to("/dev"):
            raise ValueError("不能通过别名挂载设备")
        if real == Path("/") or real.is_relative_to(login) or login.is_relative_to(real):
            raise ValueError("训练资源不能与 Codex 私有目录重叠")
    cmd = ["/usr/bin/unshare", "--mount", "--ipc", "--pid", "--fork", "--kill-child",
           "--mount-proc", sys.executable, "-I", "-S", str(Path(__file__).resolve()), *argv]
    io.setdefault("start_new_session", True)
    return subprocess.run(cmd, env=env, **io)


def _mount(*args):
    subprocess.run(["/usr/bin/mount", *args], check=True, stdin=subprocess.DEVNULL)


def _bind(root, source, readonly=False, target=None):
    dest = root / (target or source).lstrip("/")
    if dest.resolve() != dest:
        raise ValueError(f"训练挂载目标不能经过符号链接：{dest}")
    if not dest.exists():
        if Path(source).is_dir():
            dest.mkdir(parents=True)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.touch()
    _mount("--bind", source, dest)
    if readonly:
        _mount("-o", "remount,bind,ro,nosuid", dest)


def _seccomp():
    lib = ct.CDLL("libseccomp.so.2")
    lib.seccomp_init.argtypes = [ct.c_uint32]
    lib.seccomp_init.restype = ct.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ct.c_char_p]
    lib.seccomp_rule_add.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_int, ct.c_uint]
    lib.seccomp_load.argtypes = lib.seccomp_release.argtypes = [ct.c_void_p]
    lib.seccomp_release.restype = None
    ctx = lib.seccomp_init(0x7FFF0000)  # SCMP_ACT_ALLOW
    if not ctx:
        raise RuntimeError("seccomp_init 失败")
    try:
        for name in """mount umount2 mount_setattr open_tree move_mount fsopen fsconfig fsmount fspick
            pivot_root chroot unshare setns mknod mknodat bpf ptrace process_vm_writev process_vm_readv
            pidfd_getfd init_module finit_module delete_module kexec_load kexec_file_load reboot
            swapoff swapon settimeofday clock_settime clock_adjtime adjtimex sethostname setdomainname
            open_by_handle_at name_to_handle_at ioperm iopl syslog keyctl add_key request_key
            acct quotactl quotactl_fd userfaultfd io_uring_setup""".split():
            nr = lib.seccomp_syscall_resolve_name(name.encode())
            if nr >= 0 and lib.seccomp_rule_add(ctx, 0x50000 | errno.EPERM, nr, 0):
                raise RuntimeError(f"seccomp 规则加载失败：{name}")
        if lib.seccomp_load(ctx):
            raise RuntimeError("seccomp_load 失败")
    finally:
        lib.seccomp_release(ctx)


def _start(argv):
    if os.getpid() != 1 or os.geteuid() != 0:
        raise RuntimeError("训练启动器必须运行在新 PID 命名空间内")
    # The isolated child receives only the approved devices, never the host allocation.
    mounts, cwd, cmd = _parse(argv, os.environ.get(_DEVICES, "").split(","))
    os.chdir("/")
    _mount("--make-rprivate", "/")
    _mount("-t", "tmpfs", "-o", "mode=755,nosuid", "tmpfs", "/tmp")
    root = Path("/tmp/training")
    root.mkdir()
    for path in (root / "tmp", root / "dev/shm"):
        path.mkdir(parents=True)
        path.chmod(0o1777)
    _bind(root, "/proc", True)
    for name in ("null", "zero", "urandom", "random", "full", "tty"):
        _bind(root, "/dev/" + name)
    for name, source in (("fd", "/proc/self/fd"), ("stdin", "/proc/self/fd/0"),
                         ("stdout", "/proc/self/fd/1"), ("stderr", "/proc/self/fd/2")):
        (root / "dev" / name).symlink_to(source)
    for source, readonly in mounts:
        _bind(root, source, readonly)
    _bind(root, "/usr/local/Ascend/driver", True)
    _bind(root, "/usr/bin/ld.bfd", True, "/etc/alternatives/ld")

    seed = os.environ.pop(_SEED, None)
    if seed:
        source = Path(seed)
        if not source.is_dir() or source.is_symlink() or any(p.is_symlink() for p in source.rglob("*")):
            raise ValueError(f"{_SEED} 必须是无符号链接的目录")
        shutil.copytree(source, root / "tmp/torch_extensions")
    os.environ.update(TORCH_EXTENSIONS_DIR="/tmp/torch_extensions", HF_HOME="/tmp/hf",
                      HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      MAX_JOBS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONNOUSERSITE="1")
    os.chroot(root)
    os.chdir(cwd)
    _seccomp()
    os.execv(cmd[0], cmd)


if __name__ == "__main__":
    _start(sys.argv[1:])
