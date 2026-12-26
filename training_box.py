"""Private wln training namespace. Started by the Developer's npu tool only."""
import ctypes as ct
import errno
import fcntl
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys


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
            acct quotactl quotactl_fd userfaultfd io_uring_setup perf_event_open kcmp process_madvise process_mrelease
            setfsuid setfsgid setuid setgid setresuid setresgid setreuid setregid capset
            fanotify_init lookup_dcookie sysfs""".split():
            nr = lib.seccomp_syscall_resolve_name(name.encode())
            if nr >= 0 and lib.seccomp_rule_add(ctx, 0x50000 | errno.EPERM, nr, 0):
                raise RuntimeError(f"seccomp 规则加载失败：{name}")
        if lib.seccomp_load(ctx):
            raise RuntimeError("seccomp_load 失败")
    finally:
        lib.seccomp_release(ctx)



def loopback():
    # The eight local workers need TCP rendezvous, not a route off this node.
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        req = struct.pack("16sH22x", b"lo", 1)
        fcntl.ioctl(sock, 0x8914, req)  # SIOCSIFFLAGS


def main():
    if os.getpid() != 1 or os.geteuid() != 0:
        raise RuntimeError("Requires the private wln namespaces")
    home, workspace, scripts, output, assets, entry, ranks, *args = sys.argv[1:]
    loopback()
    os.chdir("/")
    _mount("--make-rprivate", "/")
    _mount("-t", "tmpfs", "-o", "mode=755,nosuid", "tmpfs", "/tmp")
    root = Path("/tmp/training")
    root.mkdir()
    for path in (root / "tmp", root / "dev/shm"):
        path.mkdir(parents=True)
        path.chmod(0o1777)
    for path in ["/usr", "/lib64", "/lib", "/bin", "/sbin", "/sys", "/proc",
                 "/etc/ld.so.cache", "/etc/localtime", "/etc/hosts", "/etc/resolv.conf",
                 "/etc/nsswitch.conf", "/etc/passwd", "/etc/group", "/etc/ssl",
                 "/etc/pki", "/etc/ascend_install.info", sys.base_prefix,
                 os.environ["ASCEND_HOME_PATH"]]:
        if Path(path).exists():
            _bind(root, path, True)
    _bind(root, "/usr/local/Ascend/driver", True)
    if Path("/usr/bin/ld.bfd").is_file():
        _bind(root, "/usr/bin/ld.bfd", True, "/etc/alternatives/ld")
    for name in ("null", "zero", "urandom", "random", "full", "tty",
                 "davinci_manager", "hisi_hdc", "devmm_svm"):
        _bind(root, "/dev/" + name)
    for i in os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(","):
        _bind(root, "/dev/davinci" + i)
    for name, source in (("fd", "/proc/self/fd"), ("stdin", "/proc/self/fd/0"),
                         ("stdout", "/proc/self/fd/1"), ("stderr", "/proc/self/fd/2")):
        (root / "dev" / name).symlink_to(source)
    _bind(root, workspace, True, "/project")
    _bind(root, scripts, True, "/acceptance")
    _bind(root, assets, True, "/resources")
    _bind(root, home, True, "/jobs")
    _bind(root, output, False, "/output")
    os.environ.update(HOME="/tmp", TMPDIR="/tmp", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", MAX_JOBS="1", PYTHONHASHSEED="0", PYTHONNOUSERSITE="1",
                      PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      TORCH_EXTENSIONS_DIR="/tmp/torch_extensions", HF_HOME="/tmp/hf",
                      ASCEND_WORK_PATH="/tmp/ascend", ASCEND_PROCESS_LOG_PATH="/output/ascend",
                      ASCEND_CACHE_PATH="/tmp/cache", RSI_OUTPUT="/output",
                      GLOO_SOCKET_IFNAME="lo", HCCL_SOCKET_IFNAME="lo", HCCL_IF_IP="127.0.0.1")
    os.environ["PYTHONPATH"] = "/project:" + os.environ.get("PYTHONPATH", "")
    os.chroot(root)
    os.chdir("/project")
    _seccomp()
    cmd = [sys.executable, "-u"]
    if ranks != "0":
        cmd += ["-m", "torch.distributed.run", "--master-addr=127.0.0.1", "--master-port=29500", "--nnodes=1",
                "--max-restarts=0", "--nproc-per-node=" + ranks]
    os.execv(sys.executable, [*cmd, "/acceptance/scripts/" + entry, *args])


if __name__ == "__main__":
    main()
