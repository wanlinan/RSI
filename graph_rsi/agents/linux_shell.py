"""Linux-only command launcher. Executed with -I, outside the model's workspace."""
import ctypes
import json
import os
import resource
import subprocess
import sys
from pathlib import Path


def mount(*args):
    subprocess.run(["/usr/bin/mount", "-n", *args], check=True, stdin=subprocess.DEVNULL)


def enter(spec):
    # All paths and identities come from the controller. No shell parses a path.
    uid, gid = spec["uid"], spec["gid"]
    if not (uid > 0 and gid > 0 and os.getpid() == 1):
        raise RuntimeError("Expected a fresh PID namespace and non-root identity")
    root = Path(spec["jail"])
    mount("-t", "tmpfs", "-o", "size=16m,nosuid,nodev,mode=755", "tmpfs", root)

    def bind(source, target, writable=False, device=False):
        source = Path(source)
        if source.resolve(strict=True) != source:
            raise ValueError("Noncanonical mount source")
        dest = root / target.lstrip("/")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            dest.mkdir()
        else:
            dest.touch()
        mount("--bind", source, dest)
        flags = "remount,bind,nosuid," + ("rw" if writable else "ro")
        mount("-o", flags if device else flags + ",nodev", dest)

    os.umask(0o022)
    for name in ("bin", "lib", "lib64", "libexec", "share", "include"):
        folder = Path("/usr") / name
        if folder.is_dir() and not folder.is_symlink():
            bind(folder, str(folder))
    for name in ("bin", "lib", "lib64"):
        (root / name).symlink_to("usr/" + name)
    if Path("/opt/python/3.12").is_dir():
        bind("/opt/python/3.12", "/opt/python/3.12")
    for name in ("passwd", "group", "ld.so.cache"):
        file = Path("/etc") / name
        if file.is_file() and not file.is_symlink():
            bind(file, str(file))
    for name in ("null", "zero", "urandom", "random"):
        bind("/dev/" + name, "/dev/" + name, True, True)
    for name in ("tmp", "dev/shm"):
        (root / name).mkdir()
        mount("-t", "tmpfs", "-o", "size=512m,nosuid,nodev,mode=1777", "tmpfs", root / name)
    (root / "proc").mkdir()
    mount("-t", "proc", "-o", "nosuid,nodev,noexec,ro", "proc", root / "proc")
    for source, dest, writable in spec["mounts"]:
        bind(source, dest, writable)
    # No writable controller paths, inherited credentials, devices, or outside directory FDs.
    os.chroot(root)
    os.chdir("/")
    os.setgroups([])
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(38, 1, 0, 0, 0):  # PR_SET_NO_NEW_PRIVS
        raise OSError(ctypes.get_errno(), "no_new_privs")
    os.setresgid(gid, gid, gid)
    os.setresuid(uid, uid, uid)
    os.umask(0o027)
    os.chdir("/scratch")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NPROC, (256, 256))
    env = dict(PATH="/opt/python/3.12/bin:/usr/bin:/bin", HOME="/scratch", TMPDIR="/tmp",
               LANG="C.UTF-8", LD_LIBRARY_PATH="/opt/python/3.12/lib", PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH="/hp:/rsi", TORCH_DEVICE_BACKEND_AUTOLOAD="0", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    os.execve("/bin/bash", ["bash", "--noprofile", "--norc", "-c", spec["command"]], env)


if __name__ == "__main__":
    enter(json.load(sys.stdin))
