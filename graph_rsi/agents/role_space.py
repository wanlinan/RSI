"""Publish selected experiment data to three unprivileged Linux identities."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time

USERS = {"optimizer": "rsi-optimizer", "lead": "rsi-lead", "reviewer": "rsi-reviewer"}
GROUP = "rsi-read"
REPO = Path(__file__).resolve().parents[2]


def identities():
    import grp
    import pwd
    group = grp.getgrnam(GROUP)
    accounts = {r: pwd.getpwnam(name) for r, name in USERS.items()}
    others = {u.pw_name for u in pwd.getpwall() if u.pw_gid == group.gr_gid} | set(group.gr_mem)
    if (others.difference(USERS.values()) or not group.gr_gid or len({u.pw_uid for u in accounts.values()}) != 3
            or any(not u.pw_uid or u.pw_gid != group.gr_gid or not u.pw_shell.endswith("/nologin")
                   for u in accounts.values())):
        raise RuntimeError("Expected three distinct locked RSI service users")
    return group.gr_gid, {role: u.pw_uid for role, u in accounts.items()}


def provision():
    """Explicit, idempotent setup. Never repurpose existing login accounts."""
    import grp
    import pwd
    try:
        grp.getgrnam(GROUP)
    except KeyError:
        subprocess.run(["groupadd", "--system", GROUP], check=True)
    for name in USERS.values():
        try:
            pwd.getpwnam(name)
        except KeyError:
            subprocess.run(["useradd", "--system", "--no-create-home", "--no-user-group",
                            "--gid", GROUP, "--home-dir", "/nonexistent", "--shell", "/sbin/nologin",
                            name], check=True)
    print(identities())


def _trusted(path):
    if (path.resolve(strict=True) != path or path.stat().st_uid or path.stat().st_mode & 0o022):
        raise ValueError(f"Expected a protected controller path: {path}")
    return path


def _readable(root, *, profile=False):
    # Keep owner and contents intact. Never follow a symlink or change a linked inode.
    paths = []
    for folder, _, files in os.walk(root, followlinks=False):
        base = Path(folder)
        paths.append(str(base))
        for name in files:
            file = base / name
            if profile and (".rsi." in name or file.suffix not in (".csv", ".json", ".db", ".yaml")):
                continue
            s = file.lstat()
            if stat.S_ISREG(s.st_mode) and s.st_nlink == 1:
                paths.append(str(file))
    for start in range(0, len(paths), 512):
        subprocess.run(["setfacl", "-P", "-m", f"g:{GROUP}:r-X", "--", *paths[start:start+512]], check=True)


def _publish(src, dest):
    if src.is_symlink() or not src.is_file():
        return
    if dest.exists() and dest.stat().st_mtime_ns == src.stat().st_mtime_ns and dest.stat().st_size == src.stat().st_size:
        return
    tmp = dest.with_suffix(dest.suffix + ".new")
    shutil.copy2(src, tmp)
    tmp.chmod(0o444)
    tmp.replace(dest)


class RoleSpace:
    def __init__(self, workspace, job, out, memory):
        if sys.platform != "linux" or os.geteuid() != 0:
            raise RuntimeError("Linux role isolation requires a privileged launcher")
        self.gid, self.uids = identities()
        if not job.exists():
            _trusted(job.parent)
            job.mkdir(mode=0o700)
        memory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.workspace, self.job, self.out, self.memory = map(_trusted, (workspace, job, out, memory))
        self.root = workspace / ".rsi-roles"
        if shutil.disk_usage(workspace).free == 0:
            raise RuntimeError("No unprivileged free space on --workspace filesystem")
        self.root.mkdir(mode=0o700, exist_ok=True)
        _trusted(self.root)
        self.lock = threading.Lock()
        self.known = set()
        for name in ("jail", "public", "public/records", "public/memory", "public/rsi"):
            path = self.root / name
            path.mkdir(exist_ok=True)
            _trusted(path).chmod(0o755)
        for role, uid in self.uids.items():
            scratch = self.root / role
            if not scratch.exists():
                scratch.mkdir(mode=0o700)
                os.chown(scratch, uid, self.gid)
            if scratch.is_symlink() or scratch.stat().st_uid != uid:
                raise ValueError("Mismatched role directory")
            scratch.chmod(0o700)
        self.draft = self.root / "pass"
        package = workspace / "hyper-parallel" / "hyper_parallel"
        if package.resolve(strict=True) != package:
            raise ValueError("Unexpected development package")
        self.package = package
        if not (self.root / "initialized").exists():
            self.draft.mkdir(exist_ok=True)
            _trusted(self.draft)
            _publish(workspace / "pass.py", self.draft / "pass.py")
            # Only these two development trees are writable. Do not expose .git or the workspace root.
            for tree in (package, self.draft):
                for base, _, files in os.walk(tree):
                    for item in [Path(base), *(Path(base) / f for f in files)]:
                        info = item.lstat()
                        if stat.S_ISDIR(info.st_mode):
                            mode = 0o750
                        elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                            mode = 0o750 if info.st_mode & 0o111 else 0o640
                        else:
                            raise ValueError("Unexpected development file")
                        os.chown(item, self.uids["optimizer"], self.gid)
                        item.chmod(mode)
            (self.root / "initialized").touch()
        public = self.root / "public/rsi"
        for name in ("graph_rsi", "examples"):
            if (public / name).exists():
                shutil.rmtree(public / name)
        shutil.copytree(REPO / "graph_rsi", public / "graph_rsi", ignore=shutil.ignore_patterns("__pycache__"))
        _readable(public / "graph_rsi")

    def paths(self, data):
        """Translate published paths without modifying the underlying receipts."""
        if isinstance(data, dict):
            return {key: self.paths(value) for key, value in data.items()}
        if isinstance(data, list):
            return [self.paths(value) for value in data]
        if isinstance(data, str) and data.startswith("/"):
            for src, dest in ((self.job, "/prof"), (self.out, "/records"), (REPO, "/rsi"),
                              (self.workspace / "hyper-parallel", "/hp"),
                              (self.workspace / "references", "/references")):
                if data.startswith(str(src) + "/"):
                    return dest + data[len(str(src)):]
        return data

    def refresh(self):
        public = self.root / "public"
        # Files saved by editors via a private temporary file may still be mode 0600.
        # Publish only the development trees, never the optimizer's scratch files.
        for tree in (self.package, self.draft):
            for folder, _, files in os.walk(tree):
                for path in [Path(folder), *(Path(folder) / f for f in files)]:
                    meta = path.lstat()
                    if meta.st_uid != self.uids["optimizer"] or meta.st_gid != self.gid:
                        continue
                    if stat.S_ISDIR(meta.st_mode):
                        mask = 0o050
                    elif stat.S_ISREG(meta.st_mode) and meta.st_nlink == 1:
                        mask = 0o040
                    else:
                        continue
                    if meta.st_mode & mask != mask:
                        path.chmod(stat.S_IMODE(meta.st_mode) | mask)
        for pat in ("rounds.json", "round-*.py", "t[0-9]*.json", "t[0-9]*.py"):
            for path in self.out.glob(pat):
                _publish(path, public / "records" / path.name)
        for path in self.memory.rglob("*.json"):
            _publish(path, public / "memory" / path.name)
        for folder in ("profile", "profiles", "candidate-profiles"):
            base = self.job / folder
            if not base.is_dir():
                continue
            if base.resolve() != base:
                raise ValueError("Untrusted profile root")
            if base not in self.known:
                subprocess.run(["setfacl", "-m", f"g:{GROUP}:r-x", str(base)], check=True)
                self.known.add(base)
            for folder_path in ([base] if folder == "profile" else base.iterdir()):
                if folder_path.is_symlink() or not folder_path.is_dir():
                    continue
                key = (folder_path, folder_path.stat().st_mtime_ns)
                if key not in self.known:
                    if not any(folder_path.rglob("rank-0-graph.json")) and not any(folder_path.rglob("kernel_details.csv")):
                        continue
                    _readable(folder_path, profile=True)
                    self.known.add(key)
        _publish(self.workspace / "results.json", public / "results.json")
        refs = self.workspace / "references"
        if refs.is_dir() and refs.resolve() == refs:
            _readable(refs)

    def mounts(self, role):
        public = self.root / "public"
        edit = role == "optimizer"
        pairs = [(self.root / role, "/scratch", True), (self.package, "/hp/hyper_parallel", edit),
                 (self.draft, "/pass", edit)]
        for name in ("records", "memory", "rsi"):
            pairs.append((public / name, "/" + name, False))
        for name in ("profile", "profiles", "candidate-profiles"):
            if (self.job / name).is_dir():
                pairs.append((self.job / name, "/prof/" + name, False))
        if edit:
            if (public / "results.json").is_file():
                pairs.append((public / "results.json", "/results.json", False))
            if (self.workspace / "references").is_dir():
                pairs.append((self.workspace / "references", "/references", False))
        return [(str(path), target, write) for path, target, write in pairs]

    def execute(self, role, command, timeout=120):
        if role not in USERS or not isinstance(command, str) or not command or "\0" in command or len(command.encode()) > 120000:
            raise ValueError("Invalid role or shell command")
        spec = dict(uid=self.uids[role], gid=self.gid, jail=str(self.root / "jail"),
                    mounts=self.mounts(role), command=command)
        argv = ["/usr/bin/unshare", "--mount", "--propagation", "private", "--ipc", "--net",
                "--pid", "--fork", "--kill-child", sys.executable, "-IB", str(Path(__file__).with_name("linux_shell.py"))]
        env = dict(PATH="/usr/bin:/bin", LANG="C.UTF-8", LD_LIBRARY_PATH=str(Path(sys.executable).resolve().parents[1] / "lib"))
        with self.lock, tempfile.TemporaryFile(dir=self.root) as output:
            start = time.monotonic()
            try:
                result = subprocess.run(argv, input=json.dumps(spec).encode(), cwd="/", env=env,
                                        stdout=output, stderr=subprocess.STDOUT, timeout=timeout)
                code = result.returncode
            except subprocess.TimeoutExpired:
                code = 124
            output.seek(0)
            data = output.read(64001)
            return dict(exit_code=code, output=data[:64000].decode(errors="replace"), truncated=len(data)>64000,
                        seconds=round(time.monotonic() - start, 3))


if __name__ == "__main__" and sys.argv[1:] == ["provision"]:
    provision()
