"""Map user-facing run roots to controller records. Flat archives stay in place."""
from pathlib import Path
from tempfile import NamedTemporaryFile

PRIVATE = ".controller"


def ledger(path):
    """Accept either a run or a ledger. Never fall back to a second set of locks."""
    path = Path(path)
    private = path / PRIVATE
    if path.name == PRIVATE:
        if path.is_symlink() or private.exists():
            raise ValueError("Invalid nested controller directory")
        return path
    if private.is_symlink() or (private.exists() and not private.is_dir()):
        raise ValueError("Invalid controller directory")
    if not private.is_dir():
        return path
    if any((path / name).exists() for name in ("mission.json", "campaign.json")):
        raise ValueError("Ambiguous experiment layout")
    return private


def root(out):
    return out.parent if out.name == PRIVATE else out


def workspace(out):
    run = root(out)
    return run.parent / "workspaces" / run.name


def create(run, workspace_path=None):
    if run.name == PRIVATE:
        raise ValueError("Reserved experiment name")
    run.mkdir(parents=True)
    out = run / PRIVATE
    out.mkdir(mode=0o700)
    if workspace_path:
        # Display hint only. Never add machine-local paths to the measurement context.
        (out / "workspace").write_text(str(workspace_path.absolute()), encoding="utf8")
    return out


def siblings(out, name):
    """Discover old and new experiments under the same parent, without following aliases."""
    for run in root(out).parent.iterdir():
        if run.is_symlink() or not run.is_dir():
            continue
        try:
            path = ledger(run) / name
            if path.is_file() and not path.is_symlink():
                yield path
        except (OSError, ValueError):
            continue


def publish_bytes(path, data):
    """Atomically publish changed files without following existing destination links."""
    if not path.is_symlink() and path.is_file() and path.read_bytes() == data:
        return
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            stream.write(data)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
