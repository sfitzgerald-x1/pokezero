"""Prune only committed full checkpoints in the owning output directory."""
import hashlib
import os
from pathlib import Path
import re
import stat


def retained_full_checkpoints(checkpoints, milestones, *, retain_last_committed=2):
    if type(retain_last_committed) is not int or retain_last_committed < 2:
        raise ValueError('retain_last_committed must be at least 2')
    # A journal may contain multiple updates per round. Keep its final checkpoint.
    final = {row['iteration']: row['path'] for row in checkpoints}
    protected = set(milestones) | {-1} | set(sorted(final)[-retain_last_committed:])
    return {path for iteration, path in final.items() if iteration in protected}


def _open_artifacts(root):
    # Anchor every lookup to its opened parent, including the run root itself.
    path = Path(root).absolute() / 'artifacts'
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(path.anchor, flags)
    try:
        for part in path.parts[1:]:
            if part == '..':
                raise ValueError('checkpoint retention refuses parent traversal')
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        return fd
    except BaseException:
        os.close(fd)
        raise


def retain_full_checkpoints(root, checkpoints, milestones, *, retain_last_committed=2):
    """Called with committed receipts only. Missing files are normal on repeated recovery."""
    if not checkpoints:
        return
    keep = retained_full_checkpoints(checkpoints, milestones, retain_last_committed=retain_last_committed)
    try:
        directory = _open_artifacts(root)
    except OSError as error:
        raise ValueError('checkpoint retention requires an owned artifact directory') from error
    try:
        for row in checkpoints:
            iteration, relative = row['iteration'], row['path']
            if iteration == -1:
                continue
            if (type(iteration) is not int or iteration < 0 or type(relative) is not str
                    or not re.fullmatch(rf'artifacts/train-{iteration}(?:-[0-9a-f]{{32}})?\.pt', relative)):
                raise ValueError('checkpoint retention refuses an unowned path')
            name = Path(relative).name
            try:
                info = os.stat(name, dir_fd=directory, follow_symlinks=False)
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError('checkpoint retention requires an owned regular file')
            if relative in keep:
                continue
            digest = hashlib.sha256()
            with os.fdopen(os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory), 'rb') as stream:
                if not os.path.samestat(info, os.fstat(stream.fileno())):
                    raise ValueError('checkpoint changed before verification')
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(block)
                if digest.hexdigest() != row.get('sha256') or not os.path.samestat(
                        info, os.stat(name, dir_fd=directory, follow_symlinks=False)):
                    raise ValueError('checkpoint differs from committed receipt')
                os.unlink(name, dir_fd=directory)
    finally:
        os.close(directory)


def prune_snapshots(root, snapshots, milestones, branch_round, *, recovery, retain_last_committed=2):
    """The branch owns only its suffix. The initializer never enters the candidate set."""
    candidates = snapshots[1:] if recovery else snapshots[-(retain_last_committed + 1):]
    retain_full_checkpoints(root, [
        dict(iteration=item.iteration, path=item.checkpoint, sha256=item.checkpoint_sha256)
        for item in candidates if item.iteration >= max(0, branch_round)
    ], milestones, retain_last_committed=retain_last_committed)
