"""CPU byte verification and a small, fail-closed prepared-store handoff.

The receipt covers an immutable, read-only inventory. Accelerator consumers
check its externally pinned digest and file identities, without rehashing the
bulk arrays. This assumes trusted, non-adversarial writers, a single monotonic
filesystem metadata clock without backward steps, and the same canonical mount
path on both hosts. It is not protection against privileged writers or a
filesystem that assigns ctime from unsynchronized client clocks.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import time

from .v5_reply_data import file_digest
from .v5_reply_views import SCHEMA

VERIFICATION_SCHEMA = 'v5-reply-store-verification-v1'


def _stat(path):
    value = path.lstat()
    if not stat.S_ISREG(value.st_mode) or path.resolve() != path:
        raise ValueError('prepared store file must be regular and not symlinked')
    # Do not bind the consumer to a host-local mount device number.
    return dict(bytes=value.st_size, inode=value.st_ino,
                mtime_ns=value.st_mtime_ns, ctime_ns=value.st_ctime_ns,
                mode=stat.S_IMODE(value.st_mode))


def _readonly(path):
    before = _stat(path)
    if before['mode'] & 0o222:
        path.chmod(before['mode'] & ~0o222)
    return _stat(path)


def _advance_stat_clock(directory, after_ns, *, timeout=3.):
    """Cross the filesystem's ctime tick before hashing the sealed inventory.

    A write/chmod/restore in the same coarse timestamp tick can otherwise keep
    every stat field unchanged. The probe uses the store's filesystem clock,
    not the consumer host's wall clock. Trusted, monotonic filesystem metadata
    is still required; this is not protection against privileged writers.
    """
    deadline = time.monotonic() + timeout
    with tempfile.NamedTemporaryFile(prefix='.verification-clock-', dir=directory) as probe:
        while True:
            os.utime(probe.name, None)
            clock_ns = Path(probe.name).stat().st_ctime_ns
            if clock_ns > after_ns:
                return clock_ns
            if time.monotonic() >= deadline:
                raise ValueError('prepared store filesystem clock did not advance')
            time.sleep(.01)


def _inventory(record):
    result = {}
    if record.get('schema') != SCHEMA or not record.get('splits'):
        raise ValueError('versioned nonempty prepared store required')
    if set(record.get('blobs', {})) - set(record['splits']):
        raise ValueError('calculator blobs without a store split')
    for split, columns in record['splits'].items():
        if split not in ('train', 'validation', 'holdout') or not columns:
            raise ValueError('invalid prepared store split')
        for prefix, values in ((split, columns), (split + '/blobs', record.get('blobs', {}).get(split, {}))):
            for key, layout in values.items():
                if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.]*', key):
                    raise ValueError('invalid prepared store column')
                if not re.fullmatch(r'[0-9a-f]{64}', layout.get('sha256', '')):
                    raise ValueError('prepared store column digest required')
                result[f'{prefix}/{key}.npy'] = layout
    return result


def verify(directory, *, manifest_sha256, output):
    """Seal read-only, cross the metadata tick, hash every file, publish once."""
    started = time.monotonic()
    directory = Path(directory).resolve(strict=True)
    output = Path(output)
    if output.exists():
        raise ValueError('verification output already exists')
    declaration = directory / 'store.json'
    declaration_stat = _readonly(declaration)
    declaration_bytes = declaration.read_bytes()
    record = json.loads(declaration_bytes)
    if record.get('manifest_sha256') != manifest_sha256:
        raise ValueError('prepared store manifest differs')
    inventory = _inventory(record)
    files = {}
    for relative, layout in inventory.items():
        path = directory / relative
        before = _readonly(path)
        if before['bytes'] != layout['bytes'] or before['mtime_ns'] != layout['mtime_ns']:
            raise ValueError('prepared store layout changed before verification')
        files[relative] = dict(before, sha256=layout['sha256'])
    # Cross the seal tick BEFORE reading any bulk bytes. This also makes a
    # same-tick change after an early hash visible at the final stat check.
    clock_ns = _advance_stat_clock(directory, max(
        declaration_stat['ctime_ns'], *(info['ctime_ns'] for info in files.values())))
    for relative, info in files.items():
        before = {k: v for k, v in info.items() if k != 'sha256'}
        path = directory / relative
        if file_digest(path) != info['sha256'] or _stat(path) != before:
            raise ValueError('prepared store bytes changed during verification')
    if _stat(declaration) != declaration_stat or declaration.read_bytes() != declaration_bytes:
        raise ValueError('prepared store declaration changed during verification')
    # A change in an early column while a later one was hashed also refuses.
    if any(_stat(directory / relative) != {k: v for k, v in info.items() if k != 'sha256'}
           for relative, info in files.items()):
        raise ValueError('prepared store inventory changed during verification')
    receipt = dict(schema=VERIFICATION_SCHEMA, directory=str(directory),
                   manifest_sha256=manifest_sha256, store_sha256=hashlib.sha256(declaration_bytes).hexdigest(),
                   declaration=declaration_stat, files=files, full_byte_verification=True,
                   seal_clock_ns=clock_ns,
                   seconds=time.monotonic()-started)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + '.tmp')
    with temporary.open('x') as stream:
        json.dump(receipt, stream, sort_keys=True, indent=2)
        stream.flush(); os.fsync(stream.fileno())
    # Hard-link publication refuses an output created concurrently.
    os.link(temporary, output)
    temporary.unlink()
    return receipt


def check(directory, *, manifest_sha256, verification, expected_sha256):
    """Check small pinned declarations and stat identities, never bulk hashes."""
    directory = Path(directory).resolve(strict=True)
    raw = Path(verification).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError('prepared store verification digest differs')
    receipt = json.loads(raw)
    if (receipt.get('schema') != VERIFICATION_SCHEMA or receipt.get('full_byte_verification') is not True
            or receipt.get('directory') != str(directory) or receipt.get('manifest_sha256') != manifest_sha256):
        raise ValueError('prepared store verification binding differs')
    if receipt.get('seal_clock_ns', -1) <= max(
            receipt['declaration']['ctime_ns'], *(info['ctime_ns'] for info in receipt['files'].values())):
        raise ValueError('prepared store verification timestamp barrier absent')
    declaration = directory / 'store.json'
    raw = declaration.read_bytes()
    if hashlib.sha256(raw).hexdigest() != receipt['store_sha256'] or _stat(declaration) != receipt['declaration']:
        raise ValueError('prepared store declaration changed after verification')
    record = json.loads(raw)
    if record.get('manifest_sha256') != manifest_sha256:
        raise ValueError('prepared store manifest differs')
    inventory = _inventory(record)
    if set(inventory) != set(receipt['files']):
        raise ValueError('prepared store verification inventory differs')
    for relative, layout in inventory.items():
        info = receipt['files'][relative]
        expected = {k: v for k, v in info.items() if k != 'sha256'}
        if (info['sha256'] != layout['sha256'] or info['bytes'] != layout['bytes']
                or info['mtime_ns'] != layout['mtime_ns'] or info['mode'] & 0o222
                or _stat(directory / relative) != expected):
            raise ValueError('prepared store file changed after verification')
    if receipt['declaration']['mode'] & 0o222:
        raise ValueError('prepared store declaration is writable')
    return receipt['store_sha256']


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory'); parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    verify(args.directory, manifest_sha256=args.manifest_sha256, output=args.out)


if __name__ == '__main__':
    main()
