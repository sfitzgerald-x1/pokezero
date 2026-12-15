"""The manager's files: its state directory and read-only markers on the shared volume.

    inbox/              run specs waiting to be accepted (written by the submit path)
    control/PAUSE       no new creates for any run
    control/<run>/STOP  stop and delete this run; control/<run>/PAUSE pauses it
    specs/<digest>.json each accepted spec, named by the sha256 of its bytes (removed when the run closes)
    refused/            refusal records, newest 200 kept
    status.json, log.jsonl  diagnostics, never read back

Decisions only read files. Only the leader writes, and only while its Lease write
is assured (``may_write``).
"""
from __future__ import annotations

import bisect
import hashlib
import json
import os
import stat

from .spec import MAX_SPEC_BYTES, Policy, Refused, load_json_bytes, parse_spec, scrub, under
from .state import iso, read_limited, write_atomic

INBOX_PER_PASS = 8
INBOX_SCAN_LIMIT = 4096
REFUSED_KEEP = 200
LOG_BYTES = 1024 * 1024
LOG_FILES = 3


class Volume:
    def __init__(self, root, data, policy: Policy, clock, echo, may_write):
        self.root, self.data, self.policy, self.clock = root, data, policy, clock
        self.echo, self.may_write = echo, may_write
        self.specs: dict = {}      # digest -> RunSpec, verified against the digest
        self.cursor = ''

    def say(self, text) -> str:
        return scrub(text, self.policy.deny_words)

    def log(self, event: str, **fields) -> None:
        entry = json.dumps({'time': iso(self.clock.wall()), 'event': event, **fields}, sort_keys=True, default=str)
        self.echo(entry)
        if not self.may_write():
            return
        path = self.root / 'log.jsonl'
        try:
            if path.exists() and path.stat().st_size > LOG_BYTES:
                for index in range(LOG_FILES - 1, 0, -1):
                    newer = path if index == 1 else self.root / f'log.jsonl.{index - 1}'
                    if newer.exists():
                        os.replace(newer, self.root / f'log.jsonl.{index}')
            with open(path, 'a') as handle:
                handle.write(entry + '\n')
        except OSError:
            pass

    # ----- reads: True, False, or None when it cannot be known -----
    @staticmethod
    def present(path) -> bool | None:
        try:
            os.stat(path)
            return True
        except FileNotFoundError:
            return False
        except OSError:
            return None

    def marker(self, relative) -> bool | None:
        """A spec-relative marker, resolved and confined to the shared volume outside the state directory."""
        if not relative:
            return False
        root = os.path.realpath(self.data)
        resolved = os.path.realpath(os.path.join(root, relative))
        state = os.path.realpath(os.path.join(root, self.policy.state_subpath))
        if not under(resolved, root) or resolved == root or under(resolved, state):
            return None
        return self.present(resolved)

    def stop(self, run_id: str) -> bool | None:
        return self.present(self.root / 'control' / run_id / 'STOP')

    def controls(self, run_id: str, spec) -> dict:
        control = self.root / 'control'
        pause = [self.present(control / 'PAUSE'), self.present(control / run_id / 'PAUSE'), self.marker(spec.pause_marker)]
        return {'stop': self.stop(run_id), 'done': self.marker(spec.done_marker),
                'pause': True if True in pause else (None if None in pause else False)}

    def load_spec(self, digest: str):
        """(spec, None), or (None, 'hold: ...') when it cannot be read, or (None, 'invalid: ...')."""
        if digest in self.specs:
            return self.specs[digest], None
        try:
            data = read_limited(self.root / 'specs' / f'{digest}.json', MAX_SPEC_BYTES)
        except FileNotFoundError:
            return None, 'hold: spec file missing'
        except (OSError, ValueError):
            return None, 'hold: spec file unreadable'
        if hashlib.sha256(data).hexdigest() != digest:
            return None, 'hold: spec file does not match its digest'
        try:
            spec, _ = parse_spec(load_json_bytes(data), self.policy, check_caps=False)
        except Refused:
            spec = None
        if spec is None:
            return None, 'invalid: spec no longer valid under this instance'
        self.specs[digest] = spec
        return spec, None

    def keep_specs(self, digests) -> None:
        self.specs = {d: s for d, s in self.specs.items() if d in digests}

    # ----- the inbox -----
    def inbox_batch(self) -> list:
        """At most INBOX_PER_PASS entry names, rotating from where the last pass stopped."""
        names = []
        try:
            with os.scandir(self.root / 'inbox') as entries:
                for entry in entries:
                    names.append(entry.name)
                    if len(names) >= INBOX_SCAN_LIMIT:
                        break
        except OSError:
            return []
        names.sort()
        start = bisect.bisect_right(names, self.cursor)
        batch = (names[start:] + names[:start])[:INBOX_PER_PASS]
        if batch:
            self.cursor = batch[-1]
        return batch

    def read_entry(self, name: str):
        """(raw spec, None) or (None, refusal reasons). Raises OSError when the entry cannot be read."""
        path = self.root / 'inbox' / name
        if not stat.S_ISREG(os.lstat(path).st_mode):
            return None, ['not a regular file']
        try:
            return load_json_bytes(read_limited(path, MAX_SPEC_BYTES)), None
        except ValueError as error:
            return None, [str(error)]
        except Refused as refusal:
            return None, refusal.reasons

    # ----- writes, by the leader after its Lease write -----
    def store_spec(self, digest: str, data: bytes) -> None:
        path = self.root / 'specs' / f'{digest}.json'
        try:
            if hashlib.sha256(read_limited(path, MAX_SPEC_BYTES)).hexdigest() == digest:
                return
        except (OSError, ValueError):
            pass
        write_atomic(path, data)

    def drop_spec(self, digest: str) -> None:
        try:
            os.unlink(self.root / 'specs' / f'{digest}.json')
        except FileNotFoundError:
            pass

    def remove_entry(self, name: str) -> None:
        os.unlink(self.root / 'inbox' / name)

    def refuse(self, name: str, reasons: list) -> None:
        """Move the entry out of the inbox and keep a record of why; the newest REFUSED_KEEP are kept."""
        folder = self.root / 'refused'
        folder.mkdir(exist_ok=True)
        stem = iso(self.clock.wall())[:19].replace(':', '').replace('-', '') + '-' + os.urandom(3).hex()
        os.rename(self.root / 'inbox' / name, folder / f'{stem}.entry')
        reasons = [self.say(r) for r in reasons[:20]]
        write_atomic(folder / f'{stem}.json', json.dumps({'entry': self.say(name), 'reasons': reasons}, indent=1).encode())
        self.log('REFUSED', entry=self.say(name), reasons=reasons[:5])
        records = sorted(p.name for p in folder.iterdir() if p.name.endswith('.json'))
        for old in records[:-REFUSED_KEEP]:
            for suffix in ('.json', '.entry'):
                target = folder / (old[:-5] + suffix)
                try:
                    if target.is_dir() and not target.is_symlink():
                        os.rmdir(target)
                    else:
                        os.unlink(target)
                except OSError:
                    pass

    def write_status(self, body: dict) -> None:
        if not self.may_write():
            return
        try:
            write_atomic(self.root / 'status.json', (json.dumps(body, indent=1, sort_keys=True) + '\n').encode())
        except OSError:
            pass
