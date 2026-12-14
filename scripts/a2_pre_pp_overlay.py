#!/usr/bin/env python3
"""The genuine pre-fix PP reader overlay for the December observation parity historical PP control (stdlib and git only).

One commit, FIX below, brought the December caller-Pressure charge into the three public readers: the device public
hooks, the wire move ledger and the Python belief ledger. In the same commit it changed the engine
(transition.py, engine_sleep_talk_callbacks.py). This script rebuilds the three readers as they were BEFORE that commit,
on any frozen head that contains it. It reverses ONLY FIX's reader hunks and keeps every engine hunk and every later
change, so engine and simulator state are unchanged while all three readers omit the charge.

One shim, disclosed: the device hook's move() keeps accepting the caller_move keyword, ignored, because the kept engine
hunk in transition.py passes it. That signature line is the one FIX reader hunk that is not reversed.

  build  --head SHA --worktree DIR   write the three overlaid reader files into DIR (a clean checkout of SHA)
  verify --head SHA --overlay SHA2 [--out overlay.json]
                                     prove that SHA2 is exactly the overlay of SHA, and record the identities

verify refuses (exit 2) unless all of these hold:
  1. FIX is an ancestor of --head, and --overlay's only parent is --head.
  2. --overlay differs from --head only in the three reader files.
  3. Rebuilding from --head gives --overlay's three files byte for byte.
  4. Every reversed hunk's text in the overlay is byte-identical to FIX^'s text, with at most 3 lines of FIX's own
     context around it. The shim hunk is the one exception, and it is listed.
  5. Commutation, per reader: FIX^'s file plus the diff FIX..head (every later change) equals the overlay file, with the
     shim applied. So the overlay is exactly the pre-fix reader carried forward through every later commit.
  6. Every later commit's added blocks in the readers (for example the switch-in rework) are present in the overlay as
     often as in head, and no overlay change touches one.
  7. The engine files FIX changed are byte-identical between head and overlay.
build refuses, writing nothing, when a FIX hunk cannot be located uniquely in head because a later commit rewrote it. It
then names the commits that touched that reader since FIX. Each such commit can be named with --also. Only its hunks that
rewrite FIX's own lines are then reversed, latest first, before FIX's hunks. A rewriting hunk is one that removes a line
FIX added, or one that sits inside a FIX-added block. Each such hunk is listed in the record. Every other hunk of that
commit is kept, so the plumbing it added stays, and is disclosed. With --also, check 5 does not apply, because the overlay
deliberately differs from FIX^ + (FIX..head). Checks 1-4, 6 and 7 still hold, and the reversed rewriting hunks are listed
per commit.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

FIX = 'd3ffbec6aa7724fd9ff1290ff38327bcd16c8233'
READERS = ('gpu_engine/engine_device_public_hooks.py', 'gpu_engine/public_moves.py', 'src/pokezero/belief.py')
ENGINE = ('gpu_engine/transition.py', 'gpu_engine/engine_sleep_talk_callbacks.py')
SHIM_FILE = 'gpu_engine/engine_device_public_hooks.py'
SHIM_LINE = (b'def move(c,state,side,move,use,*,pp_use=False,original=True,count_turn=True,preparation=False,'
             b'from_tag=False,caller_move=None):\n')
SHIM_REASON = ('move() keeps accepting caller_move, ignored: the kept engine hunk in transition.py passes it. Its '
               'pre-fix signature lacks the keyword; every other line of the pre-fix move() is restored.')
ARCHIVE_PATHS = ('src', 'gpu_engine', 'schemas', 'tests')
MAX_CONTEXT = 3
SCHEMA = 'pokezero.a2.pre_pp_overlay.v1'


class Refused(Exception):
    pass


def git(repo, *args, data=None):
    p = subprocess.run(['git', '-C', str(repo), *args], input=data, capture_output=True, timeout=300)
    if p.returncode:raise Refused(f"git {' '.join(args)}: {p.stderr.decode(errors='replace').strip()}")
    return p.stdout


def full(repo, ref):return git(repo, 'rev-parse', '--verify', ref + '^{commit}').decode().strip()


def blob(repo, ref, path):return git(repo, 'cat-file', 'blob', f'{ref}:{path}')


def sha256(data):return hashlib.sha256(data).hexdigest()


def hunks(repo, a, b, path):
    """Zero-context hunks of a..b in path: (old_start, old_lines, new_start, new_lines), 1-based starts, line lists."""
    text = git(repo, 'diff', '--no-color', '--no-ext-diff', '-U0', a, b, '--', path)
    a_lines, b_lines = blob(repo, a, path).splitlines(True), blob(repo, b, path).splitlines(True)
    out = []
    for m in re.finditer(rb'^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@', text, re.M):
        os_, ol = int(m[1]), int(m[2]) if m[2] is not None else 1
        ns, nl = int(m[3]), int(m[4]) if m[4] is not None else 1
        old = a_lines[os_ - 1:os_ - 1 + ol] if ol else []
        new = b_lines[ns - 1:ns - 1 + nl] if nl else []
        out.append(dict(old_start=os_, old=old, new_start=ns, new=new,
                        # an insertion (ol == 0) sits after line os_; a deletion (nl == 0) after line ns
                        new_at=ns - 1 if nl else ns))
    return out


def find_all(hay, needle):
    """Line-aligned byte offsets of needle in hay."""
    out, i = [], hay.find(needle)
    while i >= 0:
        if i == 0 or hay[i - 1:i] == b'\n':out.append(i)
        i = hay.find(needle, i + 1)
    return out


def locate(fix_lines, head, h):
    """(start, end, k) of h's FIX-side block in head, located with k lines of FIX context on each side, uniquely."""
    at, new = h['new_at'], h['new']
    for k in range(MAX_CONTEXT, -1, -1):
        before = b''.join(fix_lines[max(0, at - k):at]);after = b''.join(fix_lines[at + len(new):at + len(new) + k])
        if not new and not before and not after:break
        hits = find_all(head, before + b''.join(new) + after)
        if len(hits) == 1:
            start = hits[0] + len(before)
            return start, start + len(b''.join(new)), k
    return None


def later_commits(repo, head, path):
    return git(repo, 'log', '--format=%H %s', f'{FIX}..{head}', '--', path).decode().strip().splitlines()


def rewrites(repo, sha, path):
    """Indices of sha's hunks in path that rewrite FIX's own lines: a hunk that removes a line FIX added there, or one
    that sits inside a FIX-added block (its neighbouring lines in sha^ are both FIX-added lines)."""
    fix_added = {l for h in hunks(repo, FIX + '^', FIX, path) for l in h['new'] if l.strip()}
    parent = blob(repo, sha + '^', path).splitlines(True)
    line = lambda n: parent[n - 1] if 1 <= n <= len(parent) else b''
    out = []
    for i, h in enumerate(hunks(repo, sha + '^', sha, path)):
        n = len(h['old'])
        before, after = (line(h['old_start']), line(h['old_start'] + 1)) if not n else \
            (line(h['old_start'] - 1), line(h['old_start'] + n))
        if any(l in fix_added for l in h['old']) or (before in fix_added and after in fix_added):out.append(i)
    return out


def build_files(repo, head, also=()):
    """{path: bytes} of the three overlaid readers, and the per-hunk record.

    also: later commits (in FIX..head) that rewrote some of FIX's own reader lines. Only those rewriting hunks of each
    are reversed (latest commit first), then all of FIX's reader hunks; every other hunk of every commit is kept."""
    head = full(repo, head)
    try:git(repo, 'merge-base', '--is-ancestor', FIX, head)
    except Refused:raise Refused(f'{FIX[:9]} is not an ancestor of {head[:9]}')
    also = [full(repo, a) for a in also]
    for a in also:
        if a == FIX or git(repo, 'rev-list', f'{FIX}..{head}').decode().split().count(a) != 1:
            raise Refused(f'{a[:9]} is not a commit in {FIX[:9]}..{head[:9]}')
    order = [c for c in git(repo, 'rev-list', '--topo-order', f'{FIX}..{head}').decode().split() if c in also]
    files, record = {}, []
    for path in READERS:
        cur = blob(repo, head, path)
        for commit in order + [FIX]:
            commit_lines = blob(repo, commit, path).splitlines(True)
            chosen = range(len(hunks(repo, commit + '^', commit, path))) if commit == FIX else rewrites(repo, commit, path)
            all_hunks = hunks(repo, commit + '^', commit, path)
            spans = []
            for i in chosen:
                h = all_hunks[i]
                shim = commit == FIX and path == SHIM_FILE and h['new'] == [SHIM_LINE]
                where = locate(commit_lines, cur, h)
                if where is None:
                    raise Refused(f'{path}: hunk {i} of {commit[:9]} (its line {h["new_start"]}) is not uniquely present; '
                                  f'touched since {FIX[:9]} by: ' + '; '.join(later_commits(repo, head, path)))
                spans.append((where, h, shim, i))
            spans.sort(key=lambda s: s[0][0])
            for a, b in zip(spans, spans[1:]):
                if b[0][0] < a[0][1]:raise Refused(f'{path}: overlapping hunks of {commit[:9]}')
            out = cur
            for (start, end, k), h, shim, i in sorted(spans, key=lambda s: -s[0][0]):
                if not shim:out = out[:start] + b''.join(h['old']) + out[end:]
                record.append(dict(file=path, commit=commit, hunk=i, line=cur[:start].count(b'\n') + 1, context_lines=k,
                                   reversed=not shim, removed_sha256=sha256(b''.join(h['new'])),
                                   restored_sha256=sha256(b''.join(h['old'])), removed_lines=len(h['new']),
                                   restored_lines=len(h['old']) if not shim else 0))
            cur = out
        files[path] = cur
    return head, files, record


def apply_later(repo, head, path):
    """FIX^'s file plus the diff FIX..head for path, by git apply on a scratch copy (exact context, no fuzz)."""
    patch = git(repo, 'diff', '--no-color', '--no-ext-diff', '--full-index', FIX, head, '--', path)
    with tempfile.TemporaryDirectory() as d:
        target = Path(d) / path;target.parent.mkdir(parents=True)
        target.write_bytes(blob(repo, FIX + '^', path))
        if patch:
            p = subprocess.run(['git', 'apply', '--unsafe-paths', '-C3', '-'], cwd=d, input=patch, capture_output=True)
            if p.returncode:raise Refused(f'{path}: FIX..head does not apply to FIX^: {p.stderr.decode().strip()}')
        return target.read_bytes()


def changed_spans(a, b):
    """Byte spans of a that differ from b, at line granularity (difflib, stdlib)."""
    import difflib
    al, bl = a.splitlines(True), b.splitlines(True)
    offs = [0]
    for line in al:offs.append(offs[-1] + len(line))
    return [(offs[i1], offs[i2]) for tag, i1, i2, _, _ in difflib.SequenceMatcher(None, al, bl, autojunk=False).get_opcodes()
            if tag != 'equal']


def verify(repo, head, overlay, also=()):
    head, overlay = full(repo, head), full(repo, overlay)
    parents = git(repo, 'rev-list', '--parents', '-n1', overlay).decode().split()[1:]
    if parents != [head]:raise Refused(f'overlay parents {parents}, not [{head}]')
    changed = git(repo, 'diff', '--name-only', head, overlay).decode().split()
    if sorted(changed) != sorted(READERS):raise Refused(f'overlay changes {changed}, not exactly {list(READERS)}')
    _, files, record = build_files(repo, head, also)
    also = [full(repo, a) for a in also]
    checks = {}
    for path in READERS:
        got = blob(repo, overlay, path)
        if got != files[path]:raise Refused(f'{path}: overlay differs from the rebuild')
        commutes = None
        if not also:   # with later rewrites reversed too, FIX^ + (FIX..head) is not the overlay by design
            expect = apply_later(repo, head, path)
            if path == SHIM_FILE:
                old = SHIM_LINE.replace(b',caller_move=None', b'')
                if expect.count(old) != 1:raise Refused('shim: pre-fix move() signature not found exactly once')
                expect = expect.replace(old, SHIM_LINE)
            if expect != got:raise Refused(f'{path}: FIX^ + (FIX..head) differs from the overlay')
            commutes = True
        cur = blob(repo, head, path);spans = changed_spans(cur, got)
        later = []
        for line in later_commits(repo, head, path):
            sha = line.split()[0];blocks = 0
            skip = set(rewrites(repo, sha, path)) if sha in also else set()
            for i, h in enumerate(hunks(repo, sha + '^', sha, path)):
                if i in skip:continue
                block = b''.join(h['new'])
                if not block:continue
                hits = find_all(cur, block)
                if len(hits) != len(find_all(got, block)):raise Refused(f'{path}: a {sha[:9]} block changed count')
                for at in hits:
                    if any(s < at + len(block) and at < e for s, e in spans):
                        raise Refused(f'{path}: an overlay change touches a {sha[:9]} block')
                blocks += 1
            later.append(dict(commit=sha, subject=line.split(' ', 1)[1], blocks_checked=blocks,
                              rewrite_hunks_reversed=sorted(skip)))
        checks[path] = dict(head_sha256=sha256(cur), overlay_sha256=sha256(got),
                            pre_fix_sha256=sha256(blob(repo, FIX + '^', path)), fix_sha256=sha256(blob(repo, FIX, path)),
                            commutes=commutes, later_commits_untouched=later)
    for path in ENGINE:
        if blob(repo, head, path) != blob(repo, overlay, path):raise Refused(f'{path}: engine file changed')
    patch = git(repo, 'diff', '--no-color', '--no-ext-diff', '--full-index', head, overlay)
    archive = lambda ref: sha256(git(repo, 'archive', '--format=tar', ref, '--', *ARCHIVE_PATHS))
    return dict(schema=SCHEMA, fix_commit=FIX, also_reversed=also, head=head, overlay=overlay,
                head_tree=git(repo, 'rev-parse', head + '^{tree}').decode().strip(),
                overlay_tree=git(repo, 'rev-parse', overlay + '^{tree}').decode().strip(),
                head_archive_sha256=archive(head), overlay_archive_sha256=archive(overlay),
                patch_sha256=sha256(patch), patch_bytes=len(patch), readers=list(READERS),
                engine_files_unchanged=list(ENGINE), hunks=record,
                shim=dict(file=SHIM_FILE, kept_line=SHIM_LINE.decode(), reason=SHIM_REASON), files=checks,
                also_disclosure=[dict(commit=a, reversed_hunks={p: v['rewrite_hunks_reversed'] for p, f in checks.items()
                                                                for v in f['later_commits_untouched'] if v['commit'] == a},
                                      kept='every other hunk of this commit is kept, including the simulator-revision '
                                           'plumbing it added (registry, parameters, dispatch), verified untouched')
                                 for a in also])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build');b.add_argument('--head', required=True);b.add_argument('--worktree', required=True)
    v = sub.add_parser('verify');v.add_argument('--head', required=True);v.add_argument('--overlay', required=True)
    v.add_argument('--out')
    for p in (b, v):
        p.add_argument('--repo', default=str(Path(__file__).resolve().parents[1]))
        p.add_argument('--also', action='append', default=[], help='a later commit whose rewrites of FIX lines are reversed too')
    args = ap.parse_args(argv)
    try:
        if args.cmd == 'build':
            wt = Path(args.worktree)
            if full(wt, 'HEAD') != full(args.repo, args.head):raise Refused('worktree is not at --head')
            if git(wt, 'status', '--porcelain', '--', *READERS).strip():raise Refused('reader files are dirty')
            head, files, record = build_files(args.repo, args.head, args.also)
            for path, data in files.items():(wt / path).write_bytes(data)
            print(json.dumps(dict(head=head, hunks=record), indent=1))
        else:
            result = verify(args.repo, args.head, args.overlay, args.also)
            text = json.dumps(result, indent=1) + '\n'
            if args.out:Path(args.out).write_text(text)
            print(text, end='')
    except Refused as exc:
        print(f'refused: {exc}', file=sys.stderr);return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
