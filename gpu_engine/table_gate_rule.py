"""The table gate's command: two commits in, a comparison out. It decides nothing about the full GPU gate; whether a
change needs that is the Captain's rule, applied to GitHub's changed-file list, outside this tool.

``gate`` (``python -m gpu_engine.table_gate_world gate BASE_COMMIT HEAD_COMMIT --simulator-root PATH [--json OUT]``)
materialises both commits from git objects, builds both trees' tables (leg 1, table_gate_tables), compares them and
reports. ``main`` is its command line: exit 0 when the tables are identical, 3 when they differ, and 2 when it refuses or
fails for any reason (a build that fails or times out, a bad simulator root, a malformed id, an existing report file, a
failed write of its output, any exception). The report is an output; a later consumer of a stored one calls
``check_stored``.

Admission:

- Commit ids (``commit_identity``): exactly the repository's object-format length in lowercase hex, naming a commit,
  and equal to what ``git rev-parse`` resolves them to. A ref, a name, an abbreviation, a tree, a 64-digit id in a
  40-digit repository (git resolves the head followed by zeroes to the head) refuse.
- Each tree is written into a fresh folder from ``git archive`` and verified there file by file against ``git ls-tree``
  (``materialise``, ``verify_tree``); no checkout, index or ``git status`` is read.
- Symbolic links (``check_links``): main's tree holds none (the census in docs/table_gate.md), so a tree holding ANY
  symbolic link refuses, wherever it points.
- The build child (table_gate_tables) asserts after its imports that every first-party module was loaded from inside
  the materialised tree, and refuses otherwise.
- This module and table_gate_tables import nothing from the engine (``pokezero``, the engine's ``gpu_engine`` modules)
  in the parent process: the dispatcher (table_gate_world._entry) hands ``gate`` here before importing anything else.
- The simulator checkout is an explicit argument, resolved ONCE to an absolute path (``resolve_simulator_root``)
  before its commit is recorded in the report (``simulator_identity``) and before either build child is started.

Publication: the report file is created last (``_main``): everything printed is written and flushed first, so a run
that fails at any point, its final output included, leaves no report; a failure while the report is being written
removes it.

What the gate still trusts: the git object database of the repository it runs from; the Python environment's
third-party packages (and the interpreter); the simulator checkout at its recorded commit (its files are not verified);
and the tool's own code at the commit it is run from.

``check_stored`` validates everything a consumer of a stored report may read: the commit ids (canonical, as above),
both trees and their top-level folder trees and submodule commits, re-derived from the object database; the simulator
commit's form (and its value, given the simulator checkout); and, under the head commit's committed leaf manifest,
every leaf's shape against the manifest's rank and dimensions, its bytes against the manifest's dtype and shape, the
per-family, total and K1 totals, the differing leaves (their redundant shapes and counts held to the same exact types)
and the located examples (``check_report``). The report has no decision field.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil  # noqa: F401 - the mutation table's breaks use it
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REPORT_SCHEMA = 'pokezero.table-gate.report'


class Refused(ValueError):
    """The gate's inputs are not admitted, or what it produced or was given does not hold together (fail closed)."""



# ------------------------------------------------------------------------------------------------ the two commits

# The gate reads the git object database of the repository it runs from (REPOSITORY). It takes two commit ids: no
# checkout, no index, no git status and no report is read. Each commit's tree is written into a fresh folder from git
# objects (materialise) and verified there file by file against git ls-tree (verify_tree); leg 1 builds from those
# folders.
REPOSITORY = ROOT
SIDES = ('base', 'head')
GITLINK, LINK = '160000', '120000'
OBJECT_FORMATS = {'sha1': 40, 'sha256': 64}
_HEX = re.compile(r'[0-9a-f]+')
# Forced on every git command the gate runs, so that settings outside the object database cannot change what it reads:
# paths unquoted, no line-ending conversion and no attributes file when the archive is written (verify_tree checks the
# bytes against the blobs in any case).
_GIT_OVERRIDES = ('-c', 'core.quotepath=off', '-c', 'core.autocrlf=false', '-c', 'core.eol=lf',
                  '-c', f'core.attributesFile={os.devnull}')


def _git_env():
    """The environment of the gate's git commands: none of the caller's GIT_* variables, no system or global
    configuration, and replacement objects ignored."""
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    env.update(GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL=os.devnull, GIT_NO_REPLACE_OBJECTS='1', GIT_TERMINAL_PROMPT='0',
               LC_ALL='C')
    return env


def _git(repo, *args):
    p = subprocess.run(['git', '-C', str(repo), *_GIT_OVERRIDES, *args], capture_output=True, env=_git_env())
    if p.returncode != 0:
        raise Refused(f'git {" ".join(args)}: ' + p.stderr.decode(errors='replace').strip()[-400:])
    return p.stdout


def _is_id(value, lengths=tuple(OBJECT_FORMATS.values())):
    return isinstance(value, str) and len(value) in lengths and bool(_HEX.fullmatch(value))


def object_format(repo):
    """The repository's object format (sha1 or sha256), from git."""
    fmt = _git(repo, 'rev-parse', '--show-object-format').decode().strip()
    if fmt not in OBJECT_FORMATS:
        raise Refused(f'unknown object format {fmt!r}')
    return fmt


def tree_of(repo, revision):
    """The tree id of a revision (a commit or a tree)."""
    return _git(repo, 'rev-parse', '--verify', '--quiet', f'{revision}^{{tree}}').decode().strip()


def commit_identity(repo, commit):
    """{commit, tree} of a commit given by its canonical id: exactly the repository's object-format length in lowercase
    hex, an object of type commit, and equal to what ``git rev-parse --verify ID^{commit}`` resolves it to. Refuses
    anything else: a ref or branch name (which the caller's repository state resolves), an abbreviation, an id of the
    other format's length (git resolves a 40-digit id followed by 24 zeroes to the 40-digit commit), a tree or a blob."""
    length = OBJECT_FORMATS[object_format(repo)]
    if not _is_id(commit, (length,)):
        raise Refused(f'{commit!r}: not a full commit id of this repository ({length} lowercase hex digits; a ref, a name, '
                      'an abbreviation or an id of another length is not admitted)')
    kind = _git(repo, 'cat-file', '-t', commit).decode().strip()
    if kind != 'commit':
        raise Refused(f'{commit}: a {kind}, not a commit')
    resolved = _git(repo, 'rev-parse', '--verify', '--quiet', f'{commit}^{{commit}}').decode().strip()
    if resolved != commit:
        raise Refused(f'{commit}: git rev-parse resolves it to {resolved!r}, not to itself')
    return dict(commit=commit, tree=tree_of(repo, commit))


def tree_listing(repo, tree):
    """{path: (mode, type, object id)} of every entry of a tree object, recursively: blobs (100644, 100755), symbolic
    links (120000) and gitlinks (160000, a submodule's commit), from ``git ls-tree -r -z --full-tree``."""
    listing = {}
    for record in _git(repo, 'ls-tree', '-r', '-z', '--full-tree', tree).decode('utf-8', 'surrogateescape').split('\0'):
        if record:
            meta, path = record.split('\t', 1)
            mode, kind, oid = meta.split(' ')
            listing[path] = (mode, kind, oid)
    return listing


def folder_trees(repo, tree):
    """{name: tree id} of the top-level folders of a tree object (``git ls-tree``, not recursive): the per-folder
    identities a later consumer may check its own copy of a tree against (src, gpu_engine, schemas, tests, ...)."""
    out = {}
    for record in _git(repo, 'ls-tree', '-z', tree).decode('utf-8', 'surrogateescape').split('\0'):
        if record:
            meta, name = record.split('\t', 1)
            mode, kind, oid = meta.split(' ')
            if kind == 'tree':
                out[name] = oid
    return out


def submodules(listing):
    """{path: commit} of a tree's gitlinks (a materialised tree holds each as an empty folder)."""
    return {path: oid for path, (mode, _, oid) in sorted(listing.items()) if mode == GITLINK}


def check_links(listing, side):
    """Refuse a tree that holds any symbolic link. Main's tree held none when this rule was set (docs/table_gate.md), so
    the rule is the strict one: no link in either tree, wherever it points (absolute, inside or outside the tree)."""
    links = sorted(path for path, (mode, _, _) in listing.items() if mode == LINK)
    if links:
        raise Refused(f'{side}: the tree holds {len(links)} symbolic link(s) ({", ".join(links[:6])}); the gate admits '
                      'no symbolic link in either tree')


def _blob_id(data, oid):
    """The git blob id of ``data`` in the object format of ``oid`` (40 hex digits: sha1, 64: sha256)."""
    digest = hashlib.sha256 if len(oid) == 64 else hashlib.sha1
    return digest(b'blob %d\0' % len(data) + data).hexdigest()


def materialise(repo, commit, folder, side='tree'):
    """Write a commit's tree into ``folder`` (new, or empty) from git objects alone: ``git archive`` of the commit,
    unpacked here, then verified file by file against ``git ls-tree -r`` (verify_tree). No checkout, index or git status
    is read, so assume-unchanged and skip-worktree flags, untracked and ignored files cannot matter. A tree holding a
    symbolic link refuses (check_links). A submodule is not materialised: its gitlink becomes an empty folder (the table
    build does not need submodule contents; the report records each gitlink's commit). Returns {commit, tree,
    listing}."""
    identity = commit_identity(repo, commit)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise Refused(f'{folder}: not a fresh folder')
    listing = tree_listing(repo, identity['tree'])
    check_links(listing, side)
    _unpack(_git(repo, 'archive', '--format=tar', identity['commit']), folder)
    verify_tree(listing, folder)
    return dict(identity, listing=listing)


def _unpack(data, folder):
    """Unpack a git archive (tar) into ``folder``: regular files with their executable bit, and folders; refuses a
    symbolic link, any other member and any path that is absolute or climbs out."""
    import io
    import tarfile
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:') as archive:
        for member in archive:
            parts = [p for p in member.name.split('/') if p not in ('', '.')]
            if member.name.startswith('/') or '..' in parts or not parts:
                raise Refused(f'the archive holds a path outside its tree: {member.name!r}')
            target = folder.joinpath(*parts)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if member.isfile():
                target.write_bytes(archive.extractfile(member).read())
                os.chmod(target, 0o755 if member.mode & 0o100 else 0o644)
            else:
                raise Refused(f'the archive holds {member.name!r}, neither a regular file nor a folder')


def verify_tree(listing, folder):
    """Refuse unless ``folder`` holds exactly a tree's entries (``listing``, tree_listing) and nothing else: every blob
    as a regular file of its mode (100644, or 100755 when executable) whose bytes hash as a git blob to the listed object
    id; every gitlink as an empty folder; no symbolic link anywhere; and no other file or folder. Returns the number of
    entries."""
    folder = Path(folder)
    parents = {''}
    for path in listing:
        parts = path.split('/')
        parents.update('/'.join(parts[:k]) for k in range(1, len(parts)))
    problems, seen = [], set()
    for dirpath, dirs, files in os.walk(folder):
        rel = os.path.relpath(dirpath, folder).replace(os.sep, '/')
        rel = '' if rel == '.' else rel
        for name in sorted(dirs):
            path, full = f'{rel}/{name}' if rel else name, Path(dirpath) / name
            entry = listing.get(path)
            if full.is_symlink():
                dirs.remove(name)
                files.append(name)
            elif entry is not None and entry[0] == GITLINK:
                dirs.remove(name)
                seen.add(path)
                if any(full.iterdir()):
                    problems.append(f'{path}: a submodule (gitlink), but not an empty folder')
            elif path not in parents:
                problems.append(f'{path}: a folder the tree does not have')
        for name in sorted(files):
            path, full = f'{rel}/{name}' if rel else name, Path(dirpath) / name
            entry = listing.get(path)
            if entry is None:
                problems.append(f'{path}: not in the tree')
                continue
            seen.add(path)
            mode, _, oid = entry
            if full.is_symlink():
                problems.append(f'{path}: a symbolic link (the gate admits none)')
                continue
            if not full.is_file():
                problems.append(f'{path}: not a regular file')
                continue
            actual, data = '100755' if full.stat().st_mode & 0o100 else '100644', full.read_bytes()
            if actual != mode:
                problems.append(f'{path}: mode {actual}, the tree says {mode}')
            if _blob_id(data, oid) != oid:
                problems.append(f'{path}: its bytes are not the tree\'s blob {oid}')
    missing = sorted(set(listing) - seen)
    if missing:
        problems.append(f'{len(missing)} entries of the tree missing ({", ".join(missing[:6])})')
    if problems:
        raise Refused(f'{folder}: not the tree it was written from: ' + '; '.join(problems[:12])
                      + (f' (and {len(problems) - 12} more)' if len(problems) > 12 else ''))
    return len(listing)


def same_trees(claimed, derived, what):
    """Refuse unless ``claimed`` names, for the base and for the head separately, the tree ``derived`` holds."""
    problems = []
    for side in SIDES:
        if not isinstance(claimed, dict) or claimed.get(side) != derived[side]:
            named = claimed.get(side) if isinstance(claimed, dict) else None
            problems.append(f'{side}: {what} names the tree {named!r}, the {side} commit\'s tree is {derived[side]}')
    if problems:
        raise Refused('; '.join(problems))


def resolve_simulator_root(root):
    """The simulator root given explicitly (``--simulator-root``), resolved to an absolute path: what the gate records
    the identity of and what it hands to both build children, which run in other working directories. Resolved once,
    in the parent, before either use. Refuses a missing or blank root."""
    if root is None or not str(root).strip():
        raise Refused('no simulator root (--simulator-root PATH is required)')
    return Path(root).resolve()


def simulator_identity(root):
    """{commit} of the simulator checkout the build runs (``root``, resolved by resolve_simulator_root). Refuses a path
    that is not a folder, not the top of a git checkout, or has no commit. The checkout is trusted at that commit: its
    files are not verified."""
    path = resolve_simulator_root(root)
    if not path.is_dir():
        raise Refused(f'the simulator root {root} is not a folder')
    top = _git(path, 'rev-parse', '--show-toplevel').decode().strip()
    if not top or Path(top).resolve() != path.resolve():
        raise Refused(f'the simulator root {root} is not the top of a git checkout')
    commit = _git(path, 'rev-parse', '--verify', '--quiet', 'HEAD^{commit}').decode().strip()
    if not _is_id(commit):
        raise Refused(f'the simulator root {root} has no commit')
    return dict(commit=commit)


def _manifest_at(repo, commit):
    """The leaf manifest committed in a commit, read from the object database."""
    from gpu_engine import table_gate_tables as tt
    try:
        data = json.loads(_git(repo, 'show', f'{commit}:gpu_engine/{tt.MANIFEST.name}'))
        return tt._manifest(data, f'{commit}:gpu_engine/{tt.MANIFEST.name}')
    except (Refused, tt.Refused, ValueError) as error:
        raise Refused(f'no valid leaf manifest in commit {commit} ({error})') from error


def gate(base, head, *, simulator_root, repo=None, leg1=None):
    """The comparison of two commits' tables, from git objects; it decides nothing about the full GPU gate.

    1. Each commit id is admitted (commit_identity) and resolved in the object database of ``repo`` (default
       REPOSITORY, the repository this tool runs from) to its tree; the simulator root is resolved once to an absolute
       path (resolve_simulator_root), and that path's commit is read (simulator_identity).
    2. Each tree is written into a fresh temporary folder from git objects and verified there file by file
       (materialise; a tree holding a symbolic link refuses).
    3. The head's committed manifest is the one leg 1 compares under (a base whose manifest lists other leaves refuses).
    4. Leg 1 builds each materialised tree's tables (``leg1``, default table_gate_tables.build_trees: each in its own
       interpreter, which refuses a first-party module loaded from outside its tree) and compares them
       (table_gate_tables.compare); both folders are verified again after the build.
    5. The report is checked by the same assertion a stored one gets (check_report).

    Returns dict(code=0 identical or 3 differing, report, origins: what each build child loaded from its tree). Refuses
    (Refused) anything it cannot establish; the command line (main) turns every other failure into exit 2 as well."""
    from gpu_engine import table_gate_tables as tt
    import tempfile
    repo = REPOSITORY if repo is None else repo
    leg1 = tt.build_trees if leg1 is None else leg1
    commits = {side: commit_identity(repo, commit) for side, commit in zip(SIDES, (base, head))}
    root = resolve_simulator_root(simulator_root)     # once: its identity and both build children use this path
    simulator = simulator_identity(root)
    trees = {side: commits[side]['tree'] for side in SIDES}
    with tempfile.TemporaryDirectory(prefix='table-gate-') as scratch:
        folders = {side: Path(scratch) / side for side in SIDES}
        listings = {side: materialise(repo, commits[side]['commit'], folders[side], side)['listing'] for side in SIDES}
        try:
            manifest = tt.manifest_of_trees(folders['base'], folders['head'])
        except tt.Refused as refusal:
            raise Refused(str(refusal)) from refusal
        built = leg1(folders['base'], folders['head'], simulator_root=str(root))
        base_tables, head_tables = built[0], built[1]
        origins = built[2] if len(built) > 2 else None
        for side in SIDES:
            verify_tree(listings[side], folders[side])
    try:
        report = tt.compare(base_tables, head_tables, manifest=manifest)
    except tt.Refused as refusal:
        raise Refused(str(refusal)) from refusal
    report.update(schema=REPORT_SCHEMA, commits={side: commits[side]['commit'] for side in SIDES}, trees=dict(trees),
                  folder_trees={side: folder_trees(repo, trees[side]) for side in SIDES},
                  submodules={side: submodules(listings[side]) for side in SIDES}, simulator=simulator)
    check_report(report, manifest)
    from gpu_engine import table_gate_fixture as fixture
    try:
        revs = {side: fixture.tree_mechanics_revision(repo, commits[side]['commit']) for side in SIDES}
        envelope = fixture.wrap_regression_report(
            report,
            profile=fixture.PROFILE_TABLES,
            measurement='tables',
            base_mechanics_revision=revs['base'],
            head_mechanics_revision=revs['head'],
            payload_schema=REPORT_SCHEMA,
        )
    except fixture.RegressionFixtureError as refusal:
        raise Refused(str(refusal)) from refusal
    return dict(code=0 if report['identical'] else 3, report=report, envelope=envelope.to_dict(), origins=origins)


def check_stored(report, *, repo=None, manifest=None, simulator_root=None):
    """What a later consumer of a STORED gate report must call before reading any of it (the full-gate job's record is
    one). Requires the separately validated ``RegressionReceiptEnvelope`` (missing or altered purpose, qualification,
    profile, or input revision refuses), then validates everything a consumer may read:

    - the commit ids, admitted as the command admits them (commit_identity: canonical length, a commit, resolving to
      itself) in the object database of ``repo``;
    - both trees (each side on its own), their top-level folder trees, their submodule commits, and each side's
      engine mechanics revision, re-derived from those commits;
    - the simulator commit's form, and with ``simulator_root`` its value;
    - under the head commit's committed leaf manifest (or ``manifest``): every leaf measured and nothing else, its shape
      at the manifest's rank and dimensions, its bytes those of its manifest dtype and shape, the per-family, total and
      K1 totals, the differing leaves, the located examples, and no field beyond these (check_report).

    Returns the trees. The report carries no decision."""
    from gpu_engine import table_gate_fixture as fixture
    repo = REPOSITORY if repo is None else repo
    if not isinstance(report, dict):
        raise Refused('a stored gate report must be a JSON object')
    try:
        envelope = fixture.read_regression_envelope(
            report,
            expected_profile=fixture.PROFILE_TABLES,
            expected_measurement='tables',
            expected_payload_schema=REPORT_SCHEMA,
        )
    except fixture.RegressionFixtureError as refusal:
        raise Refused(str(refusal)) from refusal
    report = envelope.payload()
    commits = report.get('commits')
    if not (isinstance(commits, dict) and set(commits) == set(SIDES)):
        raise Refused('the stored report names no commits (commits: base and head)')
    derived = {side: commit_identity(repo, commits[side])['tree'] for side in SIDES}
    same_trees(report.get('trees'), derived, 'the stored report')
    for side in SIDES:
        try:
            expected_rev = fixture.tree_mechanics_revision(repo, commits[side])
        except fixture.RegressionFixtureError as refusal:
            raise Refused(str(refusal)) from refusal
        recorded_rev = envelope.base_mechanics_revision if side == 'base' else envelope.head_mechanics_revision
        if recorded_rev != expected_rev:
            raise Refused(
                f'{side}: the stored envelope names engine mechanics revision {recorded_rev!r}, '
                f'the {side} commit\'s revision is {expected_rev}'
            )
    for name, derive in (('folder_trees', lambda tree: folder_trees(repo, tree)),
                         ('submodules', lambda tree: submodules(tree_listing(repo, tree)))):
        stored = report.get(name)
        for side in SIDES:
            if not isinstance(stored, dict) or stored.get(side) != derive(derived[side]):
                raise Refused(f'{side}: the stored report\'s {name} are not the {side} commit\'s')
    if simulator_root is not None:
        stored = report.get('simulator')
        if not isinstance(stored, dict) or stored.get('commit') != simulator_identity(simulator_root)['commit']:
            raise Refused('the stored report\'s simulator commit is not the given simulator checkout\'s')
    check_report(report, _manifest_at(repo, commits['head']) if manifest is None else manifest)
    return derived


def write_exclusive(path, text):
    """Create ``path`` and write ``text``, flushed to disk; refuses when anything exists there (a failed run never leaves
    an earlier report looking current). The file is removed again if writing, flushing or closing it fails."""
    path = Path(path)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError as error:
        raise Refused(f'{path}: exists; the report is created exclusively and never replaced') from error
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


class _Parser:
    """argparse that raises Refused instead of exiting (an argument error is a refusal, exit 2)."""

    @staticmethod
    def make():
        import argparse

        class Parser(argparse.ArgumentParser):
            def error(self, message):
                raise Refused(f'{self.prog}: {message}')
        parser = Parser(prog='python -m gpu_engine.table_gate_world gate', add_help=False,
                        description='Compare two commits\' tables (leg 1). Exit 0 identical, 3 differs, 2 refused or '
                                    'failed for any reason.')
        parser.add_argument('base', help='the base commit id (full, of this repository\'s object format)')
        parser.add_argument('head', help='the head commit id (full)')
        parser.add_argument('--simulator-root', required=True, help='the simulator checkout the build runs')
        parser.add_argument('--json', help='create the report here, last (refused when the file exists)')
        return parser


def main(argv=None):
    """The ``gate`` command line. Returns 0 (identical), 3 (differs) or 2 (refused, or failed for any reason: every
    exception, a build failure or timeout, a bad simulator root, an argument error, an existing report file, a failure
    to print or flush its output or to write the report). Never raises. A run that returns 2 leaves no report."""
    try:
        return _main(sys.argv[1:] if argv is None else list(argv))
    except BaseException as error:     # noqa: BLE001 - every failure is exit 2, never 0, 1 or 3
        try:
            print(f'refused: {type(error).__name__}: {error}', file=sys.stderr)
        except BaseException:          # noqa: BLE001
            pass
        return 2


def _main(argv):
    from gpu_engine import table_gate_fixture as fixture, table_gate_tables as tt
    args = _Parser.make().parse_args(argv)
    out = Path(args.json) if args.json else None
    if out is not None and (out.exists() or out.is_symlink()):
        raise Refused(f'{out}: exists; the report is created exclusively and never replaced')
    result = gate(args.base, args.head, simulator_root=args.simulator_root)
    report, envelope_doc, code = result['report'], result['envelope'], result['code']
    if code not in (0, 3) or report['identical'] is not (code == 0):
        raise Refused(f'internal: exit {code!r} for identical={report["identical"]!r}')
    envelope = fixture.read_regression_envelope(
        envelope_doc,
        expected_profile=fixture.PROFILE_TABLES,
        expected_measurement='tables',
        expected_payload_schema=REPORT_SCHEMA,
    )
    text = json.dumps(envelope_doc, indent=1, sort_keys=True) + '\n'
    # Every output that can fail is written and flushed BEFORE the report exists: a failure here (a closed pipe at the
    # final print, a failed flush) exits 2 with no report created.
    print(fixture.human_summary_header(envelope))
    print(tt.text(report))
    print(f"simulator commit {report['simulator']['commit']}")
    if result['origins'] is not None:
        print('first-party modules loaded from each materialised tree: ' + json.dumps(result['origins'], sort_keys=True))
    print(json.dumps(dict(code=code, identical=report['identical'], commits=report['commits'], trees=report['trees']),
                     sort_keys=True))
    sys.stdout.flush()
    # The report is published LAST; nothing that can fail follows it, and a failed write removes it (write_exclusive).
    if out is not None:
        write_exclusive(out, text)
    return code


# ------------------------------------------------------------------------------------------------ the report

# Every field of a gate report, and nothing else: what check_report validates and a consumer may read.
REPORT_KEYS = frozenset(('schema', 'profile', 'manifest_version', 'commits', 'trees', 'folder_trees', 'submodules',
                         'simulator', 'leaves', 'bytes', 'differing_leaves', 'identical', 'families', 'k1', 'differing',
                         'examples', 'differences', 'measured', 'shapes'))
_FAMILY_KEYS = ('leaves', 'bytes', 'differing_leaves', 'differing_bytes')
_K1_KEYS = ('leaves', 'rows', 'bytes', 'differing_leaves', 'differing_bytes')
_DIFFERING_KEYS = frozenset(('family', 'path', 'kinds', 'differing_bytes', 'base_shape', 'head_shape'))
_EXAMPLE_KEYS = frozenset(('family', 'path', 'kinds', 'differing_bytes', 'entry', 'base', 'head'))


def _count(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _shape(value):
    return isinstance(value, list) and all(_count(n) for n in value)


def _size(shape):
    out = 1
    for n in shape:
        out *= n
    return out


def check_report(report, manifest):
    """The assertion on a gate report: on the one this invocation has just produced (gate), and on a stored one after
    its commits, trees, folder trees and submodules were re-derived (check_stored). Refuses, whatever the types it meets
    (a wrong type is a refusal, never another exception), unless the report holds exactly REPORT_KEYS and:

    - the report schema, the tables profile and the manifest's version; the commit ids, tree ids, folder trees,
      submodule commits and simulator commit well formed;
    - every manifest leaf of every family measured and nothing else, each at the manifest's rank and dimensions (its
      whole shape, which the manifest records) and with exactly the bytes its manifest dtype and shape hold;
    - every differing leaf a manifest leaf, listed once, differing in its bytes only (each side carried the manifest's
      dtype and shape), by a positive byte count no larger than the leaf, both sides' shapes the manifest's;
    - the per-family, total and K1 counts (leaves, bytes, differing leaves and differing BYTES) the sums over the
      leaves, and the K1 rows the manifest's; ``identical`` exactly when no leaf differs; the located examples
      (``differences``) exactly the first ``examples`` differing leaves, each with its manifest dtype and shape and a
      first differing entry inside that shape."""
    try:
        problems = _report_problems(report, manifest)
    except (TypeError, ValueError, KeyError, AttributeError, OverflowError, IndexError) as error:
        problems = [f'malformed ({type(error).__name__}: {error})']
    if problems:
        raise Refused('the tables report is not internally consistent: ' + '; '.join(problems[:12]))


def _ids(value, what, problems, *, nested=False):
    """Check {base, head} -> id (or, nested, -> {name: id}); append a problem otherwise."""
    ok = isinstance(value, dict) and set(value) == set(SIDES)
    if ok:
        for side in SIDES:
            v = value[side]
            if nested:
                ok = ok and isinstance(v, dict) and all(isinstance(k, str) and k and _is_id(i) for k, i in v.items())
            else:
                ok = ok and _is_id(v)
    if not ok:
        problems.append(f'{what} (base and head) are missing or malformed')


def _report_problems(report, manifest):
    from gpu_engine.table_gate_tables import FAMILIES, is_k1
    if not isinstance(report, dict):
        return ['not a JSON object']
    import numpy as np
    problems = []
    if set(report) != REPORT_KEYS:
        missing, extra = sorted(REPORT_KEYS - set(report)), sorted(set(report) - REPORT_KEYS)
        problems.append(f'the report\'s fields are not the gate\'s (missing {missing}, unknown {extra})')
    if report.get('schema') != REPORT_SCHEMA:
        problems.append(f'schema {report.get("schema")!r}, not {REPORT_SCHEMA}')
    if report.get('profile') != 'tables':
        problems.append(f'profile {report.get("profile")!r}, not the tables profile')
    if not _count(report.get('manifest_version')) or report['manifest_version'] != manifest['version']:
        problems.append(f'manifest version {report.get("manifest_version")!r}, the committed manifest is version '
                        f'{manifest["version"]}')
    _ids(report.get('commits'), 'the commit ids (commits)', problems)
    _ids(report.get('trees'), 'the identities of the two trees compared (trees)', problems)
    _ids(report.get('folder_trees'), 'the top-level folder trees (folder_trees)', problems, nested=True)
    _ids(report.get('submodules'), 'the submodule commits (submodules)', problems, nested=True)
    simulator = report.get('simulator')
    if not (isinstance(simulator, dict) and set(simulator) == {'commit'} and _is_id(simulator['commit'])):
        problems.append('the simulator commit (simulator) is missing or malformed')
    leaves, rows = manifest['leaves'], manifest['species_axis']['rows']
    itemsize = {f: {p: np.dtype(e['dtype']).itemsize for p, e in g.items()} for f, g in leaves.items()}
    measured, shapes = report.get('measured'), report.get('shapes')
    if not (isinstance(measured, dict) and isinstance(shapes, dict) and set(measured) == set(FAMILIES) == set(shapes)
            and all(isinstance(measured[f], dict) and isinstance(shapes[f], dict) for f in FAMILIES)):
        problems.append('the measured leaves and their shapes (measured, shapes: per leaf of each family) are missing or '
                        'malformed')
        return problems
    for family in FAMILIES:
        missing = sorted(set(leaves[family]) - set(measured[family]))
        unlisted = sorted(set(measured[family]) - set(leaves[family]))
        if missing:
            problems.append(f'{family}: {len(missing)} manifest leaves not measured ({", ".join(missing[:6])})')
        if unlisted:
            problems.append(f'{family}: {len(unlisted)} measured leaves not in the manifest ({", ".join(unlisted[:6])})')
        if set(shapes[family]) != set(measured[family]):
            problems.append(f'{family}: the recorded shapes are not of the measured leaves')
        for path in sorted(set(leaves[family]) & set(measured[family])):
            size, shape, entry = measured[family][path], shapes[family].get(path), leaves[family][path]
            want = _size(entry['shape']) * itemsize[family][path]
            if not _shape(shape) or len(shape) != entry['rank']:
                problems.append(f'{family}:{path}: shape {shape!r}, the manifest says rank {entry["rank"]}')
            elif shape != entry['shape']:
                problems.append(f'{family}:{path}: shape {shape}, the manifest says {entry["shape"]}')
            elif not _count(size) or size != want:
                problems.append(f'{family}:{path}: {size!r} bytes, but the manifest\'s {entry["dtype"]}{entry["shape"]} '
                                f'holds {want}')
    if problems:
        return problems
    differing = report.get('differing')
    if not isinstance(differing, list) or not all(isinstance(d, dict) for d in differing):
        return problems + ['the differing leaves (differing) are missing or malformed']
    seen = set()
    for d in differing:
        family, path, kinds, count = d.get('family'), d.get('path'), d.get('kinds'), d.get('differing_bytes')
        if set(d) != _DIFFERING_KEYS:
            problems.append(f'a differing leaf with the fields {sorted(d)}')
            continue
        if not (isinstance(family, str) and isinstance(path, str)):
            problems.append(f'a differing leaf named {family!r}:{path!r}')
            continue
        key = f'{family}:{path}'
        if key in seen:
            problems.append(f'{key}: listed twice as differing')
        seen.add(key)
        if family not in leaves or path not in leaves[family]:
            problems.append(f'{key}: a differing leaf that is not in the manifest')
            continue
        if kinds != ['bytes']:
            problems.append(f'{key}: differing kinds {kinds!r} (each side carries the manifest\'s dtype and shape, so only '
                            'bytes can differ)')
            continue
        if not (_count(count) and count > 0):
            problems.append(f'{key}: {count!r} differing bytes for kinds {kinds}')
            continue
        shape = leaves[family][path]['shape']
        # The redundant shapes are held to the exact types too: [916.0] equals [916] in Python, but is not a shape.
        sides = (d['base_shape'], d['head_shape'])
        if not all(_shape(side) and side == shape for side in sides):
            problems.append(f'{key}: shapes {d["base_shape"]!r} and {d["head_shape"]!r}, the manifest says {shape}')
        if count > measured[family][path]:
            problems.append(f'{key}: {count} differing bytes, more than the {measured[family][path]} bytes it holds')
    if problems:
        return problems
    families = report.get('families')
    if not isinstance(families, dict) or set(families) != set(FAMILIES):
        problems.append('the per-family counts (families) are missing or malformed')
    else:
        for family in FAMILIES:
            f = families[family] if isinstance(families[family], dict) else {}
            if set(f) != set(_FAMILY_KEYS):
                problems.append(f'{family}: the counts {sorted(f)} are not {list(_FAMILY_KEYS)}')
            mine = [d for d in differing if d['family'] == family]
            want = dict(leaves=len(leaves[family]), bytes=sum(measured[family].values()), differing_leaves=len(mine),
                        differing_bytes=sum(d['differing_bytes'] for d in mine))
            for key, value in want.items():
                if not _count(f.get(key)) or f[key] != value:
                    problems.append(f'{family}: {key} is {f.get(key)!r}, the leaves give {value}')
    want = dict(leaves=sum(len(leaves[f]) for f in FAMILIES), bytes=sum(sum(measured[f].values()) for f in FAMILIES),
                differing_leaves=len(differing))
    for key, value in want.items():
        if not _count(report.get(key)) or report[key] != value:
            problems.append(f'{key} is {report.get(key)!r}, the leaves give {value}')
    if report.get('identical') is not (len(differing) == 0):
        problems.append(f'identical is {report.get("identical")!r} with {len(differing)} differing leaves')
    k1 = report.get('k1') if isinstance(report.get('k1'), dict) else {}
    if set(k1) != set(_K1_KEYS):
        problems.append(f'k1: the counts {sorted(k1)} are not {list(_K1_KEYS)}')
    names = [(f, p) for f in FAMILIES for p in leaves[f] if is_k1(f, p)]
    want = dict(leaves=len(names), rows=rows,
                bytes=sum(measured[f][p] for f, p in names),
                differing_leaves=sum(1 for d in differing if is_k1(d['family'], d['path'])),
                differing_bytes=sum(d['differing_bytes'] for d in differing if is_k1(d['family'], d['path'])))
    for key, value in want.items():
        if not _count(k1.get(key)) or k1[key] != value:
            problems.append(f'k1: {key} is {k1.get(key)!r}, the K1 leaves give {value}')
    examples, differences = report.get('examples'), report.get('differences')
    located = [(d['family'], d['path'], d['kinds'], d['differing_bytes']) for d in differing]
    if not (_count(examples) and isinstance(differences, list) and all(isinstance(d, dict) for d in differences)):
        problems.append('the located examples (examples, differences) are missing or malformed')
    elif not all(_count(d.get('differing_bytes')) for d in differences):
        # the redundant counts are held to the exact types too: true equals 1 in Python, but is not a count
        problems.append('a located example\'s differing bytes are not a count')
    elif [(d.get('family'), d.get('path'), d.get('kinds'), d.get('differing_bytes')) for d in differences] != located[:examples]:
        problems.append(f'the located examples are not the first {examples} differing leaves')
    else:
        for d in differences:
            entry = leaves[d['family']][d['path']]
            named = f'{entry["dtype"]}{entry["shape"]}'
            at = d.get('entry')
            inside = (at is None) if not entry['shape'] else (
                isinstance(at, list) and len(at) == len(entry['shape'])
                and all(_count(i) and i < n for i, n in zip(at, entry['shape'])))
            if set(d) != _EXAMPLE_KEYS or d['base'] != named or d['head'] != named or not inside:
                problems.append(f'{d["family"]}:{d["path"]}: the located example {d!r} is not of the manifest\'s '
                                f'{named}')
    return problems
