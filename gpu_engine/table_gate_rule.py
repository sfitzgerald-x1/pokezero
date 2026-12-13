"""The table gate's trigger rule: when a change needs the full gate (games replayed through the engine step) on top of
leg 1 (the tables profile) and the encoder-only check over the stored fixture. The full gate is required when EITHER
rule fires.

The trigger is deliberately coarse. It decides from paths and from leg 1's report, never from reasoning about imports
or from a measurement, so almost every change to the engine's source needs the full gate once, at its final head.

``gate`` is the single command: it takes two commit ids and nothing else, writes each commit's tree from git objects
into a fresh folder and verifies it there file by file (``materialise``, ``verify_tree``), runs leg 1 on those folders,
checks the report it has just produced for internal consistency (``check_report``) and applies both rules. The report
is an output; a later consumer of a stored one calls ``check_stored``, which re-derives both trees from its commits.
The gate trusts the git object database of the repository it runs from and the Python environment it runs in, and
nothing else.

(a) The PATH rule (``path_rule``). The changed paths are those of ``git diff-tree --no-renames`` of the two TREE objects
    leg 1 compares, with submodule ignoring disabled (``changed_paths``), so a renamed file is the removal of its old
    path and the addition of its new one, and a changed gitlink is a changed path. A changed, added or removed path
    requires the full gate when it lies under one of ``ENGINE_ROOTS`` (``.gitmodules`` among them), is a gitlink, or is
    a Python file anywhere (the repository root is on the step's and the build's import path), unless it lies under one of
    ``EXEMPT_PREFIXES`` (tests, docs, workflow files) or is an exact path on the committed ``EXEMPT`` list, each entry
    with a reason. A new file or package under a root is on no list, so it requires the full gate; nothing is inferred.
    An exemption must name a file that exists under a root (``check_exempt``), so a stale entry refuses.
    It cannot see what lies outside the repository (the simulator checkout, the installed packages themselves), a file
    outside the roots that code under a root reads by path (the build measurement checks that every data file the build
    opens through Python lies under a root; ``check_closure``), environment variables and flags, or a change to an
    exempt file's content (which needs a human look in review).
(b) The VALUE rule (``value_rule``): leg 1 found a difference in a table leaf whose class in the committed leaf manifest
    is fold-read (the engine step's initialisation or step reads it), or in a leaf the manifest does not classify. It
    reads the report the same invocation has just produced, after the consistency assertion (``check_report``).
    It sees a changed value whatever caused it: a constant bound when a module is imported (Pressure's never-pressured
    move set in src/pokezero/belief.py feeds the fold-read field public_foe_targeted), a data file, the simulator
    checkout, a dependency. It cannot see what leg 1 does not build or compare: a change to the step's or the fold's
    CODE (the tables stay identical), the engine's own mechanics tables (prepared.engine_tables, which the step reads
    and leg 1 does not dump), and tables under other build inputs than leg 1's (its one contract, team bank and
    simulator).


ADVISORY only (they help a reviewer judge an exemption; neither can turn the full gate off):

- ``static_closure``: the static first-party import closure of ``CLOSURE_ENTRIES`` (an AST walk over every import
  statement, nested ones included; relative imports resolved; a name that is both a module ``name.py`` and a package
  ``name/__init__.py`` resolves to both files; parent packages added).
- ``trace_reads`` traces a program (the engine step's initialisation and step, or the encoder) with the belief tables
  wrapped so that every attribute access is recorded (field and file), and follows the tables' array leaves through
  the program's jaxpr: every equation that consumes table data is attributed to the innermost repository frame that
  created it.
- ``watch_build`` records, while the tables and games are built, every repository function that runs (by its file),
  every regular repository file opened through Python in the build process (by a str, bytes or path-like path) and
  every repository file passed to a subprocess. It does not see what a child process opens (the node scripts read the
  simulator checkout) or an open by file descriptor.

``check_closure`` turns the measurements into test failures, never into a gate decision: a measured first-party import
or a traced file outside the closure, an exempt file imported or run, a data file the build opens that is not listed
in ``BUILD_DATA`` (or not under a root), and a listed one it does not open each fail the tests.

``BELIEF_FIELDS`` classifies EVERY field of the belief tables (``engine_device_belief.Tables``): ``fold-read``,
``encoder-only`` or ``exempt`` with a reason; a field the schema has and the rule does not classify, or a classification
the measured reads contradict, fails closed. The manifest's leaf classes come from it (``leaf_class``).
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import re
import shutil  # noqa: F401 - the mutation table's checkout-copy breaks use it
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_FILE = 'gpu_engine/engine_device_belief.py'
SCHEMA_CLASS = 'Tables'

FOLD, ENCODER_ONLY, EXEMPT_CLASS = 'fold-read', 'encoder-only', 'exempt'


class Refused(ValueError):
    """The rule's inputs are not admitted, or its instruments found the rule incomplete or contradicted (fail closed)."""


# ------------------------------------------------------------------------------------------------ the classification

# Every field of engine_device_belief.Tables: (class, reason). fold-read: read in the engine step (initialisation or step
# with the public trackers) as measured by trace_reads. encoder-only: read by the device encoder and not by the step.
# exempt: read by neither in the production preparation; the reason says why it is outside both.
BELIEF_FIELDS = {
    'species_initial_mask': (FOLD, ''),
    'move_mask': (FOLD, ''),
    'ability_mask': (FOLD, ''),
    'item_mask': (FOLD, ''),
    'source_species': (FOLD, ''),
    'variant_valid': (ENCODER_ONLY, ''),
    'variant_ability': (ENCODER_ONLY, ''),
    'variant_item': (ENCODER_ONLY, ''),
    'variant_move': (ENCODER_ONLY, ''),
    'ability_category': (ENCODER_ONLY, ''),
    'item_category': (ENCODER_ONLY, ''),
    'move_category': (ENCODER_ONLY, ''),
    'engine_ability': (FOLD, ''),
    'engine_item': (ENCODER_ONLY, ''),
    'engine_move': (ENCODER_ONLY, ''),
    'max_pp': (ENCODER_ONLY, ''),
    'spreads': (ENCODER_ONLY, ''),
    'spread_status': (ENCODER_ONLY, ''),
    'base_stats': (ENCODER_ONLY, ''),
    'info_present': (ENCODER_ONLY, ''),
    'exact_hp': (ENCODER_ONLY, ''),
    'flying': (ENCODER_ONLY, ''),
    'trapper': (ENCODER_ONLY, ''),
    'early_bird': (FOLD, ''),
    'levitate': (ENCODER_ONLY, ''),
    'species_types': (FOLD, ''),
    'public_move': (FOLD, ''),
    'source_move_evidence': (FOLD, ''),
    'public_foe_targeted': (FOLD, ''),
    'public_pressure': (FOLD, ''),
    'standing_pins_enabled': (ENCODER_ONLY, ''),
    'nonproc_items': (FOLD, ''),
    'self_moves': (ENCODER_ONLY, ''),
    'posterior': (FOLD, 'None in the production preparation; the step reads its presence'),
    'law': (FOLD, 'scalar law version; the step and the encoder read it'),
    'law_valid': (FOLD, ''),
    'law_logp': (ENCODER_ONLY, ''),
    'law_p1': (ENCODER_ONLY, ''),
    'law_count': (ENCODER_ONLY, ''),
    'law_strike': (FOLD, "law 3's strike tables, read by the device fold"),
    'stall_moves': (FOLD, ''),
}

# ------------------------------------------------------------------------------------------------ the PATH rule

# The engine's source roots: a folder (every path under it) or a single file. A changed, added or removed path under a
# root requires the full gate unless it is exempt by prefix or listed in EXEMPT. Every root says why it is one.
ENGINE_ROOTS = {
    'gpu_engine': 'the engine step, the belief fold, the belief tables\' schema and builder, the table preparation, the '
                  'team build, the scripts the build runs on the simulator, and the gate itself',
    'src': 'first on the step\'s and the build\'s import path: src/pokezero, its data files, and any package added beside it',
    'scripts': 'importable as the scripts package, because the repository root is on the import path; engine modules '
               'import from it',
    'third_party': 'vendored code and patches: src/pokezero/foulplay_bridge.py puts third_party/foul-play on the import '
                   'path, and the native search engine is built with the patches',
    'rust': 'the native search engine, which src/pokezero imports as an installed extension',
    'pyproject.toml': 'the dependency pins: another jax or numpy can change the compiled step or a table',
    'uv.lock': 'the locked dependency versions (as pyproject.toml)',
    '.gitmodules': 'the submodule settings: where each submodule (third_party/foul-play) comes from, and whether git '
                   'ignores its changes',
}

# Folders whose paths never require the full gate, Python files included: the ruling exempts tests, documentation and
# workflow files by prefix.
EXEMPT_PREFIXES = {
    'tests/': 'tests (the gate\'s own tests run in CI and in its validation)',
    'docs/': 'documentation',
    '.github/workflows/': 'workflow files',
}

_BENCHMARK = 'a benchmark of the device engine, or its report'
_CANARY = 'a canary of the live fidelity harness'
_SEARCH_GATE = 'a latency, throughput or parity gate of the depth search'
_ANALYSIS = 'an analysis, audit or probe tool that writes reports'
_RUN_BY_HAND = ('; run by hand as its own program, never by the engine step or the table and game build (advisory: no '
                'measured run imports it, check_closure)')

# Exact paths under a root that do NOT require the full gate: path -> reason. Exact paths only (is_exempt): no folder,
# prefix or pattern exempts a file, and a new file is on no list. check_exempt refuses an entry that does not exist,
# is not under a root, lies under an exempt prefix, is a closure entry or listed build data, or gives no reason.
EXEMPT = {
    'gpu_engine/b4_canary_collection.py': _CANARY + _RUN_BY_HAND,
    'gpu_engine/b4_device_canary_collection.py': _CANARY + _RUN_BY_HAND,
    'gpu_engine/benchmark.py': _BENCHMARK + _RUN_BY_HAND,
    'gpu_engine/benchmark_games.py': _BENCHMARK + _RUN_BY_HAND,
    'gpu_engine/benchmark_retained_games.py': _BENCHMARK + _RUN_BY_HAND,
    'gpu_engine/d3_chunk_equal.py': _SEARCH_GATE + _RUN_BY_HAND,
    'gpu_engine/d3_depth2_gate.py': _SEARCH_GATE + _RUN_BY_HAND,
    'gpu_engine/d3_depth2_throughput.py': _SEARCH_GATE + _RUN_BY_HAND,
    'gpu_engine/d3_depthn_gate.py': _SEARCH_GATE + _RUN_BY_HAND,
    'gpu_engine/d3_depthn_throughput.py': _SEARCH_GATE + _RUN_BY_HAND,
    'gpu_engine/d3_saved_root_gate.py': _SEARCH_GATE + _RUN_BY_HAND,
    'gpu_engine/d3_search_latency.py': _SEARCH_GATE + _RUN_BY_HAND,
    'gpu_engine/precision_benchmark.py': _BENCHMARK + _RUN_BY_HAND,
    'gpu_engine/report.py': _BENCHMARK + _RUN_BY_HAND,
    'src/pokezero/b4_canary_endpoint.py': _CANARY + _RUN_BY_HAND,
    'src/pokezero/b4_device_canary_runtime.py': _CANARY + _RUN_BY_HAND,
    'src/pokezero/b4_fidelity_canary.py': _CANARY + _RUN_BY_HAND,
    'src/pokezero/capstone_analysis.py': _ANALYSIS + _RUN_BY_HAND,
    'src/pokezero/deep_line_audit.py': _ANALYSIS + _RUN_BY_HAND,
    'src/pokezero/encoding_collision_audit.py': _ANALYSIS + _RUN_BY_HAND,
    'src/pokezero/fullgame_phase_progress.py': _ANALYSIS + _RUN_BY_HAND,
    'src/pokezero/truth_differential.py': _ANALYSIS + _RUN_BY_HAND,
    'src/pokezero/value_precision_probe.py': _ANALYSIS + _RUN_BY_HAND,
}

# Repository files that are not Python modules and that the table and game build opens or runs (data and scripts).
# They lie under a root, so a change to one requires the full gate like any other path there; the list is what the
# build measurement is checked against (check_closure): it must open or run every one, and every data file or script it
# opens or runs must be listed here.
BUILD_DATA = {
    'gpu_engine/gender_policy.cjs': 'the gender policy script the team build runs on the pinned simulator',
    'gpu_engine/generate_teams.cjs': 'the team generator script the team build runs on the pinned simulator',
    'src/pokezero/data/gen3_generator_weights.json': 'the generator weights the K1 prior and the law tables are built from',
    'src/pokezero/data/set_posterior_p1_contexts.json': 'the set-posterior contexts the law tables are built from',
}

# The gate's own modules. They lie under gpu_engine/, so a change to them requires the full gate like any other path
# there; the advisory closure includes them because the measured runs execute them.
GATE_FILES = (
    'gpu_engine/table_gate.py',
    'gpu_engine/table_gate_rule.py',
    'gpu_engine/table_gate_tables.py',
    'gpu_engine/table_gate_world.py',
    'gpu_engine/table_gate_mutations.py',
)


def _under(path, root):
    return path == root or path.startswith(root + '/')


def root_of(path):
    """The engine root ``path`` lies under, or None."""
    return next((root for root in ENGINE_ROOTS if _under(path, root)), None)


def is_exempt(path, exempt):
    """Whether ``path`` itself is on the exempt list (exact paths only: no folder, prefix or pattern exempts a file)."""
    return path in exempt


def path_rule(changed, *, exempt=None, gitlinks=()):
    """{changed path: why} for each changed, added or removed repository path (relative, '/'-separated) that requires the
    full gate: under an engine root, a submodule (``gitlinks``: a changed gitlink anywhere, since its contents are not
    paths of the tree and may hold Python), or a Python file anywhere; and not under an exempt prefix, and not on the
    exempt list. Paths only: nothing is read, imported or inferred."""
    exempt = EXEMPT if exempt is None else exempt
    required = {}
    for path in sorted(set(changed)):
        if any(path.startswith(prefix) for prefix in EXEMPT_PREFIXES) or is_exempt(path, exempt):
            continue
        root = root_of(path)
        if root is not None:
            required[path] = f'under the engine root {root}'
        elif path in gitlinks:
            required[path] = 'a submodule (gitlink): its contents are not paths of the tree'
        elif path.endswith('.py'):
            required[path] = 'a Python file (the repository root is on the import path)'
    return required


def full_gate_required(changed, *, exempt=None):
    """The changed paths the PATH rule says require the full gate (sorted). Paths only: see value_rule for the leaves
    whose values changed, and the module docstring for what each rule can and cannot see."""
    return sorted(path_rule(changed, exempt=exempt))


def check_exempt(exempt=None, files=None, *, root=ROOT):
    """Refuse unless every exemption names a file that exists (in ``files``, a tree's paths, or else on disk under
    ``root``), lies under an engine root and under no exempt prefix, is neither a closure entry nor listed build data,
    and gives a reason. An entry whose file was removed or renamed is stale, and refuses."""
    exempt = EXEMPT if exempt is None else exempt
    exists = (lambda p: p in files) if files is not None else (lambda p: (Path(root) / p).is_file())
    problems = []
    for path, reason in sorted(exempt.items()):
        if not exists(path):
            problems.append(f'{path}: exempt, but no such file (a stale exemption)')
        if root_of(path) is None:
            problems.append(f'{path}: exempt, but not under an engine root')
        if any(path.startswith(prefix) for prefix in EXEMPT_PREFIXES):
            problems.append(f'{path}: exempt, but already under an exempt prefix')
        if path in CLOSURE_ENTRIES:
            problems.append(f'{path}: an entry of the closure cannot be exempt')
        if path in BUILD_DATA:
            problems.append(f'{path}: listed build data cannot be exempt')
        if not (reason or '').strip():
            problems.append(f'{path}: an exemption needs a reason')
    if problems:
        raise Refused('exempt list: ' + '; '.join(problems))


# ------------------------------------------------------------------------------------------------ the two commits

# What the gate trusts: the git object database of the repository it runs from (REPOSITORY), and the Python environment
# it runs in. It takes two commit ids and nothing else: no checkout, no index, no git status and no report is read. Each
# commit's tree is written into a fresh folder from git objects (materialise) and verified there file by file against
# git ls-tree (verify_tree); leg 1 builds from those folders; the changed paths come from a diff of the two tree objects.
REPOSITORY = ROOT
SIDES = ('base', 'head')
GITLINK = '160000'
_OBJECT_ID = re.compile(r'[0-9a-f]{40}([0-9a-f]{24})?')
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


def tree_of(repo, revision):
    """The tree id of a revision (a commit or a tree)."""
    return _git(repo, 'rev-parse', '--verify', '--quiet', f'{revision}^{{tree}}').decode().strip()


def commit_identity(repo, commit):
    """{commit, tree} of a commit given by its full object id. Refuses anything else: a ref or branch name (which the
    caller's repository state resolves), an abbreviation, a tree or a blob."""
    if not isinstance(commit, str) or not _OBJECT_ID.fullmatch(commit):
        raise Refused(f'{commit!r}: not a full commit id (a ref, a name or an abbreviation is not admitted)')
    kind = _git(repo, 'cat-file', '-t', commit).decode().strip()
    if kind != 'commit':
        raise Refused(f'{commit}: a {kind}, not a commit')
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


def changed_paths(repo, base_tree, head_tree):
    """[(status, path, base mode, head mode)] for every path whose entry differs between two TREE objects:
    ``git -c diff.ignoreSubmodules=none diff-tree -r --no-renames -z --ignore-submodules=none``, so submodule ignoring
    is disabled on the command line and by a -c override (git's submodule-ignore settings, in the repository's
    configuration or in .gitmodules, cannot hide a changed gitlink), and a renamed file is the removal (D) of its old
    path and the addition (A) of its new one. A changed gitlink is a changed path. Nothing is read from a working tree.
    The list is cross-checked against the two trees' own listings (check_changed); any disagreement refuses."""
    out = _git(repo, '-c', 'diff.ignoreSubmodules=none', 'diff-tree', '-r', '--no-renames', '-z',
               '--ignore-submodules=none', base_tree, head_tree)
    tokens = out.decode('utf-8', 'surrogateescape').split('\0')
    if tokens and tokens[-1] == '':
        tokens.pop()
    found, k = [], 0
    while k < len(tokens):
        meta = tokens[k]
        if not meta.startswith(':') or len(meta[1:].split(' ')) != 5:
            raise Refused(f'git diff-tree: unexpected record {meta!r}')
        old_mode, new_mode, _, _, status = meta[1:].split(' ')
        if status not in ('A', 'D', 'M', 'T'):
            raise Refused(f'git diff-tree: unexpected status {status!r}')
        found.append((status, tokens[k + 1], old_mode, new_mode))
        k += 2
    check_changed(found, tree_listing(repo, base_tree), tree_listing(repo, head_tree))
    return found


def _type_of(mode):
    return mode[:2]     # 10: a regular file, 12: a symbolic link, 16: a gitlink


def check_changed(found, base, head):
    """Refuse unless ``found`` (changed_paths' diff) lists exactly the paths whose entries differ between the two
    trees' listings (tree_listing), each once, with the status and modes those listings give: an independent second
    reading of the same two tree objects."""
    want = {}
    for path in set(base) | set(head):
        b, h = base.get(path), head.get(path)
        if b == h:
            continue
        status = 'A' if b is None else 'D' if h is None else 'M' if _type_of(b[0]) == _type_of(h[0]) else 'T'
        want[path] = (status, b[0] if b else '000000', h[0] if h else '000000')
    have = {path: (status, old, new) for status, path, old, new in found}
    if len(have) != len(found) or have != want:
        missing, extra = sorted(set(want) - set(have)), sorted(set(have) - set(want))
        other = sorted(p for p in set(want) & set(have) if want[p] != have[p])
        raise Refused('the diff of the two trees disagrees with their listings: '
                      f'{len(missing)} changed paths missing ({", ".join(missing[:6])}), {len(extra)} extra '
                      f'({", ".join(extra[:6])}), {len(other)} with another status or mode ({", ".join(other[:6])})'
                      + ('' if len(have) == len(found) else '; a path listed twice'))


def _blob_id(data):
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def materialise(repo, commit, folder):
    """Write a commit's tree into ``folder`` (new, or empty) from git objects alone: ``git archive`` of the commit,
    unpacked here, then verified file by file against ``git ls-tree -r`` (verify_tree). No checkout, index or git status
    is read, so assume-unchanged and skip-worktree flags, untracked and ignored files cannot matter. A submodule is not
    materialised: its gitlink becomes an empty folder (the table build does not need submodule contents; the gate's
    report records each gitlink's commit). Returns {commit, tree, listing}."""
    identity = commit_identity(repo, commit)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise Refused(f'{folder}: not a fresh folder')
    listing = tree_listing(repo, identity['tree'])
    _unpack(_git(repo, 'archive', '--format=tar', identity['commit']), folder)
    verify_tree(listing, folder)
    return dict(identity, listing=listing)


def _unpack(data, folder):
    """Unpack a git archive (tar) into ``folder``: regular files with their executable bit, symbolic links as links,
    folders; refuses any other member and any path that is absolute or climbs out."""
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
            if member.issym():
                os.symlink(member.linkname, target)
            elif member.isfile():
                target.write_bytes(archive.extractfile(member).read())
                os.chmod(target, 0o755 if member.mode & 0o100 else 0o644)
            else:
                raise Refused(f'the archive holds {member.name!r}, neither a file, a link nor a folder')


def verify_tree(listing, folder):
    """Refuse unless ``folder`` holds exactly a tree's entries (``listing``, tree_listing) and nothing else: every blob
    as a regular file of its mode (100644, or 100755 when executable) or a symbolic link (120000), whose bytes hash as
    a git blob to the listed object id; every gitlink as an empty folder; and no other file, link or folder. Returns
    the number of entries."""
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
                actual, data = '120000', os.readlink(os.fsencode(full))
            elif full.is_file():
                actual, data = '100755' if full.stat().st_mode & 0o100 else '100644', full.read_bytes()
            else:
                problems.append(f'{path}: neither a regular file nor a link')
                continue
            if actual != mode:
                problems.append(f'{path}: mode {actual}, the tree says {mode}')
            if _blob_id(data) != oid:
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


def _manifest_at(repo, commit):
    """The leaf manifest committed in a commit, read from the object database."""
    from gpu_engine import table_gate_tables as tt
    import json
    try:
        data = json.loads(_git(repo, 'show', f'{commit}:gpu_engine/{tt.MANIFEST.name}'))
        return tt._manifest(data, f'{commit}:gpu_engine/{tt.MANIFEST.name}')
    except (Refused, tt.Refused, ValueError) as error:
        raise Refused(f'no valid leaf manifest in commit {commit} ({error})') from error


def gate(base, head, *, repo=None, showdown_root=None, leg1=None, exempt=None, advise=False):
    """The single command (``python -m gpu_engine.table_gate_world gate BASE_COMMIT HEAD_COMMIT``): leg 1 and the
    trigger decision, computed in one invocation from the two commits' trees as this function materialises them.

    1. Each commit id is resolved in the object database of ``repo`` (default REPOSITORY, the repository this tool
       runs from) to its tree (commit_identity), and each tree is written into a fresh temporary folder from git
       objects and verified there file by file against git ls-tree (materialise).
    2. The head's committed manifest is the one leg 1 compares under (a base whose manifest lists other leaves
       refuses); the exempt list must be sound in the head tree (check_exempt).
    3. The changed paths come from a diff of the two tree objects (changed_paths).
    4. Leg 1 builds each materialised tree's tables (``leg1``, default table_gate_tables.build_trees: each in its own
       interpreter) and compares them (table_gate_tables.compare); both folders are verified again after the build.
    5. The report is checked for internal consistency (check_report) and the two rules are applied to it and to the
       changed paths: the full gate is required when either fires.

    Returns dict(code: 0 leg 1 identical and the full gate not required, 1 leg 1 identical and the full gate
    required, 3 leg 1 found a difference (full_gate_required says whether the full gate is required too); ...,
    report: the report, an OUTPUT, never read back). Refuses (Refused) on anything it cannot establish."""
    from gpu_engine import table_gate_tables as tt
    import tempfile
    repo = REPOSITORY if repo is None else repo
    exempt = EXEMPT if exempt is None else exempt
    leg1 = tt.build_trees if leg1 is None else leg1
    commits = {side: commit_identity(repo, commit) for side, commit in zip(SIDES, (base, head))}
    trees = {side: commits[side]['tree'] for side in SIDES}
    with tempfile.TemporaryDirectory(prefix='table-gate-') as scratch:
        folders = {side: Path(scratch) / side for side in SIDES}
        listings = {side: materialise(repo, commits[side]['commit'], folders[side])['listing'] for side in SIDES}
        try:
            manifest = tt.manifest_of_trees(folders['base'], folders['head'])
        except tt.Refused as refusal:
            raise Refused(str(refusal)) from refusal
        check_exempt(exempt, set(listings['head']))
        changed = changed_paths(repo, trees['base'], trees['head'])
        base_tables, head_tables = leg1(folders['base'], folders['head'], showdown_root=showdown_root)
        for side in SIDES:
            verify_tree(listings[side], folders[side])
        closures = None
        if advise:
            closures = [static_closure([e for e in CLOSURE_ENTRIES if (folders[side] / e).is_file()],
                                       tree=_Tree(folders[side])) for side in SIDES]
    try:
        report = tt.compare(base_tables, head_tables, manifest=manifest, trees=trees)
    except tt.Refused as refusal:
        raise Refused(str(refusal)) from refusal
    report['commits'] = {side: commits[side]['commit'] for side in SIDES}
    report['folder_trees'] = {side: folder_trees(repo, trees[side]) for side in SIDES}
    report['submodules'] = {side: {path: oid for path, (mode, _, oid) in sorted(listings[side].items()) if mode == GITLINK}
                            for side in SIDES}
    report['submodules_materialised'] = False
    same_trees(report['trees'], trees, 'the report just produced')
    check_report(report, manifest)
    values = value_rule(report, manifest)
    gitlinks = {path for _, path, old, new in changed if GITLINK in (old, new)}
    paths = path_rule([path for _, path, _, _ in changed], exempt=exempt, gitlinks=gitlinks)
    required = bool(paths) or bool(values)
    decision = dict(code=(1 if required else 0) if report['identical'] else 3, full_gate_required=required,
                    leg1_identical=report['identical'], path_rule=paths, value_rule=values,
                    changed={s: sum(1 for t, *_ in changed if t == s) for s in sorted({t for t, *_ in changed})},
                    changed_paths=[[status, path] for status, path, _, _ in changed])
    report['decision'] = decision
    out = dict(decision, commits=report['commits'], trees=trees, report=report)
    if advise:
        out['advisory_closure'] = {p: next((chain(c, p) for c in closures if p in c), None) for p in paths}
    return out


def check_stored(report, *, repo=None, manifest=None):
    """What a later consumer of a STORED gate report must call before relying on it (the full-gate job's record is one:
    it quotes leg 1's report). Re-derives both tree identities from the report's commit ids in the object database of
    ``repo`` and refuses when the report names another tree for the base or for the head (same_trees), or other
    top-level folder trees (``folder_trees``, which a consumer checks its own copy of each folder against); then
    re-runs the internal consistency check (check_report) under the head commit's committed manifest. Returns the
    trees."""
    repo = REPOSITORY if repo is None else repo
    if not isinstance(report, dict):
        raise Refused('a stored gate report must be a JSON object')
    commits = report.get('commits')
    if not (isinstance(commits, dict) and set(commits) == set(SIDES)):
        raise Refused('the stored report names no commits (commits: base and head)')
    derived = {side: commit_identity(repo, commits[side])['tree'] for side in SIDES}
    same_trees(report.get('trees'), derived, 'the stored report')
    stored = report.get('folder_trees')
    for side in SIDES:
        if not isinstance(stored, dict) or stored.get(side) != folder_trees(repo, derived[side]):
            raise Refused(f'{side}: the stored report\'s top-level folder trees (folder_trees) are not the {side} '
                          'commit\'s')
    check_report(report, _manifest_at(repo, commits['head']) if manifest is None else manifest)
    return derived


# ------------------------------------------------------------------------------------------------ advisory: the closure

# The modules the advisory closure starts from: the engine step (initialisation and step with the public trackers), the
# belief fold it runs, the belief tables' schema and builder, the preparation of the tables the gate compares, the build
# of the games' teams, and the gate's own build of the tables and games (whose imports are the measured build's).
CLOSURE_ENTRIES = (
    'gpu_engine/transition.py',
    'gpu_engine/engine_device_public_hooks.py',
    'gpu_engine/device_set_posterior.py',
    'gpu_engine/engine_device_law.py',
    'gpu_engine/engine_device_belief.py',
    'gpu_engine/v5_device_backend.py',
    'gpu_engine/team_pool.py',
    'gpu_engine/table_gate.py',
    'gpu_engine/table_gate_world.py',
    'gpu_engine/table_gate_tables.py',
)

# Packages the closure resolves: first-party import names and the folders they live in.
PACKAGES = {'gpu_engine': 'gpu_engine', 'pokezero': 'src/pokezero', 'scripts': 'scripts'}


class _Tree:
    """Read access to the repository files of a source tree in a folder (``root``): this checkout, or a tree the gate
    materialised."""

    def __init__(self, root=ROOT):
        self.root, self._cache = Path(root), {}

    def exists(self, path):
        return (self.root / path).is_file()

    def read(self, path):
        if path not in self._cache:
            self._cache[path] = (self.root / path).read_text()
        return self._cache[path]


def _module_paths(name, tree):
    """The repository files of a first-party module name: both ``name/__init__.py`` and ``name.py`` when both exist (the
    import system prefers the package; the closure holds both, so precedence cannot hide either); [] for a name that is
    third-party, standard library or not a module."""
    parts = name.split('.')
    if parts[0] not in PACKAGES or not all(parts):
        return []
    base = '/'.join([PACKAGES[parts[0]]] + parts[1:])
    return [candidate for candidate in (base + '/__init__.py', base + '.py') if tree.exists(candidate)]


def _module_name(path):
    """(dotted module name, is a package) of a repository file under PACKAGES."""
    for package, folder in PACKAGES.items():
        if path.startswith(folder + '/') and path.endswith('.py'):
            parts = [package] + path[len(folder) + 1:-3].split('/')
            if parts[-1] == '__init__':
                return '.'.join(parts[:-1]), True
            return '.'.join(parts), False
    raise Refused(f'{path}: not a module of a first-party package')


def imports(path, tree):
    """The first-party files ``path`` imports: every ``import`` and ``from ... import`` statement anywhere in the file
    (nested in functions, classes, conditionals and try blocks too, by ast.walk), relative imports resolved against the
    containing package, ``from P import name`` resolved to the submodule P.name when it is one, and the parent packages
    of every module imported (an import runs their __init__)."""
    module, is_package = _module_name(path)
    package = module if is_package else module.rpartition('.')[0]
    names = set()
    for node in ast.walk(ast.parse(tree.read(path), filename=path)):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ''
            if node.level:
                parts = package.split('.') if package else []
                if node.level - 1 >= len(parts):
                    raise Refused(f'{path}:{node.lineno}: a relative import above the top-level package')
                parts = parts[:len(parts) - (node.level - 1)]
                base = '.'.join(parts + ([base] if base else []))
            names.add(base)
            names.update(f'{base}.{alias.name}' for alias in node.names if alias.name != '*')
    found = set()
    for name in names:
        parts = name.split('.')
        for k in range(1, len(parts) + 1):
            found.update(_module_paths('.'.join(parts[:k]), tree))
    found.discard(path)
    return found


def static_closure(entries=CLOSURE_ENTRIES, *, tree=None):
    """{file: the file that first imported it (None for an entry)}: the static first-party import closure of
    ``entries`` (breadth first, so each file's importer chain back to an entry is a shortest one). Advisory."""
    tree = tree or _Tree()
    parent = {}
    queue = []
    for entry in entries:
        if not tree.exists(entry):
            raise Refused(f'closure entry {entry} does not exist')
        parent[entry] = None
        queue.append(entry)
    for path in queue:
        for target in sorted(imports(path, tree)):
            if target not in parent:
                parent[target] = path
                queue.append(target)
    return parent


def chain(closure, path):
    """The importer chain from an entry to ``path`` in a static_closure result."""
    out = [path]
    while closure.get(out[-1]) is not None:
        out.append(closure[out[-1]])
    return out[::-1]


def first_party(path):
    """Whether a repository file is a module of a first-party package (PACKAGES)."""
    return path.endswith('.py') and any(path.startswith(folder + '/') for folder in PACKAGES.values())


def check_closure(closure, *, exempt=None, data=None, traced=None, imported=None, opened=None, root=ROOT):
    """Refuse unless the measured runs agree with the advisory closure and the lists (a test failure; the gate's
    decision never depends on it):

    - every listed build data file exists under an engine root, is not a Python module, and gives a reason;
    - (``traced``: files the measured runs executed or read table data in) every traced file is in the closure or is
      one of the gate's own files, and no traced file is exempt;
    - (``imported``: repository modules the measured runs imported) every first-party module imported is in the
      closure or is one of the gate's own files, and no exempt file was imported;
    - (``opened``: repository data files and scripts the build opened or ran) every one is listed in ``data``, and every
      listed one was opened or run."""
    exempt = EXEMPT if exempt is None else exempt
    data = BUILD_DATA if data is None else data
    problems = []
    for path, reason in sorted(data.items()):
        if not (Path(root) / path).is_file():
            problems.append(f'{path}: listed build data, no such file')
        if root_of(path) is None:
            problems.append(f'{path}: listed build data outside the engine roots')
        if path.endswith('.py'):
            problems.append(f'{path}: a Python module belongs to the closure, not to the data list')
        if not (reason or '').strip():
            problems.append(f'{path}: a build data entry needs a reason')
    for path in sorted(traced or ()):
        if path in exempt:
            problems.append(f'{path}: exempt, but a measured run executes it or reads table data there')
        elif path not in closure and path not in GATE_FILES:
            problems.append(f'{path}: a measured run executes it or reads table data there, but it is not in the static '
                            'closure')
    for path in sorted(imported or ()):
        if path in exempt:
            problems.append(f'{path}: exempt, but a measured run imports it')
        elif first_party(path) and path not in closure and path not in GATE_FILES:
            problems.append(f'{path}: a measured run imports it, but it is not in the static closure')
    if opened is not None:
        for path in sorted(set(opened) - set(data)):
            problems.append(f'{path}: the build opens or runs it, but it is not listed as build data')
        for path in sorted(set(data) - set(opened)):
            problems.append(f'{path}: listed as build data, but the build neither opens nor runs it')
    if problems:
        raise Refused('closure: ' + '; '.join(problems))


# ------------------------------------------------------------------------------------------------ the VALUE rule

_KINDS = ('dtype', 'shape', 'bytes')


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
    """The internal consistency assertion on the leg-1 report this invocation has just produced (gate), and on a stored
    one after its trees were re-derived (check_stored). Refuses, whatever the types it meets (a wrong type is a refusal,
    never another exception), unless:

    - the tables profile at the manifest's version, with the two tree identities well formed;
    - every manifest leaf of every family measured and nothing else, each with a positive byte count equal to its
      recorded shape's size times the item size of its manifest dtype, at the manifest's rank, and on the manifest's
      row count when the manifest puts it on the species axis (the manifest records rank and dtype, not whole shapes);
    - every differing leaf a manifest leaf, listed once, with known kinds; a differing byte count that is positive
      exactly when its bytes differ and never more than the larger of its two sides holds; both sides' shapes
      recorded, equal unless the kinds say shape, the base's being the measured one;
    - per-family, total and K1 counts (leaves, bytes, differing leaves and differing BYTES) equal to the sums over the
      leaves; ``identical`` exactly when no leaf differs; the located examples (``differences``) exactly the first
      ``examples`` entries of the differing list; and ``value_rule`` the one the rule computes."""
    try:
        problems = _report_problems(report, manifest)
    except (TypeError, ValueError, KeyError, AttributeError, OverflowError) as error:
        problems = [f'malformed ({type(error).__name__}: {error})']
    if problems:
        raise Refused('the tables report is not internally consistent: ' + '; '.join(problems[:12]))


def _report_problems(report, manifest):
    from gpu_engine.table_gate_tables import FAMILIES, is_k1
    if not isinstance(report, dict):
        return ['not a JSON object']
    import numpy as np
    problems = []
    if report.get('profile') != 'tables':
        problems.append(f'profile {report.get("profile")!r}, not the tables profile')
    if not _count(report.get('manifest_version')) or report['manifest_version'] != manifest['version']:
        problems.append(f'manifest version {report.get("manifest_version")!r}, the committed manifest is version '
                        f'{manifest["version"]}')
    trees = report.get('trees')
    if not (isinstance(trees, dict) and set(trees) == set(SIDES)
            and all(isinstance(v, str) and _OBJECT_ID.fullmatch(v) for v in trees.values())):
        problems.append('the identities of the two trees compared (trees: base and head) are missing or malformed')
    leaves, rows = manifest['leaves'], manifest['species_axis']['rows']
    axis = set(manifest['species_axis']['leaves'])
    itemsize = {f: {p: np.dtype(e['dtype']).itemsize for p, e in g.items()} for f, g in leaves.items()}
    measured, shapes = report.get('measured'), report.get('shapes')
    if not (isinstance(measured, dict) and isinstance(shapes, dict) and set(measured) == set(FAMILIES) == set(shapes)
            and all(isinstance(measured[f], dict) and isinstance(shapes[f], dict) for f in FAMILIES)):
        problems.append('the measured leaves and their shapes (measured, shapes: per leaf of each family) are missing or '
                        'malformed')
        measured = None
    else:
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
                if not (_count(size) and size > 0):
                    problems.append(f'{family}:{path}: measured with {size!r} bytes')
                elif not _shape(shape) or len(shape) != entry['rank']:
                    problems.append(f'{family}:{path}: shape {shape!r}, the manifest says rank {entry["rank"]}')
                elif size != _size(shape) * itemsize[family][path]:
                    problems.append(f'{family}:{path}: {size} bytes, but its shape {shape} of {entry["dtype"]} holds '
                                    f'{_size(shape) * itemsize[family][path]}')
                elif f'{family}:{path}' in axis and shape[0] != rows:
                    problems.append(f'{family}:{path}: shape {shape}, not on the {rows}-row species axis')
    differing = report.get('differing')
    if not isinstance(differing, list) or not all(isinstance(d, dict) for d in differing):
        problems.append('the differing leaves (differing) are missing or malformed')
        differing = None
    else:
        seen = set()
        for d in differing:
            family, path, kinds, count = d.get('family'), d.get('path'), d.get('kinds'), d.get('differing_bytes')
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
            if not (isinstance(kinds, list) and kinds and all(isinstance(k, str) for k in kinds)
                    and set(kinds) <= set(_KINDS) and len(set(kinds)) == len(kinds)):
                problems.append(f'{key}: differing kinds {kinds!r}')
                continue
            if not _count(count) or ('bytes' in kinds) != (count > 0):
                problems.append(f'{key}: {count!r} differing bytes for kinds {kinds}')
                continue
            base_shape, head_shape = d.get('base_shape'), d.get('head_shape')
            if not (_shape(base_shape) and _shape(head_shape)):
                problems.append(f'{key}: the two sides\' shapes are missing or malformed')
                continue
            if (base_shape != head_shape) != ('shape' in kinds):
                problems.append(f'{key}: shapes {base_shape} and {head_shape} for kinds {kinds}')
            if measured is not None and shapes[family].get(path) != base_shape:
                problems.append(f'{key}: base shape {base_shape}, the measured shape is {shapes[family].get(path)}')
            limit = max(_size(base_shape), _size(head_shape)) * itemsize[family][path]
            if count > limit:
                problems.append(f'{key}: {count} differing bytes, more than the {limit} bytes it holds')
    if problems:
        return problems
    families = report.get('families')
    if not isinstance(families, dict) or set(families) != set(FAMILIES):
        problems.append('the per-family counts (families) are missing or malformed')
    else:
        for family in FAMILIES:
            f = families[family] if isinstance(families[family], dict) else {}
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
    elif [(d.get('family'), d.get('path'), d.get('kinds'), d.get('differing_bytes')) for d in differences] != located[:examples]:
        problems.append(f'the located examples are not the first {examples} differing leaves')
    if report.get('value_rule') != value_rule(report, manifest):
        problems.append('the report\'s value_rule is not the one the rule computes from its differing leaves')
    return problems


def value_rule(report, manifest):
    """{leaf: why} for each leaf that leg 1 (the tables profile's report) found differing and whose class in the
    manifest is fold-read, or that the manifest does not classify: each requires the full gate. ``gate`` applies it only to a report that passed
    check_report."""
    leaves = manifest['leaves']
    required = {}
    for d in report['differing']:
        family, path = d['family'], d['path']
        entry = leaves.get(family, {}).get(path)
        kind = entry['class'] if entry else None
        if kind == FOLD:
            required[f'{family}:{path}'] = 'its values differ and the engine step reads it (fold-read)'
        elif kind not in (ENCODER_ONLY, EXEMPT_CLASS):
            required[f'{family}:{path}'] = 'its values differ and the manifest does not classify it'
    return required


def leaf_class(family, path):
    """The class of a table leaf for the manifest: a belief-table leaf takes its field's class (BELIEF_FIELDS); every
    other leaf (the encoder's tables, the calculator's tables, the encoder binding) is encoder-only, because the engine
    step is given the belief tables alone (transition.initialize_with_public and step_with_public take
    belief_tables=tables.belief). None for a belief leaf whose field is not classified."""
    if family == 'observation' and path.startswith('.belief.'):
        field = path[len('.belief.'):].split('.', 1)[0].split('[', 1)[0]
        value = BELIEF_FIELDS.get(field)
        return value[0] if value else None
    return ENCODER_ONLY


def counts():
    """Counts per class, for the documentation and the report."""
    fields = {}
    for c, _ in BELIEF_FIELDS.values():
        fields[c] = fields.get(c, 0) + 1
    return dict(fields=fields, roots=len(ENGINE_ROOTS), exempt_prefixes=len(EXEMPT_PREFIXES), exempt=len(EXEMPT),
                data=len(BUILD_DATA), closure_entries=len(CLOSURE_ENTRIES))


# ------------------------------------------------------------------------------------------------ the schema

def schema_fields(root=ROOT, path=SCHEMA_FILE, name=SCHEMA_CLASS):
    """The belief-table schema read from the source with the AST: the annotated fields of ``class Tables``, in order."""
    tree = ast.parse((Path(root) / path).read_text())
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            fields = [s.target.id for s in node.body if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)]
            if fields:
                return tuple(fields)
    raise Refused(f'no class {name} with annotated fields in {path}')


def check_fields(schema, classes, *, fold_reads=None, encoder_reads=None, fold_complete=True):
    """Refuse unless ``classes`` classifies every schema field and nothing else, every class is known and every
    exemption gives a reason. With the measured reads: a field the step reads must be fold-read; an encoder-only field
    must be read by the encoder and not by the step; an exempt field must be read by neither; and, when the step's
    measurement is complete (``fold_complete``: the engine step traced, not only its initialisation), a fold-read field
    must be read by the step."""
    problems = []
    unclassified = [f for f in schema if f not in classes]
    if unclassified:
        problems.append('unclassified belief-table field(s): ' + ', '.join(unclassified))
    stale = sorted(set(classes) - set(schema))
    if stale:
        problems.append('classified field(s) not in the schema: ' + ', '.join(stale))
    for f, value in classes.items():
        kind, reason = value
        if kind not in (FOLD, ENCODER_ONLY, EXEMPT_CLASS):
            problems.append(f'{f}: unknown class {kind!r}')
        if kind == EXEMPT_CLASS and not (reason or '').strip():
            problems.append(f'{f}: an exemption needs a reason')
    if fold_reads is not None and encoder_reads is not None:
        for f in schema:
            if f not in classes:
                continue
            kind = classes[f][0]
            measured = FOLD if f in fold_reads else ENCODER_ONLY if f in encoder_reads else EXEMPT_CLASS
            if measured == FOLD and kind != FOLD:
                problems.append(f'{f}: classified {kind}, measured fold-read')
            elif kind == ENCODER_ONLY and measured != ENCODER_ONLY:
                problems.append(f'{f}: classified encoder-only, measured {measured}')
            elif kind == EXEMPT_CLASS and measured != EXEMPT_CLASS:
                problems.append(f'{f}: classified exempt, measured {measured}')
            elif kind == FOLD and measured != FOLD and fold_complete:
                problems.append(f'{f}: classified fold-read, measured {measured}')
    if problems:
        raise Refused('belief-table classification: ' + '; '.join(problems))


# ------------------------------------------------------------------------------------------------ reads of a program

def _relative(filename, root=ROOT):
    try:
        path = Path(filename).resolve()
        return path.relative_to(Path(root).resolve()).as_posix()
    except (ValueError, OSError):
        return None


def _repository_file(filename, root=ROOT):
    rel = _relative(filename, root)
    if rel is None or not rel.endswith('.py'):
        return None
    return rel


_WATCHED = {}


def watched(tables, log):
    """``tables`` (a NamedTuple instance) as an instance of a subclass that records every attribute access to one of its
    fields in ``log`` (a set of (field, repository file of the accessing frame)). Iteration, flattening and _replace
    keep the subclass and record nothing; jax rebuilds it from its type."""
    base = type(tables)
    key = (base, id(log))
    if hasattr(log, 'sink'):
        key = (base, id(log.sink), log.prefix)
    if key not in _WATCHED:
        fields = frozenset(base._fields)

        def __getattribute__(self, name, _fields=fields, _log=log):
            if name in _fields:
                frame = sys._getframe(1)
                _log.add((name, _repository_file(frame.f_code.co_filename) or '<outside>'))
            return base.__getattribute__(self, name)
        _WATCHED[key] = type(base.__name__, (base,), dict(__getattribute__=__getattribute__, __slots__=()))
    return _WATCHED[key](*tuple(tables))


def _is_jaxpr(v):
    return hasattr(v, 'eqns') and hasattr(v, 'invars') and hasattr(v, 'outvars')


def _open(v):
    """The open jaxpr of a Jaxpr or ClosedJaxpr parameter, else None."""
    if _is_jaxpr(v):
        return v
    inner = getattr(v, 'jaxpr', None)
    return inner if _is_jaxpr(inner) else None


def _subjaxprs(eqn):
    out = []
    for name, value in eqn.params.items():
        values = value if isinstance(value, (tuple, list)) else (value,)
        for v in values:
            sub = _open(v)
            if sub is not None:
                out.append((name, sub))
    return out


def _innermost_file(eqn, root):
    """The repository file of the innermost frame of the Python stack that created ``eqn`` (frames outside the repository,
    jax's own included, are skipped)."""
    tb = getattr(eqn.source_info, 'traceback', None)
    if tb is None:
        raise Refused('the trace recorded no source locations; the rule cannot attribute reads')
    codes, _ = tb.raw_frames()
    for code in codes:
        rel = _repository_file(code.co_filename, root)
        if rel is not None:
            return rel
    return None


class _Taint:
    """Forward propagation of label bitmasks through a jaxpr (union over each equation's inputs), with fixpoints for
    loops, recording for each equation that consumes labelled data its innermost repository frame's file."""

    def __init__(self, root):
        self.root = root
        self.files = {}          # file -> union of labels consumed there
        self._attributed = {}    # id(eqn) -> file (cache)
        self._memo = {}          # (id(jaxpr), input masks) -> output masks: a body with the same labels is walked once
        self.walked, self.depth, self.progress = 0, 0, None

    def note(self, eqn, mask):
        key = id(eqn)
        if key not in self._attributed:
            self._attributed[key] = _innermost_file(eqn, self.root) or '<outside>'
        f = self._attributed[key]
        self.files[f] = self.files.get(f, 0) | mask

    def run(self, jaxpr, masks):
        if not any(masks):
            return [0] * len(jaxpr.outvars)   # no labelled input: nothing in this body consumes table data
        key = (id(jaxpr), tuple(masks))
        if key in self._memo:
            return self._memo[key][1]
        outs = self._run(jaxpr, masks)
        self._memo[key] = (jaxpr, outs)    # the jaxpr is kept alive so its id is not reused
        return outs

    def _run(self, jaxpr, masks):
        self.depth += 1
        try:
            return self._walk(jaxpr, masks)
        finally:
            self.depth -= 1

    def _walk(self, jaxpr, masks):
        env = {}       # id(var) -> label mask; literals and unlabelled vars are absent (mask 0)
        get = env.get
        for v, m in zip(jaxpr.invars, masks):
            env[id(v)] = m
        for eqn in jaxpr.eqns:
            self.walked += 1
            if self.progress is not None and self.walked % 200000 == 0:
                self.progress(f'flow: {self.walked} equations walked, depth {self.depth}, {len(self._memo)} bodies memoised')
            ins = [get(id(v), 0) for v in eqn.invars]
            anyin = 0
            for m in ins:
                anyin |= m
            if not anyin:
                continue            # outputs of an equation with no labelled input carry no label (the env default)
            self.note(eqn, anyin)
            outs = self.equation(eqn, ins, anyin)
            for v, m in zip(eqn.outvars, outs):
                if m:
                    env[id(v)] = m
        return [get(id(v), 0) for v in jaxpr.outvars]

    def equation(self, eqn, ins, anyin):
        n = len(eqn.outvars)
        subs = _subjaxprs(eqn)
        if not subs:
            return [anyin] * n
        name = eqn.primitive.name
        p = eqn.params
        if name == 'cond':
            pred, ops = ins[0], ins[1:]
            outs = [0] * n
            for _, sub in subs:
                if len(sub.invars) != len(ops):
                    return self.generic(subs, anyin, n)
                for k, m in enumerate(self.run(sub, ops)):
                    outs[k] |= m
            return [m | pred for m in outs]
        if name == 'while' and 'cond_nconsts' in p and 'body_nconsts' in p:
            cn, bn = p['cond_nconsts'], p['body_nconsts']
            cond, body = _open(p['cond_jaxpr']), _open(p['body_jaxpr'])
            cconst, bconst, carry = ins[:cn], ins[cn:cn + bn], list(ins[cn + bn:])
            for _ in range(64):
                pred = 0
                for m in self.run(cond, cconst + carry):
                    pred |= m
                body_out = self.run(body, bconst + carry)
                new = [a | b | pred for a, b in zip(carry, body_out)]
                if new == carry:
                    break
                carry = new
            return carry
        if name == 'scan' and 'num_consts' in p and 'num_carry' in p:
            nc, nk = p['num_consts'], p['num_carry']
            body = _open(p['jaxpr'])
            consts, carry, xs = ins[:nc], list(ins[nc:nc + nk]), ins[nc + nk:]
            out = None
            for _ in range(64):
                out = self.run(body, consts + carry + xs)
                new = [a | b for a, b in zip(carry, out[:nk])]
                if new == carry:
                    break
                carry = new
            return carry + out[nk:]
        if len(subs) == 1 and len(subs[0][1].invars) == len(ins) and len(subs[0][1].outvars) == n:
            return self.run(subs[0][1], ins)
        return self.generic(subs, anyin, n)

    def generic(self, subs, anyin, n):
        # Unknown higher-order primitive: every output depends on every input; its bodies are walked with every input
        # labelled by the union, so their consumers are still attributed.
        for _, sub in subs:
            self.run(sub, [anyin] * len(sub.invars))
        return [anyin] * n


def trace_reads(fn, labelled, *args, root=ROOT, progress=None):
    """Trace ``fn(entries, *args)`` to a jaxpr without compiling it (make_jaxpr). ``labelled`` is a list of (name, tree).
    A NamedTuple tree is wrapped by ``watched`` (its attribute reads are recorded) and each of its top-level fields gets
    its own label ``name.field``; any other tree gets one label ``name``. Array leaves are traced arguments carrying
    their label; every other leaf (None, Python scalars) is static. ``fn`` receives the rebuilt trees as a list.

    Returns dict(labels: [label], accessed: {(label, file)} for attribute reads of the wrapped trees' fields,
    files: {file: bitmask of the labels consumed by equations created there}, outputs: [bitmask per flattened output
    leaf], equations: the top-level equation count)."""
    import jax
    import numpy as np
    log, labels, entries, slots = set(), [], [], []
    for name, tree in labelled:
        if hasattr(tree, '_fields'):
            parts = [(f'{name}.{f}', getattr(tree, f)) for f in tree._fields]
            wrapped = watched(tree, _Prefixed(log, name))
        else:
            parts, wrapped = [(name, tree)], tree
        bits = []
        for label, part in parts:
            labels.append(label)
            bits.extend([len(labels) - 1] * len(jax.tree.leaves(part, is_leaf=lambda x: x is None)))
        leaves, structure = jax.tree.flatten(wrapped, is_leaf=lambda x: x is None)
        if len(leaves) != len(bits):
            raise Refused(f'trace: the leaves of {name} do not follow its fields')
        dynamic = [isinstance(x, (jax.Array, np.ndarray)) for x in leaves]
        entries.append((structure, dynamic, [None if d else x for d, x in zip(dynamic, leaves)]))
        slots.extend((bit, x) for bit, d, x in zip(bits, dynamic, leaves) if d)

    def run(arrays, *inner):
        it = iter(arrays)
        rebuilt = [jax.tree.unflatten(structure, [next(it) if d else s for d, s in zip(dynamic, static)])
                   for structure, dynamic, static in entries]
        return fn(rebuilt, *inner)
    import time
    arrays = [x for _, x in slots]
    started = time.monotonic()
    closed = jax.make_jaxpr(run)(arrays, *args)
    traced = time.monotonic()
    jaxpr = getattr(closed, 'jaxpr', closed)
    masks = [1 << bit for bit, _ in slots] + [0] * len(jax.tree.leaves(args))
    if len(masks) != len(jaxpr.invars):
        raise Refused('trace: unexpected argument structure')
    taint = _Taint(root)
    taint.progress = progress
    if progress is not None:
        progress(f'traced: {len(jaxpr.eqns)} top-level equations in {traced - started:.1f} s')
    outputs = taint.run(jaxpr, masks)
    return dict(labels=labels, accessed=set(log), files=taint.files, outputs=outputs, equations=len(jaxpr.eqns),
                seconds=dict(trace=round(traced - started, 1), flow=round(time.monotonic() - traced, 1)), walked=taint.walked)


class _Prefixed:
    """A set-like sink for ``watched`` that records (prefix.field, file)."""

    def __init__(self, sink, prefix):
        self.sink, self.prefix = sink, prefix

    def add(self, item):
        self.sink.add((f'{self.prefix}.{item[0]}', item[1]))


def reads(result, prefix):
    """(fields, files) a ``trace_reads`` result shows read under the entry ``prefix``: the fields read by attribute or
    consumed by an equation, and the repository files that read or consumed them."""
    fields, files = set(), set()
    head = prefix + '.'
    for label, file in result['accessed']:
        if label.startswith(head):
            fields.add(label[len(head):])
            if file != '<outside>':
                files.add(file)
    wanted = 0
    for k, label in enumerate(result['labels']):
        if label.startswith(head) or label == prefix:
            wanted |= 1 << k
    for file, mask in result['files'].items():
        if mask & wanted:
            for k, label in enumerate(result['labels']):
                if mask >> k & 1 and label.startswith(head):
                    fields.add(label[len(head):])
            if file != '<outside>':
                files.add(file)
    return fields, files


# ------------------------------------------------------------------------------------------------ the build

@contextmanager
def watch_build(root=ROOT):
    """Record what building tables and games touches in the repository: ``seen['functions']`` the files of every
    repository function that ran, ``seen['data']`` every repository file opened, ``seen['scripts']`` every repository
    file passed to a subprocess. Module bodies, and functions they call while a module is being imported, are not
    counted: what an import runs depends on which modules were imported before, not on what the build does."""
    seen = dict(functions=set(), data=set(), scripts=set())
    root = Path(root).resolve()
    state = _AUDIT.setdefault('state', dict(active=None))
    state['active'] = (seen, root)
    if not _AUDIT.get('installed'):
        sys.addaudithook(_audit)
        _AUDIT['installed'] = True
    monitoring = getattr(sys, 'monitoring', None)
    tool = None
    if monitoring is not None:
        for candidate in (4, 3, 2, 1):
            if monitoring.get_tool(candidate) is None:
                tool = candidate
                break
    if tool is not None:
        monitoring.use_tool_id(tool, 'table_gate_rule')
        monitoring.restart_events()

        def start(code, offset):
            if not code.co_flags & 0x1:     # CO_OPTIMIZED: functions, not module or class bodies
                return monitoring.DISABLE
            rel = _repository_file(code.co_filename, root)
            if rel is None:
                return monitoring.DISABLE
            if _importing(sys._getframe(1)):
                return None                 # run by an import, not by the build: look again at its next call
            seen['functions'].add(rel)
            return monitoring.DISABLE
        monitoring.register_callback(tool, monitoring.events.PY_START, start)
        monitoring.set_events(tool, monitoring.events.PY_START)
        try:
            yield seen
        finally:
            monitoring.set_events(tool, 0)
            monitoring.register_callback(tool, monitoring.events.PY_START, None)
            monitoring.free_tool_id(tool)
            state['active'] = None
    else:
        codes = {}

        def profile(frame, event, arg):
            if event == 'call':
                code = frame.f_code
                if code not in codes and code.co_flags & 0x1:
                    rel = _repository_file(code.co_filename, root)
                    if rel is not None and not _importing(frame.f_back):
                        codes[code] = True
                        seen['functions'].add(rel)
        previous = sys.getprofile()
        sys.setprofile(profile)
        try:
            yield seen
        finally:
            sys.setprofile(previous)
            state['active'] = None


_AUDIT = {}


def _importing(frame):
    """Whether ``frame`` runs inside an import (a module body executing under importlib)."""
    while frame is not None:
        if frame.f_code.co_filename.startswith('<frozen importlib'):
            return True
        frame = frame.f_back
    return False


def _audit(event, args):
    state = _AUDIT.get('state')
    active = state and state['active']
    if not active:
        return
    seen, root = active
    try:
        if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)) and os.path.isfile(args[0]):
            # Regular files only: the import system also tries to open path entries that are missing directories
            # (zipimport), and those are neither data nor scripts. A bytes path counts like a str one.
            rel = _relative(os.fsdecode(args[0]), root)
            if rel is not None and not rel.endswith('.pyc') and '__pycache__' not in rel:
                seen['data'].add(rel)
        elif event == 'subprocess.Popen' and len(args) > 1:
            for a in args[1] or ():
                if isinstance(a, (str, bytes, os.PathLike)) and os.path.isfile(a):
                    rel = _relative(os.fsdecode(a), root)
                    if rel is not None:
                        seen['scripts'].add(rel)
    except Exception:   # noqa: BLE001 - an audit hook must never raise
        pass


def build_files(seen, *, imported_only=()):
    """The repository files a ``watch_build`` record touched: functions run, data opened (Python sources read by an
    import excluded) and scripts run."""
    data = {p for p in seen['data'] if not p.endswith('.py')}
    return set(seen['functions']) | data | set(seen['scripts'])


def build_data(seen):
    """The repository files that are not Python modules a ``watch_build`` record opened or ran (data and scripts)."""
    return ({p for p in seen['data'] if not p.endswith('.py')} | set(seen['scripts'])) - set(seen['functions'])


def imported_files(root=ROOT):
    """The repository files of every module this interpreter has imported."""
    found = set()
    for module in list(sys.modules.values()):
        filename = getattr(module, '__file__', None)
        rel = _repository_file(filename, root) if filename else None
        if rel is not None and (Path(root) / rel).is_file():
            found.add(rel)
    return found
