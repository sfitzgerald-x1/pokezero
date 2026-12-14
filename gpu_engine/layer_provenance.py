"""Proven pre-layer provenance of a declared fused run's actor archives.

A declared run (a set source or a mechanics revision) that commits a v5 calculator (``v5_calc_sha256``) or declares a
set-posterior law loads actor archives that must carry that layer, equal to the run's. The only exception is an
archive whose provenance is PROVEN to predate the layer:

- the reference run's iteration -1 initializer, when the reference run's declaration declares no such layer. This
  module reads that declaration itself, bound by the digest its journal's RUN_STARTED event records, and finds the
  initializer in that journal;
- a cooldown parent's own archives (its snapshot, which the child renumbers -1 as its first, and the history the
  child inherits), when the parent's run declaration declares no such layer. This module reads that declaration
  itself, bound by the digest the parent's state records. A chained parent's ancestor is proved the same way, from
  the ancestor's own declaration.

A branch restart shares its source's declaration, so a source archive is never pre-layer for a layer the run itself
declares: it is not in any proof. Own-run snapshots are never in a proof.

Pre-calculator and pre-law are separate proofs: an archive may predate one layer and not the other. A proof is built
only here, from declarations this module reads, and its content is held in a module-private record keyed by the
proof object's identity. The object carries nothing a caller could change; ``admits`` answers from the private record
only. ``gpu_engine.v5_model.load`` takes such a proof and nothing else.
"""
from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

CALCULATOR = 'calculator'
LAW = 'law'
LAYERS = (CALCULATOR, LAW)
ARCHIVE = 'archive'
CHECKPOINT = 'checkpoint'
KINDS = (ARCHIVE, CHECKPOINT)

_SEAL = object()
_RECORDS = {}   # id(proof) -> (proof, {(kind, sha256): (frozenset of layers it predates, role, origin)})


class LayerProvenance:
    """A proof of pre-layer provenance. Opaque: its content lives in this module's private record."""
    __slots__ = ()

    def __init__(self, seal):
        if seal is not _SEAL:
            raise ValueError('layer provenance is built only from verified run declarations (gpu_engine.layer_provenance)')

    def __repr__(self):
        return 'LayerProvenance(<private>)'

    def __reduce__(self):
        raise TypeError('layer provenance does not travel')


def _proof(entries):
    proof = LayerProvenance(_SEAL)
    # The record holds the proof itself, so its identity is never reused while the record exists.
    _RECORDS[id(proof)] = (proof, MappingProxyType(dict(entries)))
    return proof


def _record(proof, *, context):
    held = _RECORDS.get(id(proof)) if type(proof) is LayerProvenance else None
    if held is None or held[0] is not proof:
        raise ValueError(f'{context}: not a verified layer provenance')
    return held[1]


def check(proof, *, context='layer provenance'):
    """Refuse anything but a proof this module built."""
    _record(proof, context=context)
    return proof


def admits(proof, sha256, layer, *, kind=ARCHIVE, context='layer provenance'):
    """Whether the archive (or, kind=CHECKPOINT, the checkpoint) with this digest is proven to predate ``layer``."""
    record = _record(proof, context=context)
    if (type(sha256) is not str or type(layer) is not str or layer not in LAYERS
            or type(kind) is not str or kind not in KINDS):
        raise ValueError(f'{context}: a sha256 str, a layer name ({", ".join(LAYERS)}) and a kind ({", ".join(KINDS)}) '
                         f'are required')
    entry = record.get((kind, sha256))
    return entry is not None and layer in entry[0]


# The loads each proven role may stand for: the reference initializer only as a run's first (iteration -1) actor; a
# cooldown parent's archive as the child's first (the parent snapshot renumbered -1) or as inherited history.
_ROLE_LOADS = MappingProxyType({'initializer': frozenset({'first'}), 'cooldown parent': frozenset({'first', 'inherited'})})
LOADS = ('first', 'inherited', 'own')


def for_roles(proof, loads, *, context='layer provenance'):
    """A new proof keeping only the archives whose proven role stands for EVERY load in ``loads`` (a frozenset of
    'first', 'inherited' and 'own': all the roles one digest holds in the run now). An 'own' load (a snapshot of this
    run, or of a branch source, which shares this run's declaration) keeps nothing, so a digest never inherits the more
    permissive of two roles."""
    record = _record(proof, context=context)
    if type(loads) is not frozenset or not loads or any(type(load) is not str or load not in LOADS for load in loads):
        raise ValueError(f'{context}: the loads are a non-empty frozenset of {", ".join(LOADS)}')
    return _proof({key: entry for key, entry in record.items() if loads <= _ROLE_LOADS[entry[1]]})


def pre_layers(declaration, *, context):
    """The layers a run declaration does NOT declare: CALCULATOR when it carries no ``v5_calc_sha256`` (or ``v5_calc``),
    LAW when it carries no set-posterior law declaration."""
    from pokezero import posterior_law_flag as law
    if type(declaration) is not dict:
        raise ValueError(f'{context}: a run declaration is a JSON object')
    layers = set()
    if 'v5_calc_sha256' not in declaration and 'v5_calc' not in declaration:
        layers.add(CALCULATOR)
    if law.KEY not in declaration and law.SHA_KEY not in declaration:
        layers.add(LAW)
    return frozenset(layers)


def _absent_layers(payload):
    """The layers a checkpoint payload carries neither the declaration nor the tables of."""
    from pokezero import posterior_law_flag as law, v5_calc_model as v5_layer
    metadata = payload.get('metadata', {}) if type(payload) is dict else None
    if type(metadata) is not dict:
        raise ValueError('layer provenance: a checkpoint payload and its metadata are exactly dicts')
    layers = set()
    if v5_layer.METADATA_KEY not in metadata and v5_layer.TABLES_KEY not in payload:
        layers.add(CALCULATOR)
    if law.KEY not in metadata and law.SHA_KEY not in metadata:
        layers.add(LAW)
    return frozenset(layers)


def _initializer(run, path, sha256, *, context):
    """(run declaration, the layers proven absent from the run's verified untrained iteration -1 initializer): the
    journal binds the declaration (RUN_STARTED) and exactly one iteration -1 CHECKPOINT with this path and digest, whose
    bytes, recipe and counters are verified; the checkpoint is untrained. A layer is proven absent when the declaration
    does not declare it, or when that untrained checkpoint carries none of it (an untrained iteration -1 model predates
    every layer; the run adds its own)."""
    from pokezero.checkpoint_self_moves import run_checkpoint, verified_run
    _, declaration, _ = verified_run(run)
    checked, _, _ = run_checkpoint(run, path, sha256, iteration=-1)
    metadata = checked.metadata
    section = checked.payload.get('v2')
    if (type(metadata.get('steps')) is not int or type(metadata.get('rows')) is not int
            or metadata['steps'] != 0 or metadata['rows'] != 0 or metadata.get('progress') is not None
            or section is not None and (type(section) is not dict or section.get('steps') != 0
                                        or section.get('rows') != 0 or section.get('cursor') is not None)):
        raise ValueError(f'{context}: an untrained iteration -1 initializer is required')
    return declaration, pre_layers(declaration, context=context) | _absent_layers(checked.payload)


def of_initializer_checkpoint(run, checkpoint, *, expected_declaration_sha256):
    """The proof for exporting a run's own iteration -1 initializer (v5_run.Store.snapshot): ``checkpoint`` is the
    CHECKPOINT record the store emitted; the run's journal must bind the declaration whose digest the store's plan has
    (``expected_declaration_sha256``). Key: the checkpoint digest, role 'initializer'."""
    from pokezero.checkpoint_self_moves import _sha
    context = 'initializer provenance'
    if (type(checkpoint) is not dict or type(checkpoint.get('iteration')) is not int or checkpoint['iteration'] != -1
            or type(checkpoint.get('path')) is not str or type(checkpoint.get('sha256')) is not str):
        raise ValueError(f'{context}: the checkpoint record is the iteration -1 CHECKPOINT dict')
    if type(expected_declaration_sha256) is not str:
        raise ValueError(f"{context}: the plan's declaration sha256 str is required")
    declaration, layers = _initializer(run, checkpoint['path'], checkpoint['sha256'], context=context)
    if _sha(declaration) != expected_declaration_sha256:
        raise ValueError(f"{context}: the run's journal binds another declaration than the plan's")
    return _proof({(CHECKPOINT, checkpoint['sha256']): (layers, 'initializer', 'run journal')})


def of_reference_run(run, first):
    """The proof for a run with no parent: the reference run's iteration -1 initializer archive ``first``, which must be
    exactly the journal's iteration -1 SNAPSHOT, with archive bytes hashing to it, over the verified untrained
    initializer checkpoint (``_initializer``)."""
    from pokezero.checkpoint_self_moves import _snapshot, verified_run
    from pokezero.v5_run import Snapshot
    context = 'reference provenance'
    if type(first) is not Snapshot or type(first.iteration) is not int or first.iteration != -1:
        raise ValueError(f'{context}: the typed iteration -1 initializer snapshot is required')
    root, _, events = verified_run(run)
    initial = [event['payload'] for event in events
               if event.get('kind') == 'SNAPSHOT' and event['payload'].get('iteration') == -1]
    if len(initial) != 1 or Snapshot(**initial[0]) != first:
        raise ValueError(f"{context}: the initializer is not the reference run journal's iteration -1 snapshot")
    archive = (root / first.archive).resolve()
    if not archive.is_relative_to(root) or _snapshot(archive)[1] != first.archive_sha256:
        raise ValueError(f"{context}: the initializer archive is not the journal's")
    _, layers = _initializer(run, first.checkpoint, first.checkpoint_sha256, context=context)
    # The initializer's archive and the untrained checkpoint it was exported from, both journal-bound to the snapshot.
    return _proof({(ARCHIVE, first.archive_sha256): (layers, 'initializer', 'reference run'),
                   (CHECKPOINT, first.checkpoint_sha256): (layers, 'initializer', 'reference run')})


def _parent_entries(root, *, declaration_fallback=None, ancestor_root=None):
    from pokezero import v2_fused_state
    from pokezero.v5_deferred_evaluation import read_evaluation_declaration
    from pokezero.v5_run import Snapshot
    root = Path(root).resolve()
    state = v2_fused_state.read_state(root, include_full_reports=False)
    declaration = read_evaluation_declaration(root, state['declaration_sha256'], fallback=declaration_fallback)
    layers = pre_layers(declaration, context='cooldown parent declaration')
    # The parent's own archives: every committed snapshot after its initializer (the child's first and its history).
    entries = {}
    for payload in state['snapshots'][1:]:
        snapshot = Snapshot(**payload)
        # each committed snapshot's archive and the checkpoint it was exported from (the state binds both)
        entries[(ARCHIVE, snapshot.archive_sha256)] = (layers, 'cooldown parent', str(root))
        entries[(CHECKPOINT, snapshot.checkpoint_sha256)] = (layers, 'cooldown parent', str(root))
    if state.get('cooldown_parent') is not None:
        if ancestor_root is None:
            raise ValueError('cooldown parent provenance: a parent that is itself a fork needs its ancestor output')
        for key, (older, role, origin) in _parent_entries(ancestor_root).items():
            # an archive in both (none is expected) is proven to predate only what both declarations prove
            entries[key] = (older & entries[key][0], role, origin) if key in entries else (older, role, origin)
    return entries


def of_parent(root, *, declaration_fallback=None, ancestor_root=None):
    """The proof for a cooldown child: its parent's own archives (the parent snapshot the child renumbers -1 and the
    history it inherits), from the parent's run declaration (read here, bound by the digest its state records), and a
    chained parent's ancestor's from the ancestor's."""
    return _proof(_parent_entries(root, declaration_fallback=declaration_fallback, ancestor_root=ancestor_root))
