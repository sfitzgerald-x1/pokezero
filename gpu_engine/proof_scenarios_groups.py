"""Re-envelope one authored Gen 3 group scenario file into the document the converter accepts (gen3-PV8).

The converter (:mod:`gpu_engine.proof_scenarios`, ``schema_errors``) reads ONE document whose top-level keys are
``proof_scenarios.TOP_KEYS``: ``schema``, ``note``, ``simulator_commit``, ``format``, ``defaults``, ``macros``,
``team_library``, ``lead_library``, ``shapes``, ``family_meta`` and ``families``. The group files use two other
layouts:

* bare: ``_meta`` (the authors' envelope copy, notes, library additions and ``family_meta``), ``_findings`` and every
  family id at the top level;
* half-enveloped: the envelope keys and ``family_meta`` at the top level, with ``_meta`` / ``_findings`` beside them
  and the family ids still at the top level instead of under ``families``.

:func:`assemble` re-envelopes one group against a base document (the pilot). It does not rewrite any lane, plan row,
macro body or team. Anything that needs more than re-enveloping is left for ``proof_scenarios.validate`` to name.

Rules. Each refusal raises :class:`GroupAssemblyError`, which lists every finding as ``CODE: detail``.

1. Envelope values. For each of ``schema``, ``format``, ``simulator_commit``, ``defaults``, ``macros``,
   ``team_library``, ``lead_library`` and ``shapes``, the group's value is read from its top level, or else from
   ``_meta`` under the same name. If both are present and differ, the group is refused (``GROUP_ENVELOPE_AMBIGUOUS``).
   A ``schema``, ``format`` or ``simulator_commit`` that differs from the base is refused
   (``GROUP_ENVELOPE_MISMATCH``). If an object-valued key is given as a non-object (``"macros": "as the pilot"``), it
   is treated as a pointer to the base: the base value is used and ``GROUP_ENVELOPE_POINTER`` is recorded.
2. Libraries (``macros``, ``team_library``, ``lead_library``, ``shapes``) hold the base's entries plus the group's. The
   group's entries come from the library itself and from the addition keys in LIBRARY_ADDITION_KEYS (at the top level
   or in ``_meta``). If one name maps to two different values, the group is refused
   (``GROUP_LIBRARY_CONFLICT: <library>.<name>``) unless the caller resolves that name explicitly with
   ``resolutions={'<library>.<name>': 'base' | 'group'}``; the value not kept is recorded in ``note.resolved_away``.
   A name the group adds is kept. A library key that starts with ``_`` is an author's note: it goes to the note, not
   into the library. So does (gen3-PV9) a group entry that cannot be a set, bench, shape or macro
   (:func:`is_library_note`) when no lane references it (:func:`library_references`): it moves to
   ``note.library_notes`` (``GROUP_LIBRARY_NOTE_MOVED``). A referenced entry stays and is refused as before.
3. Families. A top-level key is a family id when it is not an envelope key, not ``note`` / ``family_meta`` /
   ``families``, not an addition key, does not start with ``_``, and its value is an object of lanes. A family moves
   under ``families`` unchanged. Any other such key is carried in the note (``GROUP_TOP_KEY_NOT_FAMILY``). A
   top-level ``families`` object is merged in; an id present in both places is refused (``GROUP_FAMILY_DUPLICATE``).
4. ``family_meta`` is collected from the top level, from ``_meta.family_meta``, and from a ``_meta`` /
   ``family_meta`` object inside a family. That object is removed from the family; no lane is touched. Which objects
   under those reserved keys are metas is decided by :func:`in_family_meta_kind` (gen3-PV10): a family-meta
   ``impossible`` LIST is a meta marker, an ``impossible`` STR (the impossible-lane entry) a lane marker. A lane-shaped
   object stays in the family (``GROUP_IN_FAMILY_META_IS_LANE``); one with both lane and meta markers is refused
   (``GROUP_META_AMBIGUOUS``). Two different metas for one id are refused (``GROUP_META_CONFLICT``).
   A meta key that starts with ``_`` and is not a converter
   sentinel goes to the note. A family with no meta is NOT given one: ``FAMILY_META_MISSING`` is recorded, and the
   converter reports META_MISSING. A meta whose id is not a family goes to the note (``FAMILY_META_ORPHAN``).
5. ``_meta`` and ``_findings`` are kept in ``note``. The converter's schema allows a ``note`` that is a str or an object
   and never reads it for identity (proof_scenarios.schema_errors), so the output ``note`` is an object (NOTE_SCHEMA). It carries the
   base note, the group's top-level note, ``_meta``, ``_findings``, every other ``_`` top-level key, the moved notes and
   the assembly findings. :func:`findings` returns ``_meta`` and ``_findings`` as a list for review.

Standard library only (plus gpu_engine.proof_scenarios, which is stdlib only); no JAX, no numpy.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from . import proof_scenarios as ps

NOTE_SCHEMA = 'pokezero.proof_scenarios.group_assembly_note.v1'

ENVELOPE_KEYS = ('schema', 'format', 'simulator_commit', 'defaults', 'macros', 'team_library', 'lead_library',
                 'shapes')
MATCH_KEYS = ('schema', 'format', 'simulator_commit')          # a group value must equal the base's
LIBRARY_KEYS = ('macros', 'team_library', 'lead_library', 'shapes')
# Addition keys the group authors used (top level or _meta). Their entries join the named library.
LIBRARY_ADDITION_KEYS = {
    'team_library': ('team_library_additions', 'team_library_ext'),
    'shapes': ('shapes_added', 'shapes_additions', 'shapes_ext'),
}
ADDITION_KEYS = frozenset(k for keys in LIBRARY_ADDITION_KEYS.values() for k in keys)
NOT_FAMILY_KEYS = frozenset(ENVELOPE_KEYS) | {'note', 'family_meta', 'families'} | ADDITION_KEYS
IN_FAMILY_META_KEYS = ('_meta', 'family_meta')                 # meta kept inside a family body
# Keys only a family meta can hold (never a lane or impossible-lane key): their presence marks a meta (gen3-PV10).
META_ONLY_KEYS = frozenset((set(ps.META_KEYS) | set(ps.META_ANNOTATION_KEYS) | set(ps.META_KEYS_UNSUPPORTED))
                           - set(ps.LANE_KEYS) - set(ps.IMPOSSIBLE_KEYS))
NOTE_SOURCE_KEYS = ('_meta', '_findings')
RESOLUTION_CHOICES = ('base', 'group')


class GroupAssemblyError(ValueError):
    """The group cannot be re-enveloped without a choice. ``errors`` lists every finding as ``CODE: detail``."""

    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__('; '.join(self.errors))


# ---- Helpers ---------------------------------------------------------------------------------------------------------

def _is_str(value) -> bool:
    return type(value) is str


def _underscore(key) -> bool:
    return _is_str(key) and key.startswith('_')


def _is_family(value) -> bool:
    """An object of lanes: every value whose key does not start with ``_`` is an object."""
    return type(value) is dict and all(type(v) is dict for k, v in value.items() if not _underscore(k))


def in_family_meta_kind(value) -> str:
    """What an object under a reserved in-family meta key (IN_FAMILY_META_KEYS) is (gen3-PV10):

    * ``'not_object'``: not a dict; left in the family for the converter to name.
    * ``'lane'``: lane-shaped and not meta-shaped: a lane marker (any of ``proof_scenarios.LANE_REQUIRED``, a
      ``reason``, or an ``impossible`` that is a str: the impossible-LANE entry) and no meta marker. Left in the family
      untouched (GROUP_IN_FAMILY_META_IS_LANE); the converter names the reserved name.
    * ``'meta'``: no lane marker. Moved to ``family_meta``. An ``impossible`` that is a list is the family-meta
      ``impossible`` list (order cells recorded unreachable), a meta marker, never a lane.
    * ``'ambiguous'``: both a lane marker and a meta marker (a META_ONLY_KEYS key or an ``impossible`` list), or an
      ``impossible`` that is neither a str nor a list. Refused (GROUP_META_AMBIGUOUS)."""
    if type(value) is not dict:
        return 'not_object'
    imp_type = type(value['impossible']) if 'impossible' in value else None
    if imp_type is not None and imp_type not in (str, list):
        return 'ambiguous'
    lane_marker = imp_type is str or 'reason' in value or any(k in value for k in ps.LANE_REQUIRED)
    meta_marker = imp_type is list or any(k in META_ONLY_KEYS for k in value)
    if lane_marker and meta_marker:
        return 'ambiguous'
    return 'lane' if lane_marker else 'meta'


def _group_value(group: dict, meta: dict, key: str, errors: list) -> tuple:
    """(present, value) of one envelope key: the group's top level first, else its ``_meta``."""
    in_top, in_meta = key in group, key in meta
    if in_top and in_meta and group[key] != meta[key]:
        errors.append(f'GROUP_ENVELOPE_AMBIGUOUS: {key}: the top level and _meta give different values')
    if in_top:
        return True, group[key]
    if in_meta:
        return True, meta[key]
    return False, None


def _lanes(families: dict):
    """(family id, lane name, lane) of every lane-like object in the families (an in-family meta is not a lane)."""
    for fid, body in families.items():
        if type(body) is not dict:
            continue
        for name, lane in body.items():
            if _underscore(name) or name in IN_FAMILY_META_KEYS or type(lane) is not dict:
                continue
            yield fid, name, lane


def library_references(families: dict, defaults) -> dict:
    """Every library name a lane (or the defaults) can use, per library: lead_library <- lane p1 / p2 strings;
    team_library <- lane b1 / b2 and defaults.bench; shapes <- lane sh; macros <- lane plan strings (a plan names a
    macro instance, never a template, so a macro key is referenced only when a plan string equals it)."""
    refs = {lib: set() for lib in LIBRARY_KEYS}
    for _, _, lane in _lanes(families):
        for key, lib in (('p1', 'lead_library'), ('p2', 'lead_library'), ('b1', 'team_library'),
                         ('b2', 'team_library'), ('sh', 'shapes')):
            if _is_str(lane.get(key)):
                refs[lib].add(lane[key])
        if type(lane.get('plan')) is list:
            refs['macros'].update(x for x in lane['plan'] if _is_str(x))
    if type(defaults) is dict and type(defaults.get('bench')) is list:
        refs['team_library'].update(x for x in defaults['bench'] if _is_str(x))
    return refs


def is_library_note(lib: str, name: str, value) -> bool:
    """True when the entry cannot be a set, a bench, a shape or a macro, so it can only be review text (gen3-PV9):
    team_library: not a list; shapes: not an object; macros: a key that is not a converter macro template (a macro
    body is always a str, so the key decides); lead_library: a str under a key that is not an alias documentation key
    (J:<moves>, Z:<moves>), not a converter note key (speeds_note) and not a parameterised alias definition
    (NAME:<moves>). Everything else stays in the library, where the converter checks it."""
    if lib == 'team_library':
        return type(value) is not list
    if lib == 'shapes':
        return type(value) is not dict
    if lib == 'macros':
        return name not in ps.MACRO_NAMES
    if lib == 'lead_library':
        return (_is_str(value) and name not in ps.ALIAS_DOC_KEYS and name not in ps.LEAD_LIBRARY_NOTE_KEYS
                and not ps.is_alias_definition_key(name))
    return False


def _merge_library(lib, base_value, parts, resolutions, used, errors, notes, refs=frozenset(), found=None,
                   resolved_away=None) -> dict:
    """The base library plus every group part. A different value under one name is refused unless resolved. A group
    entry that :func:`is_library_note` and that no lane references moves to the note (GROUP_LIBRARY_NOTE_MOVED); a
    referenced one stays, so the converter (or a conflict) still names it."""
    found = found if found is not None else []
    resolved_away = resolved_away if resolved_away is not None else {}
    out = copy.deepcopy(base_value) if type(base_value) is dict else {}
    seen = {}                                                    # name -> (source, value), from the group
    for source, part in parts:
        for name, value in part.items():
            if _underscore(name):
                notes.setdefault(lib, {})[f'{source}.{name}'] = copy.deepcopy(value)
                continue
            if name not in refs and is_library_note(lib, name, value):
                notes.setdefault(lib, {})[f'{source}.{name}'] = copy.deepcopy(value)
                found.append(f'GROUP_LIBRARY_NOTE_MOVED: {lib}.{name}: not a {lib} entry and no lane references it; '
                             f'carried in note.library_notes.{lib}')
                continue
            ref = f'{lib}.{name}'
            if name in seen:
                if seen[name][1] != value:
                    errors.append(f'GROUP_LIBRARY_CONFLICT: {ref} ({seen[name][0]} and {source} differ inside the '
                                  'group)')
                continue
            seen[name] = (source, value)
            if name in out and out[name] != value:
                choice = resolutions.get(ref)
                if choice not in RESOLUTION_CHOICES:
                    errors.append(f'GROUP_LIBRARY_CONFLICT: {ref}')
                    continue
                used.add(ref)
                # The losing text is review material (often the group's sim citations): kept, never used.
                resolved_away[ref] = {'kept': choice, 'base': copy.deepcopy(out[name]),
                                      'group': copy.deepcopy(value), 'group_source': source}
                if choice == 'base':
                    continue
            out[name] = copy.deepcopy(value)
    return out


# ---- Assembly --------------------------------------------------------------------------------------------------------

def assemble(base: dict, group: dict, *, resolutions: dict | None = None) -> dict:
    """One group -> one document in the pilot's envelope that holds exactly the group's families. Pure and
    deterministic: neither input is modified, and the same inputs give the same document. Raises GroupAssemblyError."""
    if type(base) is not dict:
        raise GroupAssemblyError(['BASE_MALFORMED: the base document must be a JSON object'])
    if type(group) is not dict:
        raise GroupAssemblyError(['GROUP_MALFORMED: the group document must be a JSON object'])
    resolutions = dict(resolutions or {})
    errors = [f'RESOLUTION_MALFORMED: {k!r}: {v!r} is not one of {RESOLUTION_CHOICES}'
              for k, v in resolutions.items() if v not in RESOLUTION_CHOICES]
    meta = group['_meta'] if type(group.get('_meta')) is dict else {}
    found, notes, used = [], {}, set()
    doc = {}

    # 1. schema / format / simulator_commit: the group's must equal the base's.
    for key in MATCH_KEYS:
        present, value = _group_value(group, meta, key, errors)
        if present and key in base and value != base[key]:
            errors.append(f'GROUP_ENVELOPE_MISMATCH: {key}: base {base[key]!r}, group {value!r}')
        elif present:
            doc[key] = copy.deepcopy(value)
        elif key in base:
            doc[key] = copy.deepcopy(base[key])

    # defaults: the group's object when it gives one, else the base's.
    present, value = _group_value(group, meta, 'defaults', errors)
    if present and type(value) is dict:
        doc['defaults'] = copy.deepcopy(value)
    else:
        if present:
            found.append('GROUP_ENVELOPE_POINTER: defaults: the group gives a non-object; the base value is used')
        if 'defaults' in base:
            doc['defaults'] = copy.deepcopy(base['defaults'])

    # 2. Libraries: base plus group, refusing an unresolved different value. The lanes' references are read first (from
    # the same family candidates as step 3) so that only an unreferenced note-like entry moves to the note.
    candidates = {k: v for k, v in group.items()
                  if k not in NOTE_SOURCE_KEYS and not _underscore(k) and k not in NOT_FAMILY_KEYS and _is_family(v)}
    if type(group.get('families')) is dict:
        candidates.update({f'families.{k}': v for k, v in group['families'].items()})
    refs = library_references(candidates, doc.get('defaults'))
    resolved_away = {}
    for lib in LIBRARY_KEYS:
        parts = []
        present, value = _group_value(group, meta, lib, errors)
        if present:
            if type(value) is dict:
                parts.append((lib, value))
            else:
                found.append(f'GROUP_ENVELOPE_POINTER: {lib}: the group gives a non-object; the base value is used')
        for add in LIBRARY_ADDITION_KEYS.get(lib, ()):
            for where, holder in (('', group), ('_meta.', meta)):
                if add not in holder:
                    continue
                if type(holder[add]) is dict:
                    parts.append((where + add, holder[add]))
                else:
                    found.append(f'GROUP_ADDITION_MALFORMED: {where}{add}: not an object; ignored')
        if parts:
            doc[lib] = _merge_library(lib, base.get(lib), parts, resolutions, used, errors, notes, refs[lib], found,
                                      resolved_away)
        elif lib in base:
            doc[lib] = copy.deepcopy(base[lib])

    # 3. Families: top-level family ids, plus a top-level families object.
    families, extra, other_underscore = {}, {}, {}
    for key, value in group.items():
        if key in NOTE_SOURCE_KEYS:
            continue
        if _underscore(key):
            other_underscore[key] = copy.deepcopy(value)
            continue
        if key in NOT_FAMILY_KEYS:
            continue
        if _is_family(value):
            families[key] = copy.deepcopy(value)
        else:
            extra[key] = copy.deepcopy(value)
            found.append(f'GROUP_TOP_KEY_NOT_FAMILY: {key}: not an object of lanes; carried in note.extra_top_keys')
    if 'families' in group:
        if type(group['families']) is not dict:
            errors.append('GROUP_FAMILIES_MALFORMED: a top-level families must be an object of families')
        else:
            for fid, lanes in group['families'].items():
                if fid in families:
                    errors.append(f'GROUP_FAMILY_DUPLICATE: {fid}: both a top-level family and a families entry')
                else:
                    families[fid] = copy.deepcopy(lanes)

    # 4. family_meta: wherever the group keeps it, moved to where the converter reads it.
    metas, sources = {}, {}

    def put(fid, value, source):
        if fid in metas:
            if metas[fid] != value:
                errors.append(f'GROUP_META_CONFLICT: {fid}: {sources[fid]} and {source} differ')
            return
        metas[fid] = copy.deepcopy(value)
        sources[fid] = source

    for source, holder in (('family_meta', group.get('family_meta')), ('_meta.family_meta', meta.get('family_meta'))):
        if holder is None:
            continue
        if type(holder) is not dict:
            errors.append(f'GROUP_META_MALFORMED: {source}: must be an object')
            continue
        for fid, value in holder.items():
            put(fid, value, source)
    for fid, body in families.items():
        if type(body) is not dict:
            continue
        for key in IN_FAMILY_META_KEYS:
            if key not in body:
                continue
            kind = in_family_meta_kind(body[key])
            if kind == 'meta':
                put(fid, body.pop(key), f'families.{fid}.{key}')
            elif kind == 'ambiguous':
                errors.append(f'GROUP_META_AMBIGUOUS: families.{fid}.{key}: holds both lane and family-meta markers '
                              '(or an impossible that is neither a lane str nor a meta list)')
            elif kind == 'lane':
                found.append(f'GROUP_IN_FAMILY_META_IS_LANE: families.{fid}.{key}: lane-shaped; left in the family '
                             'untouched for the converter to name')

    family_meta, meta_notes, orphans = {}, {}, {}
    for fid, value in metas.items():
        if fid in ps.SENTINEL_KEYS:
            family_meta[fid] = value
        elif _underscore(fid):
            meta_notes[fid] = value
            found.append(f'FAMILY_META_NOTE_MOVED: {fid}: carried in note.family_meta_notes')
        elif fid not in families:
            orphans[fid] = value
            found.append(f'FAMILY_META_ORPHAN: {fid}: no such family; carried in note.orphan_family_meta')
        else:
            family_meta[fid] = value
    for fid in families:
        if fid not in ps.SENTINEL_KEYS and fid not in family_meta:
            found.append(f'FAMILY_META_MISSING: families.{fid}: the group carries no meta for it; none is invented')

    listed = meta.get('families')
    if type(listed) is list and all(_is_str(x) for x in listed):
        for fid in listed:
            if fid not in families:
                found.append(f'FAMILY_LISTED_NOT_AUTHORED: {fid}: in _meta.families, not authored')
        for fid in families:
            if fid not in ps.SENTINEL_KEYS and fid not in listed:
                found.append(f'FAMILY_AUTHORED_NOT_LISTED: {fid}: authored, not in _meta.families')

    for ref in sorted(set(resolutions) - used):
        if resolutions[ref] in RESOLUTION_CHOICES:
            found.append(f'RESOLUTION_UNUSED: {ref}: no conflict under that name')

    if errors:
        raise GroupAssemblyError(errors)

    # 5. The note: the authors' notes and findings, and what assembly did.
    note = {'schema': NOTE_SCHEMA}
    if 'note' in base:
        note['base_note'] = copy.deepcopy(base['note'])
    if 'note' in group:
        note['group_note'] = copy.deepcopy(group['note'])
    for key, out_key in (('_meta', 'group_meta'), ('_findings', 'group_findings')):
        if key in group:
            note[out_key] = copy.deepcopy(group[key])
    for out_key, value in (('group_underscore_keys', other_underscore), ('extra_top_keys', extra),
                           ('library_notes', notes), ('family_meta_notes', meta_notes),
                           ('orphan_family_meta', orphans)):
        if value:
            note[out_key] = value
    if used:
        note['resolutions'] = {ref: resolutions[ref] for ref in sorted(used)}
        note['resolved_away'] = {ref: resolved_away[ref] for ref in sorted(resolved_away)}
    note['assembly_findings'] = found
    doc['note'] = note
    doc['family_meta'] = family_meta
    doc['families'] = families
    return doc


def findings(group) -> list:
    """The group's ``_meta`` and ``_findings``, one entry each (a ``_findings`` list or object gives one entry per item),
    as ``{group, source, index, id, finding}`` for review. Empty when the group has neither."""
    if type(group) is not dict:
        return []
    meta = group.get('_meta')
    label = meta.get('group') if type(meta) is dict else None
    out = []
    if '_meta' in group:
        out.append({'group': label, 'source': '_meta', 'index': None, 'id': None, 'finding': copy.deepcopy(meta)})
    if '_findings' not in group:
        return out
    raw = group['_findings']
    if type(raw) is list:
        for i, item in enumerate(raw):
            fid = item.get('id') if type(item) is dict else None
            out.append({'group': label, 'source': '_findings', 'index': i, 'id': fid, 'finding': copy.deepcopy(item)})
    elif type(raw) is dict:
        for i, (key, item) in enumerate(raw.items()):
            out.append({'group': label, 'source': '_findings', 'index': i, 'id': key, 'finding': copy.deepcopy(item)})
    else:
        out.append({'group': label, 'source': '_findings', 'index': 0, 'id': None, 'finding': copy.deepcopy(raw)})
    return out


def assembly_findings(doc) -> list:
    """The non-refusal findings :func:`assemble` recorded in ``doc['note']``."""
    note = doc.get('note') if type(doc) is dict else None
    return list(note.get('assembly_findings', [])) if type(note) is dict else []


# ---- Files -----------------------------------------------------------------------------------------------------------

def _strict_load(path) -> dict:
    """Strict JSON (no duplicate key, no NaN / Infinity). Not validated: a group is not a valid document yet."""
    name = Path(path).name

    def pairs(items):
        out = {}
        for key, value in items:
            if key in out:
                raise GroupAssemblyError([f'JSON_DUPLICATE_KEY: {name}: {key!r} appears twice in one object'])
            out[key] = value
        return out

    def constant(text):
        raise GroupAssemblyError([f'JSON_NON_FINITE: {name}: {text} is not JSON'])

    return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=pairs, parse_constant=constant)


def assemble_path(base_path, group_path, *, resolutions: dict | None = None) -> dict:
    """:func:`assemble` over two files read strictly."""
    return assemble(_strict_load(base_path), _strict_load(group_path), resolutions=resolutions)


def dumps(doc) -> str:
    """Canonical text: sorted keys, 2-space indent, ASCII, trailing newline."""
    return json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + '\n'
