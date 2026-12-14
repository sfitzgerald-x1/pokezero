"""The set-posterior law declaration (workstream I, contract K3): one optional key, absent = off.

``set_posterior_law`` is 2 or 3 when declared, and absent (None) otherwise. Every document that records it (the run plan's
manifest, the declaration, the actor contract's identity and encoder masks, the trainer checkpoint's metadata, the actor
archive's metadata, a public posterior's serialisation) writes the key only when it is declared, so a law-off run's bytes,
hashes and fold binding are those of today. The law changes the fold (device belief update, host fold, lane weights), so
unlike ``self_moves`` it joins the encoder's fold-state binding when declared.

It is read independently of ``self_moves`` and of the calculator (``v5_calc``): no flag implies or refuses another.
Workstream P owns what the law does; this module owns only the declaration's values and their checks.
"""
from __future__ import annotations

KEY = 'set_posterior_law'
VERSIONS = (2, 3)


def check(value, *, context='set_posterior_law'):
    """``value`` as declared: None (off) or one of VERSIONS (a bool is refused)."""
    if value is None:
        return None
    if type(value) is not int or value not in VERSIONS:
        raise ValueError(f'{context}: set_posterior_law must be absent or one of {VERSIONS}, not {value!r}')
    return value


def write(document, value):
    """``document`` with the key added only when the law is declared (in place; returned for chaining)."""
    value = check(value)
    if value is not None:
        document[KEY] = value
    return document


def read(document, *, context='set_posterior_law'):
    """The declaration a document records: absent -> None; a present key must be a declared version."""
    if KEY not in document:
        return None
    value = document[KEY]
    if value is None:
        raise ValueError(f'{context}: a recorded set_posterior_law key must carry a version (absent = off)')
    return check(value, context=context)


def require_equal(recorded, expected, *, context):
    """Refuse a consumer whose law differs from the producer's (absent on both sides is equal)."""
    if check(recorded, context=context) != check(expected, context=context):
        raise ValueError(f'{context}: set_posterior_law {recorded!r} differs from the run\'s {expected!r}')


# The law hash (workstream P): set_posterior_law.law_sha256 binds the version, every law constant, the K1 prior hash and
# the source binding. A run's plan carries only the version; the hash is derived at run start and recorded beside the
# version in checkpoints and archives, written only when the law is declared (law off: no key, today's bytes).
SHA_KEY = 'set_posterior_law_sha256'


def declaration(version, *, prior_sha256, source_binding):
    """(version, law hash) for a declared law; (None, None) when off."""
    version = check(version)
    if version is None:
        return None, None
    from .set_posterior_law import law_sha256
    return version, law_sha256(law=version, prior_sha256=prior_sha256, source_binding=source_binding)


def _check_sha(value, *, context):
    if type(value) is not str or len(value) != 64 or any(ch not in '0123456789abcdef' for ch in value):
        raise ValueError(f'{context}: set_posterior_law_sha256 must be a lowercase sha256 hex digest')
    return value


def write_declaration(document, version, law_sha256):
    """``document`` with both keys added only when the law is declared (in place; returned for chaining). A declared
    version needs its hash, and the off state carries none."""
    version = check(version)
    if version is None:
        if law_sha256 is not None:
            raise ValueError('set_posterior_law_sha256 without a declared set_posterior_law')
        return document
    document[KEY] = version
    document[SHA_KEY] = _check_sha(law_sha256, context='set_posterior_law')
    return document


def read_declaration(document, *, context='set_posterior_law'):
    """(version, law hash) a document records: both absent -> (None, None); a present version requires its hash and a
    present hash requires its version."""
    version = read(document, context=context)
    if version is None:
        if SHA_KEY in document:
            raise ValueError(f'{context}: a recorded set_posterior_law_sha256 needs its set_posterior_law')
        return None, None
    if SHA_KEY not in document:
        raise ValueError(f'{context}: a declared set_posterior_law needs its set_posterior_law_sha256')
    return version, _check_sha(document[SHA_KEY], context=context)


def require_equal_declaration(recorded, expected, *, context):
    """Refuse a consumer whose (version, law hash) differs from the producer's (off on both sides is equal)."""
    if tuple(recorded) != tuple(expected):
        raise ValueError(f'{context}: set_posterior_law declaration {tuple(recorded)!r} differs from the run\'s '
                         f'{tuple(expected)!r}')


def run_declaration(version, set_source=None):
    """A run's (version, law hash), derived (never stored): the law over the run's K1 prior and the belief set source
    every collector encodes with. Undeclared set source: the frozen K1 prior (set_posterior_tables.K1_PRIOR_SHA256) and
    the champion contract's ``belief_set_source_hash``, which v5_worker checks against the loaded source. A declared
    set source (pokezero.set_source): its lineage's prior and source. (None, None) when the law is off."""
    if check(version) is None:
        return None, None
    from .set_source import law_inputs
    prior_sha256, source_binding = law_inputs(set_source)
    return declaration(version, prior_sha256=prior_sha256, source_binding=source_binding)
