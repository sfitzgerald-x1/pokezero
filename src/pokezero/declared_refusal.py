"""What a caller with no declared route refuses: declared operation, from any one side, by the presence of its key.

Some callers are not adapted to a declared set source, mechanics revision or calculator commitment (the staged CPU
progress evaluator, the final-arm endpoint). They refuse declared operation by name, before they build an actor or
accept a stored result, rather than run it on the undeclared path. A declaration counts from ANY one side alone: the
run's own declaration, its runtime document, the actor archive's own metadata, or a persisted result's recipe.

The test is the PRESENCE of a declaration key, not its validity: an orphan lineage digest (``set_source_sha256``
without a name), an unregistered name or a malformed value are all declarations, and all refused. An undeclared
document carries none of these keys, so it passes unchanged.

An archive's metadata is read from bytes the caller has already read and bound by the digest it carries (never from a
second read of the path), so the declarations checked are those of the bytes the digest names.
"""
from __future__ import annotations

import hashlib
import io
import json

from .mechanics_revision import KEY as MECHANICS_KEY
from .set_source import KEY as SOURCE_KEY, SHA_KEY as SOURCE_SHA_KEY
from .v5_calc_model import METADATA_KEY as CALC_LAYER_KEY

CALC_COMMITMENT_KEY = 'v5_calc_sha256'
# The run declaration: set source, its lineage digest (an orphan counts), mechanics revision, calculator commitment.
RUN_KEYS = (SOURCE_KEY, SOURCE_SHA_KEY, MECHANICS_KEY, CALC_COMMITMENT_KEY)
# The runtime document: its set source entry ({name, root}) and its mechanics revision.
RUNTIME_KEYS = (SOURCE_KEY, MECHANICS_KEY)
# An actor archive's metadata, and a recipe that records what was served: the run keys and the calculator layer.
ARCHIVE_KEYS = (SOURCE_KEY, SOURCE_SHA_KEY, MECHANICS_KEY, CALC_LAYER_KEY, CALC_COMMITMENT_KEY)

# numpy reads an .npz (and so an archive's metadata_json) only from a zip; a file without this prefix carries no
# metadata any archive reader can find.
_ZIP_PREFIX = b'PK\x03\x04'


def declared_keys(document, keys, *, context):
    """The declaration keys among ``keys`` that ``document`` carries, in ``keys``' order; () when undeclared.
    ``document`` must be exactly a dict (a JSON object) before anything is looked up in it."""
    if type(document) is not dict:
        raise ValueError(f'{context}: a declaration is read from a JSON object, not {type(document).__name__}')
    return tuple(key for key in keys if key in document)


def bound_archive_metadata(blob, sha256, *, context):
    """An actor archive's metadata, parsed from ``blob`` after checking that ``blob`` is exactly the bytes ``sha256``
    names."""
    if type(blob) is not bytes:
        raise ValueError(f'{context}: archive bytes are exactly bytes, not {type(blob).__name__}')
    if type(sha256) is not str:
        raise ValueError(f'{context}: the archive digest is exactly a str, not {type(sha256).__name__}')
    actual = hashlib.sha256(blob).hexdigest()
    if actual != sha256:
        raise ValueError(f'{context}: the archive bytes hash to {actual}, not the bound {sha256}')
    return archive_metadata(blob, context=context)


def archive_metadata(blob, *, context):
    """An actor archive's metadata, parsed from ``blob``: bytes the CALLER has just read once and checked against the
    digest it carries (bound_archive_metadata does both). A file that is not a zip carries no metadata any archive
    reader can find: {}."""
    if type(blob) is not bytes:
        raise ValueError(f'{context}: archive bytes are exactly bytes, not {type(blob).__name__}')
    if not blob.startswith(_ZIP_PREFIX):
        return {}
    import numpy as np
    with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
        metadata = json.loads(archive['metadata_json'].tobytes())
    if type(metadata) is not dict:
        raise ValueError(f'{context}: archive metadata is a JSON object, not {type(metadata).__name__}')
    return metadata
