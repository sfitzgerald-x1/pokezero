"""The runtime document and device preparation of a run declaring a set-source mixture.

A single-meta runtime names one set source, one constructor pool and one gender policy. A mixture runtime names one of
each per format, in the declaration's order, and one shared vocabulary document (shared_gen3_vocab). Everything else
(showdown checkout, versions, memory and precision policy) is the single-meta runtime's and is checked by the same code.

The plan has one ``pool_sha256``. For a mixture it is ``pool_binding``: the digest of every format's pool, in order.

A run too long to hold its pools names a segment manifest per format instead (``pool_segments``: ``gpu_engine.pool_segments``),
for every format or for none; its ``pool_sha256`` is then ``segment_binding``, the digest of every manifest.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
from typing import Any, Mapping

from . import set_source_mixture as mixtures

FORMATS_KEY = 'formats'
FORMAT_KEYS = ('format_id', 'set_source', 'root', 'constructor_pool', 'gender_policy')
SEGMENTS_KEY = 'pool_segments'
SEGMENTED_KEYS = ('format_id', 'set_source', 'root', SEGMENTS_KEY)
SHARED_KEYS = ('schema', 'source_commit', 'control_inventory', 'category_vocabulary', 'showdown', 'versions',
               'memory_policy', 'precision_policy', 'mechanics_revision', mixtures.SHA_KEY, FORMATS_KEY)
POOL_DOMAIN = 'pokezero.mixture_constructor_pools.v1'
SEGMENT_DOMAIN = 'pokezero.mixture_pool_segments.v1'
# Plan options whose tables are built for one set source. A mixture refuses them by name.
SINGLE_SOURCE_OPTIONS = ('set_source', 'v5_calc', 'damage_calc', 'set_posterior_narrowing')


def _refuse(message: str) -> mixtures.MixtureError:
    return mixtures.MixtureError(message)


def pool_binding(formats: Any) -> str:
    """One digest over every format's constructor pool: ``formats`` is the ordered (format id, pool sha256) list."""
    return _binding(POOL_DOMAIN, formats)


def segment_binding(formats: Any) -> str:
    """One digest over every format's segment manifest: the ordered (format id, manifest sha256) list. A manifest names
    every pool and gender policy file by digest, so this binds them all. It never equals a ``pool_binding``."""
    return _binding(SEGMENT_DOMAIN, formats)


def _binding(domain: str, formats: Any) -> str:
    rows = [[format_id, digest] for format_id, digest in formats]
    if not rows or any(not mixtures._hex64(digest) for _, digest in rows):
        raise _refuse('mixture pool binding needs every format and its pool sha256')
    return hashlib.sha256(json.dumps([domain, rows], separators=(',', ':')).encode()).hexdigest()


def is_segmented(formats: Any) -> bool:
    """Whether a run's format records name segment manifests: all of them, or none."""
    present = {SEGMENTS_KEY in item for item in formats}
    if len(present) != 1:
        raise _refuse('runtime: every format states a segment manifest, or none does')
    return present == {True}


def formats_binding(formats: Any) -> str:
    """The ``pool_sha256`` of a plan whose runtime has these format records."""
    if is_segmented(formats):
        return segment_binding((item['format_id'], item[SEGMENTS_KEY]['sha256']) for item in formats)
    return pool_binding((item['format_id'], item['constructor_pool']['sha256']) for item in formats)


IDENTITY_FIELDS = ('run_id', 'pool_sha256', 'team_rows')
ANCESTOR_FIELDS = (*IDENTITY_FIELDS, 'declaration_identity')


def _identity(run_id: Any, pool_sha256: Any, spans: list, addressing: str) -> dict[str, Any]:
    if type(run_id) is not str or not run_id or not mixtures._hex64(pool_sha256) or not spans:
        raise _refuse('a training identity needs a run id, the declared pool sha256 and at least one batch')
    identity = dict(run_id=run_id, pool_sha256=pool_sha256,
                    team_rows=[min(start for start, _ in spans), max(start + 2 * games for start, games in spans)])
    # Global addressing predates this field. Keep those archive identities byte-for-byte.
    if addressing == 'packed':
        identity['pool_addressing'] = addressing
    elif addressing != 'global':
        raise _refuse('unknown pool addressing in training identity')
    return identity


def training_identity(plan: Any) -> dict[str, Any]:
    """What a run draws its training teams from: its id, its declared pools and its whole declared team row range. An
    archive states it, so weights cannot be read beside another run's declaration and vouched for by that run's pools."""
    return _identity(plan.run_id, plan.pool_sha256,
                     [(batch.games.team_start, len(batch.games)) for batches in plan.iterations for batch in batches],
                     getattr(plan, 'pool_addressing', 'global'))


def ancestor_identity(declaration: Mapping) -> dict[str, Any]:
    """The same of a run whose weights another run starts from, read from the declaration that run committed, with the
    digest of everything in that declaration a launch cannot change (v2_fused_state.declaration_identity)."""
    from .v2_fused_state import declaration_identity
    games = [batch['games'] for batches in declaration['iterations'] for batch in batches]
    return dict(_identity(declaration['run_id'], declaration['pool_sha256'],
                          [(item['team_start'], item['game_count']) for item in games],
                          declaration.get('pool_addressing', 'global')),
                declaration_identity=declaration_identity(declaration))


def check_lineage(value: Any, *, context: str) -> list[dict] | None:
    """The ancestors an archive states, nearest first: [] for weights made by the run itself, None when it does not say."""
    if value is None:
        return None
    if type(value) is not list or any(
            type(item) is not dict or set(item) - {'pool_addressing'} != set(ANCESTOR_FIELDS)
            or ('pool_addressing' in item and item['pool_addressing'] != 'packed')
            or type(item['run_id']) is not str
            or not mixtures._hex64(item['pool_sha256']) or not mixtures._hex64(item['declaration_identity'])
            or type(item['team_rows']) is not list or len(item['team_rows']) != 2
            or any(type(row) is not int for row in item['team_rows']) for item in value):
        raise _refuse(f'{context}: a training lineage is a list of ancestors with {ANCESTOR_FIELDS} '
                      'and optionally packed pool_addressing')
    return value


def segment_manifests(formats: Any, *, compiled_tree_sha256: str) -> list[dict]:
    """The checked segment manifest of every (segmented) format record, in order. No pool file is read."""
    from gpu_engine import pool_segments
    from . import v5_worker as worker
    manifests = []
    for item in formats:
        context = f"format {item['format_id']!r} segments"
        manifest = pool_segments.check_manifest(worker._record(item[SEGMENTS_KEY]), context=context)
        if manifest['set_source'] != item['set_source'] or manifest['compiled_tree_sha256'] != compiled_tree_sha256:
            raise _refuse(f"{context}: the manifest is for another set source or simulator build")
        manifests.append(manifest)
    pool_segments.require_memory(manifests, context='mixture segments')
    return manifests


def packed_offsets(plan):
    """Global batch order, independent of rank, resume point and absolute team addresses."""
    from .mixture_schedule import prefixes
    mixture = plan.set_source_mixture
    ranges = tuple((b.games.stream_start, len(b.games)) for batches in plan.iterations for b in batches)
    return prefixes(mixture.sampling_seed, tuple(f.weight for f in mixture.formats), ranges, mixture.block_games)


def require_coverage(plan, manifests, *, context):
    from gpu_engine import pool_segments
    packed = getattr(plan, 'pool_addressing', 'global') == 'packed'
    offsets = packed_offsets(plan) if packed else None
    for index, (item, manifest) in enumerate(zip(plan.set_source_mixture.formats, manifests, strict=True)):
        name = f'{context}: format {item.format_id!r}'
        if packed:
            pool_segments.require_packed(manifest, offsets, index, context=name)
        else:
            pool_segments.require_rows(manifest, plan.iterations, context=name)
    return offsets


def check_plan(plan: Any, *, context: str) -> mixtures.SetSourceMixture:
    """The mixture of a plan the device route can collect; refuses what the route does not carry, by name."""
    mixture = mixtures.check(getattr(plan, mixtures.KEY, None), context=context)
    if mixture is None:
        raise _refuse(f'{context}: the plan declares no set-source mixture')
    single = [name for name in SINGLE_SOURCE_OPTIONS if getattr(plan, name, None) is not None]
    if single:
        raise _refuse(f'{context}: {", ".join(single)} binds the tables of one set source; a mixture cannot declare it')
    version = getattr(plan, 'set_posterior_law', None)
    if version is not None:
        from .mixture_layers import fields
        fields(mixture, getattr(plan, 'mechanics_revision', None), version)
        if getattr(plan, 'self_moves', None) is not True:
            raise _refuse(f'{context}: mixture law requires self_moves')
    from .mixture_layers import calc_fields
    if calc_fields(plan) and (plan.model.width != 512 or plan.model.dropout != 0):
        raise _refuse(f'{context}: incompatible mixture calculator model')
    if plan.model.arm == 'D':
        raise _refuse(f'{context}: the mixture route collects arms A and B; arm D needs one public-world teacher')
    mixture.check_model(plan.model, context=context)
    return mixture


def check_document(runtime: Any, mixture: mixtures.SetSourceMixture, *, context: str = 'runtime') -> None:
    """The runtime names exactly this mixture and its formats, in order. Reads no file."""
    if type(runtime) is not dict or set(runtime) != set(SHARED_KEYS):
        found = set(runtime) if type(runtime) is dict else set()
        raise _refuse(f'{context}: a mixture runtime has exactly its own keys (missing {sorted(set(SHARED_KEYS) - found)}, '
                      f'unexpected {sorted(found - set(SHARED_KEYS))})')
    if runtime[mixtures.SHA_KEY] != mixture.sha256:
        raise _refuse(f'{context}: the runtime is for another set-source mixture')
    formats = runtime[FORMATS_KEY]
    if type(formats) is not list or not any(all(type(item) is dict and set(item) == set(keys) for item in formats)
                                            for keys in (FORMAT_KEYS, SEGMENTED_KEYS)):
        raise _refuse(f'{context}: every format states exactly {FORMAT_KEYS}, or every one {SEGMENTED_KEYS}')
    found = [(item['format_id'], item['set_source']) for item in formats]
    if found != [(item.format_id, item.set_source) for item in mixture.formats]:
        raise _refuse(f'{context}: the runtime formats are not the mixture\'s, in its order')


def member_runtime(runtime: Mapping, index: int) -> dict[str, Any]:
    """Format ``index``'s own single-source runtime document, for the checks and table builds that read one. A segmented
    format has no pool of its own to name there: both pool entries are None."""
    item = runtime[FORMATS_KEY][index]
    member = {key: value for key, value in runtime.items() if key not in (FORMATS_KEY, mixtures.SHA_KEY)}
    return dict(member, set_source=dict(name=item['set_source'], root=item['root']),
                constructor_pool=item.get('constructor_pool'), gender_policy=item.get('gender_policy'))


def metadata(runtime: Any, declaration: Mapping, *, verify_pool_files: bool = True) -> tuple[Any, dict, dict | None, Any]:
    """``v5_worker._runtime_metadata`` for a mixture: (profile, vocabulary document, gender policies by format id or
    None, category vocabulary). Files are hashed and read; nothing is compiled.

    A segment file is only looked up here (present, at its size) and hashed when it is loaded; its gender policy comes with
    it, so a segmented runtime returns no policies ({}). ``verify_pool_files=False`` skips the pool files altogether, for a
    reader that plays no training game: the plan's pool binding is still checked."""
    from gpu_engine.mechanics_guard import refuse_regression_fixture_world, require_metadata_engine_mechanics
    from . import shared_gen3_vocab as shared_vocab, v5_phasec as phase, v5_worker as worker
    refuse_regression_fixture_world(runtime, context='mixture_runtime.metadata')
    mixture = mixtures.read_declaration(declaration, context='declaration')
    if mixture is None:
        raise _refuse('runtime: the declaration has no set-source mixture')
    check_document(runtime, mixture)
    revision = require_metadata_engine_mechanics(runtime, context='mixture runtime')
    if runtime['schema'] != worker.SCHEMA:
        raise _refuse('runtime: explicit original worker schema required')
    commit = runtime['source_commit']
    if type(commit) is not str or len(commit) != 40 or any(c not in '0123456789abcdef' for c in commit):
        raise _refuse('runtime: explicit original worker source commit required')
    inventory = runtime['control_inventory']
    worker._record(inventory)
    profile = phase.ChampionProfile.read(inventory['path'], expected_sha256=inventory['sha256'])
    vocabulary = worker._record(runtime['category_vocabulary'])
    shared = shared_vocab.from_document(vocabulary)
    if (shared.binding, shared.size, shared.labels.sha256) != (
            mixture.category_vocabulary_binding, mixture.category_vocab_size, mixture.label_vocabulary_sha256):
        raise _refuse('runtime: the shared vocabulary is not the one the mixture declares')
    mixture.check_conditioning(shared)
    formats, show = runtime[FORMATS_KEY], runtime['showdown']
    for item in formats:
        worker._absolute(item['root'])
    if declaration.get('pool_addressing') == 'packed' and not is_segmented(formats):
        raise _refuse('packed addressing requires segment manifests')
    if formats_binding(formats) != declaration['pool_sha256']:
        raise _refuse('runtime: the declared constructor pools differ')
    if is_segmented(formats):
        genders = {}
        if verify_pool_files:
            from gpu_engine import pool_segments
            for item, manifest in zip(formats, segment_manifests(formats, compiled_tree_sha256=show['compiled_tree_sha256'])):
                worker._record(manifest['anchor'], json_value=False)
                pool_segments.check_presence(manifest, context=f"format {item['format_id']!r} segments")
    else:
        if verify_pool_files:
            for item in formats:
                worker._record(item['constructor_pool'], json_value=False)
        present = {item['gender_policy'] is not None for item in formats}
        if len(present) != 1:
            raise _refuse('runtime: every format states a gender policy, or none does')
        genders = {item['format_id']: worker._record(item['gender_policy']) for item in formats} if present == {True} else None
    worker._keys(show, ('root', 'commit', 'compiled_tree_sha256', 'node'))
    worker._absolute(show['root']); worker._digest(show['compiled_tree_sha256'])
    worker._record(show['node'], json_value=False)
    if show['commit'] != revision:
        raise _refuse(f"runtime: the mechanics checkout is at {show['commit']!r}, but the run is built on {revision!r}")
    worker._runtime_policies(runtime)
    return profile, vocabulary, genders, shared.category


@dataclass(frozen=True, eq=False)
class FormatDevice:
    """One format's compiled device tables, pool and label axis."""
    format_id: str
    set_source: str
    prepared: Any
    pool: Any
    gender_policy: Any
    source_labels: Any      # the set source's own label vocabulary (its variant census)
    segments: Any = None    # a segment manifest: ``pool`` is then its anchor, and games come from the segments

    @property
    def source_hash(self) -> str:
        return self.prepared.source.metadata.source_hash


def check_prepared_law(prepared, contract):
    """Compare all lane and strike leaves before sharing an executable.

    Subsequent require_admitted_prepared calls rehash these exact tables.
    """
    import jax
    import numpy as np
    from gpu_engine import engine_device_belief as belief, v4_encoder
    catalog = v4_encoder.check_catalog(prepared.catalog)
    if (catalog.masks != v4_encoder.Masks.from_checkpoint(contract.encoder_masks())
            or catalog.source.source_hash != contract.belief_set_source_hash):
        raise ValueError('mixture catalog source or masks differ')
    actual = prepared.observation_tables.belief
    lanes = belief.law_source_tables(catalog.source, source=prepared.source)
    strike = belief.compile_law_strike(json.loads(prepared.metadata_json), catalog, source=prepared.source)
    wanted = (np.int32(3), *lanes, strike)
    found = (actual.law, actual.law_valid, actual.law_logp, actual.law_p1, actual.law_count, actual.law_strike)
    if jax.tree.structure(wanted) != jax.tree.structure(found):
        raise ValueError('mixture law table structure differs')
    for left, right in zip(jax.tree.leaves(wanted), jax.tree.leaves(found), strict=True):
        a, b = np.asarray(left), np.asarray(right)
        if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
            raise ValueError('mixture law lanes or strike tables differ')


def prepare_formats(inputs: Any, *, checkout: Any) -> tuple[Any, mixtures.FormatRouter]:
    """(shared vocabulary, router of ``FormatDevice``): every format's belief source, encoder tables and pool, each
    built and admitted on its own, all on the shared vocabularies."""
    from gpu_engine import device_set_posterior, public_belief, source_provenance, v4_encoder, v5_device_backend
    from gpu_engine.mechanics_guard import (refuse_regression_fixture_world, require_contract_engine_mechanics,
                                            require_engine_mechanics_revision)
    from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
    from . import set_source as declared_source, shared_gen3_vocab as shared_vocab
    from .declared_binding import check_association, checked_dex, checked_node
    from .live_protocol_actor import ActorContract
    context = 'mixture device runtime'
    refuse_regression_fixture_world(inputs, getattr(inputs, 'plan', None), context=context)
    plan, runtime = inputs.plan, inputs.runtime
    mixture = check_plan(plan, context=context)
    check_document(runtime, mixture)
    mechanics = require_engine_mechanics_revision(plan.mechanics_revision, context=context)
    shared = shared_vocab.from_document(inputs.vocabulary)
    if shared.binding != mixture.category_vocabulary_binding or shared.labels.sha256 != mixture.label_vocabulary_sha256:
        raise _refuse(f'{context}: the shared vocabulary is not the one the mixture declares')
    if getattr(plan, 'mixture_calc', None) is not None:
        from .mixture_layers import _same
        rebuilt = shared_vocab.load_shared_gen3_vocabulary(checkout.root,
            format_ids=[i for i in shared.format_ids if i not in mixtures.RESERVED_FORMATS])
        if not _same(rebuilt.document(), inputs.vocabulary):
            raise _refuse('calculator shared vocabulary differs from verified checkout')
    if mixture.has_overrides:
        mixture.check_conditioning(shared)
    genders = inputs.gender_policy
    manifests = None
    if is_segmented(runtime[FORMATS_KEY]):
        manifests = segment_manifests(runtime[FORMATS_KEY], compiled_tree_sha256=runtime['showdown']['compiled_tree_sha256'])
        require_coverage(plan, manifests, context=context)
    elif getattr(plan, 'pool_addressing', 'global') == 'packed':
        raise _refuse('packed addressing requires segment manifests')
    devices = {}
    calculators = {}
    teams = set()
    for index, item in enumerate(mixture.formats):
        member = member_runtime(runtime, index)
        name = f'{context}: format {item.format_id!r}'
        verified = check_association(checkout, member, context=name)
        contract = replace(ActorContract.for_set_source(item.set_source, mechanics),
                           self_moves=bool(getattr(plan, 'self_moves', False)),
                           set_posterior_law=getattr(plan, 'set_posterior_law', None))
        require_contract_engine_mechanics(contract, context=name)
        if verified.revision != contract.showdown_revision:
            raise _refuse(f'{name}: the verified checkout is not at the run\'s mechanics revision')
        tables = declared_source.load(item.set_source, set_source_root=member['set_source']['root'],
                                      mechanics_root=verified.root, dex=checked_dex(verified, context=name),
                                      node=checked_node(verified, context=name), shared_vocabulary=shared,
                                      k1_tables=contract.set_posterior_law is not None)
        checked_node(verified, context=f'{name}, after the build')
        source = tables.world.source
        if contract.set_posterior_law is not None:
            from .mixture_layers import check_source
            check_source(source, item.set_source, tables.source_label_vocabulary)
        if getattr(plan, 'mixture_calc', None) is not None:
            from .mixture_v5_calc import admit_member
            calculators[item.format_id] = admit_member(verified, shared, plan.model, item.set_source,
                                                       mechanics, tables.k1_tables, member)
        device_set_posterior.register_source(source)
        catalog = v4_encoder.compile_encoder(public_belief.compile_source(source), checked_dex(verified, context=name),
                                             shared.category, simulator_revision=ENGINE_MECHANICS_REVISION,
                                             checkpoint_sha256=contract.checkpoint_sha256,
                                             feature_masks=contract.encoder_masks())
        segments = None if manifests is None else manifests[index]
        reference = member['constructor_pool'] if segments is None else segments['anchor']
        pool = source_provenance.load_constructor_pool(reference['path'])
        header = pool.metadata()
        if (source_provenance._pool(pool, rehash=True)['pool_sha256'] != reference['sha256']
                or header['compiled_tree']['sha256'] != runtime['showdown']['compiled_tree_sha256']):
            raise _refuse(f'{name}: the constructor pool differs from its declaration')
        declared_source.check_bank_generator(header, item.set_source, context=name)
        if segments is None:   # the rows of a segmented run were checked above
            teams.add(len(pool.arrays['species']))
        prepared = v5_device_backend.prepare(catalog, source, pool, source_commit=runtime['source_commit'],
                                             mechanics_revision=contract.mechanics_revision)
        if contract.set_posterior_law is not None:
            check_prepared_law(prepared, contract)
        devices[item.format_id] = FormatDevice(item.format_id, item.set_source, prepared, pool,
                                               genders[item.format_id] if genders and segments is None else None,
                                               tables.source_label_vocabulary, segments)
    if len(teams) > 1:
        # The plan draws team indices once, before a game's format is known to it.
        raise _refuse(f'{context}: every format\'s pool must hold the same number of teams; found {sorted(teams)}')
    router = mixtures.FormatRouter(mixture, devices)
    if calculators:
        from .mixture_v5_calc import admit_bundle
        router.calc_bundle = admit_bundle(mixture, calculators, mechanics_revision=mechanics,
                                          expected_sha256=plan.v5_calc_sha256)
    return shared, router
