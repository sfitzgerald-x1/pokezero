r"""Diagnostic cross-contract / cross-era benchmark on April or December 2026 sets.

    python -m gpu_engine.cross_contract_evaluation --candidate A.npz --opponent B.npz \
        --games 200 --batch-size 64 --seed 0 --out receipt.json

Use built POKEZERO_SHOWDOWN_ROOT (April generator) and POKEZERO_ENGINE_SHOWDOWN_ROOT
(engine mechanics). The team RNG domain is exclusive to this diagnostic. Standalone
archives establish reader and tensor identities, but cannot certify training bank
disjointness or run provenance. No result is eligible for promotion.

Run the same matchup with --world april and --world december. Subtract the
April score from the December score. Each world draws its own mirrored bank.
legacy_oov counts non-padding categorical entries on requested legacy decisions,
including repeated tokens. Held actions and padded lanes do not contribute.

For a specialized raw archive whose format list omits parent rows, pass its
--candidate-vocabulary runtime JSON. For WiSE-FT pass --candidate-wise-ft with
the parent, child and alpha object used by mixture_evaluation and supply
--candidate-sha256 for the derived archive. The same options
exist for a mixture opponent. Explicit own IDs are diagnostic interventions.
"""
import argparse
from dataclasses import dataclass, replace
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from types import SimpleNamespace

from .mechanics_pin import ENGINE_MECHANICS_REVISION
from .v2_engine_evaluation import schedule, score

SCHEMA = 'pokezero.cross_contract_evaluation_receipt.v1'
APRIL = 'gen3rb-2026-04'
DECEMBER = 'sets-24c80eef'
SOURCES = {'april': APRIL, 'december': DECEMBER}
KINDS = ('auto', 'v5', 'champion', 'mixture', 'max_damage')


def _validate(games, batch_size, seed, max_requests):
    if type(games) is not int or games <= 0 or games % 2:
        raise ValueError('games must be positive and even')
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError('batch size must be positive')
    if type(seed) is not int or not 0 <= seed < seed + games // 2 <= 2**32:
        raise ValueError('battle seeds must fit uint32')
    if type(max_requests) is not int or not 1 <= max_requests <= 250:
        raise ValueError('max requests must be in 1..250')


def summarize(cells, outcomes, max_requests):
    """Validate the mirrored schedule and estimate SE across independent pair means."""
    checked = score(cells, outcomes, max_requests=max_requests)
    wins, caps, n = checked['wins'], checked['caps'], len(cells) // 2
    ties = sum(g.winner == 2 for g in outcomes)
    pairs = {}
    for game in outcomes:
        points = .5 if game.winner == 2 else int(game.winner == game.seat)
        pairs[game.seed] = pairs.get(game.seed, 0.) + points / 2
    mean = (wins + .5 * ties) / len(cells)
    se = math.sqrt(sum((x - mean)**2 for x in pairs.values()) / (n * (n - 1))) if n > 1 else None
    return dict(games=len(cells), mirrored_pairs=n, candidate_p1=n, candidate_p2=n,
                wins=wins, ties=ties, losses=len(cells) - wins - ties - caps, caps=caps,
                score=mean, paired_cluster_se=se)


def _token(token, mixture, shared):
    from pokezero.set_source_mixture import UNKNOWN_FORMAT, LIVE_FORMAT
    value = {'UNKNOWN': UNKNOWN_FORMAT, 'LIVE': LIVE_FORMAT}.get(token, token)
    if value not in mixture.conditioning_ids:
        raise ValueError(f'untrained conditioning token {token!r}')
    return value, shared.format_row(value)


@dataclass(frozen=True, eq=False)
class Reader:
    params: object
    model: object
    vocabulary: object
    masks: dict
    identity: dict


def _metadata(path):
    import numpy as np
    from . import v5_model
    from .v2_engine_eval_runner import _strict_json
    blob, digest = v5_model._snapshot(path)
    with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
        if len(set(archive.files)) != len(archive.files) or 'metadata_json' not in archive.files:
            raise ValueError('duplicate entries or missing metadata')
        return _strict_json(archive['metadata_json'].tobytes(), context='actor'), digest


def _mixture(path, meta, digest, engine_root, token, vocabulary, wise_ft, expected_sha256, checkpoint):
    params, model, shared, conditioning = _load_mixture_archive(
        path, meta, digest, engine_root, vocabulary, wise_ft, expected_sha256, checkpoint)
    value, row = _token(token, conditioning, shared)
    return params, model, shared, value, row, conditioning


def _load_mixture_archive(path, meta, digest, engine_root, vocabulary, wise_ft, expected_sha256, checkpoint=None):
    from pokezero import mixture_runtime, set_source_mixture as mixtures, shared_gen3_vocab as vocab
    from . import mixture_actor, v5_model
    from .v2_engine_eval_runner import _strict_json

    def read(file):
        return _strict_json(Path(file).read_bytes(), context='mixture input')

    from pokezero import mixture_layers
    supplied = meta
    mixture = mixtures.read_declaration(meta)
    if mixture is None or meta.get('self_moves') is not True:
        raise ValueError('a self_moves mixture is required')
    schema = meta['schema']
    if schema in (mixture_actor.LAW_SCHEMA, mixture_actor.WISE_LAW_SCHEMA):
        from pokezero.v5_contract import _binding
        _binding(expected_sha256)
        _binding(checkpoint)
        if digest != expected_sha256 or meta['checkpoint_sha256'] != checkpoint:
            raise ValueError('mixture archive or checkpoint pin differs')
    if schema in (mixture_actor.WISE_SCHEMA, mixture_actor.WISE_LAW_SCHEMA):
        if not wise_ft or vocabulary:
            raise ValueError('a blend requires its wise-ft specification and uses its verified parent vocabulary')
        params, meta, trunk, fork = mixture_actor.load_wise_ft(
            path, expected_archive_sha256=expected_sha256, **read(wise_ft))
        model = fork.plan.model
        conditioning = trunk.plan.set_source_mixture
        document = fork.vocabulary
    else:
        if wise_ft:
            raise ValueError('wise-ft supplied for raw actor')
        model = v5_model._config(meta['model'])
        conditioning = mixture
        document = read(vocabulary) if vocabulary else None
        # Only the archive's own identity is available in this diagnostic. Validate
        # its shape and reuse the tensor reader without claiming an admitted run.
        identity = meta.get('training_identity')
        rows = identity.get('team_rows') if type(identity) is dict else None
        if (type(rows) is not list or len(rows) != 2 or any(type(i) is not int for i in rows)
                or not 0 <= rows[0] < rows[1] or (rows[1] - rows[0]) % 2):
            raise ValueError('invalid mixture training rows')
        recorded = mixture_runtime._identity(identity.get('run_id'), identity.get('pool_sha256'),
                                             [(rows[0], (rows[1] - rows[0]) // 2)],
                                             identity.get('pool_addressing', 'global'))
        plan = SimpleNamespace(model=model, self_moves=True, set_source_mixture=mixture,
                               mechanics_revision=ENGINE_MECHANICS_REVISION,
                               set_posterior_law=3 if schema == mixture_actor.LAW_SCHEMA else None,
                               **mixture_layers.calc_options(meta))
        mixture_runtime.check_plan(plan, context='diagnostic')
        params, model, meta = mixture_actor._load(path, plan, mixture, ENGINE_MECHANICS_REVISION,
                                                  [recorded], digest, meta['checkpoint_sha256'])
    if not mixture_layers._same(dict(supplied, weights_archive_sha256=digest), meta):
        raise ValueError('archive differs from supplied metadata')
    ids = ([i for i in vocab.from_document(document).format_ids if i not in mixtures.RESERVED_FORMATS]
           if document is not None else [item.format_id for item in mixture.formats])
    shared = vocab.load_shared_gen3_vocabulary(engine_root, format_ids=ids)
    if document is not None and shared.document() != document:
        raise ValueError('shared vocabulary differs from rebuilt Gen 3 rows')
    mixture.check_model(model, context='diagnostic')
    if (shared.size != 1813 or model.category_vocabulary_sha256 != shared.binding
            or model.category_vocab_size != shared.size or model.label_vocabulary != shared.labels):
        raise ValueError('expected the verified 1813-entry Gen 3 vocabulary')
    conditioning.check_conditioning(shared)
    return params, model, shared, conditioning


def _check_calc(world, model, layer):
    """Rebuild April K1 and dense tables independently of the archive's own hashes."""
    from pokezero import declared_binding, set_posterior_tables
    dex = declared_binding.checked_dex(world.april_checkout)
    source = world.april_source
    k1 = set_posterior_tables.build(source, dex, set_posterior_tables.k1_prior(source))
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory).resolve() / 'vocabulary.json'
        blob = json.dumps(dict(tokens=world.legacy.tokens)).encode()
        path.write_bytes(blob)
        runtime = dict(showdown=world.april, category_vocabulary=dict(path=str(path), sha256=hashlib.sha256(blob).hexdigest()))
        _, expected, _, _ = declared_binding.admit_calculator(
            runtime, model, k1, set_source=None, mechanics_revision=None, checkout=world.april_checkout,
            rung=layer['calc']['rung'], set_posterior_law=3)
    if expected != layer:
        raise ValueError('calculator differs from the April vocabulary, dex or law')


def _reader(path, kind, world, *, token='UNKNOWN', vocabulary=None, wise_ft=None, expected_sha256=None,
            checkpoint=None, vocabulary_root=None):
    from pokezero import declared_binding, mechanics_revision, posterior_law_flag, set_source, set_source_mixture
    from pokezero.checkpoint_self_moves import archive_self_moves
    from pokezero.live_protocol_actor import ActorContract
    from . import champion, mixture_actor, v5_model

    meta, digest = _metadata(path)
    schema = meta['schema']
    if schema in (mixture_actor.WISE_SCHEMA, mixture_actor.WISE_LAW_SCHEMA) and not expected_sha256:
        raise ValueError('WiSE-FT requires an explicit archive SHA256')
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError('actor archive SHA256 differs from the supplied digest')
    if checkpoint is not None and (type(checkpoint) is not str or meta.get('checkpoint_sha256') != checkpoint):
        raise ValueError('checkpoint SHA256 differs')
    actual = {mixture_actor.LAW_SCHEMA: 'mixture', mixture_actor.WISE_LAW_SCHEMA: 'mixture',
              mixture_actor.ARCHIVE_SCHEMA: 'mixture', mixture_actor.WISE_SCHEMA: 'mixture',
              v5_model.ARCHIVE_SCHEMA: 'v5', 'pokezero.gpu_champion_forward.v1': 'champion'}.get(schema)
    if actual is None or kind not in ('auto', actual):
        raise ValueError(f'unexpected {kind} actor schema {schema!r}')
    contract = ActorContract.champion()
    law = value = row = calc = None
    if actual == 'mixture':
        from pokezero.mixture_layers import resolve_target, calc_options
        law = posterior_law_flag.read_declaration(meta)[0]
        if law is not None and world.ruleset is None:
            raise ValueError('mixture law requires an explicit ruleset and set_source_root')
        params, model, shared, value, row, conditioning = _mixture(
            path, meta, digest, vocabulary_root or world.show['root'], token, vocabulary, wise_ft, expected_sha256, checkpoint)
        producer = SimpleNamespace(model=model, self_moves=True, mechanics_revision=ENGINE_MECHANICS_REVISION,
                                   set_source_mixture=set_source_mixture.read_declaration(meta),
                                   set_posterior_law=law, conditioning_mixture=conditioning, **calc_options(meta))
        resolved = resolve_target(producer, world.ruleset or (APRIL if world.name == 'april' else 'gen3rb-2026-12'),
                                  world.april_checkout if world.name == 'april' else world.engine_checkout,
                                  world.generator['root'], shared, value)
        if 'mixture_calc' in meta:
            params = resolved.bind(params)
            calc = resolved.calculator.layer['calc']
        if resolved.source.metadata.source_hash != world.source.metadata.source_hash:
            raise ValueError('diagnostic source differs from resolved target')
        shared.admit_labels(world.source_labels)
        variants = [v for u in world.source.universes.values() for v in u.variants]
        species = {v.species for v in variants}
        shared.admit_source(species={world.dex.species_info(name).name for name in species},
                            moves={m for v in variants for m in v.moves}, abilities={v.ability for v in variants},
                            items={v.item for v in variants if v.item})
        category = shared.category
        contract = replace(world.engine_contract, self_moves=True, set_posterior_law=law)
    else:
        if vocabulary or wise_ft or set_source_mixture.read_declaration(meta) is not None or 'damage_calc' in meta:
            raise ValueError('unexpected legacy actor options or layers')
        category = world.legacy
        if actual == 'champion':
            if expected_sha256 is None:
                from pokezero.depthn_live_actor import CHAMPION_ARCHIVE_SHA256
                if digest != CHAMPION_ARCHIVE_SHA256:
                    raise ValueError('supply --opponent-sha256 for a separate export of champion 9375')
            params, model, loaded = champion.load(path)
            if (loaded['weights_archive_sha256'] != digest or meta['checkpoint_sha256'] != contract.checkpoint_sha256
                    or model != champion.Config() or archive_self_moves(meta) or 'v5_calc' in meta
                    or posterior_law_flag.read_declaration(meta) != (None, None)
                    or set_source.read_declaration(meta)[0] is not None
                    or mechanics_revision.read_declaration(meta) is not None):
                raise ValueError('expected the original 9375 champion')
        else:
            law = 3
            if not archive_self_moves(meta) or 'v5_calc' not in meta:
                raise ValueError('legacy v5 requires self_moves and v5_calc')
            declared_binding.check_calculator_inputs(meta['v5_calc'], set_posterior_law=law, set_source=None,
                                                     mechanics_revision=None, context='April v5')
            declared_label_sha = meta.get('model', {}).get('label_vocabulary_sha256')
            if declared_label_sha not in (world.labels.sha256, world.dex_labels.sha256):
                raise ValueError('v5 actor category/label namespace differs')
            params, model, _ = v5_model.load(
                path, expected_archive_sha256=digest, expected_checkpoint_sha256=meta['checkpoint_sha256'],
                expected_category_vocabulary_sha256=set_source.vocabulary_identities(category)[1],
                expected_label_vocabulary_sha256=declared_label_sha, expected_set_posterior_law=law, enable_v5=True)
            if model.category_vocab_size != 916:
                raise ValueError('legacy v5 category size differs')
            _check_calc(world, model, meta['v5_calc'])
            calc = meta['v5_calc']['calc']
            contract = replace(contract, self_moves=True, set_posterior_law=law)
    tokens, binding, size = set_source.vocabulary_identities(category)
    source = world.source if actual == 'mixture' else world.april_source
    identity = dict(belief_source_hash=source.metadata.source_hash, kind=actual, schema=schema, archive_sha256=digest, checkpoint_sha256=meta['checkpoint_sha256'],
                    category_vocab_size=size, category_vocabulary_sha256=binding, category_tokens_sha256=tokens,
                    self_moves=contract.self_moves, law=law, calc=calc and calc['version'],
                    calc_tables_sha256=calc and calc['tables_sha256'], conditioning_token=value, format_row=row,
                    switch_legality=contract.switch_legality, layers=model.layers, width=model.width)
    if actual == 'mixture' and (law is not None or world.ruleset is not None):
        identity['target'] = resolved.identity
    return Reader(params, model, category, contract.encoder_masks(), identity)


@dataclass(frozen=True, eq=False)
class World:
    april: dict
    april_checkout: object
    show: dict
    engine_contract: object
    dex: object
    source: object
    labels: object
    dex_labels: object
    legacy: object
    metadata: dict
    april_source: object
    source_labels: object
    name: str
    engine_checkout: object
    ruleset: str | None
    generator_info: dict

    @property
    def generator(self):
        return self.generator_info

    @property
    def domain(self):
        return f'pokezero-cross-contract-{self.name}-v1'


def _world(april_root, engine_root, name='april', *, ruleset=None, set_source_root=None):
    from pokezero import declared_binding, search_tables, set_source, v5_evaluation
    from pokezero.live_protocol_actor import ActorContract
    from pokezero.randbat import Gen3RandbatSource
    from . import mechanics_guard, mixture_evaluation, pin_gate, v2_engine_eval_runner

    if ruleset is not None:
        requested = mixture_evaluation.wire_ruleset(ruleset)
        if (not set_source_root or (name == 'april') != (requested.name == APRIL)
                or name == 'april' and Path(april_root).resolve() != Path(set_source_root).resolve()):
            raise ValueError('target ruleset and generator checkout must agree')
    if not april_root or not engine_root:
        raise ValueError('both the April and engine Showdown checkouts are required')
    node = Path(shutil.which('node') or 'node').resolve(strict=True)
    node_ref = dict(path=str(node), sha256=hashlib.sha256(node.read_bytes()).hexdigest())

    def checkout(root, contract, tree):
        show = dict(root=str(Path(root).resolve(strict=True)), commit=contract.showdown_revision,
                    compiled_tree_sha256=tree, node=node_ref)
        verified = declared_binding.verify_mechanics_checkout(dict(showdown=show), contract, context='diagnostic')
        return show, verified

    champion = ActorContract.champion()
    tree = pin_gate._measure_compiled_tree(Path(april_root))
    april, old = checkout(april_root, champion, tree)
    v5_evaluation._require_undeclared_checkout(dict(showdown=april), champion, tree, set_source=None, mechanics=None)
    pin = search_tables.verify_root('pinned', april['root'])
    if search_tables.executed_digest(april['root'], node=str(node)) != pin.executed_sha256:
        raise ValueError('April generator build differs')
    target = mixture_evaluation.target_ruleset('gen3rb-2026-12' if name == 'april' else ruleset or 'gen3rb-2026-12')
    contract = ActorContract.for_set_source(target.set_source, target.mechanics_revision)
    mechanics_guard.require_contract_engine_mechanics(contract, context='diagnostic')
    show, current = checkout(engine_root, contract, target.simulator_compiled_tree_sha256)
    source = Gen3RandbatSource.from_showdown_root(april['root'], rules=pin.rules, use_cache=False, node=str(node))
    if source.metadata.source_hash != champion.belief_set_source_hash:
        raise ValueError('expected April belief source')
    from pokezero.v5_contract import LabelVocabulary
    v2_engine_eval_runner._refuse_law_prior_override(source.metadata.source_hash)
    labels = set_source.label_vocabulary(source, expected_source_hash=champion.belief_set_source_hash)
    april_dex = declared_binding.checked_dex(old)
    dex_labels = LabelVocabulary.from_public_source(
        source, move_ids=tuple(sorted(april_dex.moves)), expected_source_hash=champion.belief_set_source_hash)
    legacy = set_source.category_vocabulary(april['root'], april['root'], dex=april_dex)
    if set_source.vocabulary_identities(legacy) != (champion.category_vocab_sha256,
                                                   set_source._DEFAULT_CATEGORY_BINDING, 916):
        raise ValueError('expected the original April vocabulary')
    april_source = source
    source_labels = labels
    dex = declared_binding.checked_dex(current)
    generator = april
    if name != 'april':
        root = str(Path(set_source_root or show['root']).resolve(strict=True))
        tables = set_source.load(target.set_source, set_source_root=root, mechanics_root=show['root'],
                                 dex=dex, node=str(node))
        generator = dict(root=root, commit=tables.world.pin.showdown_commit,
                         compiled_tree_sha256=pin_gate._measure_compiled_tree(Path(root)))
        source = tables.world.source
        source_labels = tables.label_vocabulary
        v2_engine_eval_runner._refuse_law_prior_override(source.metadata.source_hash)
    # Only the header supplies mechanics. Actual teams are packed separately to
    # retain explicit gender and happiness, as in the registered V2 decoder.
    stream = subprocess.check_output([node, Path(__file__).with_name('generate_snapshot_teams.cjs'),
                                      generator['root'],
                                      show['root'], '1', '0', ENGINE_MECHANICS_REVISION])
    metadata = json.loads(stream.splitlines()[0])
    mechanics_guard.require_pool_engine_mechanics(metadata, declared=ENGINE_MECHANICS_REVISION, context='diagnostic')
    if metadata['compiled_tree']['sha256'] != show['compiled_tree_sha256']:
        raise ValueError('constructor build differs from engine')
    return World(april, old, show, contract, dex, source, labels, dex_labels, legacy, metadata, april_source, source_labels, name,
                 current, ruleset, generator)


# Same generator and four little-endian words as regenerate_packed.cjs, with
# a separate RNG domain so no training pool address is reused.
_DRAW = """
const {Teams} = require(process.argv[1] + '/dist/sim/teams.js');
const crypto = require('node:crypto');
const [domain, first, count] = process.argv.slice(2);
for (let k = 0; k < Number(count); ++k) {
  const address = 2 * Number(first) + k;
  const bytes = crypto.createHash('sha256').update(domain + ':' + address).digest();
  const seed = Array.from({length: 4}, (_, i) => bytes.readUInt16LE(2 * i));
  console.log(JSON.stringify(Teams.pack(Teams.generate('gen3randombattle', {seed}))));
}
"""


def _bank(world, seed, games):
    node = world.show['node']['path']
    lines = subprocess.check_output([node, '-e', _DRAW, world.generator['root'], world.domain, str(seed), str(games)])
    teams = [json.loads(line) for line in lines.splitlines()]
    if len(teams) != games:
        raise ValueError('incomplete team bank')
    return [dict(offset=i, seed=seed + i, teams=dict(p1=teams[2*i], p2=teams[2*i+1])) for i in range(games // 2)]


def _check_team_categories(arrays, tables, vocabulary, metadata):
    """Strict bank coverage includes bench moves the champion may never see."""
    import numpy as np
    for field, rows in (('species', tables.species), ('ability', tables.abilities),
                        ('item', tables.items), ('moves', tables.move_primary)):
        ids = np.unique(arrays[field])
        ids = ids[ids != 0]
        if np.any((ids < 0) | (ids >= len(rows))):
            raise ValueError(f'invalid engine {field} ID')
        categories = np.asarray(rows)[ids]
        if np.any((categories <= 0) | (categories > len(vocabulary.tokens))):
            raise ValueError(f'OOV {field} on strict team bank')
    # Request rows collapse Hidden Power, while private moves retain its type.
    for index in np.unique(arrays['moves']):
        if not index:
            continue
        move = metadata['vocabulary']['moves'][index]
        if not vocabulary.is_enumerated('belief:possible_move:' + move):
            raise ValueError('OOV private move on strict team bank')


def _play(world, a, b, rows, batch_size, max_requests):
    from . import cross_contract_device as device, device_set_posterior, engine_device_observation
    from . import encoder_numeric, mechanics_guard, ported, public_belief, team_pool, transition, v4_encoder
    from . import v2_engine_eval_max_damage as baseline, v2_engine_eval_runner as runner

    cells = schedule(rows)
    arrays, genders = runner._declared_decode(rows, metadata=world.metadata, show=world.show)
    arrays['metadata_utf8'] = team_pool.encode_header(world.metadata)
    arrays['pp_ups'] = team_pool.constructor_pp_ups(arrays['moves'], world.metadata['vocabulary']['moves'])
    mechanics_guard.require_ported_team(ported.members_from_arrays(arrays), world.metadata, context='diagnostic')
    beliefs = {}

    def catalog(reader):
        source = world.source if reader.identity['kind'] == 'mixture' else world.april_source
        key = source.metadata.source_hash
        if key not in beliefs:
            device_set_posterior.register_source(source)
            beliefs[key] = public_belief.compile_source(source)
        return v4_encoder.compile_encoder(beliefs[key], world.dex, reader.vocabulary,
                                          simulator_revision=ENGINE_MECHANICS_REVISION,
                                          checkpoint_sha256=reader.identity['checkpoint_sha256'],
                                          feature_masks=reader.masks)

    # These mixed-era tables are private to this benchmark. Ordinary engine
    # admission excludes April and must never receive or register these tables.
    first = catalog(a)
    engine = mechanics_guard._admit_trace_copy(transition.tables_from_metadata(world.metadata),
                                               world.metadata, first, context='diagnostic')
    own = engine_device_observation.compile_tables(world.metadata, catalog=first)
    _check_team_categories(arrays, own, a.vocabulary, world.metadata)
    choose_a = device._policy(a)
    rival = None
    if b is None:
        choose_b = None
        opponent_params = baseline.compile_tables(world.metadata['vocabulary'], world.dex)
    else:
        second = catalog(b)
        mechanics_guard._require_trace_copy_pairing(engine, world.metadata, second, context='diagnostic')
        rival = engine_device_observation.compile_tables(world.metadata, catalog=second)
        # Both catalogs use this world's dex and metadata. The remaining
        # belief inputs include the category mapping and all resolved masks
        # (in particular law 3 adds K1 and strike tables even on April).
        if (world.name == 'april' and first.source is second.source and first.masks == second.masks
                and a.identity['category_vocabulary_sha256'] == b.identity['category_vocabulary_sha256']):
            rival = rival._replace(belief=own.belief)
        allow_oov = world.name != 'april' and b.identity['kind'] != 'mixture'
        if not allow_oov:
            _check_team_categories(arrays, rival, b.vocabulary, world.metadata)
        choose_b = device._policy(b, allow_oov=allow_oov)
        opponent_params = b.params
    run = device._batch(engine, own, rival, choose_a, choose_b, max_requests)
    numeric = encoder_numeric.numeric_tables()
    totals = [0, 0]

    def execute(*args):
        import jax
        status, winners, requests, counts = run(*args, engine, own, rival, numeric)
        for missed, checked in jax.device_get(counts):
            totals[0] += int(missed)
            totals[1] += int(checked)
        return status, winners, requests

    outcomes = runner._play(cells, arrays, genders, execute, a.params, opponent_params, batch_size)
    missed, checked = totals
    return cells, outcomes, dict(occurrences=missed, checked=checked, rate=missed / checked if checked else 0.)


def evaluate(*, candidate, opponent=None, opponent_kind='auto', conditioning_token='UNKNOWN',
             opponent_conditioning_token=None, games=2, seed=0, batch_size=2, max_requests=250,
             april_root=None, engine_root=None, world=None, set_source=None, candidate_vocabulary=None,
             opponent_vocabulary=None, candidate_wise_ft=None, opponent_wise_ft=None,
             candidate_sha256=None, opponent_sha256=None, ruleset=None, set_source_root=None, vocabulary_root=None,
             candidate_checkpoint_sha256=None, opponent_checkpoint_sha256=None):
    start = time.perf_counter()
    _validate(games, batch_size, seed, max_requests)
    if ruleset is not None:
        from .mixture_evaluation import wire_ruleset
        target = wire_ruleset(ruleset)
        if not set_source_root or world is not None or set_source is not None:
            raise ValueError('explicit ruleset requires set_source_root and excludes legacy selectors')
        set_source = target.set_source or APRIL
        world = {APRIL: 'april', DECEMBER: 'december'}.get(set_source, ruleset)
        if world == 'april':
            if april_root and Path(april_root).resolve() != Path(set_source_root).resolve():
                raise ValueError('April roots differ')
            april_root = set_source_root
    else:
        world = 'april' if world is None else world
        if set_source_root or world not in SOURCES or set_source not in (None, SOURCES[world]):
            raise ValueError('invalid world or inconsistent set source')
        set_source = SOURCES[world]
    baseline = opponent_kind == 'max_damage' or (opponent_kind == 'auto' and opponent == 'max_damage')
    if baseline and (opponent not in (None, 'max_damage') or opponent_wise_ft or opponent_vocabulary
                     or opponent_sha256 is not None):
        raise ValueError('max_damage takes no archive')
    if not baseline and not opponent:
        raise ValueError('opponent archive required')
    world = _world(april_root or os.getenv('POKEZERO_SHOWDOWN_ROOT'),
                   engine_root or os.getenv('POKEZERO_ENGINE_SHOWDOWN_ROOT') or os.getenv('POKEZERO_SEARCH_TABLES_ROOT_24C80EEF'),
                   world, ruleset=ruleset, set_source_root=set_source_root)
    a = _reader(candidate, 'mixture', world, token=conditioning_token,
                checkpoint=candidate_checkpoint_sha256, vocabulary_root=vocabulary_root,
                vocabulary=candidate_vocabulary, wise_ft=candidate_wise_ft, expected_sha256=candidate_sha256)
    b = None if baseline else _reader(opponent, opponent_kind, world,
                                      token=conditioning_token if opponent_conditioning_token is None else opponent_conditioning_token,
                                      checkpoint=opponent_checkpoint_sha256, vocabulary_root=vocabulary_root,
                                      expected_sha256=opponent_sha256,
                                      vocabulary=opponent_vocabulary, wise_ft=opponent_wise_ft)
    if opponent_conditioning_token is not None and (b is None or b.identity['kind'] != 'mixture'):
        raise ValueError('only a mixture opponent accepts a conditioning token')
    rows = _bank(world, seed, games)
    cells, outcomes, legacy_oov = _play(world, a, b, rows, batch_size, max_requests)
    result = summarize(cells, outcomes, max_requests)
    elapsed = time.perf_counter() - start
    # _play aborts on ANY refused enabled lane, including nonfinite requested
    # logits, illegal actions and diverging state leaves. No rows are dropped.
    return dict(schema=SCHEMA, benchmark='diagnostic cross-contract / cross-era', promotion_eligible=False,
                candidate=a.identity, opponent='max_damage' if b is None else b.identity,
                mechanics_revision=ENGINE_MECHANICS_REVISION, set_source=set_source,
                engine_tree_sha256=world.show['compiled_tree_sha256'],
                world=world.name, team_generator_commit=world.generator['commit'], legacy_oov=legacy_oov,
                generator_tree_sha256=world.generator['compiled_tree_sha256'],
                generator_revision=world.generator['commit'], belief_source_hash=world.source.metadata.source_hash,
                conditioning_token=a.identity['conditioning_token'], inference='raw_legal_greedy_float32',
                seed=seed, team_seed_domain=world.domain, batch_size=batch_size, max_requests=max_requests,
                bank_sha256=hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
                bank_checked_against_training_seeds=False, refused=0, state_mismatches=0,
                nonfinite_logits=0, illegal_actions=0, wall_seconds=elapsed, games_per_second=games / elapsed,
                terminals=[[g.seed, g.seat, g.requests, g.capped, g.winner] for g in outcomes], **result)


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--candidate', required=True)
    p.add_argument('--opponent')
    p.add_argument('--opponent-kind', choices=KINDS, default='auto')
    p.add_argument('--conditioning-token', default='UNKNOWN', help='UNKNOWN, LIVE or a trained format ID')
    p.add_argument('--opponent-conditioning-token', help='defaults to the candidate token for a mixture')
    for role in ('candidate', 'opponent'):
        p.add_argument(f'--{role}-sha256', help='expected archive digest (required for WiSE-FT and alternate 9375 exports)')
        p.add_argument(f'--{role}-checkpoint-sha256')
        p.add_argument(f'--{role}-vocabulary', type=Path)
        p.add_argument(f'--{role}-wise-ft', type=Path)
    p.add_argument('--world', choices=SOURCES)
    p.add_argument('--ruleset')
    p.add_argument('--set-source-root', type=Path)
    p.add_argument('--vocabulary-root', type=Path)
    p.add_argument('--set-source', choices=SOURCES.values(), help='optional assertion of the selected source')
    p.add_argument('--april-root', type=Path)
    p.add_argument('--engine-root', '--engine-showdown-root', type=Path)
    p.add_argument('--games', type=int, required=True)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--max-requests', type=int, default=250)
    p.add_argument('--out', required=True, type=Path)
    return p


def main(argv=None):
    args = vars(parser().parse_args(argv))
    out = args.pop('out')
    _validate(args['games'], args['batch_size'], args['seed'], args['max_requests'])
    if out.exists():
        raise FileExistsError(out)
    import jax
    if jax.default_backend() != 'gpu':
        raise ValueError('the CLI requires a GPU')
    jax.config.update('jax_enable_x64', False)
    jax.config.update('jax_default_matmul_precision', 'highest')
    receipt = evaluate(**args)
    with out.open('x') as stream:
        json.dump(receipt, stream, sort_keys=True, allow_nan=False)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
