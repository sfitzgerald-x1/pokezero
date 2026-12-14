"""Run the two S0 PROGRESS panels against a committed V2 milestone (``evaluate``), or one declared match of a declared
run's milestone (``evaluate_declared``).

The undeclared path is the original panel runner, unchanged except that a declared run reaching it is refused by name.
The declared path builds its world from the caller's expectations, loads no champion, and keeps immutable numbered
attempts per match; see the section header below."""

import argparse
from dataclasses import asdict, dataclass, replace
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

from .v2_engine_evaluation import PANEL_PAIRS, SEATS, Terminal, schedule, score


CONFIG_SCHEMA = 'pokezero.v2.engine_eval.inputs.v1'
RECEIPT_SCHEMA = 'pokezero.v2.engine_eval.receipt.v1'


def _artifact(ref):
    from pokezero.v5_evaluation import Artifact
    return Artifact(**ref)


def _decode(starts, *, metadata, show):
    import numpy as np
    from .team_pool import FIELDS

    node = _artifact(show['node']).verify()
    packed = [row['teams'][owner] for row in starts for owner in SEATS]
    script = Path(__file__).with_name('v2_engine_eval_starts.cjs')
    decoded = json.loads(subprocess.check_output(
        [node, script, show['root'], show['compiled_tree_sha256']], input=json.dumps(packed), text=True))
    if decoded['vocabulary'] != metadata['vocabulary'] or len(decoded['teams']) != len(packed):
        raise ValueError('decoded teams differ from the engine vocabulary or registered count')
    fields = (*FIELDS, 'happiness', 'gender')
    arrays = {name: np.asarray([[mon[name] for mon in team] for team in decoded['teams']], np.int32)
              for name in fields}
    return arrays, decoded['genderPolicy']


def _raw(arrays, gender_policy, cells):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from . import transition
    from .gender import validate_policy

    indices = 2 * np.asarray([cell.offset for cell in cells], np.int32)[:, None] + np.arange(2)
    seeds = jnp.asarray([cell.seed for cell in cells], jnp.uint32)
    chance = jax.vmap(jax.random.PRNGKey)(seeds)
    state = transition.state_from_pool(arrays, indices)._replace(keys=chance)
    codes = validate_policy(gender_policy, gender_policy['species'])
    fixed = codes[arrays['species'][indices]]
    explicit = arrays['gender'][indices]
    if np.any((fixed < 0) & (explicit < 0)):
        raise ValueError('registered start has an unresolved gender law')

    def mixed(key):
        key = jax.random.fold_in(key, 0x067B3D92)
        return jax.random.randint(key, (2, 6), 1, 3, dtype=jnp.int32)

    gender = jnp.where(explicit >= 0, explicit, jnp.where(fixed == 3, jax.vmap(mixed)(chance), fixed))
    return state._replace(gender=gender), seeds


def _prepare(config):
    from pokezero.category_vocab import CategoryVocabulary
    from pokezero.dex import load_showdown_dex_cached
    from pokezero.live_protocol_actor import ActorContract, _vocab_sha
    from pokezero.randbat import load_gen3_randbat_source_cached
    from pokezero.v5_progress_evaluation import SCHEMA as PROGRESS_SCHEMA
    from . import champion_evaluator, engine_device_observation, public_belief, transition, v4_encoder

    profile = _artifact(config['progress_profile']).document()
    if profile['schema'] != PROGRESS_SCHEMA or type(profile['max_requests']) is not int or profile['max_requests'] <= 0:
        raise ValueError('registered PROGRESS profile and cap required')
    runtime = _artifact(profile['runtime']).document()
    show = runtime['showdown']
    node = _artifact(show['node']).verify()
    if node.name != 'node':
        raise ValueError('pinned Node executable must have its normal name')
    os.environ['PATH'] = os.pathsep.join((str(node.parent), os.environ['PATH']))

    metadata = _artifact(config['constructor_metadata']).document()
    if metadata['compiled_tree']['sha256'] != show['compiled_tree_sha256']:
        raise ValueError('engine and registered PROGRESS dex trees differ')
    document = _artifact(runtime['category_vocabulary']).document()
    vocabulary = CategoryVocabulary(tuple(document['tokens']), document['oov_buckets'], document['aliases'])
    original = ActorContract.champion()
    source = load_gen3_randbat_source_cached(show['root'])
    if (show['commit'] != original.showdown_revision or _vocab_sha(vocabulary) != original.category_vocab_sha256
            or source.metadata.source_hash != original.belief_set_source_hash):
        raise ValueError('original acting vocabulary and belief source required')
    dex = load_showdown_dex_cached(show['root'])
    belief = public_belief.compile_source(source)

    def compile_catalog(contract):
        return v4_encoder.compile_encoder(belief, dex, vocabulary,
            checkpoint_sha256=contract.checkpoint_sha256, feature_masks=contract.encoder_masks())

    archive = _artifact(config['champion_archive'])
    champion = champion_evaluator.load(archive.path, expected_archive_sha256=archive.sha256,
        expected_checkpoint_sha256=profile['champion']['sha256'], precision='float32')
    champion_catalog = compile_catalog(original)
    champion_evaluator.check_binding(champion, champion_catalog)
    champion_tables = engine_device_observation.compile_tables(metadata, catalog=champion_catalog)
    engine = transition.tables_from_metadata(metadata)
    return profile, show, metadata, vocabulary, compile_catalog, dex, engine, champion, champion_tables


def _candidate(request, vocab, metadata, compile_catalog, *, champion_tables=None):
    from pokezero import v5_deferred_evaluation as deferred, v5_run
    from pokezero.checkpoint_self_moves import archive_self_moves
    from pokezero import posterior_law_flag as law
    from pokezero.live_protocol_actor import ActorContract
    from pokezero.v5_model import V5ModelConfig
    from pokezero.v5_phasec import category_binding
    from . import engine_device_observation, v5_model

    declaration = deferred.read_evaluation_declaration(request.run_directory, request.declaration_sha256)
    declared_model = V5ModelConfig.from_metadata(declaration['model'])
    candidate, model_config, actor = v5_model.load(request.archive_path,
        expected_archive_sha256=request.snapshot.archive_sha256,
        expected_checkpoint_sha256=request.snapshot.checkpoint_sha256,
        expected_category_vocabulary_sha256=category_binding(vocab),
        expected_label_vocabulary_sha256=declared_model.label_vocabulary.sha256, enable_v5=True)
    if model_config != declared_model or v5_run._sha(model_config.metadata()) != request.snapshot.model_sha256:
        raise ValueError('the candidate model differs from the committed milestone')
    declared_law = law.read(declaration, context='candidate run')
    law.require_equal_declaration(law.read_declaration(actor, context='candidate archive'),
                                  law.run_declaration(declared_law), context='candidate archive')
    champion_contract = ActorContract.champion()
    contract = replace(champion_contract, checkpoint_sha256=request.snapshot.checkpoint_sha256,
                       model_config_sha256=request.snapshot.model_sha256, self_moves=archive_self_moves(actor),
                       set_posterior_law=declared_law)
    if contract.self_moves != declaration.get('self_moves', False):
        raise ValueError('candidate self-move encoding differs from its declaration')
    if champion_tables is not None and contract.encoder_masks() == champion_contract.encoder_masks():
        tables = champion_tables
    else:
        tables = engine_device_observation.compile_tables(metadata, catalog=compile_catalog(contract))
    return candidate, model_config, tables


def _play(cells, arrays, gender_policy, execute, candidate, opponent, batch_size, *, progress=None):
    import jax
    import jax.numpy as jnp
    from .v5_device_rollout import CAPPED, COMPLETE

    outcomes = []
    for offset in range(0, len(cells), batch_size):
        real = cells[offset:offset + batch_size]
        batch = real + [real[-1]] * (batch_size - len(real))
        state, seeds = _raw(arrays, gender_policy, batch)
        seats = jnp.asarray([cell.seat for cell in batch], jnp.int32)
        enabled = jnp.arange(batch_size) < len(real)
        status, winners, requests = jax.device_get(execute(state, seats, seeds, enabled, candidate, opponent))
        for cell, state_code, winner, frames in zip(real, status, winners, requests):
            if state_code not in (COMPLETE, CAPPED):
                raise ValueError(f'engine refused seed {cell.seed} on seat {cell.seat}')
            capped = bool(state_code == CAPPED)
            outcomes.append(Terminal(cell.seed, cell.seat, int(frames), capped, None if capped else int(winner)))
        if progress is not None:
            progress(len(outcomes))
    return outcomes


def _publish(path, receipt):
    """Publish one complete receipt even if a dispatcher repeats this look."""
    from pokezero.v5_deferred_evaluation import sync_directory

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.pending-', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write((json.dumps(receipt, sort_keys=True, allow_nan=False) + '\n').encode())
            stream.flush()
            os.fchmod(stream.fileno(), 0o444)
            os.fsync(stream.fileno())
            try:
                os.link(temporary, path)
            except FileExistsError:
                return _existing(path, receipt['binding'])
            sync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)
    return receipt


def _existing(path, binding):
    try:
        receipt = json.loads(path.read_bytes())
    except FileNotFoundError:
        return None
    if receipt['schema'] != RECEIPT_SCHEMA or receipt['binding'] != binding:
        raise ValueError('existing receipt belongs to a different evaluator or milestone')
    return receipt


def evaluate(dispatch, config_ref, output, *, source_sha, batch_size, progress=None):
    import jax
    from pokezero import v5_deferred_evaluation as deferred
    from . import v2_engine_eval_max_damage, v2_engine_evaluation_device as device

    start = time.perf_counter()
    output = Path(output).resolve()
    binding = dict(dispatch_sha256=dispatch.sha256, config_sha256=config_ref.sha256,
                   engine_source_sha=source_sha, precision='float32', batch_size=batch_size)
    request = deferred.read_owned_milestone(dispatch)
    if output.is_relative_to(request.run_directory):
        raise ValueError('write evaluation receipts outside the immutable training root')
    _refuse_declared_run(request)
    if receipt := _existing(output, binding):
        return receipt
    if len(jax.devices()) != 1 or jax.devices()[0].platform != 'gpu':
        raise ValueError('the panel runner requires one GPU')
    config = config_ref.document()
    if config['schema'] != CONFIG_SCHEMA or set(config['banks']) != set(PANEL_PAIRS):
        raise ValueError('the two original PROGRESS team banks are required')
    profile, show, metadata, vocab, compile_catalog, dex, engine, champion, champion_tables = _prepare(config)
    candidate, model_config, candidate_tables = _candidate(
        request, vocab, metadata, compile_catalog, champion_tables=champion_tables)
    max_damage = v2_engine_eval_max_damage.compile_tables(metadata['vocabulary'], dex)
    rivals = {
        'champion_9375': (device.champion_opponent(champion, champion_tables), champion.params, champion_tables),
        'max_damage': (v2_engine_eval_max_damage.opponent(max_damage, engine.struggle), None, None),
    }
    cap = profile['max_requests']
    panels = {}
    for name, (opponent, weights, opponent_tables) in rivals.items():
        panel_start = time.perf_counter()
        bank = _artifact(config['banks'][name]).document()
        if len(bank) != PANEL_PAIRS[name]:
            raise ValueError(f'wrong registered pair count for {name}')
        cells = schedule(bank)
        notify = None if progress is None else partial(progress, name, len(cells))
        if notify is not None:
            notify(0)
        arrays, gender_policy = _decode(bank, metadata=metadata, show=show)
        execute = device.make_batch(engine, candidate_tables, model_config, opponent, max_requests=cap,
                                    opponent_tables=opponent_tables)
        outcomes = _play(cells, arrays, gender_policy, execute, candidate, weights, batch_size, progress=notify)
        stats = score(cells, outcomes, max_requests=cap, interim=name == 'champion_9375')
        elapsed = time.perf_counter() - panel_start
        panels[name] = dict(stats, wall_seconds=elapsed, games_per_second=stats['games'] / elapsed,
                            outcomes=[asdict(terminal) for terminal in outcomes])
    deferred.require_live_milestone(request)
    elapsed = time.perf_counter() - start
    receipt = dict(schema=RECEIPT_SCHEMA, binding=binding, declared_games=request.declared_games,
                   checkpoint_sha256=request.snapshot.checkpoint_sha256,
                   champion_checkpoint_sha256=champion.checkpoint_sha256, max_requests=cap,
                   wall_seconds=elapsed, gpu_seconds=elapsed,
                   games_per_second=sum(panel['games'] for panel in panels.values()) / elapsed, panels=panels)
    return _publish(output, receipt)


# ---------------------------------------------------------------------------------------------------- declared path
# A DECLARED run (its declaration names a set source and a mechanics revision) is evaluated here and only here, one
# match (candidate milestone, opponent, bank) per call:
# - its world is the run's rule set: pokezero.rulesets.of on the run's and each archive's own pair must give the
#   expected rule set by name. Set source and vocabulary come through set_source.load, the contract through
#   ActorContract.for_set_source, the verified checkout and identities through declared_binding.effective_binding;
#   each binding is compared, in both directions, with the caller's DeclaredExpectations (the frozen plan, the run
#   declaration and the verified runtime), never with archive metadata;
# - no champion is loaded;
# - device tables are reused only when every binding of the world AND the encoder masks are equal (_TableCache);
# - make_batch runs only after both sides are verified to carry the same world (_declared_batch);
# - each match keeps immutable numbered attempts under one exclusive owner file (begin_attempt).

DECLARED_CONFIG_SCHEMA = 'pokezero.v2.engine_eval.declared_inputs.v1'
DECLARED_CONFIG_KEYS = ('bank', 'constructor_metadata', 'runtime', 'schema')
DECLARED_RECEIPT_SCHEMA = 'pokezero.v2.engine_eval.declared_receipt.v1'
ATTEMPT_SCHEMA = 'pokezero.v2.engine_eval.attempt.v1'
OWNER_FILE = 'owner.json'
_DIGESTS = ('ruleset_sha256', 'compiled_tree_sha256', 'dex_sha256', 'category_vocabulary_binding', 'label_vocabulary_sha256',
            'set_posterior_law_sha256', 'v5_calc_sha256')


class DeclaredEvaluationError(ValueError):
    """Every refusal of the declared path."""


def _hex(value, size=64):
    return type(value) is str and len(value) == size and all(c in '0123456789abcdef' for c in value)


def _canon(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _declarations(document, *, context):
    """(set source, mechanics revision) a document declares, each None when absent."""
    from pokezero import mechanics_revision as declared_mechanics, set_source as declared_source
    return (declared_source.read_declaration(document, context=context)[0],
            declared_mechanics.read_declaration(document, context=context))


def _refuse_declared_run(request):
    """The original panels refuse a declared run or archive by name before anything is loaded."""
    from pokezero import v5_deferred_evaluation as deferred
    from .v5_live_protocol import archive_mechanics_revision, archive_set_source
    declaration = deferred.read_evaluation_declaration(request.run_directory, request.declaration_sha256)
    run = _declarations(declaration, context='run declaration')
    archive = archive_set_source(request.archive_path), archive_mechanics_revision(request.archive_path)
    if run != (None, None) or archive != (None, None):
        raise DeclaredEvaluationError(f'a declared run or archive (run {run}, archive {archive}) is evaluated only by '
                                      f'evaluate_declared, never by the original panels')


_EXPECTATION_FIELDS = ('ruleset', 'ruleset_sha256', 'set_source', 'mechanics_revision', 'compiled_tree_sha256', 'dex_sha256',
                       'category_vocabulary_binding', 'category_vocab_size', 'label_vocabulary_sha256',
                       'set_posterior_law', 'set_posterior_law_sha256', 'self_moves', 'v5_calc_sha256')


@dataclass(frozen=True)
class DeclaredExpectations:
    """What a declared match must find, from the frozen plan, the run declaration and the verified runtime (never from
    an archive). Every field is required and exactly typed. Consumers never read these attributes: ``_expected`` reads
    the instance's own values once, checks them, and returns the plain dict every consumer of one call uses. The rule
    set (pokezero.rulesets, by name) must hash, from its own slot values, to ``ruleset_sha256`` (the caller's pin, never
    the module's) and be exactly this set source, mechanics revision and compiled simulator tree."""
    ruleset: str
    ruleset_sha256: str
    set_source: str
    mechanics_revision: str
    compiled_tree_sha256: str
    dex_sha256: str
    category_vocabulary_binding: str
    category_vocab_size: int
    label_vocabulary_sha256: str
    set_posterior_law: int
    set_posterior_law_sha256: str
    self_moves: bool
    v5_calc_sha256: str

    def __post_init__(self):
        _expected(self)

    @classmethod
    def from_plan(cls, world, model_bindings, *, dex_sha256, ruleset_sha256):
        """From a frozen plan's world and model-binding blocks, the verified runtime's dex digest and the rule set's pinned
        canonical digest (from the execution registration)."""
        if type(world) is not dict or type(model_bindings) is not dict:
            raise DeclaredEvaluationError('declared expectations: the plan blocks are dicts')
        b = model_bindings
        return cls(world['ruleset'], ruleset_sha256, world['set_source'], world['mechanics_revision'], world['simulator_compiled_tree_sha256'],
                   dex_sha256, b['category_vocabulary_binding'], b['category_vocab_size'], b['label_vocabulary_sha256'],
                   b['set_posterior_law'], b['set_posterior_law_sha256'], b['self_moves'], b['v5_calc_sha256'])


def _expected(expectations):
    """The expectations' own values (the instance ``__dict__``, after an exact-type check), checked with exact types
    before any comparison, as a fresh plain dict: what every consumer of the call reads."""
    from pokezero import mechanics_revision as declared_mechanics, posterior_law_flag as law, rulesets
    from pokezero import set_source as declared_source
    context = 'declared expectations'
    if type(expectations) is not DeclaredExpectations:
        raise DeclaredEvaluationError(f'{context}: DeclaredExpectations are required')
    values = object.__getattribute__(expectations, '__dict__')
    if type(values) is not dict or set(values) != set(_EXPECTATION_FIELDS):
        raise DeclaredEvaluationError(f'{context}: the expectations do not carry exactly their fields')
    e = {name: values[name] for name in _EXPECTATION_FIELDS}
    if type(e['ruleset']) is not str or type(e['set_source']) is not str or type(e['mechanics_revision']) is not str:
        raise DeclaredEvaluationError(f'{context}: a rule set, a set source and a mechanics revision are all required, '
                                      f'as strs')
    if not all(_hex(e[name]) for name in _DIGESTS):
        raise DeclaredEvaluationError(f'{context}: every digest is an exact sha256 hex str')
    if (type(e['category_vocab_size']) is not int or e['category_vocab_size'] <= 0 or type(e['self_moves']) is not bool
            or type(e['set_posterior_law']) is not int):
        raise DeclaredEvaluationError(f'{context}: a positive int vocabulary size, a bool self_moves and an int '
                                      f'posterior law are required')
    # The rule set by name (refused by name while not usable on this tree), read from its own slots against the pin.
    record = _ruleset(rulesets.get(e['ruleset']), e['ruleset_sha256'], context=context)
    if (record['name'], record['set_source'], record['mechanics_revision'],
            record['simulator_compiled_tree_sha256']) != (e['ruleset'], e['set_source'], e['mechanics_revision'],
                                                          e['compiled_tree_sha256']):
        raise DeclaredEvaluationError(f"{context}: rule set '{e['ruleset']}' is not this set source, mechanics revision "
                                      f"and compiled simulator tree")
    declared_source.check(e['set_source'], context=context)
    declared_mechanics.check(e['mechanics_revision'], context=context)
    law.check(e['set_posterior_law'], context=context)
    if law.run_declaration(e['set_posterior_law'], e['set_source']) != (e['set_posterior_law'],
                                                                        e['set_posterior_law_sha256']):
        raise DeclaredEvaluationError(f'{context}: the posterior law hash is not the one its law and set source give')
    lineage = declared_source.lineage(e['set_source'])
    if (e['category_vocabulary_binding'], e['category_vocab_size'], e['label_vocabulary_sha256']) != (
            lineage.category_vocabulary_binding, lineage.category_vocab_size, lineage.label_vocabulary_sha256):
        raise DeclaredEvaluationError(f"{context}: the vocabularies are not set source '{e['set_source']}''s lineage's")
    return e


RULESET_SCHEMA = 'pokezero.ruleset.v1'
_RULESET_FIELDS = ('name', 'format', 'set_source', 'mechanics_revision', 'simulator_compiled_tree_sha256',
                   'team_builder')


def _ruleset(record, pin, *, context):
    """A rule-set record's values, never its own digest or identity: read from its tuple slots after an exact-type
    and length check; every named field must equal its slot (exact type first); the canonical JSON of the slots and
    the schema (sort_keys, ',' ':' separators, ASCII) must hash to the caller's ``pin``."""
    from pokezero import rulesets
    if type(record) is not rulesets.RuleSet or tuple.__len__(record) != len(_RULESET_FIELDS):
        raise DeclaredEvaluationError(f'{context}: the rule set is not exactly a rule-set record')
    slots = tuple(tuple.__getitem__(record, i) for i in range(len(_RULESET_FIELDS)))
    kinds = (str, str, (str, type(None)), (str, type(None)), str, str)
    if not all(type(value) is kind or type(kind) is tuple and type(value) in kind for value, kind in zip(slots, kinds)):
        raise DeclaredEvaluationError(f'{context}: the rule-set record has a value of another type')
    for name, slot in zip(_RULESET_FIELDS, slots):
        named = getattr(record, name)
        if type(named) is not type(slot) or named != slot:
            raise DeclaredEvaluationError(f'{context}: the rule-set record\'s {name} does not read as its value')
    values = dict(zip(_RULESET_FIELDS, slots))
    canonical = json.dumps(dict(values, schema=RULESET_SCHEMA), sort_keys=True, separators=(',', ':'),
                           ensure_ascii=True).encode()
    if not _hex(pin) or hashlib.sha256(canonical).hexdigest() != pin:
        raise DeclaredEvaluationError(f'{context}: the rule set {_shown(slots[0])} is not the pinned record')
    return values


_PLAIN = (str, int, bool, type(None))


def _shown(value):
    """A value for a refusal message: shown only when it is exactly a plain scalar, else by its type's name."""
    return repr(value) if type(value) in _PLAIN else f'a {type(value).__name__}'


def _require_equal(checks):
    for where, name, found, expected in checks:
        if type(found) is not type(expected) or found != expected:
            raise DeclaredEvaluationError(f'declared evaluation: the {where} has {name} {_shown(found)}, but the '
                                          f'expectation is {_shown(expected)}')


def _verify_world(expected, declaration, runtime, checkout):
    """(effective binding, declared model): every binding of the run declaration, the runtime document and the verified
    checkout equals the expectation (an absence on either side refuses), and so does the effective binding built from
    them against the registries."""
    from types import SimpleNamespace
    from pokezero import declared_binding, mechanics_revision as declared_mechanics, posterior_law_flag as law
    from pokezero import rulesets, set_source as declared_source
    from pokezero.v5_model import V5ModelConfig
    e = expected   # the dict _expected returned, in this call
    if type(e) is not dict:
        raise DeclaredEvaluationError('declared evaluation: the checked expectations are required')
    source, revision = _declarations(declaration, context='run declaration')
    run_law = law.read_declaration(declaration, context='run declaration')
    model = V5ModelConfig.from_metadata(declaration['model'])
    run = SimpleNamespace(model=model, set_source=source, mechanics_revision=revision, set_posterior_law=run_law[0],
                          v5_calc_sha256=declaration.get('v5_calc_sha256'))
    _require_equal([
        ('run declaration', 'set_source', source, e['set_source']),
        ('run declaration', 'mechanics_revision', revision, e['mechanics_revision']),
        ('run declaration', 'set_posterior_law', run_law[0], e['set_posterior_law']),
        ('run declaration', 'set_posterior_law_sha256', run_law[1], e['set_posterior_law_sha256']),
        ('run declaration', 'self_moves', declaration.get('self_moves', False), e['self_moves']),
        ('run declaration', 'v5_calc_sha256', run.v5_calc_sha256, e['v5_calc_sha256']),
        ('run declaration', 'category_vocabulary_binding', model.category_vocabulary_sha256,
         e['category_vocabulary_binding']),
        ('run declaration', 'category_vocab_size', model.category_vocab_size, e['category_vocab_size']),
        ('run declaration', 'label_vocabulary_sha256', model.label_vocabulary.sha256, e['label_vocabulary_sha256']),
        ('runtime', 'set_source', declared_source.runtime_declaration(runtime)[0], e['set_source']),
        ('runtime', 'mechanics_revision', declared_mechanics.read_declaration(runtime, context='runtime'),
         e['mechanics_revision']),
        ('runtime', 'compiled_tree_sha256', runtime['showdown']['compiled_tree_sha256'], e['compiled_tree_sha256']),
        ('verified checkout', 'revision', checkout.revision, e['mechanics_revision']),
        ('verified checkout', 'compiled_tree_sha256', checkout.compiled_tree_sha256, e['compiled_tree_sha256']),
        ('verified checkout', 'dex_sha256', checkout.dex_sha256, e['dex_sha256']),
    ])
    # the run's own pair names the expected rule set, read from its slots against the caller's pin
    record = _ruleset(rulesets.of(source, revision), e['ruleset_sha256'], context='run declaration rule set')
    _require_equal([('run declaration', 'rule set', record['name'], e['ruleset'])])
    binding = declared_binding.effective_binding(run, checkout, context='declared evaluation')
    identity = binding.identity()
    _require_equal([('effective binding', name, identity[name], e[attr]) for name, attr in (
        ('set_source', 'set_source'), ('mechanics_revision', 'mechanics_revision'),
        ('category_binding', 'category_vocabulary_binding'), ('category_vocab_size', 'category_vocab_size'),
        ('label_vocabulary_sha256', 'label_vocabulary_sha256'), ('set_posterior_law', 'set_posterior_law'),
        ('v5_calc_sha256', 'v5_calc_sha256'))] + [
        ('effective binding', 'checkout ' + name, identity['checkout'][name], e[attr]) for name, attr in (
            ('revision', 'mechanics_revision'), ('compiled_tree_sha256', 'compiled_tree_sha256'),
            ('dex_sha256', 'dex_sha256'))])
    return binding, model


def _world_identity(binding, expected, *, belief_source_hash, constructor_tree_sha256):
    """Every binding of one declared world: the effective binding's identity plus the law hash, the belief source and
    the constructor metadata's compiled tree."""
    return dict(binding.identity(), ruleset=expected['ruleset'], ruleset_sha256=expected['ruleset_sha256'],
                set_posterior_law_sha256=expected['set_posterior_law_sha256'],
                belief_source_hash=belief_source_hash, constructor_compiled_tree_sha256=constructor_tree_sha256)


@dataclass(frozen=True, eq=False)
class _World:
    expected: dict
    identity: dict
    contract: object
    model: object
    show: dict
    metadata: dict
    vocabulary: object
    dex: object
    belief: object
    engine: object


def _declared_prepare(config, expected, declaration):
    """The declared world, verified against the expectations. No champion is read or loaded."""
    from pokezero import declared_binding, v5_worker as worker
    from pokezero.category_vocab import CategoryVocabulary
    from pokezero.live_protocol_actor import ActorContract, _vocab_sha
    from pokezero.v5_phasec import category_binding
    from . import public_belief, transition
    e = expected
    runtime = _artifact(config['runtime']).document()
    show = runtime['showdown']
    node = _artifact(show['node']).verify()
    if node.name != 'node':
        raise ValueError('pinned Node executable must have its normal name')
    os.environ['PATH'] = os.pathsep.join((str(node.parent), os.environ['PATH']))
    contract = ActorContract.for_set_source(e['set_source'], e['mechanics_revision'])
    checkout = declared_binding.verify_mechanics_checkout(runtime, contract, context='declared evaluation runtime')
    binding, model = _verify_world(e, declaration, runtime, checkout)
    metadata = _artifact(config['constructor_metadata']).document()
    _require_equal([('constructor metadata', 'compiled tree', metadata['compiled_tree']['sha256'],
                     e['compiled_tree_sha256'])])
    document = _artifact(runtime['category_vocabulary']).document()
    vocabulary = CategoryVocabulary(tuple(document['tokens']), document['oov_buckets'], document['aliases'])
    _require_equal([('runtime vocabulary', 'tokens digest', _vocab_sha(vocabulary), contract.category_vocab_sha256),
                    ('runtime vocabulary', 'category binding', category_binding(vocabulary),
                     e['category_vocabulary_binding']),
                    ('runtime vocabulary', 'size', vocabulary.size, e['category_vocab_size'])])
    # set_source.load: every table rebuilt from the pin and the verified checkout and compared with the lineage
    source = worker.declared_tables(runtime, document, checkout=checkout).world.source
    _require_equal([('belief source', 'source hash', source.metadata.source_hash, contract.belief_set_source_hash)])
    dex = declared_binding.check_checkout(checkout, context='declared evaluation catalog').dex
    identity = _world_identity(binding, e, belief_source_hash=source.metadata.source_hash,
                               constructor_tree_sha256=metadata['compiled_tree']['sha256'])
    return _World(e, identity, contract, model, show, metadata, vocabulary, dex, public_belief.compile_source(source),
                  transition.tables_from_metadata(metadata))


@dataclass(frozen=True, eq=False)
class _Tables:
    world: str      # canonical world identity the tables were compiled in
    masks: str      # canonical encoder masks they were compiled with
    device: object


def _masks(contract):
    return _canon(contract.encoder_masks())


class _TableCache:
    """The device tables of ONE declared match, never process-global: an entry is reused only when its world identity
    (every binding) AND its encoder masks equal the request's; anything else is compiled fresh."""

    def __init__(self, compile_tables):
        self._compile = compile_tables
        self._entries = []

    def tables(self, world, contract):
        key = _canon(world.identity), _masks(contract)
        for entry in self._entries:
            if (entry.world, entry.masks) == key:
                return entry
        entry = _Tables(*key, self._compile(world, contract))
        self._entries.append(entry)
        return entry


def _compile_declared_tables(world, contract):
    from . import engine_device_observation, v4_encoder
    catalog = v4_encoder.compile_encoder(world.belief, world.dex, world.vocabulary,
        checkpoint_sha256=contract.checkpoint_sha256, feature_masks=contract.encoder_masks())
    return engine_device_observation.compile_tables(world.metadata, catalog=catalog)


@dataclass(frozen=True, eq=False)
class _Side:
    world: str
    choose: object        # the opponent's policy; None for the candidate, which plays make_batch's own slot
    params: object
    model_config: object
    contract: object
    tables: object        # _Tables, or None for a state-only opponent
    snapshot: dict | None


def _v5_opponent(model_config, tables):
    """A declared anchor on its own verified tables, raw greedy over legal actions like the candidate's slot."""
    from . import engine_device_observation as encoder, v5_model
    from .v2_engine_evaluation_device import _choose, _observe

    def choose(params, state, public, sides, legal, seeds, requests):
        observation = _observe(state, public, sides, legal, tables)
        output = v5_model.forward(params, encoder.actor_inputs(observation), model_config, compute_dtype='float32')
        action, valid = _choose(output, observation)
        return encoder.map_actions(observation, state, sides, action), valid

    return choose


def _declared_actor(request, world, cache, *, role):
    """A declared archive of the run (candidate or anchor) against the world's expectations, never its own metadata."""
    from pokezero import mechanics_revision as declared_mechanics, posterior_law_flag as law
    from pokezero import rulesets, set_source as declared_source, v5_run
    from pokezero.checkpoint_self_moves import archive_self_moves
    from . import v5_model
    from .v5_live_protocol import archive_mechanics_revision, archive_set_source
    e = world.expected
    context = f'declared {role} archive'
    # The archive's own declarations, read unbound only to refuse a difference by name before anything is loaded; the
    # bound comparison (digest, lineage vocabularies, calculator commitment) is v5_model.load's.
    pair = archive_set_source(request.archive_path), archive_mechanics_revision(request.archive_path)
    declared_source.require_equal(pair[0], e['set_source'], context=context)
    declared_mechanics.require_equal(pair[1], e['mechanics_revision'], context=context)
    record = _ruleset(rulesets.of(*pair), e['ruleset_sha256'], context=f'{context} rule set')
    _require_equal([(role + ' archive', 'rule set', record['name'], e['ruleset'])])
    params, model_config, actor = v5_model.load(request.archive_path,
        expected_archive_sha256=request.snapshot.archive_sha256,
        expected_checkpoint_sha256=request.snapshot.checkpoint_sha256,
        expected_category_vocabulary_sha256=e['category_vocabulary_binding'],
        expected_label_vocabulary_sha256=e['label_vocabulary_sha256'], enable_v5=True,
        expected_set_source=e['set_source'], expected_mechanics_revision=e['mechanics_revision'],
        expected_v5_calc_sha256=e['v5_calc_sha256'])
    if model_config != world.model or v5_run._sha(model_config.metadata()) != request.snapshot.model_sha256:
        raise DeclaredEvaluationError(f'{context}: the model differs from the run declaration or the milestone')
    law.require_equal_declaration(law.read_declaration(actor, context=context),
                                  (e['set_posterior_law'], e['set_posterior_law_sha256']), context=context)
    _require_equal([(role + ' archive', 'self_moves', archive_self_moves(actor), e['self_moves'])])
    contract = replace(world.contract, checkpoint_sha256=request.snapshot.checkpoint_sha256,
                       model_config_sha256=request.snapshot.model_sha256, self_moves=e['self_moves'],
                       set_posterior_law=e['set_posterior_law'])
    tables = cache.tables(world, contract)
    choose = None if role == 'candidate' else _v5_opponent(model_config, tables.device)
    return _Side(_canon(world.identity), choose, params, model_config, contract, tables, asdict(request.snapshot))


SEAT_RULE = 'p1_address_start_plus_2k_p2_plus_1'   # the k-th cluster's teams are addresses start+2k and start+2k+1
_BANK_PLAN_KEYS = ('bank_sha256', 'battle_seed_base', 'builder', 'builder_sha256', 'cluster_start', 'cluster_stop',
                   'constructor_address_start', 'constructor_address_stop', 'generator_executed_sha256', 'seat_rule',
                   'seed_domain', 'teams_per_cluster')


def _strict_json(blob, *, context):
    """JSON with no repeated member and no non-finite number."""
    def pairs(items):
        keys = [key for key, _ in items]
        if len(set(keys)) != len(keys):
            raise DeclaredEvaluationError(f'{context}: a JSON object repeats a member')
        return dict(items)

    def constant(name):
        raise DeclaredEvaluationError(f'{context}: a JSON number is not finite')

    try:
        return json.loads(blob, object_pairs_hook=pairs, parse_constant=constant)
    except (ValueError, UnicodeDecodeError) as error:
        if isinstance(error, DeclaredEvaluationError):
            raise
        raise DeclaredEvaluationError(f'{context}: not JSON') from None


def _bank_slice(blob, *, bank_sha256, plan_bank, set_source, ruleset_tree, panel_start, panel_stop):
    """(local rows, first cluster, first and last team address) of one panel's slice of a registered bank.

    The bank's original bytes must hash to the caller's registered ``bank_sha256`` (also the plan's). Its existing header
    is checked against independent values, never against itself: the builder path and digest against the plan; the
    executed generator digest against the plan and the set source's registered pin; the source hash against the
    lineage; the compiled simulator tree against the rule set; the seed domain against the set source; the cluster,
    address and battle-seed ranges against the plan, with two teams per cluster by ``SEAT_RULE``. Every start is
    checked in order (offset k, seed = battle-seed base + cluster, exactly two non-empty packed teams). The slice is
    the panel's own cluster range; its rows are re-indexed locally while the returned first cluster keeps the global
    cluster identities."""
    from pokezero import set_source as declared_source
    context = 'declared bank'
    if type(blob) is not bytes or not _hex(bank_sha256) or hashlib.sha256(blob).hexdigest() != bank_sha256:
        raise DeclaredEvaluationError(f'{context}: the bank bytes are not the registered bank')
    if (type(plan_bank) is not dict or not set(_BANK_PLAN_KEYS) <= set(plan_bank)
            or type(plan_bank['bank_sha256']) is not str or plan_bank['bank_sha256'] != bank_sha256):
        raise DeclaredEvaluationError(f'{context}: the plan does not register this bank')
    p = {key: plan_bank[key] for key in _BANK_PLAN_KEYS}
    ints = ('battle_seed_base', 'cluster_start', 'cluster_stop', 'constructor_address_start', 'constructor_address_stop',
            'teams_per_cluster')
    if not all(type(p[key]) is int and p[key] >= 0 for key in ints) or not all(
            type(p[key]) is str for key in set(_BANK_PLAN_KEYS) - set(ints)):
        raise DeclaredEvaluationError(f'{context}: the plan bank block is not exactly typed')
    clusters = p['cluster_stop'] - p['cluster_start']
    if (clusters <= 0 or p['seat_rule'] != SEAT_RULE or p['teams_per_cluster'] != 2
            or p['constructor_address_stop'] - p['constructor_address_start'] != 2 * clusters):
        raise DeclaredEvaluationError(f'{context}: the plan bank block is not two teams per cluster by the seat rule')
    if not (type(panel_start) is int and type(panel_stop) is int
            and p['cluster_start'] <= panel_start < panel_stop <= p['cluster_stop']):
        raise DeclaredEvaluationError(f'{context}: the panel clusters are not inside the bank')
    generator = declared_source.set_generator(set_source)
    lineage = declared_source.lineage(set_source)
    document = _strict_json(blob, context=context)
    if type(document) is not dict:
        raise DeclaredEvaluationError(f'{context}: the bank is a JSON object with a header and its starts')
    builder, root, starts = document.get('builder'), document.get('root_identity'), document.get('starts')
    if type(builder) is not dict or type(root) is not dict or type(starts) is not list:
        raise DeclaredEvaluationError(f'{context}: the bank header lacks its builder, root identity or starts')
    _require_equal([
        ('bank builder', 'path', builder.get('path'), p['builder']),
        ('bank builder', 'sha256', builder.get('sha256'), p['builder_sha256']),
        ('bank root identity', 'executed generator', root.get('executed_sha256'), p['generator_executed_sha256']),
        ('bank root identity', 'executed generator', root.get('executed_sha256'), generator['executed_sha256']),
        ('bank root identity', 'source hash', root.get('source_hash'), lineage.source_hash),
        ('bank root identity', 'compiled tree', root.get('dist_tree'), ruleset_tree),
        ('bank', 'seed domain', document.get('seed_domain'), p['seed_domain']),
        ('bank', 'seed domain', document.get('seed_domain'), generator['seed_domain']),
        ('bank', 'cluster start', document.get('cluster_start'), p['cluster_start']),
        ('bank', 'cluster stop', document.get('cluster_stop'), p['cluster_stop']),
        ('bank', 'address start', document.get('address_start'), p['constructor_address_start']),
        ('bank', 'address stop', document.get('address_stop'), p['constructor_address_stop']),
        ('bank', 'battle seed base', document.get('battle_seed_base'), p['battle_seed_base']),
        ('bank', 'start count', len(starts), clusters),
    ])
    for k, row in enumerate(starts):
        teams = row.get('teams') if type(row) is dict else None
        if (type(row) is not dict or set(row) != {'offset', 'seed', 'teams'} or type(row['offset']) is not int
                or row['offset'] != k or type(row['seed']) is not int
                or row['seed'] != p['battle_seed_base'] + p['cluster_start'] + k
                or type(teams) is not dict or set(teams) != set(SEATS)
                or not all(type(team) is str and team for team in teams.values())):
            raise DeclaredEvaluationError(f'{context}: start {k} is not the registered start of cluster '
                                          f'{p["cluster_start"] + k}')
    first, last = panel_start - p['cluster_start'], panel_stop - p['cluster_start']
    rows = [dict(offset=i, seed=starts[first + i]['seed'], teams=dict(starts[first + i]['teams']))
            for i in range(last - first)]
    addresses = (p['constructor_address_start'] + 2 * first, p['constructor_address_start'] + 2 * (last - 1) + 1)
    return rows, panel_start, addresses


def _max_damage_side(world):
    """The max-damage opponent on the declared world's engine vocabulary and verified dex."""
    from . import v2_engine_eval_max_damage as max_damage
    tables = max_damage.compile_tables(world.metadata['vocabulary'], world.dex)
    return _Side(_canon(world.identity), max_damage.opponent(tables, world.engine.struggle), None, None, None, None,
                 None)


def _declared_batch(world, candidate, opponent, *, max_requests):
    """make_batch, only once both sides carry the match's world and each side's tables carry that world and its own
    encoder masks: a mixed pair is never batched."""
    from . import v2_engine_evaluation_device as device
    expected = _canon(world.identity)
    if candidate.world != expected or opponent.world != expected:
        raise DeclaredEvaluationError('declared match: the two sides carry different worlds; a mixed pair is refused')
    if candidate.tables is None or candidate.contract is None:
        raise DeclaredEvaluationError('declared match: the candidate needs its own tables')
    for side in (candidate, opponent):
        if side.tables is not None and (side.tables.world != expected or side.tables.masks != _masks(side.contract)):
            raise DeclaredEvaluationError("declared match: device tables do not carry their side's world and encoder "
                                          "masks")
    return device.make_batch(world.engine, candidate.tables.device, candidate.model_config, opponent.choose,
                             max_requests=max_requests,
                             opponent_tables=None if opponent.tables is None else opponent.tables.device)


# ---- attempts: one directory per match, immutable numbered attempts, one exclusive owner file

@dataclass(frozen=True)
class Attempt:
    match_dir: Path
    path: Path
    number: int
    owner: str


def _write_once(path, document):
    """Publish an immutable JSON file; an existing file is never replaced (FileExistsError)."""
    from pokezero.v5_deferred_evaluation import sync_directory
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.pending-', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write((json.dumps(document, sort_keys=True, allow_nan=False) + '\n').encode())
            stream.flush()
            os.fchmod(stream.fileno(), 0o444)
            os.fsync(stream.fileno())
            os.link(temporary, path)
            sync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)
    return document


def _read(path):
    return json.loads(Path(path).read_bytes())


def _attempts(match_dir):
    found = sorted((int(m.group(1)), path) for path in Path(match_dir).iterdir()
                   if (m := re.fullmatch(r'attempt-(\d{4})', path.name)))
    if [number for number, _ in found] != list(range(1, len(found) + 1)):
        raise DeclaredEvaluationError(f'match {Path(match_dir).name}: attempts are not numbered consecutively from 1')
    return found


def _attempt_state(path):
    present = [name for name in ('receipt.json', 'failure.json', 'interrupted.json') if (path / name).exists()]
    if len(present) > 1:
        raise DeclaredEvaluationError(f'{path.name}: carries more than one outcome {present}')
    return {'receipt.json': 'complete', 'failure.json': 'failed', 'interrupted.json': 'interrupted'}.get(
        present[0] if present else None, 'open')


def _holder(lease):
    """The owner token a match's owner file names, or None when it has none."""
    try:
        record = _read(lease)
    except FileNotFoundError:
        return None
    if type(record) is not dict or set(record) != {'owner'} or type(record['owner']) is not str:
        raise DeclaredEvaluationError(f'{lease.parent.name}: the owner file is malformed')
    return record['owner']


def _release(attempt):
    lease = attempt.match_dir / OWNER_FILE
    if _holder(lease) == attempt.owner:
        lease.unlink(missing_ok=True)


def _owned(attempt):
    holder = _holder(attempt.match_dir / OWNER_FILE)
    if holder != attempt.owner or _attempt_state(attempt.path) != 'open':
        raise DeclaredEvaluationError(f'{attempt.path.name}: no longer owned by {attempt.owner!r} (now {holder!r}); '
                                      f'its outcome is not published')


def begin_attempt(match_dir, identity, *, owner, reclaim=None):
    """Take exclusive ownership of one match and open its next numbered attempt.

    Another live owner is a conflict, reported by name. ``reclaim`` names a previous owner the caller knows has ended;
    its open attempt is then kept and marked interrupted, never merged. A complete or failed attempt ends the match:
    it is never rerun. An attempt with another identity belongs to another evaluator or milestone and refuses."""
    token = re.compile(r'[A-Za-z0-9._:-]{1,128}')
    if (type(owner) is not str or not token.fullmatch(owner)
            or reclaim is not None and (type(reclaim) is not str or not token.fullmatch(reclaim) or reclaim == owner)):
        raise DeclaredEvaluationError('attempt: an owner (and a reclaimed owner) is a short token of letters, digits '
                                      'and ._:-, and the two differ')
    match_dir = Path(match_dir)
    match_dir.mkdir(parents=True, exist_ok=True)
    lease = match_dir / OWNER_FILE
    if reclaim is not None:
        holder = _holder(lease)
        if holder is None:
            raise DeclaredEvaluationError(f'match {match_dir.name}: nothing to reclaim, it has no owner')
        if holder != reclaim:
            raise DeclaredEvaluationError(f'match {match_dir.name}: owned by {holder!r}, not by {reclaim!r}')
        lease.unlink()
    try:
        _write_once(lease, dict(owner=owner))
    except FileExistsError:
        raise DeclaredEvaluationError(f'match {match_dir.name}: owned by {_holder(lease)!r}; an overlapping job '
                                      f'is refused') from None
    attempt = Attempt(match_dir, match_dir, 0, owner)
    try:
        attempts = _attempts(match_dir)
        for number, path in attempts:
            start = _read(path / 'start.json') if (path / 'start.json').exists() else None
            if start is not None and (type(start) is not dict or start.get('identity') != identity):
                raise DeclaredEvaluationError(f'{path.name}: belongs to a different evaluator or milestone')
            state = _attempt_state(path)
            if state in ('complete', 'failed'):
                raise DeclaredEvaluationError(f'match {match_dir.name}: attempt {number} is {state}; a match is never '
                                              f'rerun after a complete or failed attempt')
            if state == 'open':   # its owner is gone (we hold the lease): kept, marked, never merged
                _write_once(path / 'interrupted.json', dict(schema=ATTEMPT_SCHEMA, attempt=number,
                                                           marked_by=owner, next_attempt=len(attempts) + 1))
        number = len(attempts) + 1
        path = match_dir / f'attempt-{number:04d}'
        path.mkdir()
        _write_once(path / 'start.json', dict(schema=ATTEMPT_SCHEMA, attempt=number, owner=owner,
                                              reclaimed_from=reclaim, identity=identity, started_unix=time.time()))
    except BaseException:
        _release(attempt)
        raise
    return Attempt(match_dir, path, number, owner)


def finish_attempt(attempt, receipt):
    """Publish the attempt's receipt (immutable) and release the match."""
    _owned(attempt)
    _write_once(attempt.path / 'receipt.json', receipt)
    _release(attempt)
    return receipt


def fail_attempt(attempt, error):
    """Record why the attempt failed (immutable) and release the match; a failed match is not rerun."""
    _owned(attempt)
    _write_once(attempt.path / 'failure.json', dict(schema=ATTEMPT_SCHEMA, attempt=attempt.number,
                                                    error=type(error).__name__, message=str(error)[:4000]))
    _release(attempt)


def _score(games, cells, first_cluster, cap, block):
    """The match result, after every terminal is checked against its scheduled cell: the k-th terminal is the k-th
    cell's cluster, seat and seed, with exact int fields, 1 <= requests <= cap, a capped game exactly at the cap with
    no winner, a complete game with winner 0, 1 or 2. Any other terminal invalidates the match."""
    from . import eval_scorer as scorer
    if (type(games) is not list or len(games) != len(cells) or type(first_cluster) is not int
            or type(cap) is not int or cap <= 0):
        raise DeclaredEvaluationError('declared match: the terminals do not cover the schedule')
    keys = {'cluster', 'seat', 'status', 'winner', 'seed', 'requests'}
    played = []
    for game, cell in zip(games, cells):
        expected = (first_cluster + cell.offset, cell.seat, cell.seed)
        if (type(game) is not dict or set(game) != keys
                or not all(type(game[k]) is int for k in ('cluster', 'seat', 'seed', 'requests'))
                or (game['cluster'], game['seat'], game['seed']) != expected
                or not 1 <= game['requests'] <= cap or type(game['status']) is not str
                or (game['status'] == 'CAPPED' and (game['requests'] != cap or game['winner'] is not None))):
            raise DeclaredEvaluationError(f'declared match: the terminal of cluster {expected[0]} seat {expected[1]} '
                                          f'is not valid evidence for its scheduled cell')
        played.append(scorer.Game(game['cluster'], game['seat'], game['status'], game['winner']))
    clusters = sorted({first_cluster + cell.offset for cell in cells})
    result = scorer.summary(scorer.cluster_totals(played, clusters), scorer.ScorerSpec.from_plan(block))
    return dict(result, caps=scorer.caps(played), games=len(played))


_RECEIPT_KEYS = ('attempt', 'candidate', 'clusters', 'declared_games', 'games', 'gpu_seconds', 'identity', 'max_requests',
                 'opponent', 'result', 'schema', 'scorer', 'wall_seconds', 'world')


def scored_attempt(match_dir, identity, *, cells, first_cluster, cap, block, world=None, sides=None):
    """The match's completed receipt, re-admitted as evidence against the EXPECTED match the caller reconstructed (its
    schedule, cap and scorer), never against the receipt's own: the attempt chain is only interrupted attempts before
    one complete last attempt (a failed attempt ends the match), the receipt carries every field with its identity,
    cap, scorer, clusters and (when given) world and sides (candidate snapshot, opponent record) equal to the expected
    ones, and its result re-scores from its terminals checked cell by cell. None when no attempt is complete."""
    match_dir = Path(match_dir)
    if not match_dir.is_dir():
        return None
    attempts = _attempts(match_dir)
    states = [_attempt_state(path) for _, path in attempts]
    if 'failed' in states:
        raise DeclaredEvaluationError(f'match {match_dir.name}: attempt {states.index("failed") + 1} failed; a failed '
                                      f'match is never reused or rerun')
    if 'complete' not in states:
        return None
    number = states.index('complete') + 1
    if number != len(states) or any(state != 'interrupted' for state in states[:-1]):
        raise DeclaredEvaluationError(f'match {match_dir.name}: the attempt chain is not interrupted attempts before '
                                      f'one complete last attempt')
    path = attempts[-1][1]
    receipt, start = _read(path / 'receipt.json'), _read(path / 'start.json')
    clusters = [first_cluster, first_cluster + len({cell.offset for cell in cells})]
    if (type(receipt) is not dict or set(receipt) != set(_RECEIPT_KEYS) or type(start) is not dict
            or receipt['schema'] != DECLARED_RECEIPT_SCHEMA or receipt['identity'] != identity
            or start.get('identity') != identity or receipt['attempt'] != dict(number=number, owner=start.get('owner'))
            or receipt['max_requests'] != cap or type(receipt['max_requests']) is not int
            or receipt['scorer'] != block or receipt['clusters'] != clusters
            or (world is not None and receipt['world'] != world)
            or (sides is not None and (receipt['candidate'], receipt['opponent']) != sides)):
        raise DeclaredEvaluationError(f'{path.name}: is not a receipt of this expected match')
    if _score(receipt['games'], cells, first_cluster, cap, block) != receipt['result']:
        raise DeclaredEvaluationError(f'{path.name}: its result does not re-score from its terminal evidence')
    return receipt


def _committed_snapshot(request):
    """The request's snapshot, re-read from the run's COMMITTED state (v2_fused_state.read_state): exactly one committed
    snapshot carries its checkpoint digest, and it equals the request's snapshot identity field by field."""
    from pokezero import v2_fused_state
    from pokezero.v5_run import Snapshot
    if type(request.snapshot) is not Snapshot:
        raise DeclaredEvaluationError('declared evaluation: a milestone request carries an exact snapshot identity')
    expected = asdict(request.snapshot)
    state = v2_fused_state.read_state(request.run_directory, include_full_reports=False)
    payloads = state.get('snapshots') if type(state) is dict else None
    if type(payloads) is not list or not all(type(p) is dict and set(p) == set(expected) for p in payloads):
        raise DeclaredEvaluationError('declared evaluation: the committed state carries no exact snapshot list')
    matches = [p for p in payloads if type(p['checkpoint_sha256']) is str
               and p['checkpoint_sha256'] == expected['checkpoint_sha256']]
    if len(matches) != 1 or any(type(matches[0][k]) is not type(v) or matches[0][k] != v for k, v in expected.items()):
        raise DeclaredEvaluationError(f'declared evaluation: milestone {request.declared_games} is not exactly one '
                                      f'committed snapshot of its run')
    return expected


def _recheck_sides(request, anchor):
    """Immediately before a result is published or returned: both milestones still live (no VOID), and both snapshots
    still the committed ones. Returns the expected (candidate snapshot, opponent record) of the receipt."""
    from pokezero import v5_deferred_evaluation as deferred
    for side in (request,) if anchor is None else (request, anchor):
        deferred.require_live_milestone(side)
    candidate = _committed_snapshot(request)
    opponent = dict(kind='max_damage') if anchor is None else dict(
        kind='run_milestone', declared_games=anchor.declared_games, snapshot=_committed_snapshot(anchor))
    return candidate, opponent


def _record_readmission_failure(match_dir, error):
    """A cached receipt that fails re-admission: recorded once under readmissions/, never as a gameplay attempt."""
    folder = Path(match_dir) / 'readmissions'
    folder.mkdir(exist_ok=True)
    stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    _write_once(folder / f'{stamp}-{os.urandom(4).hex()}.json',
                dict(schema=ATTEMPT_SCHEMA, kind='readmission-failed', error=type(error).__name__,
                     message=str(error)[:4000]))


def _plan_match(plan_document, panel_id, declared_games, opponent_games):
    """(panel, cap, scorer block, bank block) of one roster match of the plan: exactly one in-engine panel with this
    id, the milestone on its schedule, and the opponent its kind and milestone name. Interim: the verified plan
    reader's handle replaces the plain document."""
    engine = plan_document.get('in_engine') if type(plan_document) is dict else None
    panels = engine.get('panels') if type(engine) is dict else None
    if type(panels) is not list or type(panel_id) is not str or type(declared_games) is not int:
        raise DeclaredEvaluationError('declared evaluation: the plan has no in-engine panels to select from')
    matches = [panel for panel in panels if type(panel) is dict and panel.get('id') == panel_id]
    if len(matches) != 1:
        raise DeclaredEvaluationError('declared evaluation: the plan has no unique panel of that id')
    panel = matches[0]
    first, last, step = panel.get('first_declared_games'), panel.get('last_declared_games'), panel.get('step')
    if (not all(type(v) is int for v in (first, last, step)) or step <= 0
            or not first <= declared_games <= last or (declared_games - first) % step):
        raise DeclaredEvaluationError('declared evaluation: the milestone is not on the panel schedule')
    kind, games = panel.get('opponent_kind'), panel.get('opponent_declared_games')
    if not ((kind == 'max_damage' and games is None and opponent_games is None)
            or (kind == 'run_milestone' and type(games) is int and opponent_games == games)):
        raise DeclaredEvaluationError('declared evaluation: the opponent is not the panel\'s registered opponent')
    if type(panel.get('cluster_start')) is not int or type(panel.get('cluster_stop')) is not int:
        raise DeclaredEvaluationError('declared evaluation: the panel cluster range is not exactly typed')
    cap = engine.get('max_requests')
    if type(cap) is not int or cap <= 0:
        raise DeclaredEvaluationError('declared evaluation: the plan request cap is not a positive int')
    return panel, cap, engine.get('scorer'), plan_document.get('bank_e')


def _refuse_law_prior_override(source_hash):
    """Refuse before any model load while the process holds a registered law-prior override for the run's source: the
    device law tables must come from the registered prior of the verified source, never from process state."""
    from . import engine_device_belief
    if source_hash in engine_device_belief._LAW_PRIORS:
        raise DeclaredEvaluationError('declared evaluation: this process holds a registered law-prior override for the '
                                      'run\'s belief source; the declared route never uses one')


def evaluate_declared(dispatch, config_ref, match_dir, *, expectations, plan_document, panel_id, bank_sha256,
                      source_sha, batch_size, owner, opponent=None, bindings=None, reclaim=None, progress=None):
    """One declared roster match: the candidate milestone ``dispatch`` on panel ``panel_id`` of the plan, against max
    damage (``opponent`` None) or the panel's registered earlier milestone of the same run (``opponent``, its
    dispatch), on the panel's slice of the registered bank (``bank_sha256``, from the caller's registration), capped
    and scored as the plan states.

    INTERIM: ``plan_document`` is the plan as a plain document until the verified plan reader's handle replaces it;
    the attempt protocol here is not yet mutually exclusive. ``bindings`` (name -> sha256) are the caller's authority
    digests recorded with the match identity. The match writes only under ``match_dir``, never under the training
    run."""
    import jax
    from pokezero import set_source as declared_source, v5_deferred_evaluation as deferred
    start = time.perf_counter()
    expected = _expected(expectations)   # read and checked once; everything below reads this dict
    _refuse_law_prior_override(declared_source.lineage(expected['set_source']).source_hash)
    if bindings is not None and type(bindings) is not dict:
        raise DeclaredEvaluationError('declared evaluation: bindings map names to sha256 hex strs')
    bindings = {} if bindings is None else dict(bindings)
    if not all(type(k) is str and _hex(v) for k, v in bindings.items()):
        raise DeclaredEvaluationError('declared evaluation: bindings map names to sha256 hex strs')
    if type(batch_size) is not int or not 0 < batch_size <= 1 << 16:
        raise DeclaredEvaluationError('declared evaluation: the batch size is a positive bounded int')
    if type(source_sha) is not str or not re.fullmatch(r'[0-9a-f]{40}', source_sha):
        raise DeclaredEvaluationError('declared evaluation: the engine source is a 40-hex commit str')
    request = deferred.read_owned_milestone(dispatch)
    match_dir = Path(match_dir).resolve()
    if match_dir.is_relative_to(request.run_directory):
        raise ValueError('write evaluation receipts outside the immutable training root')
    anchor = None if opponent is None else deferred.read_owned_milestone(opponent)
    if anchor is not None and ((anchor.run_directory, anchor.declaration_sha256)
                               != (request.run_directory, request.declaration_sha256)
                               or anchor.declared_games >= request.declared_games):
        raise DeclaredEvaluationError('declared evaluation: an anchor is an earlier milestone of the same run')
    declaration = deferred.read_evaluation_declaration(request.run_directory, request.declaration_sha256)
    if _declarations(declaration, context='run declaration') == (None, None):
        raise DeclaredEvaluationError('an undeclared run is evaluated by the original panels, never by evaluate_declared')
    panel, cap, block, plan_bank = _plan_match(plan_document, panel_id, request.declared_games,
                                               None if anchor is None else anchor.declared_games)
    from .eval_scorer import ScorerSpec
    ScorerSpec.from_plan(block)   # refuse a malformed scorer before anything is built
    config = config_ref.document()
    if type(config) is not dict or set(config) != set(DECLARED_CONFIG_KEYS) or config['schema'] != DECLARED_CONFIG_SCHEMA:
        raise DeclaredEvaluationError(f'declared evaluation: the config carries exactly {list(DECLARED_CONFIG_KEYS)}')
    bank, first, _ = _bank_slice(Path(_artifact(config['bank']).path).read_bytes(), bank_sha256=bank_sha256,
                                 plan_bank=plan_bank, set_source=expected['set_source'],
                                 ruleset_tree=expected['compiled_tree_sha256'], panel_start=panel['cluster_start'],
                                 panel_stop=panel['cluster_stop'])
    cells = schedule(bank)
    identity = dict(dispatch_sha256=dispatch.sha256, opponent_dispatch_sha256=None if opponent is None else
                    opponent.sha256, config_sha256=config_ref.sha256, bank_sha256=bank_sha256, panel=panel_id,
                    engine_source_sha=source_sha, precision='float32', batch_size=batch_size,
                    expectations=dict(expected), bindings=bindings)
    sides = _recheck_sides(request, anchor)
    try:
        receipt = scored_attempt(match_dir, identity, cells=cells, first_cluster=first, cap=cap, block=block,
                                 sides=sides)
    except ValueError as error:
        if match_dir.is_dir():
            _record_readmission_failure(match_dir, error)
        raise
    if receipt is not None:
        if _recheck_sides(request, anchor) != sides:
            raise DeclaredEvaluationError('declared evaluation: a milestone changed while its receipt was re-admitted')
        return receipt
    if len(jax.devices()) != 1 or jax.devices()[0].platform != 'gpu':
        raise ValueError('the panel runner requires one GPU')
    world = _declared_prepare(config, expected, declaration)
    cache = _TableCache(_compile_declared_tables)
    candidate = _declared_actor(request, world, cache, role='candidate')
    rival = _max_damage_side(world) if anchor is None else _declared_actor(anchor, world, cache, role='anchor')
    execute = _declared_batch(world, candidate, rival, max_requests=cap)
    arrays, gender_policy = _decode(bank, metadata=world.metadata, show=world.show)
    attempt = begin_attempt(match_dir, identity, owner=owner, reclaim=reclaim)
    try:
        outcomes = _play(cells, arrays, gender_policy, execute, candidate.params, rival.params, batch_size,
                         progress=progress)
        games = [dict(cluster=first + c.offset, seat=c.seat, status='CAPPED' if t.capped else 'COMPLETE',
                      winner=t.winner, seed=t.seed, requests=t.requests) for c, t in zip(cells, outcomes)]
        result = _score(games, cells, first, cap, block)
        if _recheck_sides(request, anchor) != sides or candidate.snapshot != sides[0] or (
                anchor is not None and rival.snapshot != sides[1]['snapshot']):
            raise DeclaredEvaluationError('declared evaluation: a milestone changed during the match')
        elapsed = time.perf_counter() - start
        receipt = dict(schema=DECLARED_RECEIPT_SCHEMA, identity=identity,
                       attempt=dict(number=attempt.number, owner=owner), declared_games=request.declared_games,
                       candidate=sides[0], opponent=sides[1], world=world.identity, max_requests=cap,
                       clusters=[first, first + len(bank)], scorer=block, games=games, result=result,
                       wall_seconds=elapsed, gpu_seconds=elapsed)
    except Exception as error:
        fail_attempt(attempt, error)
        raise
    return finish_attempt(attempt, receipt)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dispatch', type=Path, required=True)
    parser.add_argument('--dispatch-sha256', required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--config-sha256', required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=256)
    args = parser.parse_args(argv)
    source_sha = os.environ.get('V2_SOURCE_COMMIT', '')
    if not re.fullmatch('[0-9a-f]{40}', source_sha) or args.batch_size <= 0:
        parser.error('a bound launcher source SHA and positive batch size are required')
    receipt = evaluate(_artifact(dict(path=str(args.dispatch.resolve()), sha256=args.dispatch_sha256)),
        _artifact(dict(path=str(args.config.resolve()), sha256=args.config_sha256)),
        args.receipt.resolve(), source_sha=source_sha, batch_size=args.batch_size)
    print(json.dumps({name: panel['games'] for name, panel in receipt['panels'].items()}), flush=True)


if __name__ == '__main__':
    main()
