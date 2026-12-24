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
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from types import SimpleNamespace
from typing import Any, NamedTuple

from .v2_distributed import OUTPUT_LOCK as _MATCH_LOCK   # the match lock file: the trainer's output lock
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
    from .mechanics_guard import (compile_admitted_tables, refuse_regression_fixture_world,
        require_contract_engine_mechanics, require_metadata_engine_mechanics, require_pool_engine_mechanics)
    refuse_regression_fixture_world(config, context='v2_engine_eval_runner._prepare')
    from pokezero.category_vocab import CategoryVocabulary
    from pokezero.dex import load_showdown_dex_cached
    from pokezero.live_protocol_actor import ActorContract, _vocab_sha
    from pokezero.randbat import load_gen3_randbat_source_cached
    from pokezero.v5_progress_evaluation import SCHEMA as PROGRESS_SCHEMA
    from pokezero import set_source as declared_source
    from . import champion_evaluator, public_belief, v4_encoder

    profile = _artifact(config['progress_profile']).document()
    if profile['schema'] != PROGRESS_SCHEMA or type(profile['max_requests']) is not int or profile['max_requests'] <= 0:
        raise ValueError('registered PROGRESS profile and cap required')
    runtime = _artifact(profile['runtime']).document()
    mechanics = require_metadata_engine_mechanics(runtime, context='v2_engine_eval_runner._prepare runtime')
    set_source, set_source_root = declared_source.runtime_declaration(runtime)
    original = ActorContract.for_set_source(set_source, mechanics)
    require_contract_engine_mechanics(original, context='v2_engine_eval_runner._prepare contract')
    show = runtime['showdown']
    node = _artifact(show['node']).verify()
    if node.name != 'node':
        raise ValueError('pinned Node executable must have its normal name')
    os.environ['PATH'] = os.pathsep.join((str(node.parent), os.environ['PATH']))

    metadata = _artifact(config['constructor_metadata']).document()
    require_pool_engine_mechanics(metadata, context='v2_engine_eval_runner._prepare metadata', declared=mechanics)
    if metadata['compiled_tree']['sha256'] != show['compiled_tree_sha256']:
        raise ValueError('engine and registered PROGRESS dex trees differ')
    document = _artifact(runtime['category_vocabulary']).document()
    vocabulary = CategoryVocabulary(tuple(document['tokens']), document['oov_buckets'], document['aliases'])
    source = load_gen3_randbat_source_cached(show['root'] if set_source_root is None else set_source_root)
    if (show['commit'] != original.showdown_revision or _vocab_sha(vocabulary) != original.category_vocab_sha256
            or source.metadata.source_hash != original.belief_set_source_hash):
        raise ValueError('original acting vocabulary and belief source required')
    dex = load_showdown_dex_cached(show['root'])
    belief = public_belief.compile_source(source)

    def compile_catalog(contract):
        from .mechanics_pin import ENGINE_MECHANICS_REVISION
        return v4_encoder.compile_encoder(belief, dex, vocabulary,
            simulator_revision=ENGINE_MECHANICS_REVISION,checkpoint_sha256=contract.checkpoint_sha256, feature_masks=contract.encoder_masks())

    archive = _artifact(config['champion_archive'])
    champion = champion_evaluator.load(archive.path, expected_archive_sha256=archive.sha256,
        expected_checkpoint_sha256=profile['champion']['sha256'], precision='float32')
    champion_catalog = compile_catalog(original)
    champion_evaluator.check_binding(champion, champion_catalog, contract=original)
    engine, champion_tables = compile_admitted_tables(
        metadata, champion_catalog, source=source, declared=mechanics,
        context='v2_engine_eval_runner._prepare')
    return profile, show, metadata, vocabulary, compile_catalog, dex, engine, champion, champion_tables


def _candidate(request, vocab, metadata, compile_catalog, *, champion_tables=None, engine_tables=None):
    from .mechanics_guard import (EngineMechanicsMismatch, compile_admitted_observation_tables, load_engine_v5_model,
        refuse_regression_fixture_world, require_contract_engine_mechanics, require_metadata_engine_mechanics)
    refuse_regression_fixture_world(request, vocab, metadata, champion_tables, engine_tables,
        context='v2_engine_eval_runner._candidate')
    from pokezero import set_source as declared_source, v5_deferred_evaluation as deferred, v5_run
    from pokezero.checkpoint_self_moves import archive_self_moves
    from pokezero import posterior_law_flag as law
    from pokezero.live_protocol_actor import ActorContract
    from pokezero.v5_model import V5ModelConfig
    from pokezero.v5_phasec import category_binding

    declaration = deferred.read_evaluation_declaration(request.run_directory, request.declaration_sha256)
    mechanics = require_metadata_engine_mechanics(declaration, context='v2_engine_eval_runner._candidate declaration')
    set_source = declared_source.read_declaration(declaration, context='candidate run')[0]
    declared_law = law.read(declaration, context='candidate run')
    declared_model = V5ModelConfig.from_metadata(declaration['model'])
    candidate, model_config, actor = load_engine_v5_model(request.archive_path,
        expected_archive_sha256=request.snapshot.archive_sha256,
        expected_checkpoint_sha256=request.snapshot.checkpoint_sha256,
        expected_category_vocabulary_sha256=category_binding(vocab),
        expected_label_vocabulary_sha256=declared_model.label_vocabulary.sha256, enable_v5=True,
        expected_set_source=set_source, expected_mechanics_revision=mechanics,
        expected_set_posterior_law=declared_law,
        expected_v5_calc_sha256=declaration.get('v5_calc_sha256'),
        context='v2_engine_eval_runner._candidate')
    if model_config != declared_model or v5_run._sha(model_config.metadata()) != request.snapshot.model_sha256:
        raise ValueError('the candidate model differs from the committed milestone')
    law.require_equal_declaration(law.read_declaration(actor, context='candidate archive'),
                                  law.run_declaration(declared_law, set_source), context='candidate archive')
    base_contract = ActorContract.for_set_source(set_source, mechanics)
    contract = replace(base_contract, checkpoint_sha256=request.snapshot.checkpoint_sha256,
                       model_config_sha256=request.snapshot.model_sha256, self_moves=archive_self_moves(actor),
                       set_posterior_law=declared_law)
    require_contract_engine_mechanics(contract, context='v2_engine_eval_runner._candidate contract')
    if contract.self_moves != declaration.get('self_moves', False):
        raise ValueError('candidate self-move encoding differs from its declaration')
    if champion_tables is not None and contract.encoder_masks() == base_contract.encoder_masks():
        tables = champion_tables
    else:
        if engine_tables is None:
            raise EngineMechanicsMismatch(
                'v2_engine_eval_runner._candidate: admitted engine_tables required for non-shared observation compilation')
        tables = compile_admitted_observation_tables(metadata, compile_catalog(contract),
            engine_tables=engine_tables, declared=mechanics, context='v2_engine_eval_runner._candidate')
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
    from .mechanics_guard import refuse_regression_fixture_world
    refuse_regression_fixture_world(dispatch, config_ref, context='v2_engine_eval_runner.evaluate')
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
        request, vocab, metadata, compile_catalog, champion_tables=champion_tables, engine_tables=engine)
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
#   ActorContract.for_set_source, the verified checkout (declared_binding's record of it) and the effective identity;
#   each binding is compared, in both directions, with the caller's DeclaredExpectations (the frozen plan, the run
#   declaration and the verified runtime), never with archive metadata;
# - no champion is loaded;
# - device tables are reused only when every binding of the world AND the encoder masks are equal (_TableCache);
# - make_batch runs only after both sides are verified to carry the same world (_declared_batch);
# - each match keeps numbered attempts, each with one create-once terminal decision (open_attempt).

_DECLARED_CONFIG_SCHEMA = 'pokezero.v2.engine_eval.declared_inputs.v1'
_DECLARED_CONFIG_KEYS = ('bank', 'constructor_metadata', 'runtime', 'schema')
_DECLARED_RECEIPT_SCHEMA = 'pokezero.v2.engine_eval.declared_receipt.v1'
_ATTEMPT_SCHEMA = 'pokezero.v2.engine_eval.attempt.v1'
_DIGESTS = ('ruleset_sha256', 'compiled_tree_sha256', 'dex_sha256', 'category_vocabulary_sha256',
            'category_vocabulary_binding', 'label_vocabulary_sha256', 'set_posterior_law_sha256', 'v5_calc_sha256',
            'model_sha256')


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
                       'category_vocabulary_sha256', 'category_vocabulary_binding', 'category_vocab_size',
                       'label_vocabulary_sha256', 'set_posterior_law', 'set_posterior_law_sha256', 'self_moves',
                       'v5_calc_sha256', 'model_sha256')
# The plan blocks each expectation is committed in: (block, key) per field, the dex digest and the rule-set pin aside.
_PLAN_COMMITMENTS = (('ruleset', 'world', 'ruleset'), ('set_source', 'world', 'set_source'),
                     ('mechanics_revision', 'world', 'mechanics_revision'),
                     ('compiled_tree_sha256', 'world', 'simulator_compiled_tree_sha256'),
                     ('category_vocabulary_sha256', 'model_bindings', 'category_vocabulary_sha256'),
                     ('category_vocabulary_binding', 'model_bindings', 'category_vocabulary_binding'),
                     ('category_vocab_size', 'model_bindings', 'category_vocab_size'),
                     ('label_vocabulary_sha256', 'model_bindings', 'label_vocabulary_sha256'),
                     ('set_posterior_law', 'model_bindings', 'set_posterior_law'),
                     ('set_posterior_law_sha256', 'model_bindings', 'set_posterior_law_sha256'),
                     ('self_moves', 'model_bindings', 'self_moves'),
                     ('v5_calc_sha256', 'model_bindings', 'v5_calc_sha256'),
                     ('model_sha256', 'model_bindings', 'model_sha256'))


class DeclaredExpectations(NamedTuple):
    """What a declared match must find, from the frozen plan, the run declaration and the verified runtime (never from
    an archive). Every field is required and exactly typed. A checked record (pokezero.checked_record): ``make`` and
    ``from_plan`` build one through the seal and check it; consumers never read its attributes: ``_expected`` reads its
    slots once (class layout, exact types, every named field equal to its slot), checks them, and returns the plain dict
    every consumer of one call uses. The rule set (pokezero.rulesets, by name) must hash, from its own slot values, to
    ``ruleset_sha256`` (the caller's pin, never the module's) and be exactly this set source, mechanics revision and
    compiled simulator tree."""
    ruleset: str
    ruleset_sha256: str
    set_source: str
    mechanics_revision: str
    compiled_tree_sha256: str
    dex_sha256: str
    category_vocabulary_sha256: str
    category_vocabulary_binding: str
    category_vocab_size: int
    label_vocabulary_sha256: str
    set_posterior_law: int
    set_posterior_law_sha256: str
    self_moves: bool
    v5_calc_sha256: str
    model_sha256: str

    @classmethod
    def make(cls, **values):
        """A checked record of exactly these values (every field required), checked as a consumer reads it."""
        if set(values) != set(_EXPECTATION_FIELDS):
            raise DeclaredEvaluationError('declared expectations: every field is required, and nothing else')
        record = _checked_record().build(_expectation_seal(), tuple(values[name] for name in _EXPECTATION_FIELDS),
                                         _expectation_values_ok)
        if record is None:
            raise DeclaredEvaluationError('declared expectations: the values are not exactly typed')
        _expected(record)
        return record

    @classmethod
    def from_plan(cls, plan, *, dex_sha256, ruleset_sha256):
        """From a VERIFIED plan (an EvaluationPlan handle: its world and model-binding blocks, read from the verified
        bytes), the verified runtime's dex digest and the rule set's pinned canonical digest (both from the execution
        registration). A block value the plan leaves open (null) refuses."""
        from pokezero import evaluation_plan
        document = evaluation_plan.document(plan)
        values = dict(dex_sha256=dex_sha256, ruleset_sha256=ruleset_sha256)
        for field, block, key in _PLAN_COMMITMENTS:
            part = document.get(block)
            if type(part) is not dict or key not in part or part[key] is None:
                raise DeclaredEvaluationError(f'declared expectations: the plan does not commit {block}.{key}')
            values[field] = part[key]
        return cls.make(**values)


_SEALS = {}


def _checked_record():
    from pokezero import checked_record
    return checked_record


def _expectation_seal():
    if 'expectations' not in _SEALS:
        _SEALS['expectations'] = _checked_record().seal(DeclaredExpectations, _EXPECTATION_FIELDS)
    return _SEALS['expectations']


def _expectation_values_ok(values):
    """Exact types by position, in the literal field order (str everywhere but the size, the law and self_moves)."""
    kinds = (str, str, str, str, str, str, str, str, int, str, int, str, bool, str, str)
    return len(values) == len(kinds) and all(type(v) is k for v, k in zip(values, kinds))


def _expected(expectations):
    """The expectations' slots (a checked record: class layout, exact types, every named field equal to its slot),
    checked before any comparison, as a fresh plain dict: what every consumer of the call reads."""
    from pokezero import mechanics_revision as declared_mechanics, posterior_law_flag as law, rulesets
    from pokezero import set_source as declared_source
    context = 'declared expectations'
    if type(expectations) is not DeclaredExpectations:
        raise DeclaredEvaluationError(f'{context}: DeclaredExpectations are required')
    values = _checked_record().checked_slots(_expectation_seal(), expectations, _expectation_values_ok)
    if values is None:
        raise DeclaredEvaluationError(f'{context}: the expectations do not read back as exactly typed values of their '
                                      f'fields')
    e = dict(zip(_EXPECTATION_FIELDS, values))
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
    if (e['category_vocabulary_sha256'], e['category_vocabulary_binding'], e['category_vocab_size'],
            e['label_vocabulary_sha256']) != (lineage.category_vocabulary_sha256, lineage.category_vocabulary_binding,
                                              lineage.category_vocab_size, lineage.label_vocabulary_sha256):
        raise DeclaredEvaluationError(f"{context}: the vocabularies are not set source '{e['set_source']}''s lineage's")
    return e


_RULESET_SCHEMA = 'pokezero.ruleset.v1'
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
    canonical = json.dumps(dict(values, schema=_RULESET_SCHEMA), sort_keys=True, separators=(',', ':'),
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


def _effective_identity(run, checkout, runtime, *, context):
    """The effective identity of a declared run and its verified mechanics checkout (what declared_binding's former
    effective_binding().identity() gave): the run's set source, mechanics revision, vocabularies, law and calculator
    commitment, admitted against the registries by name, and the VERIFIER's record of the checkout (declared_binding:
    the very object it issued, associated with this runtime's own mechanics checkout)."""
    from pokezero import declared_binding, mechanics_revision as declared_mechanics, set_source as declared_source
    from pokezero.live_protocol_actor import ActorContract
    from pokezero.posterior_law_flag import check as check_law
    checkout = declared_binding.check_association(checkout, runtime, context=context)
    held = declared_binding.VerifiedCheckout.identity(checkout)
    name = declared_source.check(run.set_source, context=context)
    revision = declared_mechanics.check(run.mechanics_revision, context=context)
    if name is None or revision is None:
        raise DeclaredEvaluationError(f'{context}: an effective identity is for a declared run (set source and '
                                      f'mechanics revision) only')
    declared_mechanics.require_supported(name, revision, context=context)
    if held['revision'] != ActorContract.for_set_source(name, revision).showdown_revision:
        raise DeclaredEvaluationError(f"{context}: the verified checkout is not at the run's Showdown revision")
    model = run.model
    record = declared_source.lineage(name)
    values = (model.category_vocabulary_sha256, model.category_vocab_size, model.label_vocabulary.sha256)
    if values != (record.category_vocabulary_binding, record.category_vocab_size, record.label_vocabulary_sha256):
        raise DeclaredEvaluationError(f"{context}: the vocabularies are not set source '{name}''s lineage's")
    check_law(run.set_posterior_law, context=context)
    if run.v5_calc_sha256 is not None and not _hex(run.v5_calc_sha256):
        raise DeclaredEvaluationError(f'{context}: v5_calc_sha256 is a sha256 hex str or absent')
    return dict(set_source=name, mechanics_revision=revision, checkout=held, category_binding=values[0],
                category_vocab_size=values[1], label_vocabulary_sha256=values[2],
                set_posterior_law=run.set_posterior_law, v5_calc_sha256=run.v5_calc_sha256)


def _verify_world(expected, declaration, runtime, checkout):
    """(effective identity, declared model): every binding of the run declaration, the runtime document and the
    verified checkout (the verifier's record of it) equals the expectation (an absence on either side refuses), and so
    does the effective identity built from them against the registries."""
    from types import SimpleNamespace
    from pokezero import declared_binding, mechanics_revision as declared_mechanics, posterior_law_flag as law
    from pokezero import rulesets, set_source as declared_source
    from pokezero.v5_model import V5ModelConfig
    held = declared_binding.VerifiedCheckout.identity(
        declared_binding.check_association(checkout, runtime, context='declared evaluation'))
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
        ('verified checkout', 'revision', held['revision'], e['mechanics_revision']),
        ('verified checkout', 'compiled_tree_sha256', held['compiled_tree_sha256'], e['compiled_tree_sha256']),
        ('verified checkout', 'dex_sha256', held['dex_sha256'], e['dex_sha256']),
    ])
    # the run's own pair names the expected rule set, read from its slots against the caller's pin
    record = _ruleset(rulesets.of(source, revision), e['ruleset_sha256'], context='run declaration rule set')
    _require_equal([('run declaration', 'rule set', record['name'], e['ruleset'])])
    identity = _effective_identity(run, checkout, runtime, context='declared evaluation')
    _require_equal([('effective binding', name, identity[name], e[attr]) for name, attr in (
        ('set_source', 'set_source'), ('mechanics_revision', 'mechanics_revision'),
        ('category_binding', 'category_vocabulary_binding'), ('category_vocab_size', 'category_vocab_size'),
        ('label_vocabulary_sha256', 'label_vocabulary_sha256'), ('set_posterior_law', 'set_posterior_law'),
        ('v5_calc_sha256', 'v5_calc_sha256'))] + [
        ('effective binding', 'checkout ' + name, identity['checkout'][name], e[attr]) for name, attr in (
            ('revision', 'mechanics_revision'), ('compiled_tree_sha256', 'compiled_tree_sha256'),
            ('dex_sha256', 'dex_sha256'))])
    return identity, model


def _world_identity(identity, expected, *, belief_source_hash, constructor_tree_sha256):
    """Every binding of one declared world: the effective identity plus the law hash, the belief source and the
    constructor metadata's compiled tree."""
    return dict(identity, ruleset=expected['ruleset'], ruleset_sha256=expected['ruleset_sha256'],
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
    from .mechanics_guard import (compile_admitted_tables, refuse_regression_fixture_world,
        require_contract_engine_mechanics, require_pool_engine_mechanics)
    refuse_regression_fixture_world(config, expected, declaration, context='v2_engine_eval_runner._declared_prepare')
    from pokezero import declared_binding, v5_worker as worker
    from pokezero.category_vocab import CategoryVocabulary
    from pokezero.live_protocol_actor import ActorContract, _vocab_sha
    from pokezero.v5_phasec import category_binding
    from . import public_belief, v4_encoder
    e = expected
    runtime = _artifact(config['runtime']).document()
    show = runtime['showdown']
    node = _artifact(show['node']).verify()
    if node.name != 'node':
        raise ValueError('pinned Node executable must have its normal name')
    os.environ['PATH'] = os.pathsep.join((str(node.parent), os.environ['PATH']))
    contract = ActorContract.for_set_source(e['set_source'], e['mechanics_revision'])
    mechanics = require_contract_engine_mechanics(contract, context='v2_engine_eval_runner._declared_prepare')
    checkout = declared_binding.verify_mechanics_checkout(runtime, contract, context='declared evaluation runtime')
    effective, model = _verify_world(e, declaration, runtime, checkout)
    metadata = _artifact(config['constructor_metadata']).document()
    require_pool_engine_mechanics(metadata, declared=mechanics, context='v2_engine_eval_runner._declared_prepare')
    _require_equal([('constructor metadata', 'compiled tree', metadata['compiled_tree']['sha256'],
                     e['compiled_tree_sha256'])])
    document = _artifact(runtime['category_vocabulary']).document()
    vocabulary = CategoryVocabulary(tuple(document['tokens']), document['oov_buckets'], document['aliases'])
    _require_equal([('runtime vocabulary', 'tokens digest', _vocab_sha(vocabulary), contract.category_vocab_sha256),
                    ('runtime vocabulary', 'tokens digest', _vocab_sha(vocabulary), e['category_vocabulary_sha256']),
                    ('runtime vocabulary', 'category binding', category_binding(vocabulary),
                     e['category_vocabulary_binding']),
                    ('runtime vocabulary', 'size', vocabulary.size, e['category_vocab_size'])])
    # set_source.load: every table rebuilt from the pin and the verified checkout and compared with the lineage
    source = worker.declared_tables(runtime, document, checkout=checkout).world.source
    _require_equal([('belief source', 'source hash', source.metadata.source_hash, contract.belief_set_source_hash)])
    dex = declared_binding.checked_dex(checkout, context='declared evaluation catalog')   # the verifier's copy
    identity = _world_identity(effective, e, belief_source_hash=source.metadata.source_hash,
                               constructor_tree_sha256=metadata['compiled_tree']['sha256'])
    belief = public_belief.compile_source(source)
    base_catalog = v4_encoder.compile_encoder(belief, dex, vocabulary,
        simulator_revision=mechanics,
        checkpoint_sha256=contract.checkpoint_sha256, feature_masks=contract.encoder_masks())
    engine, _ = compile_admitted_tables(metadata, base_catalog, source=source, declared=mechanics,
        context='v2_engine_eval_runner._declared_prepare')
    return _World(e, identity, contract, model, show, metadata, vocabulary, dex, belief, engine)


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
    from . import v4_encoder
    from .mechanics_guard import (compile_admitted_observation_tables, refuse_regression_fixture_world,
        require_contract_engine_mechanics)
    from .mechanics_pin import ENGINE_MECHANICS_REVISION
    refuse_regression_fixture_world(world, contract, context='v2_engine_eval_runner._compile_declared_tables')
    mechanics = require_contract_engine_mechanics(contract, context='v2_engine_eval_runner._compile_declared_tables')
    # These tables replay the engine's own battle, so the catalog's ledger is bound to the engine's revision (as
    # compile_catalog above); engine_device_belief.compile_tables refuses a ledger bound to any other revision.
    catalog = v4_encoder.compile_encoder(world.belief, world.dex, world.vocabulary,
        simulator_revision=mechanics,
        checkpoint_sha256=contract.checkpoint_sha256, feature_masks=contract.encoder_masks())
    return compile_admitted_observation_tables(world.metadata, catalog, engine_tables=world.engine,
        declared=mechanics, context='v2_engine_eval_runner._compile_declared_tables')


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

    def choose(params, state, public, sides, legal, seeds, requests, *, known_disabled=None):
        observation = _observe(state, public, sides, legal, tables, known_disabled=known_disabled)
        output = v5_model.forward(params, encoder.actor_inputs(observation), model_config, compute_dtype='float32')
        action, valid = _choose(output, observation)
        return encoder.map_actions(observation, state, sides, action), valid

    return choose


def _declared_actor(request, world, cache, *, role):
    """A declared archive of the run (candidate or anchor) against the world's expectations, never its own metadata."""
    from .mechanics_guard import load_engine_v5_model, refuse_regression_fixture_world
    refuse_regression_fixture_world(request, world, cache, context=f'v2_engine_eval_runner._declared_actor:{role}')
    from pokezero import mechanics_revision as declared_mechanics, posterior_law_flag as law
    from pokezero import rulesets, set_source as declared_source, v5_run
    from pokezero.checkpoint_self_moves import archive_self_moves
    from .v5_live_protocol import archive_mechanics_revision, archive_set_source
    e = world.expected
    context = f'declared {role} archive'
    # The archive's own declarations, read unbound only to refuse a difference by name before anything is loaded; the
    # bound comparison (digest, lineage vocabularies, calculator commitment) is load_engine_v5_model's.
    pair = archive_set_source(request.archive_path), archive_mechanics_revision(request.archive_path)
    declared_source.require_equal(pair[0], e['set_source'], context=context)
    declared_mechanics.require_equal(pair[1], e['mechanics_revision'], context=context)
    record = _ruleset(rulesets.of(*pair), e['ruleset_sha256'], context=f'{context} rule set')
    _require_equal([(role + ' archive', 'rule set', record['name'], e['ruleset'])])
    params, model_config, actor = load_engine_v5_model(request.archive_path,
        expected_archive_sha256=request.snapshot.archive_sha256,
        expected_checkpoint_sha256=request.snapshot.checkpoint_sha256,
        expected_category_vocabulary_sha256=e['category_vocabulary_binding'],
        expected_label_vocabulary_sha256=e['label_vocabulary_sha256'], enable_v5=True,
        expected_set_source=e['set_source'], expected_mechanics_revision=e['mechanics_revision'],
        expected_v5_calc_sha256=e['v5_calc_sha256'], expected_set_posterior_law=e['set_posterior_law'],
        context=f'v2_engine_eval_runner._declared_actor:{role}')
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


_SEAT_RULE = 'p1_address_start_plus_2k_p2_plus_1'   # the k-th cluster's teams are addresses start+2k and start+2k+1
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
    address and battle-seed ranges against the plan, with two teams per cluster by ``_SEAT_RULE``. Every start is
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
    if (clusters <= 0 or p['seat_rule'] != _SEAT_RULE or p['teams_per_cluster'] != 2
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
                or type(teams) is not dict or set(teams) != {'p1', 'p2'}
                or not all(type(team) is str and team for team in teams.values())):
            raise DeclaredEvaluationError(f'{context}: start {k} is not the registered start of cluster '
                                          f'{p["cluster_start"] + k}')
    first, last = panel_start - p['cluster_start'], panel_stop - p['cluster_start']
    rows = [dict(offset=i, seed=starts[first + i]['seed'], teams=dict(starts[first + i]['teams']))
            for i in range(last - first)]
    addresses = (p['constructor_address_start'] + 2 * first, p['constructor_address_start'] + 2 * (last - 1) + 1)
    return rows, panel_start, addresses


def _declared_schedule(rows):
    """The two mirrored cells of each row of a checked panel slice: seat 0 then seat 1, the teams packed p1 then p2.
    Every seed is an unsigned 32-bit int (the device converts seeds to uint32)."""
    from .v2_engine_evaluation import Cell
    for row in rows:
        if type(row['seed']) is not int or not 0 <= row['seed'] < 2 ** 32:
            raise DeclaredEvaluationError(f'declared bank: the seed of offset {row["offset"]} is not an unsigned '
                                          f'32-bit int')
    return [Cell(row['offset'], row['seed'], seat, (row['teams']['p1'], row['teams']['p2']))
            for row in rows for seat in (0, 1)]


def _declared_decode(rows, *, metadata, show):
    """The declared path's decoder: the original decoder's steps, with the physical team order of each checked row
    written as literals (p1, then p2), never read from a module constant."""
    import numpy as np
    from .team_pool import FIELDS

    node = _artifact(show['node']).verify()
    packed = [team for row in rows for team in (row['teams']['p1'], row['teams']['p2'])]
    script = Path(__file__).with_name('v2_engine_eval_starts.cjs')
    decoded = json.loads(subprocess.check_output(
        [node, script, show['root'], show['compiled_tree_sha256']], input=json.dumps(packed), text=True))
    if decoded['vocabulary'] != metadata['vocabulary'] or len(decoded['teams']) != len(packed):
        raise ValueError('decoded teams differ from the engine vocabulary or registered count')
    fields = (*FIELDS, 'happiness', 'gender')
    arrays = {name: np.asarray([[mon[name] for mon in team] for team in decoded['teams']], np.int32)
              for name in fields}
    return arrays, decoded['genderPolicy']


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


# ---- attempts: one directory per match; numbered attempts created once; ONE create-once terminal decision each
#
# attempt-NNNN/ is created by an exclusive mkdir. Its start.json (owner = launcher run name, the pod UID, the match
# identity) is written before admission; admission.json after it. receipt.json and failure.json are STAGING only. An
# attempt ends only when its single terminal.json is committed, create-once: 'complete' or 'failed' by the finalizer,
# 'interrupted' by the classifier (from cluster evidence bound to the start record's pod UID). Whoever commits first
# decides; the other refuses. Only a committed eligible interruption allows the next attempt. Contradictory evidence
# (a staged outcome in an interrupted attempt, a decision that is not its staging's) quarantines the whole match:
# neither score is admissible, both attempts are kept, and the chain is revalidated whenever a score is consumed.

class Attempt(NamedTuple):
    """An opened attempt, a checked record: finish_attempt and fail_attempt read its slots only (_attempt_slots)."""
    match_dir: Path
    path: Path
    number: int
    owner: str


_ATTEMPT_FIELDS = ('match_dir', 'path', 'number', 'owner')


def _attempt_seal():
    if 'attempt' not in _SEALS:
        _SEALS['attempt'] = _checked_record().seal(Attempt, _ATTEMPT_FIELDS)
    return _SEALS['attempt']


def _attempt_values_ok(values):
    return (len(values) == 4 and isinstance(values[0], Path) and isinstance(values[1], Path)
            and type(values[2]) is int and values[2] > 0 and type(values[3]) is str
            and values[1] == values[0] / f'attempt-{values[2]:04d}')


def _make_attempt(match_dir, path, number, owner):
    record = _checked_record().build(_attempt_seal(), (Path(match_dir), Path(path), number, owner), _attempt_values_ok)
    if record is None:
        raise DeclaredEvaluationError('attempt: not a well-formed attempt record')
    return record


def _attempt_slots(attempt):
    values = _checked_record().checked_slots(_attempt_seal(), attempt, _attempt_values_ok)
    if values is None:
        raise DeclaredEvaluationError('attempt: an attempt record that does not read back as its values')
    return SimpleNamespace(**dict(zip(_ATTEMPT_FIELDS, values)))


_TERMINAL = 'terminal.json'
_QUARANTINE = 'quarantine.json'
_START_KEYS = ('attempt', 'identity', 'owner', 'pod_uid', 'schema', 'started_unix')
_DECISIONS = ('complete', 'failed', 'interrupted')
# Kubernetes DisruptionTarget reasons (and the kubelet's eviction) that classify a stopped pod as interrupted
_INTERRUPTION_REASONS = ('DeletionByTaintManager', 'EvictionByEvictionAPI', 'PreemptionByScheduler', 'Evicted',
                        'TerminationByKubelet')
_TOKEN = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,127}')
_UID = re.compile(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}')


def _write_once(path, document):
    """Publish an immutable JSON file, create-once: an existing file is never replaced (FileExistsError)."""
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


class _UncertainEvidence(DeclaredEvaluationError):
    """A record of an attempt chain is missing, unreadable or malformed: the writing paths refuse exactly as before, but
    nothing about the match is DEMONSTRATED by it (inspection reports it as unavailable evidence, never as a
    contradiction)."""


class _DemonstratedMismatch(DeclaredEvaluationError):
    """Well-formed records that positively disagree (another identity, another owner, an exit that disagrees with its
    decision, retained evidence of another digest): the writing paths refuse it, and inspection reports the match as
    contradicted. The ONLY raised error inspection maps to contradicted."""


def _read(path):
    """A chain record's JSON; one that is not JSON (or has a repeated member or a non-finite number) is uncertain."""
    blob = Path(path).read_bytes()
    try:
        return _strict_json(blob, context=Path(path).name)
    except DeclaredEvaluationError as error:
        raise _UncertainEvidence(str(error)) from None


def _file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _regular(path):
    """Whether the record ``path`` exists, as a regular file. A path of that name that is anything else (a folder, a
    link) is uncertain evidence, decided before any outcome is read from the record set."""
    import stat
    try:
        mode = os.lstat(path).st_mode
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(mode):
        raise _UncertainEvidence(f'{Path(path).parent.name}: {Path(path).name} is not a regular file')
    return True


_NULLABLE_DIGESTS = frozenset({'opponent_dispatch_sha256'})   # identity fields None by design (a max-damage match)


def _shape_matches(found, expected, key=None):
    """``found`` has the JSON structure of ``expected``: the same keys, each value of the same type, lists of the same
    length, a sha256 hex str wherever ``expected`` has one, nested alike. Null only where the field is nullable by
    design (``_NULLABLE_DIGESTS``): there either side may be null, and a non-null value is a sha256 hex str. Null
    anywhere else, on either side, is not the expected structure."""
    if key in _NULLABLE_DIGESTS:
        return found is None or _hex(found)
    if found is None or expected is None:
        return found is None and expected is None
    if type(found) is not type(expected):
        return False
    if type(expected) is dict:
        return set(found) == set(expected) and all(_shape_matches(found[k], expected[k], k) for k in expected)
    if type(expected) is list:
        return len(found) == len(expected) and all(_shape_matches(a, b) for a, b in zip(found, expected))
    if type(expected) is str and _hex(expected):
        return _hex(found)
    return True


def _attempts(match_dir):
    names = [path.name for path in Path(match_dir).iterdir() if path.name.startswith('attempt-')]
    found = sorted((int(name[8:]), Path(match_dir) / name) for name in names if re.fullmatch(r'attempt-\d{4}', name))
    if len(found) != len(names) or [number for number, _ in found] != list(range(1, len(found) + 1)):
        raise _UncertainEvidence(f'match {Path(match_dir).name}: attempts are not numbered consecutively from 1')
    return found


def _quarantine(match_dir, reason, attempts):
    """Quarantine the whole match (create-once; the first reason stands) and refuse: no score of it is admissible."""
    try:
        _write_once(Path(match_dir) / _QUARANTINE, dict(schema=_ATTEMPT_SCHEMA, reason=reason, attempts=attempts))
    except FileExistsError:
        pass
    raise DeclaredEvaluationError(f'match {Path(match_dir).name}: quarantined ({reason}); no score of it is admissible')


def _start(path, number, identity):
    if not _regular(path / 'start.json'):
        raise _UncertainEvidence(f'{path.name}: its start record is missing')
    start = _read(path / 'start.json')
    if (type(start) is not dict or set(start) != set(_START_KEYS) or start['schema'] != _ATTEMPT_SCHEMA
            or type(start['attempt']) is not int or start['attempt'] != number
            or type(start['owner']) is not str or not _TOKEN.fullmatch(start['owner'])
            or type(start['pod_uid']) is not str or not _UID.fullmatch(start['pod_uid'])
            or type(start['started_unix']) not in (int, float) or not math.isfinite(start['started_unix'])):
        raise _UncertainEvidence(f'{path.name}: its start record is malformed')
    if type(start['identity']) is not dict or not _shape_matches(start['identity'], _plain(identity)):
        raise _UncertainEvidence(f'{path.name}: its start record\'s identity is not of a match identity\'s structure')
    if not _same(start['identity'], _plain(identity)):
        raise _DemonstratedMismatch(f'{path.name}: belongs to a different evaluator or milestone')
    return start


_CONTAINER_REASONS = (None, 'Error', 'ContainerStatusUnknown')   # what a disrupted container may report
_SIGNAL_EXITS = (None, 137, 143)                                    # killed (SIGKILL) or terminated (SIGTERM)
_EVIDENCE_FILE = 'interruption-evidence.json'


_EVALUATOR_CONTAINER = 'worker'   # the launcher's one container per evaluation pod


def _pod_evidence(pod):
    """The evidence summary DERIVED from a raw pod record (Kubernetes ``get pod -o json``: metadata.uid, status.phase,
    the DisruptionTarget condition or the pod's own reason, and the terminated state of the evaluator container), or
    None when any required field is missing or of another type: the UID a Kubernetes
    UID str; the phase a str; the conditions absent or a list of objects, a DisruptionTarget's status and reason strs,
    else the pod's own reason a str or absent; exactly one container status, the evaluator's by its registered name,
    with an object state; a terminated state absent or an object whose exit code is an int (never a bool) or absent and
    whose reason is a str or absent. No container is ever chosen by position."""
    if type(pod) is not dict or type(pod.get('metadata')) is not dict or type(pod.get('status')) is not dict:
        return None
    status, uid = pod['status'], pod['metadata'].get('uid')
    if type(uid) is not str or not _UID.fullmatch(uid) or type(status.get('phase')) is not str:
        return None
    conditions = status.get('conditions', [])   # absent reads as none; an explicit null is malformed
    if type(conditions) is not list or not all(type(c) is dict for c in conditions):
        return None
    disruptions = [c for c in conditions if c.get('type') == 'DisruptionTarget']
    if any(type(c.get('status')) is not str or type(c.get('reason')) is not str for c in disruptions):
        return None
    disruptions = [c for c in disruptions if c['status'] == 'True']
    if len(disruptions) == 1:
        reason = disruptions[0]['reason']
    elif 'reason' in status:
        reason = status['reason']
        if type(reason) is not str:
            return None
    else:
        reason = None
    containers = status.get('containerStatuses')
    if (type(containers) is not list or len(containers) != 1 or type(containers[0]) is not dict
            or containers[0].get('name') != _EVALUATOR_CONTAINER or type(containers[0].get('state')) is not dict):
        return None
    terminated = containers[0]['state'].get('terminated', {})   # absent reads as none; an explicit null is malformed
    if type(terminated) is not dict:
        return None
    if ('exitCode' in terminated and type(terminated['exitCode']) is not int
            or 'reason' in terminated and type(terminated['reason']) is not str):
        return None
    code, container_reason = terminated.get('exitCode'), terminated.get('reason')
    return dict(pod_uid=uid, pod_phase=status['phase'], disruption_reason=reason, container_exit_code=code,
                container_reason=container_reason)


_SHAPE_FINDING = 'the pod record does not have the expected shape'


def _interruption_findings(path, start, pod):
    """Every reason the retained pod record does NOT establish an interruption of this attempt; [] when it does. The
    record must be the ORIGINAL pod's (the UID in the start record), terminal (phase Failed) with a Kubernetes disruption
    reason, its container killed or terminated by a signal (or not reported), with no other container reason (an
    out-of-memory kill, a clean exit or a deadline is not an interruption); and the attempt's process must NOT have
    exited under its supervisor (any recorded exit contradicts an interruption)."""
    from pokezero import v2_gate_refusal
    e = _pod_evidence(pod)
    if e is None:
        return [_SHAPE_FINDING]
    findings = []
    if type(e['pod_uid']) is not str or e['pod_uid'] != start['pod_uid']:
        findings.append("the pod record is not the attempt's original pod")
    if type(e['pod_phase']) is not str or e['pod_phase'] != 'Failed':
        findings.append('the pod is not terminal (phase Failed)')
    if type(e['disruption_reason']) is not str or e['disruption_reason'] not in _INTERRUPTION_REASONS:
        findings.append('no Kubernetes disruption reason names the stop')
    code = e['container_exit_code']
    if not (code is None or type(code) is int and code in _SIGNAL_EXITS):
        findings.append('the container exit is not a signal stop')
    if not (e['container_reason'] is None or type(e['container_reason']) is str
            and e['container_reason'] in _CONTAINER_REASONS):
        findings.append('the container reports another reason')
    if _regular(path / v2_gate_refusal.EXIT_RECORD):
        findings.append("the attempt's process exited under its supervisor (an exit record exists)")
    return findings


def _exit_record(path, start):
    """The supervisor's raw exit record for this attempt, checked (v2_gate_refusal.read_exit_record) and bound to the
    start record's owner; None while there is none."""
    from pokezero import v2_gate_refusal
    if not _regular(path / v2_gate_refusal.EXIT_RECORD):
        return None
    try:
        record = v2_gate_refusal.read_exit_record(path)
    except ValueError as error:
        raise _UncertainEvidence(f'{path.name}: its exit record is malformed ({error})') from None
    if record is None:   # gone between the check and the read
        raise _UncertainEvidence(f'{path.name}: its exit record disappeared while it was read')
    codes = record['codes']
    if (record['world_size'] != 1 or set(codes) - {'deadline'} != {'0'} or codes['0'] != record['coordinator_exit']
            or codes.get('deadline', _DEADLINE_CODE) != _DEADLINE_CODE):
        raise _UncertainEvidence(f'{path.name}: its exit record is not of the shape its supervisor writes')
    if record['attempt'] != start['owner']:
        raise _DemonstratedMismatch(f'{path.name}: its exit record names another owner than its start record')
    return record


def _decision(path, start):
    """The attempt's committed terminal decision, reconciled with ALL its evidence; None while it has none.
    'contradicted' when the evidence disagrees with the decision (the match is then quarantined)."""
    # record kinds first: a path named like a record that is not a regular file is uncertain, never an outcome
    for name in ('receipt.json', 'failure.json', _TERMINAL, _EVIDENCE_FILE, 'admission.json', 'deadline.json'):
        _regular(path / name)
    staged = {name for name in ('receipt.json', 'failure.json') if _regular(path / name)}
    exit_record = _exit_record(path, start)
    if not _regular(path / _TERMINAL):
        if exit_record is not None:
            # the process ended; which decision (if any) was lost is not shown by the exit
            raise _UncertainEvidence(f'{path.name}: its process exited with code {exit_record["coordinator_exit"]} '
                                     f'and no terminal decision is recorded; it stops for investigation')
        return None
    decision = _read(path / _TERMINAL)
    if (type(decision) is not dict or decision.get('schema') != _ATTEMPT_SCHEMA
            or decision.get('attempt') != start['attempt'] or type(decision.get('attempt')) is not int
            or decision.get('decision') not in _DECISIONS or type(decision.get('decision')) is not str):
        raise _UncertainEvidence(f'{path.name}: its terminal decision is malformed')
    kind = decision['decision']
    if kind == 'interrupted':
        if set(decision) != {'schema', 'attempt', 'decision', 'evidence_sha256'} or not _hex(decision['evidence_sha256']):
            raise _UncertainEvidence(f'{path.name}: its terminal decision is malformed')
        if not _regular(path / _EVIDENCE_FILE):
            raise _UncertainEvidence(f'{path.name}: its interruption decision has no retained evidence')
        if _file_sha(path / _EVIDENCE_FILE) != decision['evidence_sha256']:
            raise _DemonstratedMismatch(f'{path.name}: its interruption decision has no retained evidence of that '
                                        f'digest')
        if staged:
            return 'contradicted'   # a late outcome
        findings = _interruption_findings(path, start, _read(path / _EVIDENCE_FILE))
        if _SHAPE_FINDING in findings:
            raise _UncertainEvidence(f'{path.name}: its retained interruption evidence is not a pod record')
        if findings:
            return 'contradicted'   # an exit record, or a retained record that does not establish the interruption
        return kind
    name = 'receipt.json' if kind == 'complete' else 'failure.json'
    if set(decision) != {'schema', 'attempt', 'decision', 'staged_sha256'} or not _hex(decision['staged_sha256']):
        raise _UncertainEvidence(f'{path.name}: its terminal decision is malformed')
    if name not in staged:
        raise _UncertainEvidence(f'{path.name}: its decision is {kind} but its staged record is missing')
    if staged != {name} or decision['staged_sha256'] != _file_sha(path / name):
        return 'contradicted'
    if exit_record is not None and (exit_record['coordinator_exit'] == 0) != (kind == 'complete'):
        raise _DemonstratedMismatch(f'{path.name}: it is {kind} but its process exited with code '
                                    f'{exit_record["coordinator_exit"]}; it stops for investigation')
    return kind


def _read_chain(match_dir, identity):
    """The attempt chain as recorded, read WITHOUT side effects: ([(number, path, start, decision)], contradiction).
    ``contradiction`` is None, or the reason the chain must be quarantined (a decision its evidence contradicts, or a
    complete or failed attempt followed by another). Refuses (DeclaredEvaluationError) a quarantined match and any
    other invalid chain; never writes."""
    match_dir = Path(match_dir)
    if (match_dir / _QUARANTINE).exists():
        raise DeclaredEvaluationError(f'match {match_dir.name}: quarantined; no score of it is admissible')
    chain = []
    for number, path in _attempts(match_dir):
        start = _start(path, number, identity)
        chain.append((number, path, start, _decision(path, start)))
    for index, (number, path, _, decision) in enumerate(chain):
        if decision == 'contradicted':
            return chain, f'{path.name} carries terminal evidence that contradicts its decision'
        if index < len(chain) - 1 and decision != 'interrupted':
            if decision in ('complete', 'failed'):
                return chain, f'{path.name} is {decision} but a later attempt exists'
            # no decision recorded for an earlier attempt: a lost record, not a contradiction
            raise _UncertainEvidence(f'{path.name}: a later attempt exists but it has no committed interruption')
    return chain, None


def _chain(match_dir, identity):
    """The validated attempt chain: [(number, path, start, decision)]. Every attempt before the last carries a
    committed eligible interruption; a complete or failed attempt is the last; anything contradictory quarantines the
    whole match (the writing paths' side effect on _read_chain's finding). A quarantined match always refuses."""
    chain, contradiction = _read_chain(match_dir, identity)
    if contradiction is not None:
        _quarantine(match_dir, contradiction, [path.name for _, path, _, _ in chain])
    return chain


def open_attempt(match_dir, identity, *, owner, pod_uid):
    """Open the next attempt of a match (the caller holds the match lock). Refuses while uncleared refusal evidence
    is recorded (v2_gate_refusal), when the match is quarantined, complete or failed, or while its last attempt has no
    committed eligible interruption. The attempt is created by an exclusive mkdir and its start record is written
    before anything else (admission included)."""
    from pokezero import v2_gate_refusal
    if type(owner) is not str or not _TOKEN.fullmatch(owner) or type(pod_uid) is not str or not _UID.fullmatch(pod_uid):
        raise DeclaredEvaluationError('attempt: the owner is the launcher run name and the pod UID a Kubernetes UID')
    match_dir = Path(match_dir)
    match_dir.mkdir(parents=True, exist_ok=True)
    v2_gate_refusal.refuse_uncleared(match_dir)
    chain = _chain(match_dir, identity)
    if chain and chain[-1][3] != 'interrupted':
        state = chain[-1][3] or 'open without a committed decision'
        raise DeclaredEvaluationError(f'match {match_dir.name}: attempt {chain[-1][0]} is {state}; a new attempt '
                                      f'needs its committed eligible interruption')
    number = len(chain) + 1
    path = match_dir / f'attempt-{number:04d}'
    path.mkdir()   # exclusive: two apparent holders cannot both create attempt N
    _write_once(path / 'start.json', dict(schema=_ATTEMPT_SCHEMA, attempt=number, owner=owner, pod_uid=pod_uid,
                                          identity=identity, started_unix=time.time()))
    return _make_attempt(match_dir, path, number, owner)


def record_admission(attempt, admitted_sha256):
    attempt = _attempt_slots(attempt)
    if not _hex(admitted_sha256):
        raise DeclaredEvaluationError('attempt: the admission digest is a sha256 hex str')
    _write_once(attempt.path / 'admission.json', dict(schema=_ATTEMPT_SCHEMA, attempt=attempt.number,
                                                      admitted_sha256=admitted_sha256))


def _commit(path, decision):
    try:
        _write_once(path / _TERMINAL, decision)
    except FileExistsError:
        raise DeclaredEvaluationError(f'{path.name}: its terminal decision is already committed; this one is '
                                      f'refused') from None


def finish_attempt(attempt, receipt):
    """Stage the receipt, then commit the attempt's terminal decision 'complete' (create-once). A finalizer that
    loses the race to an interruption commits nothing; its staged receipt then quarantines the match."""
    attempt = _attempt_slots(attempt)
    _write_once(attempt.path / 'receipt.json', receipt)
    _commit(attempt.path, dict(schema=_ATTEMPT_SCHEMA, attempt=attempt.number, decision='complete',
                               staged_sha256=_file_sha(attempt.path / 'receipt.json')))
    return receipt


def fail_attempt(attempt, error):
    """Stage why the attempt failed, commit 'failed', and record a refusal entry: a failed match is never rerun until a
    person clears it (v2_gate_refusal.clearing_instruction)."""
    attempt = _attempt_slots(attempt)
    _write_once(attempt.path / 'failure.json', dict(schema=_ATTEMPT_SCHEMA, attempt=attempt.number,
                                                    error=type(error).__name__, message=str(error)[:4000]))
    _commit(attempt.path, dict(schema=_ATTEMPT_SCHEMA, attempt=attempt.number, decision='failed',
                               staged_sha256=_file_sha(attempt.path / 'failure.json')))
    refusals = attempt.match_dir / 'refusals'
    refusals.mkdir(exist_ok=True)
    _write_once(refusals / f'{attempt.path.name}-failed.json',
                dict(schema=_ATTEMPT_SCHEMA, attempt=attempt.number, error=type(error).__name__))


_DEADLINE_CODE = 124   # the trainer's deadline outcome code (v2_distributed: codes['deadline'])


def _group_members(pgid):
    """Pids of the live (not exited) processes in process group ``pgid``. From /proc where it exists (exited processes
    awaiting collection are not members); elsewhere, whether a signal can still reach the group."""
    proc = Path('/proc')
    if proc.is_dir():
        members = []
        for entry in proc.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                fields = (entry / 'stat').read_text().rsplit(')', 1)[1].split()
            except (FileNotFoundError, ProcessLookupError):
                continue   # it exited while being read
            except (OSError, IndexError, ValueError):
                members.append(int(entry.name))   # unreadable: counted as live, never as exited
                continue
            if fields[0] != 'Z' and int(fields[2]) == pgid:
                members.append(int(entry.name))
        return members
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return []
    return [pgid]


def _end_group(pgid, grace_seconds):
    """Terminate every live process of the group: TERM, then KILL whatever is left after ``grace_seconds``. Returns
    (signals sent, live processes found at the start), confirming the group is empty."""
    import signal
    sent, found = [], len(_group_members(pgid))
    for signum, wait in ((signal.SIGTERM, grace_seconds), (signal.SIGKILL, 5.0)):
        if not _group_members(pgid):
            break
        try:
            os.killpg(pgid, signum)
        except ProcessLookupError:
            break
        sent.append(signal.Signals(signum).name)
        end = time.monotonic() + wait
        while _group_members(pgid) and time.monotonic() < end:
            time.sleep(0.05)
    if _group_members(pgid):
        raise DeclaredEvaluationError(f'supervise: process group {pgid} still has live processes after KILL')
    return sent, found


def _kill_and_reap(process, wait_seconds=5.0):
    """KILL the child and wait for it finitely (twice ``wait_seconds`` at most), then refuse: never an unbounded wait."""
    for _ in range(2):
        process.kill()
        try:
            process.wait(timeout=wait_seconds)
            return
        except subprocess.TimeoutExpired:
            continue
    raise DeclaredEvaluationError(f'supervise: the child {process.pid} did not end after KILL')


def _run_with_deadline(command, env, deadline_seconds, grace_seconds):
    """(raw code, expired, signals, descendants): run ``command`` as the leader of its own new process group, wait at
    most ``deadline_seconds``, then end the whole group (TERM, then KILL after the grace); after the child exits, end
    any surviving descendant in its group too. Fails closed (the child is killed) when the child is not the leader of
    a new group of its own."""
    process = subprocess.Popen(command, env=env, start_new_session=True)   # setsid in the child; a failure raises
    try:
        group = os.getpgid(process.pid)
    except ProcessLookupError:
        group = None
    if group != process.pid or group == os.getpgid(0):
        _kill_and_reap(process)
        raise DeclaredEvaluationError('supervise: the child is not the leader of a new process group of its own')
    expired, signals = False, []
    try:
        process.wait(timeout=deadline_seconds)
    except subprocess.TimeoutExpired:
        # the deadline is when termination BEGINS; the grace, KILL and cleanup add elapsed time after it
        expired = True
        try:
            sent, _ = _end_group(group, grace_seconds)
        finally:
            try:   # the leader's own end, bounded whatever the group enumeration showed
                process.wait(timeout=grace_seconds + 5.0)
            except subprocess.TimeoutExpired:
                _kill_and_reap(process)
        signals.extend(sent)
    survivors = 0
    if _group_members(group):   # descendants still running after the child itself exited
        sent, survivors = _end_group(group, grace_seconds)
        signals.extend(name for name in sent if name not in signals)
    return process.returncode, expired, signals, survivors


def supervise(command, match_dir, *, owner, pod_uid, env=None, deadline_seconds=None, grace_seconds=10.0):
    """Run one declared match in a child process and, after it ends, record its RAW exit in the attempt THIS child
    opened, create-once, in v2_gate_refusal's exit-record shape (world size 1, the child's code as both the rank and
    coordinator exit), checked by read_exit_record. The child's attempt is the one attempt that did not exist when the
    child started and whose start record names this owner and pod UID. A child that opened no attempt (a cache hit, or
    a refusal before opening one) supplies no exit and touches no earlier attempt. Returns the child's code. The
    terminal decision stays the child's or the classifier's; this record is the raw fact beside it.

    ``deadline_seconds`` (optional; None runs the child exactly as before): the child is launched as the leader of a
    new process group of its own (refused, and the child killed, if it is not), the supervisor waits at most that long,
    then ends the whole group itself (TERM, then KILL after ``grace_seconds``) without the child's cooperation; after
    the child exits, any surviving process of its group is ended the same way. The raw exit (a signal as Popen's
    negative code) is recorded as before, with the trainer's deadline outcome (codes['deadline'] = 124) when the
    deadline expired; a deadline record (deadline.json) beside it names the signals sent and the descendants ended."""
    match_dir = Path(match_dir)
    before = {path.name for _, path in _attempts(match_dir)} if match_dir.is_dir() else set()
    started = time.monotonic()
    deadline = None
    if deadline_seconds is None:
        code = subprocess.run(command, env=env, check=False).returncode
    else:
        if (type(deadline_seconds) not in (int, float) or not 0 < deadline_seconds < 7 * 86400
                or type(grace_seconds) not in (int, float) or not 0 < grace_seconds <= 600):
            raise DeclaredEvaluationError('supervise: the deadline and grace are positive bounded seconds')
        code, expired, signals, survivors = _run_with_deadline(command, env, deadline_seconds, grace_seconds)
        deadline = dict(schema=_ATTEMPT_SCHEMA, deadline_seconds=deadline_seconds, grace_seconds=grace_seconds,
                        expired=expired, signals=signals, descendants_ended=survivors)
    elapsed = round(time.monotonic() - started, 3)
    if not match_dir.is_dir():
        return code
    opened = [path for _, path in _attempts(match_dir) if path.name not in before]
    mine = [path for path in opened
            if (path / 'start.json').is_file() and (lambda start: type(start) is dict and start.get('owner') == owner
                                                    and start.get('pod_uid') == pod_uid)(_read(path / 'start.json'))]
    if len(opened) > 1 or len(mine) != len(opened):
        raise DeclaredEvaluationError(f'match {match_dir.name}: the attempts opened while this child ran are not '
                                      f'exactly its one attempt; it stops for investigation')
    if mine:
        with _MatchLock(match_dir):   # the child has exited and released it; the records are written under it
            _record_exit(match_dir, mine[0], owner, code, deadline, elapsed)
    return code


def _record_exit(match_dir, attempt, owner, code, deadline, elapsed):
    """The supervisor's raw facts for the attempt its child opened (create-once, under the match lock): the deadline
    sidecar (diagnostic only; rank-exit.json is authoritative), the exit record, and a refusal entry for an
    unsuccessful exit or a clean exit with no committed decision."""
    from pokezero import v2_gate_refusal
    codes = {'0': code}
    if deadline is not None and deadline['expired']:
        codes['deadline'] = _DEADLINE_CODE
    if deadline is not None:
        _write_once(attempt / 'deadline.json', deadline)
    _write_once(attempt / v2_gate_refusal.EXIT_RECORD,
                dict(attempt=owner, world_size=1, codes=codes, coordinator_exit=code, wall_seconds=elapsed))
    v2_gate_refusal.read_exit_record(attempt)   # the record reads back in the trainer's strict shape
    if code != 0 or not (attempt / _TERMINAL).exists():
        # an unsuccessful exit, or a clean exit with no committed decision: the match stops for a person
        refusals = match_dir / 'refusals'
        refusals.mkdir(exist_ok=True)
        try:
            _write_once(refusals / f'{attempt.name}-exit-{code}.json',
                        dict(schema=_ATTEMPT_SCHEMA, attempt=attempt.name, exit=code,
                             decided=(attempt / _TERMINAL).exists()))
        except FileExistsError:
            pass


def classify_interruption(match_dir, number, pod):
    """The classifier's side of the race: commit attempt ``number``'s terminal decision 'interrupted' from the RAW pod
    record the operator read from the cluster (``kubectl get pod -o json``), reconciled with every piece of evidence
    the attempt holds (_interruption_findings). The pod record is retained create-once beside the decision, which binds
    its digest. Refused when anything contradicts an interruption, when an outcome is staged, or when a decision is
    already committed. Run only where the match lock is free (its holder is gone)."""
    match_dir = Path(match_dir)
    with _MatchLock(match_dir, wait_seconds=0):   # only where the lock is free: its holder is gone
        return _classify_interruption_held(match_dir, number, pod)


def _classify_interruption_held(match_dir, number, pod):
    path = match_dir / f'attempt-{number:04d}'
    start = _read(path / 'start.json')
    if type(start) is not dict or set(start) != set(_START_KEYS):
        raise DeclaredEvaluationError(f'{path.name}: its start record is malformed')
    findings = _interruption_findings(path, start, pod)
    if findings:
        raise DeclaredEvaluationError(f'{path.name}: not eligible interruption evidence ({"; ".join(findings)}); it '
                                      f'stops for investigation')
    if any((path / name).exists() for name in ('receipt.json', 'failure.json', _TERMINAL)):
        raise DeclaredEvaluationError(f'{path.name}: an outcome is staged or its decision is already committed; it '
                                      f'stops for investigation')
    try:
        _write_once(path / _EVIDENCE_FILE, pod)
    except FileExistsError:
        raise DeclaredEvaluationError(f'{path.name}: interruption evidence is already retained; it stops for '
                                      f'investigation') from None
    _commit(path, dict(schema=_ATTEMPT_SCHEMA, attempt=number, decision='interrupted',
                       evidence_sha256=_file_sha(path / _EVIDENCE_FILE)))


def _checked_games(games, cells, first_cluster, cap):
    """Every terminal checked against its scheduled cell: the k-th terminal is the k-th cell's cluster, seat and seed,
    with exact int fields, 1 <= requests <= cap, a capped game exactly at the cap with no winner. Returns the scorer's
    games; any other terminal invalidates the match."""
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
    for game in played:
        scorer.game_halves(game)   # a refused or malformed outcome invalidates the match here, scored or not
    return played


def _score(games, cells, first_cluster, cap, block):
    """The match result, after every terminal is checked against its scheduled cell (_checked_games)."""
    from . import eval_scorer as scorer
    played = _checked_games(games, cells, first_cluster, cap)
    clusters = sorted({first_cluster + cell.offset for cell in cells})
    result = scorer.summary(scorer.cluster_totals(played, clusters), scorer.ScorerSpec.from_plan(block))
    return dict(result, caps=scorer.caps(played), games=len(played))


_RECEIPT_KEYS = ('attempt', 'candidate', 'clusters', 'declared_games', 'games', 'identity', 'max_requests',
                 'opponent', 'result', 'schema', 'scorer', 'wall_seconds', 'world')


def _same(a, b):
    """Exactly equal, with exact types at every level (True is not 1, a list is not a tuple, keys are strs)."""
    if type(a) is not type(b):
        return False
    if type(a) is dict:
        return (set(a) == set(b) and all(type(k) is str for k in a) and all(_same(a[k], b[k]) for k in a))
    if type(a) in (list, tuple):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _plain(value):
    """``value`` as JSON reads it back (tuples become lists), for exact comparison with a stored record."""
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def _expected_world(expected):
    """The match world as the receipt records it, reconstructed from the CHECKED expectations alone (no runtime, no
    tables): every expectation and the belief source the set source's lineage names. A fresh match reaches it only
    after the runtime world was verified binding by binding against those same expectations."""
    from pokezero import set_source as declared_source
    return dict({name: expected[name] for name in _EXPECTATION_FIELDS},
                belief_source_hash=declared_source.lineage(expected['set_source']).source_hash)


def _receipt_shape(receipt):
    """The nested types of a receipt with the exact key set; values are compared
    elsewhere, and wall_seconds is non-evidentiary (type-checked, never compared)."""
    attempt, clusters = receipt['attempt'], receipt['clusters']
    return (type(receipt['schema']) is str
            and type(attempt) is dict and set(attempt) == {'number', 'owner'} and type(attempt['number']) is int
            and type(attempt['owner']) is str
            and all(type(receipt[key]) is dict for key in ('identity', 'candidate', 'opponent', 'world', 'scorer',
                                                           'result'))
            and type(clusters) is list and len(clusters) == 2 and all(type(c) is int for c in clusters)
            and type(receipt['games']) is list and all(type(game) is dict for game in receipt['games'])
            and type(receipt['max_requests']) is int and type(receipt['declared_games']) is int
            and type(receipt['wall_seconds']) in (int, float) and math.isfinite(receipt['wall_seconds']))


def _receipt_findings(receipt, *, number, owner, identity, declared_games, world, sides, cells, first_cluster, cap,
                      block):
    """Every way ``receipt`` is not the receipt of the EXPECTED match (all exact, nested types included); [] when it
    is. Its result must re-score from its own terminals, each checked against its scheduled cell."""
    if type(receipt) is not dict or set(receipt) != set(_RECEIPT_KEYS):
        return ['it does not carry exactly the receipt fields']
    clusters = [first_cluster, first_cluster + len({cell.offset for cell in cells})]
    expected = dict(schema=_DECLARED_RECEIPT_SCHEMA, identity=identity, attempt=dict(number=number, owner=owner),
                    declared_games=declared_games, max_requests=cap, scorer=block, clusters=clusters, world=world,
                    candidate=sides[0], opponent=sides[1])
    findings = [f'its {key} is not the expected one' for key, value in expected.items()
                if not _same(receipt[key], _plain(value))]
    if not findings:
        try:
            if not _same(_score(receipt['games'], cells, first_cluster, cap, block), receipt['result']):
                findings.append('its result does not re-score from its terminal evidence')
        except ValueError as error:
            findings.append(f'its terminals are not valid evidence ({error})')
    return findings


def _completed_receipt(match_dir, identity, **expected):
    """The last attempt's committed complete receipt checked against the expected match (chain, decision, every
    field), WITHOUT release evidence: what a match's own process confirms right after committing. None while no
    attempt is complete; a failed or quarantined match refuses."""
    match_dir = Path(match_dir)
    if not match_dir.is_dir():
        return None
    chain = _chain(match_dir, identity)
    if not chain or chain[-1][3] in (None, 'interrupted'):
        return None
    number, path, start, decision = chain[-1]
    if decision == 'failed':
        raise DeclaredEvaluationError(f'match {match_dir.name}: attempt {number} failed; a failed match is never '
                                      f'reused or rerun without a person')
    receipt = _read(path / 'receipt.json')
    findings = _receipt_findings(receipt, number=number, owner=start['owner'], identity=identity, **expected)
    if findings:
        raise DeclaredEvaluationError(f'{path.name}: is not a receipt of this expected match ({"; ".join(findings)})')
    return number, path, start, receipt


def scored_attempt(match_dir, identity, *, admitted_sha256, declared_games, world, sides, cells, first_cluster, cap,
                   block):
    """The match's score, RELEASED only on complete evidence, re-admitted at CONSUMPTION against the EXPECTED match the
    caller reconstructed (milestone, world, sides, schedule, cap, scorer), never against the receipt's own: the whole
    attempt chain revalidated (contradictions quarantine the match), the committed decision naming exactly the staged
    receipt, every receipt field exactly the expected one, its result re-scored from its terminals; and the release
    evidence: the attempt's admission record carries the admission digest reconstructed from the expected match, and
    its supervisor recorded a successful exit (code 0). None while no attempt is complete; a complete attempt without
    that evidence stops for investigation."""
    got = _completed_receipt(match_dir, identity, declared_games=declared_games, world=world, sides=sides, cells=cells,
                             first_cluster=first_cluster, cap=cap, block=block)
    if got is None:
        return None
    number, path, start, receipt = got
    missing, wrong = _release_findings(path, start, number, admitted_sha256)
    if 'admission' in missing + wrong:
        raise DeclaredEvaluationError(f'{path.name}: its admission record is not the expected match\'s; it stops for '
                                      f'investigation')
    if missing or wrong:
        raise DeclaredEvaluationError(f'{path.name}: complete, but its supervisor recorded no successful exit; it is '
                                      f'not released and stops for investigation')
    return receipt


def _release_findings(path, start, number, admitted_sha256):
    """(missing, wrong): the release evidence of complete attempt ``path`` that is absent, and that is present but not
    the expected one ('admission': the admission record with the reconstructed admission digest; 'exit': the
    supervisor's successful exit, code 0). Both empty: the attempt is releasable. Reads only."""
    missing, wrong = [], []
    if not _regular(path / 'admission.json'):
        missing.append('admission')
    else:
        record = _read(path / 'admission.json')
        if (type(record) is not dict or set(record) != {'schema', 'attempt', 'admitted_sha256'}
                or record['schema'] != _ATTEMPT_SCHEMA or type(record['attempt']) is not int
                or not _hex(record['admitted_sha256'])):
            raise _UncertainEvidence(f'{path.name}: its admission record is not of the shape an admission writes')
        if not _same(record, dict(schema=_ATTEMPT_SCHEMA, attempt=number, admitted_sha256=admitted_sha256)):
            wrong.append('admission')
    exit_record = _exit_record(path, start)
    if exit_record is None:
        missing.append('exit')
    elif exit_record['coordinator_exit'] != 0 or exit_record['codes'] != {'0': 0}:
        wrong.append('exit')
    return missing, wrong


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
                dict(schema=_ATTEMPT_SCHEMA, kind='readmission-failed', error=type(error).__name__,
                     message=str(error)[:4000]))


_PANEL_FIELDS = ('id', 'opponent_kind', 'opponent_declared_games', 'first_declared_games', 'last_declared_games', 'step',
                 'cluster_start', 'cluster_stop')


def _panel_seal():
    if 'panel' not in _SEALS:
        from pokezero.evaluation_plan import InEnginePanel
        _SEALS['panel'] = _checked_record().seal(InEnginePanel, _PANEL_FIELDS)
    return _SEALS['panel']


def _panel_values_ok(values):
    return (len(values) == 8 and type(values[0]) is str and type(values[1]) is str
            and (values[2] is None or type(values[2]) is int) and all(type(v) is int for v in values[3:]))


def _plan_match(plan, panel_id, declared_games, opponent_games):
    """(panel, cap, scorer block, bank block) of one roster match of the verified plan ``plan`` (an EvaluationPlan from
    evaluation_plan.verify): the match is in the plan's roster (roster_member), exactly one in-engine panel carries
    this id (its record read through its checked slots), and the opponent is that panel's: max damage, or the run
    milestone it names. The cap, the scorer and the bank block come from the verified plan's own document."""
    from pokezero import evaluation_plan
    if type(panel_id) is not str or type(declared_games) is not int:
        raise DeclaredEvaluationError('declared evaluation: a roster match is a str panel and an int milestone')
    if not evaluation_plan.roster_member(plan, panel_id, declared_games):
        raise DeclaredEvaluationError('declared evaluation: the milestone is not on the panel schedule of the roster')
    records, _ = evaluation_plan.panels(plan)
    panels = []
    for record in records:
        values = _checked_record().checked_slots(_panel_seal(), record, _panel_values_ok)
        if values is None:
            raise DeclaredEvaluationError('declared evaluation: a panel record does not read back as its values')
        panels.append(dict(zip(_PANEL_FIELDS, values)))
    matches = [panel for panel in panels if panel['id'] == panel_id]
    if len(matches) != 1:
        raise DeclaredEvaluationError('declared evaluation: the plan has no unique panel of that id')
    panel = matches[0]
    kind, games = panel['opponent_kind'], panel['opponent_declared_games']
    if not ((kind == 'max_damage' and games is None and opponent_games is None)
            or (kind == 'run_milestone' and type(games) is int and type(opponent_games) is int
                and opponent_games == games)):
        raise DeclaredEvaluationError('declared evaluation: the opponent is not the panel\'s registered opponent')
    document = evaluation_plan.document(plan)
    engine = document.get('in_engine')
    cap = engine.get('max_requests') if type(engine) is dict else None
    if type(cap) is not int or cap <= 0:
        raise DeclaredEvaluationError('declared evaluation: the plan request cap is not a positive int')
    return panel, cap, engine.get('scorer'), document.get('bank_e')


def _model_commitments(document, declaration, request, anchor, expected):
    """The verified plan's world and model commitments are the expectations, value for value with exact types (an open,
    null, commitment refuses); the run declaration's model and both sides' committed snapshots are that model."""
    from pokezero import v5_run
    from pokezero.v5_model import V5ModelConfig
    checks = []
    for field, block, key in _PLAN_COMMITMENTS:
        part = document.get(block) if type(document) is dict else None
        if type(part) is not dict or key not in part or part[key] is None:
            raise DeclaredEvaluationError(f'declared evaluation: the verified plan does not commit {block}.{key}')
        checks.append(('verified plan', f'{block}.{key}', part[key], expected[field]))
    _require_equal(checks)
    model = V5ModelConfig.from_metadata(declaration['model'])
    sides = [('candidate', request)] + ([] if anchor is None else [('anchor', anchor)])
    _require_equal([('run declaration', 'model_sha256', v5_run._sha(model.metadata()), expected['model_sha256'])]
                   + [(f'{role} snapshot', 'model_sha256', side.snapshot.model_sha256, expected['model_sha256'])
                      for role, side in sides])


def _refuse_law_prior_override(source_hash):
    """Refuse before any model load while the process holds a registered law-prior override for the run's source: the
    device law tables must come from the registered prior of the verified source, never from process state."""
    from . import engine_device_belief
    if source_hash in engine_device_belief._LAW_PRIORS:
        raise DeclaredEvaluationError('declared evaluation: this process holds a registered law-prior override for the '
                                      'run\'s belief source; the declared route never uses one')


def _admit(request, dispatch, opponent, config_ref, *, expected, plan_bytes, plan_sha256, panel_id, bank_sha256):
    """Admission of one roster match, before any cache lookup or gameplay: the anchor, the run declaration, the plan's
    roster entry, cap and scorer, the config, the registered bank's panel slice, and both committed live snapshots."""
    from pokezero import v5_deferred_evaluation as deferred
    from .eval_scorer import ScorerSpec
    anchor = None if opponent is None else deferred.read_owned_milestone(opponent)
    if anchor is not None and ((anchor.run_directory, anchor.declaration_sha256)
                               != (request.run_directory, request.declaration_sha256)
                               or anchor.declared_games >= request.declared_games):
        raise DeclaredEvaluationError('declared evaluation: an anchor is an earlier milestone of the same run')
    declaration = deferred.read_evaluation_declaration(request.run_directory, request.declaration_sha256)
    if _declarations(declaration, context='run declaration') == (None, None):
        raise DeclaredEvaluationError('an undeclared run is evaluated by the original panels, never by evaluate_declared')
    # The plan is verified HERE, for this request and declaration, and must be the execution registration's plan: a
    # handle from anywhere else (evaluation_plan.load included) is never accepted.
    from pokezero import evaluation_plan
    plan = evaluation_plan.verify(plan_bytes, request, declaration)
    if type(plan.sha256) is not str or plan.sha256 != plan_sha256:
        raise DeclaredEvaluationError('declared evaluation: the verified plan is not the registered plan')
    record = _ruleset(evaluation_plan.ruleset(plan), expected['ruleset_sha256'], context='declared plan rule set')
    _require_equal([('declared plan', 'rule set', record['name'], expected['ruleset'])])
    _model_commitments(evaluation_plan.document(plan), declaration, request, anchor, expected)
    panel, cap, block, plan_bank = _plan_match(plan, panel_id, request.declared_games,
                                               None if anchor is None else anchor.declared_games)
    ScorerSpec.from_plan(block)   # refuse a malformed scorer before anything is built
    config = config_ref.document()
    if type(config) is not dict or set(config) != set(_DECLARED_CONFIG_KEYS) or config['schema'] != _DECLARED_CONFIG_SCHEMA:
        raise DeclaredEvaluationError(f'declared evaluation: the config carries exactly {list(_DECLARED_CONFIG_KEYS)}')
    bank, first, _ = _bank_slice(Path(_artifact(config['bank']).path).read_bytes(), bank_sha256=bank_sha256,
                                 plan_bank=plan_bank, set_source=expected['set_source'],
                                 ruleset_tree=expected['compiled_tree_sha256'], panel_start=panel['cluster_start'],
                                 panel_stop=panel['cluster_stop'])
    sides = _recheck_sides(request, anchor)
    admitted = dict(panel=panel_id, declared_games=request.declared_games, cap=cap, scorer=block,
                    clusters=[first, first + len(bank)], sides=list(sides), world=_expected_world(expected))
    return SimpleNamespace(anchor=anchor, declaration=declaration, cap=cap, block=block, bank=bank, first=first,
                           cells=_declared_schedule(bank), sides=sides, config=config,
                           sha256=hashlib.sha256(_canon(admitted).encode()).hexdigest())


class _MatchLock:
    """The match lock for the life of one writing step: the trainer's output lock (v2_distributed.acquire_output_lock,
    an exclusive flock on <match>/.resume.lock, waited for up to ``wait_seconds``, released only by closing it; the
    kernel drops it if the holder dies). Inspection reads under a shared lock on the same file."""

    def __init__(self, match_dir, wait_seconds=None):
        self.match_dir, self.wait_seconds = Path(match_dir), wait_seconds

    def __enter__(self):
        from . import v2_distributed
        self.match_dir.mkdir(parents=True, exist_ok=True)
        wait = v2_distributed.OUTPUT_LOCK_WAIT if self.wait_seconds is None else self.wait_seconds
        self.fd, self.owned = v2_distributed.acquire_output_lock(self.match_dir, wait)
        return self

    def __exit__(self, *exc):
        if self.owned:
            os.close(self.fd)
        return False


def _admission_guards(expected):
    """The process-state guard of every declared admission (evaluation and inspection): no law prior override is held
    for the run's source."""
    from pokezero import set_source as declared_source
    _refuse_law_prior_override(declared_source.lineage(expected['set_source']).source_hash)


def _final_recheck(request, match):
    """Immediately before a released result is returned or reported: both milestones still live (a VOID refuses) and
    both snapshots still the committed ones the admission saw."""
    if _recheck_sides(request, match.anchor) != match.sides:
        raise DeclaredEvaluationError('declared evaluation: a milestone changed while its receipt was re-admitted')


def _declared_entry(dispatch, config_ref, match_dir, *, expected, plan_bytes, plan_sha256, panel_id, bank_sha256,
                    source_sha, batch_size, opponent, bindings):
    """The checked inputs of one declared roster match, shared by evaluate_declared and inspect_declared, read only:
    the candidate's owned milestone request, the resolved match folder (never under the training run), the match
    identity every attempt's start record carries, the admission (_admit, bound to these inputs) and the expected
    match a receipt is checked against."""
    from pokezero import v5_deferred_evaluation as deferred
    if bindings is not None and type(bindings) is not dict:
        raise DeclaredEvaluationError('declared evaluation: bindings map names to sha256 hex strs')
    bindings = {} if bindings is None else dict(bindings)
    if not all(type(k) is str and _hex(v) for k, v in bindings.items()):
        raise DeclaredEvaluationError('declared evaluation: bindings map names to sha256 hex strs')
    if type(batch_size) is not int or not 0 < batch_size <= 1 << 16:
        raise DeclaredEvaluationError('declared evaluation: the batch size is a positive bounded int')
    if type(source_sha) is not str or not re.fullmatch(r'[0-9a-f]{40}', source_sha):
        raise DeclaredEvaluationError('declared evaluation: the engine source is a 40-hex commit str')
    if type(panel_id) is not str or not _hex(bank_sha256) or not _hex(plan_sha256) or type(plan_bytes) is not bytes:
        raise DeclaredEvaluationError('declared evaluation: the plan is its bytes, the panel a str, and the plan and bank '
                                      'digests (the execution registration\'s) sha256 hex strs')
    request = deferred.read_owned_milestone(dispatch)
    match_dir = Path(match_dir).resolve()
    if match_dir.is_relative_to(request.run_directory):
        raise ValueError('write evaluation receipts outside the immutable training root')
    identity = dict(dispatch_sha256=dispatch.sha256, opponent_dispatch_sha256=None if opponent is None else
                    opponent.sha256, config_sha256=config_ref.sha256, bank_sha256=bank_sha256, panel=panel_id,
                    engine_source_sha=source_sha, precision='float32', batch_size=batch_size,
                    expectations=dict(expected), bindings=bindings)
    admit = partial(_admit, request, dispatch, opponent, config_ref, expected=expected, plan_bytes=plan_bytes,
                    plan_sha256=plan_sha256, panel_id=panel_id, bank_sha256=bank_sha256)
    world = _expected_world(expected)

    def expected_match(match):
        return dict(declared_games=request.declared_games, world=world, sides=match.sides, cells=match.cells,
                    first_cluster=match.first, cap=match.cap, block=match.block)

    return SimpleNamespace(request=request, match_dir=match_dir, identity=identity, admit=admit,
                           expected_match=expected_match)


def evaluate_declared(dispatch, config_ref, match_dir, *, expectations, plan_bytes, plan_sha256, panel_id, bank_sha256,
                      source_sha, batch_size, owner, pod_uid, opponent=None, bindings=None, progress=None):
    """One declared roster match: the candidate milestone ``dispatch`` on panel ``panel_id`` of the plan, against max
    damage (``opponent`` None) or the panel's registered earlier milestone of the same run (``opponent``, its
    dispatch), on the panel's slice of the registered bank (``bank_sha256``, from the caller's registration), capped
    and scored as the plan states.

    A complete match is re-admitted (the same admission, then the whole chain, the receipt against the expected
    milestone, world and sides, and its release evidence) and returned, with no attempt created; any failure on that
    path is recorded under readmissions/. Otherwise the next attempt is opened (its start record before admission),
    admitted (its admission digest recorded), played, checked against the expected match and committed with one
    terminal decision; the returned receipt is released for consumption only once the supervisor records this
    process's successful exit.

    ``plan_bytes`` is the plan; it is verified here (evaluation_plan.verify) for this request and declaration and its
    digest must be ``plan_sha256``, the execution registration's. The match lock is held for the life of the attempt.
    ``owner`` is the launcher run name and ``pod_uid`` this pod's UID. ``bindings`` (name -> sha256) are the caller's
    authority digests recorded with the match identity. The match writes only under ``match_dir``, never under the
    training run."""
    start = time.perf_counter()
    expected = _expected(expectations)   # read and checked once; everything below reads this dict
    _admission_guards(expected)
    entry = _declared_entry(dispatch, config_ref, match_dir, expected=expected, plan_bytes=plan_bytes,
                            plan_sha256=plan_sha256, panel_id=panel_id, bank_sha256=bank_sha256, source_sha=source_sha,
                            batch_size=batch_size, opponent=opponent, bindings=bindings)
    request, match_dir, identity, admit = entry.request, entry.match_dir, entry.identity, entry.admit
    expected_match = entry.expected_match
    with _MatchLock(match_dir):   # held for the life of the attempt: one writer per match
        try:
            chain = _chain(match_dir, identity) if match_dir.is_dir() else []
            if chain and chain[-1][3] == 'complete':
                # a cache hit is admitted exactly as a fresh run is, then read only with its release evidence
                match = admit()
                receipt = scored_attempt(match_dir, identity, admitted_sha256=match.sha256, **expected_match(match))
                _final_recheck(request, match)
                return receipt
        except Exception as error:
            if match_dir.is_dir():
                _record_readmission_failure(match_dir, error)
            raise
        attempt = open_attempt(match_dir, identity, owner=owner, pod_uid=pod_uid)
        try:
            match = admit()
            record_admission(attempt, match.sha256)
            receipt = _play_declared(match, request, expected, identity, attempt, batch_size, progress, start)
            number, attempt_owner = _attempt_slots(attempt).number, _attempt_slots(attempt).owner
            findings = _receipt_findings(receipt, number=number, owner=attempt_owner, identity=identity,
                                         **expected_match(match))
            if findings:
                raise DeclaredEvaluationError(f'declared evaluation: the receipt is not the expected match\'s '
                                              f'({"; ".join(findings)})')
        except Exception as error:
            fail_attempt(attempt, error)
            raise
        finish_attempt(attempt, receipt)
        # Committed and confirmed; RELEASED for consumption (scored_attempt) only after the supervisor records this
        # process's successful exit.
        return _completed_receipt(match_dir, identity, **expected_match(match))[3]


# ---- read-only inspection of one declared match -----------------------------------------------------------------
#
# inspect_declared reports what a match folder establishes, through the SAME admission (_admit), chain reading
# (_read_chain), receipt checks (_receipt_findings) and release evidence (_release_findings) as evaluate_declared and
# scored_attempt, with every side effect left to the writing paths: it creates no folder, lock, refusal, readmission or
# quarantine record. Evidence it cannot read, or a folder that changes while it is read, raises EvidenceUnavailable;
# it never becomes a status.

class EvidenceUnavailable(RuntimeError):
    """The match's evidence could not be read, or did not hold still while it was read: no status is established."""


class MatchState(NamedTuple):
    """What one declared match folder establishes (a checked record; read it through its fields).

    status: one of untouched, in_progress, interrupted_unclassified, interrupted_eligible, failed, complete_unreleased,
    released, quarantined, contradicted. attempts: the number of attempts recorded (0 for in_progress, whose records
    are not interpreted while a writer holds the match lock). admitted_sha256: the admission
    digest reconstructed from the expected match. attempt: the attempt the status is about (None when there is none).
    receipt: for released only, the verified receipt (exactly what scored_attempt returns). evidence: ((path, sha256),
    ...) of the files that establish the status. reason: why, for every status but released and untouched."""
    status: str
    attempts: int
    admitted_sha256: str
    attempt: Any
    receipt: Any
    evidence: tuple
    reason: Any


_MATCH_STATE_FIELDS = ('status', 'attempts', 'admitted_sha256', 'attempt', 'receipt', 'evidence', 'reason')
_STATUSES = ('untouched', 'in_progress', 'interrupted_unclassified', 'interrupted_eligible', 'failed',
             'complete_unreleased', 'released', 'quarantined', 'contradicted')


def _match_state_seal():
    if 'match_state' not in _SEALS:
        _SEALS['match_state'] = _checked_record().seal(MatchState, _MATCH_STATE_FIELDS)
    return _SEALS['match_state']


def _match_state_ok(values):
    status, attempts, admitted, attempt, receipt, evidence, reason = values
    return (type(status) is str and status in _STATUSES and type(attempts) is int and attempts >= 0 and _hex(admitted)
            and (attempt is None or type(attempt) is int and 0 < attempt <= attempts)
            and (receipt is None) == (status != 'released') and (receipt is None or type(receipt) is dict)
            and type(evidence) is tuple and all(type(e) is tuple and len(e) == 2 and type(e[0]) is str
                                                and _hex(e[1]) for e in evidence)
            and (reason is None or type(reason) is str and reason)
            and (reason is None) == (status in ('untouched', 'released')))


def _match_state(status, attempts, admitted, attempt=None, receipt=None, evidence=(), reason=None):
    record = _checked_record().build(_match_state_seal(), (status, attempts, admitted, attempt, receipt,
                                                           tuple(evidence), reason), _match_state_ok)
    if record is None:
        raise DeclaredEvaluationError('inspection: not a well-formed match state')
    return record


def _evidence(*paths):
    """((path, sha256), ...) of the files among ``paths`` that exist, in the order given."""
    return tuple((str(path), _file_sha(path)) for path in paths if Path(path).is_file())


def _fingerprint(match_dir):
    """Every entry under the match folder (relative path, kind, size, modification time, inode), read without following
    links: two equal fingerprints around a reading show the folder held still."""
    import stat

    def unreadable(error):
        raise error   # a folder that cannot be listed: the fingerprint is the whole observed tree or none

    entries = []
    for root, folders, files in os.walk(match_dir, onerror=unreadable, followlinks=False):
        for name in sorted(folders) + sorted(files):
            path = Path(root) / name
            st = path.lstat()
            kind = 'dir' if stat.S_ISDIR(st.st_mode) else 'file' if stat.S_ISREG(st.st_mode) else 'other'
            entries.append((str(path.relative_to(match_dir)), kind, st.st_size, st.st_mtime_ns, st.st_ino))
    return tuple(sorted(entries))


def _writer_lock(match_dir):
    """(live, descriptor). With no match lock file there is no evidence of a live writer (live False, no descriptor;
    nothing is created). Otherwise the existing file is opened read-only and a SHARED lock is tried without waiting:
    refused because a writer holds it exclusively, live is True; granted, the descriptor is returned and keeps writers
    out until the caller closes it, so the observation is consistent."""
    import errno
    import fcntl
    import stat
    path = Path(match_dir) / _MATCH_LOCK
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except FileNotFoundError:
        return False, None
    except OSError as error:
        raise EvidenceUnavailable(f'match {Path(match_dir).name}: its lock cannot be opened ({error})') from error
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise EvidenceUnavailable(f'match {Path(match_dir).name}: its lock is not a regular file')
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except OSError as error:
        os.close(fd)
        if error.errno in (errno.EWOULDBLOCK, errno.EAGAIN):
            return True, None
        raise EvidenceUnavailable(f'match {Path(match_dir).name}: its lock cannot be read ({error})') from error
    return False, fd


def _quarantine_record(match_dir, names):
    """The match's quarantine record, strictly: exactly the record _quarantine writes (its schema, a non-empty reason,
    and the attempts it names, each an attempt of this match). Anything else is uncertain evidence."""
    record = _read(match_dir / _QUARANTINE)
    if (type(record) is not dict or set(record) != {'schema', 'reason', 'attempts'}
            or record['schema'] != _ATTEMPT_SCHEMA or type(record['reason']) is not str or not record['reason'].strip()
            or type(record['attempts']) is not list or not record['attempts']
            or not all(type(name) is str and name in names for name in record['attempts'])
            or len(set(record['attempts'])) != len(record['attempts'])):
        raise _UncertainEvidence(f'match {match_dir.name}: its quarantine record is not a quarantine of this match\'s '
                                 f'attempts')
    return record


def _classify(match_dir, identity, admitted, expected_match, live):
    """The status the match folder establishes, read only (see inspect_declared). A live writer is reported before any
    record is interpreted; a missing, unreadable or malformed record raises (EvidenceUnavailable, via
    _UncertainEvidence); only a demonstrated contradiction is 'contradicted'."""
    from pokezero import v2_gate_refusal
    if live:   # a writer may be part-way through any record: nothing is interpreted
        return _match_state('in_progress', 0, admitted, reason='a writer holds the match lock')
    quarantine = match_dir / _QUARANTINE
    attempts = _attempts(match_dir)
    count = len(attempts)
    if _regular(quarantine):
        record = _quarantine_record(match_dir, {path.name for _, path in attempts})
        return _match_state('quarantined', count, admitted, evidence=_evidence(quarantine), reason=record['reason'])
    try:
        chain, contradiction = _read_chain(match_dir, identity)
    except _DemonstratedMismatch as error:
        # well-formed records that positively disagree; every other error is uncertain
        files = [path / name for _, path in attempts
                 for name in ('start.json', 'admission.json', 'receipt.json', 'failure.json', _TERMINAL,
                              _EVIDENCE_FILE, v2_gate_refusal.EXIT_RECORD)]
        return _match_state('contradicted', count, admitted, attempt=count or None, evidence=_evidence(*files),
                            reason=str(error))
    if contradiction is not None:
        files = [path / name for _, path, _, _ in chain
                 for name in ('start.json', 'receipt.json', 'failure.json', _TERMINAL, _EVIDENCE_FILE,
                              v2_gate_refusal.EXIT_RECORD)]
        return _match_state('contradicted', count, admitted, attempt=count, evidence=_evidence(*files),
                            reason=contradiction)
    if not chain:
        try:
            refusals = v2_gate_refusal.uncleared_entries(match_dir)
        except ValueError as error:
            raise _UncertainEvidence(f'match {match_dir.name}: its refusals cannot be listed ({error})') from None
        if refusals or (match_dir / 'readmissions').exists():
            # records that only an attempt leaves, with no attempt: evidence has been lost, nothing is demonstrated
            raise _UncertainEvidence(f'match {match_dir.name}: refusal or readmission records but no attempt')
        return _match_state('untouched', 0, admitted)
    number, path, start, decision = chain[-1]
    if decision is None:
        return _match_state('interrupted_unclassified', count, admitted, attempt=number,
                            evidence=_evidence(path / 'start.json'),
                            reason='its last attempt is open, with no committed decision and no live writer')
    if decision == 'interrupted':
        return _match_state('interrupted_eligible', count, admitted, attempt=number,
                            evidence=_evidence(path / 'start.json', path / _TERMINAL, path / _EVIDENCE_FILE),
                            reason='its last attempt carries a committed eligible interruption')
    if decision == 'failed':
        return _match_state('failed', count, admitted, attempt=number,
                            evidence=_evidence(path / 'start.json', path / 'failure.json', path / _TERMINAL,
                                               path / v2_gate_refusal.EXIT_RECORD),
                            reason=f'attempt {number} failed')
    receipt = _read(path / 'receipt.json')   # uncertain when unreadable; a parsed receipt is compared exactly
    if type(receipt) is not dict or set(receipt) != set(_RECEIPT_KEYS) or not _receipt_shape(receipt):
        raise _UncertainEvidence(f'{path.name}: its receipt is not of the shape a receipt has')
    # the identity-bearing objects must have the reconstructed match's own structure before any value is compared:
    # an empty or partial object names no alternative match, a fully formed one does
    for key, value in (('identity', identity), ('world', expected_match['world']),
                       ('candidate', expected_match['sides'][0]), ('opponent', expected_match['sides'][1])):
        if not _shape_matches(receipt[key], _plain(value)):
            raise _UncertainEvidence(f'{path.name}: its receipt\'s {key} is not of the expected structure')
    findings = _receipt_findings(receipt, number=number, owner=start['owner'], identity=identity, **expected_match)
    missing, wrong = _release_findings(path, start, number, admitted) if not findings else ([], [])
    if findings:
        return _match_state('contradicted', count, admitted, attempt=number,
                            evidence=_evidence(path / 'receipt.json', path / _TERMINAL),
                            reason=f'its receipt is not the expected match\'s ({"; ".join(findings)})')
    files = _evidence(path / 'receipt.json', path / _TERMINAL, path / 'admission.json',
                      path / v2_gate_refusal.EXIT_RECORD)
    if wrong:
        return _match_state('contradicted', count, admitted, attempt=number, evidence=files,
                            reason=f'its release evidence is not the expected match\'s ({", ".join(wrong)})')
    if missing:
        return _match_state('complete_unreleased', count, admitted, attempt=number, evidence=files,
                            reason=f'complete, but its {" and ".join(missing)} record is missing')
    return _match_state('released', count, admitted, attempt=number, receipt=receipt, evidence=files)


def inspect_declared(dispatch, config_ref, match_dir, *, expectations, plan_bytes, plan_sha256, panel_id, bank_sha256,
                     source_sha, batch_size, opponent=None, bindings=None):
    """What one declared roster match folder establishes, READ ONLY, as a MatchState.

    The inputs are evaluate_declared's (the caller's complete registration values; nothing is inferred from a stored
    receipt), and so are the admission (the same _admit: plan verification, roster entry, cap, scorer, bank slice,
    both committed live snapshots; its refusals propagate), the match identity, the chain reading and the release
    evidence. A released match's receipt is exactly what scored_attempt returns for it.

    Statuses: untouched (the registered output folder is readable and holds no attempt); in_progress (a writer holds
    the match lock: positive evidence of live work, reported before any record is interpreted); interrupted_unclassified (the last attempt is open with no
    committed decision and no live writer); interrupted_eligible (its committed decision is an eligible interruption,
    classify_interruption's evidence); failed; complete_unreleased (complete, but its admission record or the
    supervisor's successful exit is not yet written); released (after a final recheck that both milestones are still
    live and committed, as on the cached evaluation path: a VOID or a changed snapshot refuses); quarantined (a valid
    quarantine record of this match's attempts); contradicted (a DEMONSTRATED contradiction the writing paths would
    quarantine or refuse: the status reports it and writes nothing).

    Raises EvidenceUnavailable when the match cannot be looked up, the output root or a record cannot be read, a chain
    or quarantine record is missing or malformed (nothing is demonstrated by a lost or damaged record), or the folder
    changes while it is read (three tries). The admission's process guard (no law prior override) applies here too.

    Creates no folder, lock, refusal, readmission or quarantine record. The observation is consistent: when a match
    lock file exists, a shared lock is held while the folder is read (a writer holding it marks the match in_progress),
    and the folder's fingerprint is compared before and after each reading. The writing paths (evaluation, smokes, the
    supervisor's records, the interruption classifier) hold the match lock while they write; a match folder with no
    lock file has never had a writer under it."""
    expected = _expected(expectations)
    try:
        entry = _declared_entry(dispatch, config_ref, match_dir, expected=expected, plan_bytes=plan_bytes,
                                plan_sha256=plan_sha256, panel_id=panel_id, bank_sha256=bank_sha256,
                                source_sha=source_sha, batch_size=batch_size, opponent=opponent, bindings=bindings)
        _admission_guards(expected)
        match = entry.admit()
    except OSError as error:
        raise EvidenceUnavailable(f'inspection: the match inputs cannot be read ({error})') from error
    match_dir, expected_match = entry.match_dir, entry.expected_match(match)
    root = match_dir.parent
    if not root.is_dir() or not os.access(root, os.R_OK | os.X_OK):
        raise EvidenceUnavailable(f'inspection: the registered output folder {root} is not a readable folder')
    for _ in range(3):
        try:
            mode = os.lstat(match_dir).st_mode
        except FileNotFoundError:
            return _match_state('untouched', 0, match.sha256)   # absent, established by a successful lookup
        except OSError as error:
            raise EvidenceUnavailable(f'inspection: match {match_dir.name} cannot be looked up ({error})') from error
        import stat
        if not stat.S_ISDIR(mode):
            raise EvidenceUnavailable(f'inspection: match {match_dir.name} is not a folder')
        live, fd = _writer_lock(match_dir)
        try:
            before = _fingerprint(match_dir)
            if not live and fd is None and any(entry_[0] == _MATCH_LOCK for entry_ in before):
                continue   # no lock file at the lookup, one now: a writer may have just taken it; look again
            state = _classify(match_dir, entry.identity, match.sha256, expected_match, live)
            if _fingerprint(match_dir) != before:
                continue
        except _UncertainEvidence as error:
            raise EvidenceUnavailable(f'inspection: match {match_dir.name} has a missing, unreadable or malformed '
                                      f'record ({error})') from error
        except ValueError as error:   # anything not positively demonstrated holds
            raise EvidenceUnavailable(f'inspection: match {match_dir.name} could not be established ({error})') \
                from error
        except OSError as error:
            raise EvidenceUnavailable(f'inspection: match {match_dir.name} cannot be read ({error})') from error
        else:
            if state.status == 'released':
                # the final live-side recheck before a release is reported, as on the cached evaluation path, with
                # the shared lock still held; its refusals (a VOID, a changed snapshot) propagate as refusals
                _final_recheck(entry.request, match)
            return state
        finally:
            if fd is not None:
                os.close(fd)
    raise EvidenceUnavailable(f'inspection: match {match_dir.name} changed while it was read; a writer is active')


def _play_declared(match, request, expected, identity, attempt, batch_size, progress, start):
    """Build the declared world and both sides, play the admitted schedule and return the receipt, after both sides
    are rechecked live and committed right before it is published."""
    import jax
    if len(jax.devices()) != 1 or jax.devices()[0].platform != 'gpu':
        raise ValueError('the panel runner requires one GPU')
    anchor, cells, first = match.anchor, match.cells, match.first
    world = _declared_prepare(match.config, expected, match.declaration)
    cache = _TableCache(_compile_declared_tables)
    candidate = _declared_actor(request, world, cache, role='candidate')
    rival = _max_damage_side(world) if anchor is None else _declared_actor(anchor, world, cache, role='anchor')
    execute = _declared_batch(world, candidate, rival, max_requests=match.cap)
    arrays, gender_policy = _declared_decode(match.bank, metadata=world.metadata, show=world.show)
    outcomes = _play(cells, arrays, gender_policy, execute, candidate.params, rival.params, batch_size,
                     progress=progress)
    games = [dict(cluster=first + c.offset, seat=c.seat, status='CAPPED' if t.capped else 'COMPLETE',
                  winner=t.winner, seed=t.seed, requests=t.requests) for c, t in zip(cells, outcomes)]
    result = _score(games, cells, first, match.cap, match.block)
    if _recheck_sides(request, anchor) != match.sides or candidate.snapshot != match.sides[0] or (
            anchor is not None and rival.snapshot != match.sides[1]['snapshot']):
        raise DeclaredEvaluationError('declared evaluation: a milestone changed during the match')
    elapsed = time.perf_counter() - start
    return dict(schema=_DECLARED_RECEIPT_SCHEMA, identity=identity,
                attempt=(lambda a: dict(number=a.number, owner=a.owner))(_attempt_slots(attempt)), declared_games=request.declared_games,
                candidate=match.sides[0], opponent=match.sides[1], world=_expected_world(expected), max_requests=match.cap,
                clusters=[first, first + len(match.bank)], scorer=match.block, games=games, result=result,
                wall_seconds=elapsed)   # wall time of this one invocation; the resource envelope is the driver's


# ---- smoke mode: an unscored functional qualification, structurally separate from counted matches
#
# A smoke registration (one file per part, its bytes and registered digest from the caller, its schema string a
# caller-supplied expectation) names its candidate (a declared trained development fixture, or a milestone archive), its
# opponent (max damage, or a distinct earlier checkpoint archive), its own bank and cluster range, its batches (one
# full, one partial) and its own output root. Its receipts carry their own schema and are never read as counted
# receipts.


def _smoke_side(side, *, context):
    names = ('kind', 'run_directory', 'archive_path', 'archive_sha256', 'checkpoint_sha256', 'model_sha256',
             'declared_games')
    if type(side) is not dict or set(side) - {'declaration_sha256'} != set(names):
        raise DeclaredEvaluationError(f'{context}: the side carries exactly its fields')
    values = {name: side[name] for name in names}
    games = values['declared_games']
    if values['kind'] == 'max_damage':
        if any(values[name] is not None for name in names[1:]):
            raise DeclaredEvaluationError(f'{context}: max damage names no archive')
        return values
    committed = values['kind'] in ('milestone', 'checkpoint', 'development_fixture')
    if (not committed
            or type(values['run_directory']) is not str or not values['run_directory'].startswith('/')
            or type(values['archive_path']) is not str or not values['archive_path'].startswith('/')
            or not all(_hex(values[name]) for name in ('archive_sha256', 'checkpoint_sha256', 'model_sha256'))
            or not (type(games) is int and games > 0)):
        raise DeclaredEvaluationError(f'{context}: an archive side names an absolute run directory and archive path, '
                                      f'its three digests and its positive declared game count')
    return values


def _smoke_registration(blob, *, registration_sha256, schema, plan_sha256):
    """The checked smoke registration: its bytes are the registered ones, its schema is the caller's, it names the
    registered plan, and it is internally exactly one of the two parts."""
    context = 'smoke registration'
    if (type(blob) is not bytes or not _hex(registration_sha256)
            or hashlib.sha256(blob).hexdigest() != registration_sha256):
        raise DeclaredEvaluationError(f'{context}: the bytes are not the registered registration')
    document = _strict_json(blob, context=context)
    names = ('schema', 'part', 'plan_sha256', 'ruleset', 'ruleset_sha256', 'candidate', 'opponent',
             'anchor_refusal_cases', 'bank', 'batches', 'max_requests', 'output_root', 'gpu', 'unscored')
    if type(document) is not dict or set(document) != set(names):
        raise DeclaredEvaluationError(f'{context}: the registration carries exactly its fields')
    r = {name: document[name] for name in names}
    if type(schema) is not str or type(r['schema']) is not str or r['schema'] != schema:
        raise DeclaredEvaluationError(f'{context}: not the expected smoke schema')
    if type(r['plan_sha256']) is not str or r['plan_sha256'] != plan_sha256 or r['unscored'] is not True:
        raise DeclaredEvaluationError(f'{context}: it names another plan or is not unscored')
    candidate = _smoke_side(r['candidate'], context=f'{context} candidate')
    opponent = _smoke_side(r['opponent'], context=f'{context} opponent')
    declaration = r['candidate'].get('declaration_sha256')
    bank = r['bank']
    bank_names = ('bank_sha256', 'attestation_sha256', 'cluster_start', 'cluster_stop', 'constructor_address_start',
                  'constructor_address_stop')
    if type(bank) is not dict or set(bank) != set(bank_names) or not all(
            _hex(bank[name]) for name in bank_names[:2]) or not all(
            type(bank[name]) is int and bank[name] >= 0 for name in bank_names[2:]):
        raise DeclaredEvaluationError(f'{context}: the bank block carries exactly its typed fields')
    clusters = bank['cluster_stop'] - bank['cluster_start']
    batches, cap = r['batches'], r['max_requests']
    if (type(batches) is not list or len(batches) != 2 or not all(type(b) is int and b > 0 for b in batches)
            or not batches[1] < batches[0] or sum(batches) != 2 * clusters or type(cap) is not int or cap <= 0):
        raise DeclaredEvaluationError(f'{context}: the batches are one full and one partial batch of the slice, and the '
                                      f'cap a positive int')
    part, cases = r['part'], r['anchor_refusal_cases']
    if part == 'A':
        shape = (candidate['kind'] == 'development_fixture'
                 and type(candidate['declared_games']) is int and candidate['declared_games'] > 0
                 and opponent['kind'] == 'max_damage' and cases == [])
    elif part == 'B':
        shape = (candidate['kind'] == 'milestone' and opponent['kind'] == 'checkpoint'
                 and type(candidate['declared_games']) is int and type(opponent['declared_games']) is int
                 and opponent['declared_games'] < candidate['declared_games']
                 and opponent['archive_sha256'] != candidate['archive_sha256']
                 and opponent['run_directory'] == candidate['run_directory']
                 and cases == ['wrong', 'same_age', 'later', 'incompatible_world'])
    else:
        shape = False
    if not shape or not _hex(declaration) or type(r['output_root']) is not str or not r['output_root'].startswith('/'):
        raise DeclaredEvaluationError(f'{context}: not a well-formed part A or part B')
    return dict(r, candidate=candidate, opponent=opponent, declaration_sha256=declaration, bank=dict(bank))


def _smoke_milestone(values, declaration_sha256):
    """Part B's admission of one side, joined to the trainer's own records: the run's owned milestone dispatch for the
    registered milestone (read_owned_milestone) names the registered run declaration and the registered checkpoint,
    archive and model, and its snapshot is exactly one COMMITTED snapshot of the run (_committed_snapshot). Returns
    the milestone request (its committed iteration, archive path and snapshot). Part A's initializer fixture has no
    committed snapshot: declared_games is null, and its admission is its digests and the registered declaration only."""
    from pokezero import v5_deferred_evaluation as deferred
    path = deferred._milestone_path(Path(values['run_directory']), values['declared_games'])
    request = deferred.read_owned_milestone(SimpleNamespace(
        path=path, document=lambda: _strict_json(path.read_bytes(), context='smoke milestone dispatch')))
    snapshot = request.snapshot
    _require_equal([
        ('smoke milestone', 'declared_games', request.declared_games, values['declared_games']),
        ('smoke milestone', 'run declaration', request.declaration_sha256, declaration_sha256),
        ('smoke milestone', 'checkpoint_sha256', snapshot.checkpoint_sha256, values['checkpoint_sha256']),
        ('smoke milestone', 'archive_sha256', snapshot.archive_sha256, values['archive_sha256']),
        ('smoke milestone', 'model_sha256', snapshot.model_sha256, values['model_sha256'])])
    if Path(request.archive_path).resolve() != Path(values['archive_path']).resolve():
        raise DeclaredEvaluationError('smoke: the registered archive is not the milestone\'s archive')
    _committed_snapshot(request)
    return request


def _smoke_development_fixture(values, declaration_sha256, *, declaration, plan):
    """Part A's provenance admission of a trained development fixture: joined to its own development run's published
    declaration (distinct from the counted plan's run_id) and to its committed iteration-0 trained snapshot via the
    actual declaration and state readers (never iteration -1, never an invented milestone dispatch)."""
    from pokezero import v2_fused_state, v5_deferred_evaluation as deferred, v5_run
    from pokezero.v5_run import Snapshot
    run_root = Path(values['run_directory']).resolve()
    if not run_root.is_dir():
        raise DeclaredEvaluationError('smoke: development_fixture run directory does not exist')
    try:
        origin_decl = deferred.read_evaluation_declaration(run_root, declaration_sha256)
    except Exception as error:
        raise DeclaredEvaluationError(f'smoke: development_fixture origin declaration refused ({error})') from None
    if origin_decl != declaration:
        raise DeclaredEvaluationError('smoke: supplied declaration does not match development run origin declaration')
    plan_run_id = plan.get('run', {}).get('run_id') if type(plan) is dict and type(plan.get('run')) is dict else None
    dev_run_id = origin_decl.get('run_id') if type(origin_decl) is dict else None
    if not (type(plan_run_id) is str and plan_run_id and type(dev_run_id) is str and dev_run_id):
        raise DeclaredEvaluationError('smoke: plan and development declaration must name non-empty run_id strings')
    if dev_run_id == plan_run_id:
        raise DeclaredEvaluationError('smoke: development_fixture run_id must differ from counted plan run_id')
    try:
        counts = list(v5_run.manifest_iteration_game_counts(origin_decl))
    except Exception as error:
        raise DeclaredEvaluationError(f'smoke: development declaration iteration game counts invalid ({error})') from None
    if not counts or type(counts[0]) is not int or counts[0] <= 0:
        raise DeclaredEvaluationError('smoke: development declaration lacks positive iteration-0 game count')
    iter0_games = counts[0]
    if values['declared_games'] != iter0_games:
        raise DeclaredEvaluationError(f'smoke: development_fixture declared_games ({values["declared_games"]}) != '
                                      f'iteration-0 cumulative games ({iter0_games})')
    try:
        state = v2_fused_state.read_state(run_root, include_full_reports=False)
    except Exception as error:
        raise DeclaredEvaluationError(f'smoke: development_fixture committed state unreadable ({error})') from None
    if type(state) is not dict or state.get('declaration_sha256') != declaration_sha256:
        raise DeclaredEvaluationError('smoke: development_fixture committed state lacks matching declaration_sha256')
    payloads = state.get('snapshots')
    expected_keys = {'iteration', 'checkpoint', 'checkpoint_sha256', 'archive', 'archive_sha256', 'model_sha256'}
    if type(payloads) is not list or not all(type(p) is dict and set(p) == expected_keys for p in payloads):
        raise DeclaredEvaluationError('smoke: development_fixture committed state carries no exact snapshot list')
    iter0 = [p for p in payloads if type(p.get('iteration')) is int and p['iteration'] == 0]
    if len(iter0) != 1:
        raise DeclaredEvaluationError(f'smoke: development_fixture requires exactly one committed iteration-0 '
                                      f'snapshot, found {len(iter0)}')
    snap = Snapshot(**iter0[0])
    _require_equal([
        ('smoke development_fixture', 'checkpoint_sha256', snap.checkpoint_sha256, values['checkpoint_sha256']),
        ('smoke development_fixture', 'archive_sha256', snap.archive_sha256, values['archive_sha256']),
        ('smoke development_fixture', 'model_sha256', snap.model_sha256, values['model_sha256']),
    ])
    expected_arch = (run_root / snap.archive).resolve()
    try:
        expected_arch.relative_to(run_root)
    except ValueError:
        raise DeclaredEvaluationError('smoke: development_fixture snapshot archive escapes run directory') from None
    if Path(values['archive_path']).resolve() != expected_arch:
        raise DeclaredEvaluationError('smoke: development_fixture archive_path does not match committed iteration-0 archive')
    if not expected_arch.is_file() or hashlib.sha256(expected_arch.read_bytes()).hexdigest() != snap.archive_sha256:
        raise DeclaredEvaluationError('smoke: development_fixture archive file missing or digest mismatch')
    request = SimpleNamespace(
        run_directory=run_root,
        declared_games=values['declared_games'],
        declaration_sha256=declaration_sha256,
        snapshot=snap,
        archive_path=str(expected_arch),
    )
    _committed_snapshot(request)
    return request


def _smoke_sides(reg, expected, *, declaration=None, plan=None):
    """(candidate side, opponent side or None, anchor refusals) of a smoke, admitted before any cache lookup or batch.
    Part A: trained development_fixture admitted via its own development run's published declaration and committed
    iteration-0 snapshot (_smoke_development_fixture). Part B: both sides are milestones of the same run
    (_smoke_milestone), the opponent strictly earlier in both its milestone and its committed iteration, and the
    registered anchor cases are refused by the anchor rule on the real sides' values before anything is batched."""
    if reg['part'] == 'A':
        return _smoke_development_fixture(reg['candidate'], reg['declaration_sha256'], declaration=declaration, plan=plan), None, {}
    candidate = _smoke_milestone(reg['candidate'], reg['declaration_sha256'])
    opponent = _smoke_milestone(reg['opponent'], reg['declaration_sha256'])
    if not (opponent.run_directory == candidate.run_directory
            and opponent.declared_games < candidate.declared_games
            and opponent.snapshot.iteration < candidate.snapshot.iteration):
        raise DeclaredEvaluationError('smoke: the opponent is not an earlier committed milestone of the same run')
    pair = (expected['set_source'], expected['mechanics_revision'])
    refusals = _smoke_anchor_cases(candidate.declared_games, candidate.declaration_sha256, opponent.declared_games,
                                   opponent.declaration_sha256, pair, expected)
    return candidate, opponent, refusals


def _anchor_rule(candidate_games, candidate_declaration, opponent_games, opponent_declaration, opponent_pair,
                 expected):
    """The rule every checkpoint opponent meets before anything is batched: the same run declaration, an earlier
    milestone, and the candidate's world (set source and mechanics revision)."""
    if (type(opponent_declaration) is not str or opponent_declaration != candidate_declaration
            or type(opponent_games) is not int or type(candidate_games) is not int
            or not opponent_games < candidate_games):
        raise DeclaredEvaluationError('declared evaluation: an anchor is an earlier milestone of the same run')
    if opponent_pair != (expected['set_source'], expected['mechanics_revision']):
        raise DeclaredEvaluationError('declared evaluation: the anchor is not built on the match world')


def _smoke_anchor_cases(candidate_games, candidate_declaration, opponent_games, opponent_declaration, pair, expected):
    """Part B's refusal cases on the real sides' values, run before batching: each must refuse; the real opponent must
    then pass the same rule."""
    other = 'f' * 64 if candidate_declaration != 'f' * 64 else 'e' * 64
    cases = dict(wrong=(opponent_games, other, pair),
                 same_age=(candidate_games, candidate_declaration, pair),
                 later=(candidate_games + 1, candidate_declaration, pair),
                 incompatible_world=(opponent_games, candidate_declaration, (pair[0], 'f' * 40)))
    refused = {}
    for name, (games, decl, world) in cases.items():
        try:
            _anchor_rule(candidate_games, candidate_declaration, games, decl, world, expected)
        except DeclaredEvaluationError as error:
            refused[name] = str(error)
            continue
        raise DeclaredEvaluationError(f'smoke: the {name} anchor case was not refused')
    _anchor_rule(candidate_games, candidate_declaration, opponent_games, opponent_declaration, pair, expected)
    return refused


def _smoke_receipt(match_dir, identity, *, cells, first_cluster, cap, expected):
    """A smoke match's receipt re-admitted against the expected smoke: chain and decision, every terminal against its
    cell, and every identity field exactly the one the registration and the checked expectations give (candidate,
    opponent, world, batches, the registered anchor cases). None while no attempt is complete. Never a counted
    receipt."""
    match_dir = Path(match_dir)
    if not match_dir.is_dir():
        return None
    chain = _chain(match_dir, identity)
    if not chain or chain[-1][3] in (None, 'interrupted'):
        return None
    number, path, start, decision = chain[-1]
    if decision == 'failed':
        raise DeclaredEvaluationError(f'smoke {match_dir.name}: attempt {number} failed')
    receipt = _read(path / 'receipt.json')
    names = ('schema', 'identity', 'attempt', 'games', 'caps', 'clusters', 'max_requests', 'batches', 'anchor_refusals',
             'world', 'candidate', 'opponent', 'unscored', 'wall_seconds')
    if type(receipt) is not dict or set(receipt) != set(names):
        raise DeclaredEvaluationError(f'{path.name}: is not a receipt of this smoke')
    fixed = dict(schema=_SMOKE_RECEIPT_SCHEMA, identity=identity, attempt=dict(number=number, owner=start['owner']),
                 unscored=True, max_requests=cap, clusters=[first_cluster, first_cluster + len(cells) // 2],
                 batches=expected['batches'], world=expected['world'], candidate=expected['candidate'],
                 opponent=expected['opponent'])
    wrong = [key for key, value in fixed.items() if not _same(receipt[key], _plain(value))]
    refusals = receipt['anchor_refusals']
    if (type(refusals) is not dict or sorted(refusals) != sorted(expected['anchor_cases'])
            or not all(type(v) is str and v for v in refusals.values())):
        wrong.append('anchor_refusals')
    if wrong:
        raise DeclaredEvaluationError(f'{path.name}: is not a receipt of this smoke ({", ".join(wrong)})')
    played = _checked_games(receipt['games'], cells, first_cluster, cap)
    if not _same(receipt['caps'], sum(game.status == 'CAPPED' for game in played)):
        raise DeclaredEvaluationError(f'{path.name}: its cap count is not its terminals\'')
    return receipt


_SMOKE_RECEIPT_SCHEMA = 'pokezero.v2.engine_eval.smoke_receipt.v1'


def evaluate_smoke(registration_bytes, config_ref, *, registration_sha256, schema, expectations, plan_bytes,
                   plan_sha256, declaration_bytes, source_sha, owner, pod_uid, progress=None):
    """One smoke part, unscored: the registration's candidate against its opponent on its own bank slice, in its
    registered batches (one full, one partial through the production padding and masking path; padding never reaches
    a terminal), under its own output root and receipt schema. Part B runs its anchor refusal cases before batching.
    The match world, sides and tables are built exactly as for a counted match."""
    from pokezero import set_source as declared_source
    start = time.perf_counter()
    expected = _expected(expectations)
    _refuse_law_prior_override(declared_source.lineage(expected['set_source']).source_hash)
    if type(source_sha) is not str or not re.fullmatch(r'[0-9a-f]{40}', source_sha):
        raise DeclaredEvaluationError('smoke: the engine source is a 40-hex commit str')
    if type(plan_bytes) is not bytes or not _hex(plan_sha256) or hashlib.sha256(plan_bytes).hexdigest() != plan_sha256:
        raise DeclaredEvaluationError('smoke: the plan bytes are not the registered plan')
    reg = _smoke_registration(registration_bytes, registration_sha256=registration_sha256, schema=schema,
                              plan_sha256=plan_sha256)
    _require_equal([('smoke registration', 'rule set', reg['ruleset'], expected['ruleset']),
                    ('smoke registration', 'rule set digest', reg['ruleset_sha256'], expected['ruleset_sha256'])])
    if (type(declaration_bytes) is not bytes
            or hashlib.sha256(declaration_bytes).hexdigest() != reg['declaration_sha256']):
        raise DeclaredEvaluationError('smoke: the declaration bytes are not the registered declaration')
    declaration = _strict_json(declaration_bytes, context='smoke declaration')
    if _declarations(declaration, context='smoke declaration') == (None, None):
        raise DeclaredEvaluationError('smoke: an undeclared run is never a smoke of the declared evaluator')
    match_dir = Path(reg['output_root']).resolve() / f'smoke-{reg["part"]}'
    identity = dict(kind='smoke', registration_sha256=registration_sha256, plan_sha256=plan_sha256,
                    config_sha256=config_ref.sha256, engine_source_sha=source_sha, precision='float32',
                    expectations=dict(expected))
    plan = _strict_json(plan_bytes, context='smoke plan')
    bank_block = dict(plan['bank_e'], **reg['bank']) if type(plan) is dict and type(plan.get('bank_e')) is dict else None
    config = config_ref.document()
    if type(config) is not dict or set(config) != set(_DECLARED_CONFIG_KEYS) or config['schema'] != _DECLARED_CONFIG_SCHEMA:
        raise DeclaredEvaluationError(f'smoke: the config carries exactly {list(_DECLARED_CONFIG_KEYS)}')
    rows, first, _ = _bank_slice(Path(_artifact(config['bank']).path).read_bytes(),
                                 bank_sha256=reg['bank']['bank_sha256'], plan_bank=bank_block,
                                 set_source=expected['set_source'], ruleset_tree=expected['compiled_tree_sha256'],
                                 panel_start=reg['bank']['cluster_start'], panel_stop=reg['bank']['cluster_stop'])
    cells, cap, batch = _declared_schedule(rows), reg['max_requests'], reg['batches'][0]
    candidate_side, opponent_side, refusals = _smoke_sides(reg, expected, declaration=declaration, plan=plan)   # admitted before any cache lookup
    # the registered plan's world and model commitments, the declared model and both sides' model digests
    _model_commitments(plan, declaration, candidate_side, opponent_side, expected)
    expected_receipt = dict(
        batches=list(reg['batches']), world=_expected_world(expected), anchor_cases=list(reg['anchor_refusal_cases']),
        candidate=asdict(candidate_side.snapshot), opponent=None if opponent_side is None else asdict(opponent_side.snapshot))
    with _MatchLock(match_dir):   # held for the life of the smoke attempt
        if (got := _smoke_receipt(match_dir, identity, cells=cells, first_cluster=first, cap=cap,
                                  expected=expected_receipt)) is not None:
            return got
        attempt = open_attempt(match_dir, identity, owner=owner, pod_uid=pod_uid)
        try:
            import jax
            if len(jax.devices()) != 1 or jax.devices()[0].platform != 'gpu':
                raise ValueError('the smoke requires one GPU')
            world = _declared_prepare(config, expected, declaration)
            cache = _TableCache(_compile_declared_tables)
            candidate = _declared_actor(candidate_side, world, cache, role='candidate')
            rival = (_max_damage_side(world) if opponent_side is None
                     else _declared_actor(opponent_side, world, cache, role='anchor'))
            execute = _declared_batch(world, candidate, rival, max_requests=cap)
            arrays, gender_policy = _declared_decode(rows, metadata=world.metadata, show=world.show)
            outcomes = _play(cells, arrays, gender_policy, execute, candidate.params, rival.params, batch,
                             progress=progress)
            games = [dict(cluster=first + c.offset, seat=c.seat, status='CAPPED' if t.capped else 'COMPLETE',
                          winner=t.winner, seed=t.seed, requests=t.requests) for c, t in zip(cells, outcomes)]
            played = _checked_games(games, cells, first, cap)
            receipt = dict(schema=_SMOKE_RECEIPT_SCHEMA, identity=identity,
                           attempt=(lambda a: dict(number=a.number, owner=a.owner))(_attempt_slots(attempt)), games=games,
                           caps=sum(game.status == 'CAPPED' for game in played), clusters=[first, first + len(rows)],
                           max_requests=cap, batches=list(reg['batches']), anchor_refusals=refusals,
                           world=_expected_world(expected), candidate=candidate.snapshot, opponent=rival.snapshot,
                           unscored=True, wall_seconds=time.perf_counter() - start)
        except Exception as error:
            fail_attempt(attempt, error)
            raise
        finish_attempt(attempt, receipt)
        return _smoke_receipt(match_dir, identity, cells=cells, first_cluster=first, cap=cap, expected=expected_receipt)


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
