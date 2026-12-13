"""The table gate's world: what tests/test_table_gate.py, tests/test_table_gate_full.py and the command line below build
their bundles and games from. A small team bank from the pinned generator (fixed seeds), eight constructed games, bundle A
from the unchanged production preparation (v5_device_backend.prepare: the champion contract's masks with self_moves and
set-posterior law 3), the v5 calculator tables from v5_calc_model.build over the frozen K1 payload, and a small randomly
initialised v5 actor with the calculator layer declared. Needs the pinned Showdown checkout (POKEZERO_SHOWDOWN_ROOT) and
node on PATH.

Command line (the per-change check: run ``encode`` in the base tree and in the changed tree, then ``compare``):

    python -m gpu_engine.table_gate_world encode OUT.npz [--fixture tests/fixtures/table_gate/states.npz]
    python -m gpu_engine.table_gate_world compare BASE.npz HEAD.npz [--json REPORT.json]
    python -m gpu_engine.table_gate_world triggers BASE_REF HEAD_REF [--tables REPORT.json] [--repo REPO] [--advise]
    python -m gpu_engine.table_gate_world coverage [--fixture ...]
    python -m gpu_engine.table_gate_world tables BASE_TREE HEAD_TREE [--json REPORT.json]   (leg 1; gpu_engine/table_gate_tables.py)
    python -m gpu_engine.table_gate_world manifest OUT.json --version N --mapping TEXT   (a layout change's new manifest)
    python -m gpu_engine.table_gate_world record RECORDING.npz            (full gate; engine step, accelerator)
    python -m gpu_engine.table_gate_world replay RECORDING.npz OUT.npz    (full gate; engine step, accelerator)

``encode`` encodes the stored fixture's decision states with this tree's tables (encoder, calculator and actor);
``compare`` admits two encodings only under the 'complete' profile (table_gate.PROFILES: the whole observation schema,
the calculator feature set and the three actor outputs, the same states and actor parameters), then reports states,
bytes and differing bytes per channel; it exits 0 when identical, 1 on any difference and 2 when it refuses.
``triggers`` applies the two rules of table_gate_rule (``triggers``): the PATH rule to the paths that differ between
the two revisions' trees (``git diff --no-renames``), and, given leg 1's report on those two trees (``tables --json``),
the VALUE rule to the leaves it found differing. It exits 1 when the full gate is required, 0 when neither rule fires,
and 2 when it refuses: no report and the PATH rule does not fire, a report that is not structurally valid, a report on
other trees than the revisions', or a stale exemption. ``--advise`` prints, for each path the PATH rule flags, its
importer chain in the advisory static closure; it decides nothing. ``manifest`` writes this tree's leaf manifest. ``coverage`` states what
the fixture's states contain. ``record`` plays the games once (in the base tree) and ``replay`` encodes that common
recording in each tree: the full gate in base-versus-head form, which is PROVISIONAL until its first clean run and not
an admission criterion.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


GAMES = 8
MANIFEST_CONTRACT = ('the pinned format\'s tables as the tables profile builds them: the champion contract\'s masks with '
                     'self_moves and set-posterior law 3 over the pinned generator\'s team bank, the v5 calculator tables '
                     'over the frozen K1 payload, and the v4 encoder binding')
TEAM_SEED = 2_143_539_976      # the generated bank's first seed (a diagnostic range: unscored, never trained on)
CANDIDATE_TEAMS = 24           # teams generated; the first 2 * GAMES with fully resolved genders are used
CONSTRUCTOR_SEED = 17
GENDER_SEED, GENDER_DOMAIN, GENDER_ROOT = 23, 29, 31
POLICY_SEED = 37
PARAM_SEED = 41
WIDTH = 32
ORACLE_STEPS = 12


def low_optimization():
    """On CPU, the XLA options CI's low-optimization cases compile the public engine step with; None on an accelerator.
    The gate and its oracle compile the engine programs with the same ones."""
    import jax
    if jax.default_backend() != 'cpu':
        return None
    from gpu_engine.effect_probe import LOW_OPTIMIZATION
    return dict(LOW_OPTIMIZATION)


def _progress(text):
    import resource
    import time
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    print(f'TABLE_GATE_PROGRESS {time.strftime("%H:%M:%S")} peak_rss_mib={peak} {text}', file=sys.stderr, flush=True)


def _emit(name, report):
    summary = report.summary()
    print('TABLE_GATE ' + json.dumps(dict(case=name, states=summary['states'], bytes_compared=summary['bytes_compared'],
                                          differing_bytes=summary['differing_bytes'], channels=summary['channels'],
                                          census=summary['census'], first=summary['differences'][:3]),
                                     sort_keys=True, default=str), file=sys.stderr, flush=True)


class World:
    """Class-level fixture; a test class mixes it in and calls build() in setUpClass."""

    # ------------------------------------------------------------------------------------------- fixtures (lazy)

    @classmethod
    def build(cls):
        import jax.numpy as j
        from pokezero.category_vocab import CategoryVocabulary  # noqa: F401
        from pokezero.dex import load_showdown_dex_cached
        from pokezero.live_protocol_actor import ActorContract
        from pokezero.randbat import load_gen3_randbat_source_cached
        from pokezero.randbat_vocab import gen3_category_vocabulary
        from gpu_engine import gender, public_belief, source_provenance, team_pool, transition, v4_encoder
        from gpu_engine import v5_device_backend, table_gate
        cls.j, cls.gate = j, table_gate
        from pokezero.local_showdown import default_showdown_root
        cls.root = root = str(default_showdown_root())
        cls.temporary = tempfile.TemporaryDirectory()
        _progress('setup: start')
        folder = Path(cls.temporary.name)
        from pokezero.generator_weights import SHOWDOWN_PIN
        team_pool.generate(folder / 'teams.npz', teams=CANDIDATE_TEAMS, seed_start=TEAM_SEED, node='node',
                           showdown_root=root, source_commit_label=SHOWDOWN_PIN)
        _progress('setup: team bank generated')
        cls.pool = pool = source_provenance.load_constructor_pool(folder / 'teams.npz')
        cls.metadata = metadata = pool.metadata()
        cls.source = source = load_gen3_randbat_source_cached(root)
        cls.dex = dex = load_showdown_dex_cached(root)
        cls.vocabulary = vocabulary = gen3_category_vocabulary(root, include_feature_pack_v4=True)
        contract = replace(ActorContract.champion(), self_moves=True, set_posterior_law=3)
        cls.contract = contract
        cls.catalog = catalog = cls.compile_catalog()
        _progress('setup: catalog compiled')
        # Bundle A: the unchanged production preparation of the device runtime.
        cls.prepared = prepared = v5_device_backend.prepare(catalog, source, pool, source_commit='0' * 40)
        cls.engine_tables = prepared.engine_tables
        _progress('setup: production tables prepared')
        # The constructed games: the first 2 * GAMES generated teams whose species all have a resolved gender law.
        species_names = metadata['vocabulary']['species']
        script = ("const {buildPolicy}=require(process.argv[1]);"
                  "const {Dex}=require(require('path').join(process.argv[2],'dist/sim/dex.js'));"
                  "process.stdout.write(JSON.stringify(buildPolicy(Dex.mod('gen3'),JSON.parse(process.argv[3]))));")
        policy = json.loads(subprocess.check_output(['node', '-e', script, str(Path(gender.__file__).with_name('gender_policy.cjs')),
                                                     root, json.dumps(species_names)], text=True))
        codes = np.asarray(policy['codes'])
        resolved = [t for t in range(CANDIDATE_TEAMS) if (codes[np.asarray(pool.arrays['species'][t], np.int64)] >= 0).all()]
        if len(resolved) < 2 * GAMES:
            raise AssertionError('too few generated teams with a resolved gender law')
        cls.indices = np.asarray(resolved[:2 * GAMES], np.int32).reshape(GAMES, 2)
        raw = transition.state_from_pool(pool.arrays, cls.indices, seed=CONSTRUCTOR_SEED)
        cls.initial = gender.initialize_genders(raw, policy, species_names, seed=GENDER_SEED, domain=GENDER_DOMAIN,
                                                root_ids=np.arange(GAMES, dtype=np.uint32) + GENDER_ROOT)
        cls.bundle_a = table_gate.Bundle(prepared.observation_tables)

    @classmethod
    def cleanup(cls):
        cls.temporary.cleanup()

    @classmethod
    def k1(cls):
        if 'k1' not in cls._cache:
            from pokezero import set_posterior_tables as T
            from pokezero.generator_weights import load_generator_weights
            table = load_generator_weights(cls.source)
            prior = T.k1_prior(cls.source, table=table)
            payload = T.build(cls.source, cls.dex, prior, table=table)
            _progress('K1 payload built')
            if payload['sha256'] != T.K1_TABLES_SHA256:
                raise AssertionError('the K1 payload does not reproduce its frozen hash')
            cls._cache['k1'] = payload
        return cls._cache['k1']

    @classmethod
    def config(cls):
        if 'config' not in cls._cache:
            from pokezero.live_protocol_actor import _vocab_sha
            from pokezero.v5_contract import LabelVocabulary
            from pokezero.v5_model import V5ModelConfig
            labels = LabelVocabulary('a' * 64, ('tackle',), (('snorlax', 1),))
            cls._cache['config'] = V5ModelConfig(cls.vocabulary.size, _vocab_sha(cls.vocabulary), labels, arm='B',
                                                 width=WIDTH, layers=1, attention_heads=4, expert_width=WIDTH,
                                                 value_hidden=(WIDTH, WIDTH))
        return cls._cache['config']

    @classmethod
    def calc_tables(cls):
        """A fresh build of the v5 calculator tables (v5_calc_model.build), each call independent."""
        from pokezero import v5_calc_model as cm
        from pokezero.generator_weights import SHOWDOWN_PIN
        path = Path(cls.temporary.name) / 'vocabulary.json'
        if not path.exists():
            path.write_text(json.dumps(dict(tokens=list(cls.vocabulary.tokens))))
        document = dict(category_vocabulary=dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
                        showdown=dict(root=cls.root, commit=SHOWDOWN_PIN))
        tables, _, _ = cm.build(document, cls.config(), cls.k1(), set_posterior_law=3)
        return tables

    @classmethod
    def measure_reads(cls, state, public, *, step, progress=None):
        """What the full-gate rule is checked against (table_gate_rule): the belief-table fields and repository files
        read by the engine step's initialisation (from ``cls.initial``), by the step itself when ``step`` (from
        ``state``/``public``; its trace takes minutes and several GB, so the nightly subset leaves it to
        tests/test_table_gate_full.py), and by the encoder (from ``state``/``public``). Traced, not compiled. Also the
        number of engine-state outputs that depend on the belief tables (0 expected)."""
        import jax
        import jax.numpy as j
        from gpu_engine import engine_device_observation as encoder, engine_device_trackers as trackers, transition
        from gpu_engine import table_gate_rule as rule
        table, observation = cls.engine_tables, cls.bundle_a.observation
        belief = observation.belief
        others = [f for f in observation._fields if f != 'belief']

        def init(entries, s):
            out = transition.initialize_with_public(s, table, belief_tables=entries[0])
            return out.state, out.trackers

        def advance(entries, s, p, a):
            out = transition.step_with_public(s, a, table, p, belief_tables=entries[0])
            return out.step.state, out.trackers

        def encode(entries, s, p):
            tables = observation._replace(belief=entries[0], **dict(zip(others, entries[1:])))
            b = s.hp.shape[0]
            masks = transition.action_mask(s, table)
            return [encoder.encode(s, trackers.readout(p, j.full(b, k, j.int32)), tables, observer_sides=j.full(b, k, j.int32),
                                   legal_action_mask=masks[:, k]) for k in range(2)]
        state, public = jax.tree.map(j.asarray, state), jax.tree.map(j.asarray, public)
        runs = dict(init=rule.trace_reads(init, [('belief', belief)], cls.initial, progress=progress))
        if step:
            actions = j.zeros((state.hp.shape[0], 2), j.int32)
            runs['step'] = rule.trace_reads(advance, [('belief', belief)], state, public, actions, progress=progress)
        runs['encoder'] = rule.trace_reads(encode, [('belief', belief)] + [(f, getattr(observation, f)) for f in others],
                                           state, public, progress=progress)
        fold, step_files = set(), set()
        for name in ('init', 'step'):
            if name in runs:
                f, files = rule.reads(runs[name], 'belief')
                fold |= f
                step_files |= files
        encoder_fields, encoder_files = rule.reads(runs['encoder'], 'belief')
        for name in others:
            encoder_files |= rule.reads(runs['encoder'], name)[1]
        n = len(jax.tree.leaves(cls.initial))
        tainted = {name: sum(1 for m in runs[name]['outputs'][:n] if m) for name in runs if name != 'encoder'}
        return dict(fold=fold, encoder=encoder_fields, step_files=step_files, encoder_files=encoder_files,
                    state_outputs_on_tables=tainted, outside=sorted(name for name, r in runs.items() if '<outside>' in r['files']),
                    seconds={name: r['seconds'] for name, r in runs.items()},
                    equations={name: r['equations'] for name, r in runs.items()})

    @staticmethod
    def measure_build():
        """What a fresh table and game build touches (table_gate_rule.watch_build), measured in a new interpreter so
        that what this process has already imported or cached does not hide anything: {build: files the table and game
        build runs, opens and starts; calculator: the same for the calculator build; opened: the data files and scripts
        either opens or runs; imported: the repository modules loaded once both are built}."""
        p = subprocess.run([sys.executable, '-B', '-m', 'gpu_engine.table_gate_world', 'build-files'], capture_output=True,
                           text=True, timeout=1800)
        if p.returncode != 0:
            raise RuntimeError('the build measurement failed:\n' + p.stderr[-3000:])
        found = json.loads(p.stdout.strip().splitlines()[-1])
        return {k: set(v) for k, v in found.items()}

    @classmethod
    def compile_catalog(cls):
        """A fresh compile of the encoder catalog (v4_encoder.compile_encoder over public_belief.compile_source) with the
        champion contract's masks, self_moves and set-posterior law 3."""
        from gpu_engine import public_belief, v4_encoder
        contract = cls.contract
        return v4_encoder.compile_encoder(public_belief.compile_source(cls.source), cls.dex, cls.vocabulary,
                                          checkpoint_sha256=contract.checkpoint_sha256, feature_masks=contract.encoder_masks())

    @classmethod
    def independent_bundle(cls):
        """Bundle B of the in-tree determinism control: a second catalog compile, the encoder and belief tables compiled
        from it (engine_device_observation.compile_tables) and the calculator tables built again (v5_calc_model.build).
        Its arrays are separate from bundle A's (tests/test_table_gate.py checks that they share none)."""
        from gpu_engine import engine_device_observation as encoder
        return cls.gate.Bundle(encoder.compile_tables(cls.metadata, catalog=cls.compile_catalog()), cls.calc_tables())

    @classmethod
    def params(cls):
        """A small randomly initialised v5 actor with the calculator layer declared (its weights; no tables)."""
        if 'params' not in cls._cache:
            from pokezero import v5_calc_model as cm
            from gpu_engine import v5_model
            config = cls.config()
            rng = np.random.default_rng(PARAM_SEED)
            params = {k: (rng.standard_normal(s) * 0.05).astype(np.float32) for k, s in v5_model.shapes(config).items()}
            edges = np.linspace(-1, 1, config.value_bins + 1, dtype=np.float32)
            params['value_centers'] = (edges[:-1] + edges[1:]) / 2
            params.update({k: (rng.standard_normal(s) * 0.2).astype(np.float32) for k, s in cm.parameter_shapes(WIDTH).items()})
            cls._cache['params'] = params
        return cls._cache['params']

    @classmethod
    def full_bundle_a(cls):
        if 'bundle_a_full' not in cls._cache:
            cls._cache['bundle_a_full'] = cls.bundle_a._replace(calc=cls.calc_tables())
        return cls._cache['bundle_a_full']

    def true_variant(self, row, side, physical):
        """The source variant (index on the species' source axis) of a constructed mon, from its literal set."""
        from gpu_engine.v5_collection_data import matching_hidden_set
        v = self.metadata['vocabulary']
        get = lambda name: np.asarray(getattr(self.initial, name))[row, side, physical]
        found = matching_hidden_set(v['species'][int(get('species'))], level=int(get('level')),
                                    moves=tuple(v['moves'][int(m)] for m in get('moves') if m),
                                    ability=v['abilities'][int(get('base_ability'))], item=v['items'][int(get('item'))],
                                    hidden_power_type=v['types'][int(get('hidden_power_type'))], source=self.catalog.source)
        if found is None:
            raise AssertionError('no source variant matches the constructed set')
        return int(found.variant_indices[0])


    @classmethod
    def identity(cls):
        """What a stored fixture of these games is bound to: the generated bank's metadata, the constructed games and the
        recording's seeds."""
        from gpu_engine import table_gate
        metadata = hashlib.sha256(json.dumps(cls.metadata, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        return dict(schema=table_gate.SCHEMA, metadata_sha256=metadata, initial_sha256=table_gate._digest(cls.initial),
                    team_seed=TEAM_SEED, games=GAMES, constructor_seed=CONSTRUCTOR_SEED, policy_seed=POLICY_SEED)

    @classmethod
    def mismatches(cls, header):
        """The fields of a stored fixture header that differ from these games: every identity field except the bank's
        metadata digest, which also covers the checkout's compiled-tree digest (a build detail); the constructed games'
        digest (initial_sha256) is what pins the teams, their sets and the engine's starting state. The header's
        ``provenance`` is not compared: apart from the observation-table digest, which tests/test_table_gate.py checks
        against bundle A, its values are recorded provenance, not enforced at run time."""
        mine = cls.identity()
        stored = {k: v for k, v in header.items() if k != 'provenance'}
        return sorted(k for k in set(mine) | set(stored) if k != 'metadata_sha256' and mine.get(k) != stored.get(k))

    @classmethod
    def provenance(cls):
        """The fixture header's account of what produced it (not compared on load; recorded provenance): source and
        Showdown commits, table digests, the seeds, the backend, and how to regenerate it. The random keys the engine
        draws from are in the stored state arrays, not here."""
        import os
        import jax
        from gpu_engine import table_gate
        from pokezero.set_posterior_tables import K1_PRIOR_SHA256, K1_TABLES_SHA256
        from pokezero.generator_weights import SHOWDOWN_PIN
        source = os.environ.get('V2_SOURCE_COMMIT') or subprocess.run(
            ['git', '-C', str(Path(__file__).resolve().parents[1]), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
        return dict(source_commit=source, showdown_commit=SHOWDOWN_PIN,
                    tables=dict(preparation='v5_device_backend.prepare', masks='champion contract, self_moves, set_posterior_law 3',
                                observation_tables_sha256=table_gate._digest(cls.bundle_a.observation),
                                k1_prior_sha256=K1_PRIOR_SHA256, k1_tables_sha256=K1_TABLES_SHA256),
                    seeds=dict(team_seed_start=TEAM_SEED, candidate_teams=CANDIDATE_TEAMS, games=GAMES,
                               constructor_seed=CONSTRUCTOR_SEED, gender=[GENDER_SEED, GENDER_DOMAIN, GENDER_ROOT],
                               policy_seed=POLICY_SEED,
                               use='diagnostic seed range for this identity-gate fixture: unscored, never trained on, '
                                   'never reused for a scored evaluation'),
                    recorded_on=dict(backend=jax.default_backend(), jax=jax.__version__),
                    regenerate='POKEZERO_TABLE_GATE_FIXTURE_OUT=<path> python -m unittest '
                               'tests.test_table_gate_full.TableGateFullTests.test_stored_fixture_is_these_states')

    @classmethod
    def templates(cls):
        """(state, public tracker) shapes after initialisation, without compiling: a stored fixture's tree structure."""
        import jax
        from gpu_engine import transition
        table, belief = cls.engine_tables, cls.bundle_a.observation.belief
        out = jax.eval_shape(lambda s: transition.initialize_with_public(s, table, belief_tables=belief), cls.initial)
        return out.state, out.trackers


FIXTURE = Path(__file__).resolve().parents[1] / 'tests' / 'fixtures' / 'table_gate' / 'states.npz'


class _Command(World):
    _cache = {}


def coverage(snap, world):
    """What a stored fixture's states contain (over every stored step of every game, both sides): the species, moves,
    items and abilities on the constructed teams and how many of them the opponent's trackers revealed; the source
    species they map to, against the source's count; weather values; and the conditional features and belief
    evidence present (number of stored (step, game) rows with at least one). Measured, not assumed: a zero-difference
    report is evidence about these states and the branches they activate only."""
    belief = world.bundle_a.observation.belief
    source_species = np.asarray(belief.source_species)
    get = lambda trees, name: np.stack([np.asarray(_leaf(t, name)) for t in trees])
    states, publics = snap.states, snap.publics
    species = get(states, 'species')
    team_species = sorted(set(species[species > 0].tolist()))
    shown = lambda trees, name: sorted(set(v for v in get(trees, name).ravel().tolist() if v > 0))
    hp, max_hp = get(states, 'hp'), get(states, 'max_hp')
    rows = lambda mask: int(mask.reshape(mask.shape[0], mask.shape[1], -1).any(-1).sum())
    features = dict(
        weather=rows(get(states, 'weather') != 0), recharge=rows(get(states, 'recharge_counter') > 0),
        hp_below_max=rows((hp > 0) & (hp < max_hp)), hp_at_most_half=rows((hp > 0) & (2 * hp <= max_hp)),
        hp_at_most_third=rows((hp > 0) & (3 * hp <= max_hp)), hp_at_most_quarter=rows((hp > 0) & (4 * hp <= max_hp)),
        fainted=rows(get(publics, 'fainted')), status=rows(get(states, 'status') != 0),
        substitute=rows(get(states, 'substitute_hp') > 0), transformed=rows(get(states, 'transformed')),
        charge=rows(get(states, 'charge_counter') > 0), encore=rows(get(states, 'encore_counter') > 0),
        spikes=rows(get(states, 'spikes') > 0), wish=rows(get(states, 'wish_counter') > 0))
    evidence = dict(
        move_revealed=rows(get(publics, 'observed_moves') > 0), ability_shown=rows(get(publics, 'shown_ability') > 0),
        item_shown=rows(get(publics, 'shown_item') > 0), item_removed=rows(get(publics, 'item_removed')),
        damage_dealt=rows(get(publics, 'damage_exact_dealt') != 0), damage_taken=rows(get(publics, 'damage_exact_taken') != 0),
        nonproc_item=rows(get(publics, 'negative_items.known')), belief_pin=rows(get(publics, 'visible_belief.pin_active')),
        visible_pin=rows(get(publics, 'visible_belief.visible_pin_active')),
        excluded_abilities=rows(get(publics, 'visible_belief.excluded_abilities') != 0),
        excluded_items=rows(get(publics, 'visible_belief.excluded_items') != 0),
        belief_conflicts=rows(get(publics, 'visible_belief.conflicts') != 0), law_evidence=rows(get(publics, 'law.evid') != 0),
        law_conflict=rows(get(publics, 'law.conflict')), law_stay_move=rows(get(publics, 'law.stay_move') != 0),
        port_known=rows(get(publics, 'public_port.known')))
    return dict(
        stored_rows=int(species.shape[0] * species.shape[1]), decision_states=int(np.asarray(snap.requested).sum()),
        species=len(team_species),
        source_species=len(set(source_species[team_species].tolist()) - {0}),
        source_species_total=int(len(set(source_species.tolist()) - {0})),
        moves=len(shown(states, 'moves')), moves_revealed=len(shown(publics, 'observed_moves')),
        items=len(shown(states, 'item')), items_shown=len(shown(publics, 'shown_item')),
        abilities=len(shown(states, 'ability')), abilities_shown=len(shown(publics, 'shown_ability')),
        weather_values=sorted(set(get(states, 'weather').ravel().tolist())), features=features, evidence=evidence)


def _leaf(tree, dotted):
    for part in dotted.split('.'):
        tree = getattr(tree, part)
    return tree


def main(argv=None):
    """The command line (module docstring). Refusals raise table_gate.Refused, which the ``__main__`` entry reports with
    exit status 2."""
    import argparse
    from gpu_engine import table_gate, table_gate_rule
    parser = argparse.ArgumentParser(prog='python -m gpu_engine.table_gate_world', description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    encode = sub.add_parser('encode', help="encode the stored fixture with this tree's tables")
    encode.add_argument('out')
    encode.add_argument('--fixture', default=str(FIXTURE))
    compare = sub.add_parser('compare', help="compare two encodings byte for byte under the 'complete' profile")
    compare.add_argument('base')
    compare.add_argument('head')
    compare.add_argument('--json')
    triggers = sub.add_parser('triggers', help='whether the full gate is required: the PATH and VALUE rules')
    triggers.add_argument('base')
    triggers.add_argument('head')
    triggers.add_argument('--tables', help="leg 1's report (tables --json) on the two revisions' trees, for the VALUE rule")
    triggers.add_argument('--repo', default=str(table_gate_rule.ROOT), help='the repository holding both revisions')
    triggers.add_argument('--advise', action='store_true', help='also print the advisory closure chain of each flagged path')
    manifest = sub.add_parser('manifest', help="write this tree's leaf manifest (a layout change's new version)")
    manifest.add_argument('out')
    manifest.add_argument('--version', type=int, required=True)
    manifest.add_argument('--mapping', required=True, help='what each leaf of the previous version became')
    cover = sub.add_parser('coverage', help="what the stored fixture's states contain")
    cover.add_argument('--fixture', default=str(FIXTURE))
    rec = sub.add_parser('record', help='play the games once and save the common recording (engine step)')
    rec.add_argument('out')
    replay = sub.add_parser('replay', help="encode a common recording with this tree's tables (engine step)")
    replay.add_argument('recording')
    replay.add_argument('out')
    tables = sub.add_parser('tables', help="leg 1: two source trees' compiled tables compared entry for entry")
    tables.add_argument('base_tree')
    tables.add_argument('head_tree')
    tables.add_argument('--json')
    sub.add_parser('build-files', help='internal: the files a fresh build runs, opens and starts (table_gate_rule)')
    args = parser.parse_args(argv)
    if args.command == 'tables':
        from gpu_engine import table_gate_tables
        from pokezero.local_showdown import default_showdown_root
        try:
            report = table_gate_tables.compare_trees(args.base_tree, args.head_tree, showdown_root=str(default_showdown_root()))
        except table_gate_tables.Refused as refusal:
            raise table_gate.Refused(str(refusal)) from refusal
        print(table_gate_tables.text(report))
        if args.json:
            Path(args.json).write_text(json.dumps(report, indent=1, sort_keys=True) + '\n')
        return 0 if report['identical'] else 1
    if args.command == 'build-files':
        with table_gate_rule.watch_build() as build:
            _Command.build()
        with table_gate_rule.watch_build() as calculator:
            _Command.full_bundle_a()
        _Command.cleanup()
        print(json.dumps(dict(build=sorted(table_gate_rule.build_files(build)),
                              calculator=sorted(table_gate_rule.build_files(calculator)),
                              opened=sorted(table_gate_rule.build_data(build) | table_gate_rule.build_data(calculator)),
                              imported=sorted(table_gate_rule.imported_files()))))
        return 0
    if args.command == 'manifest':
        from gpu_engine import table_gate_tables
        from pokezero.local_showdown import default_showdown_root
        with tempfile.TemporaryDirectory() as folder:
            table_gate_tables.dump_tree(table_gate_rule.ROOT, Path(folder) / 'tables.npz', showdown_root=str(default_showdown_root()))
            tables, _ = table_gate_tables.load(Path(folder) / 'tables.npz')
        written = table_gate_tables.make_manifest(tables, version=args.version, contract=MANIFEST_CONTRACT, mapping=args.mapping)
        Path(args.out).write_text(json.dumps(written, indent=1, sort_keys=True) + '\n')
        print(json.dumps(dict(version=args.version, counts=written['counts'], species_rows=written['species_axis']['rows']),
                         sort_keys=True))
        return 0
    if args.command == 'compare':
        report = table_gate.compare(table_gate.load_encoded(args.base), table_gate.load_encoded(args.head), profile='complete')
        print(report.text())
        if args.json:
            Path(args.json).write_text(json.dumps(report.summary(), indent=1, sort_keys=True, default=str) + '\n')
        return 0 if report.identical else 1
    if args.command == 'triggers':
        report = None
        if args.tables:
            try:
                report = json.loads(Path(args.tables).read_text())
            except (OSError, ValueError) as error:
                raise table_gate.Refused(f'{args.tables}: not a readable JSON report ({error})') from error
        try:
            out = table_gate_rule.triggers(args.base, args.head, report=report, repo=args.repo, advise=args.advise)
        except table_gate_rule.Refused as refusal:
            raise table_gate.Refused(str(refusal)) from refusal
        if out['value_rule'] is None:
            out['value_rule'] = "not applied: pass leg 1's report on these two trees with --tables"
        print(json.dumps(out, indent=1, sort_keys=True))
        return out['code']
    world = _Command
    world.build()
    try:
        if args.command in ('encode', 'coverage'):
            snap, identity = table_gate.load_snapshot(args.fixture, *world.templates())
            if world.mismatches(identity):
                raise table_gate.Refused('the fixture was not recorded from the games this tree builds: ' + json.dumps(identity))
            if args.command == 'coverage':
                print(json.dumps(coverage(snap, world), indent=1, sort_keys=True))
                return 0
            encoded = table_gate.encode_snapshot(snap, world.engine_tables, world.full_bundle_a(), params=world.params(),
                                                 config=world.config())
        elif args.command == 'record':
            recording = table_gate.record(world.engine_tables, world.initial, world.bundle_a, policy_seed=POLICY_SEED,
                                          compiler_options=low_optimization(), progress=_progress)
            table_gate.save_recording(args.out, recording, **world.identity())
            print(json.dumps(dict(states=recording.states, steps=len(recording.actions),
                                  recording=table_gate.recording_digest(recording)), sort_keys=True))
            return 0
        else:
            recording, _ = table_gate.load_recording(args.recording, world.engine_tables, world.initial)
            encoded = table_gate.encode(recording, world.full_bundle_a(), params=world.params(), config=world.config(),
                                        progress=_progress)
        table_gate.validate(encoded, 'complete', 'this encoding')
        table_gate.save_encoded(args.out, encoded)
        print(json.dumps(dict(states=encoded.states, census=encoded.census, sha256=table_gate.digest(encoded),
                              header=encoded.header), sort_keys=True))
        return 0
    finally:
        world.cleanup()


def _entry(argv=None):
    from gpu_engine import table_gate
    try:
        return main(argv)
    except table_gate.Refused as refusal:
        print(f'refused: {refusal}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(_entry())
