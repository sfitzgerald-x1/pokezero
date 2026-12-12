"""The table gate's world: what tests/test_table_gate.py, tests/test_table_gate_full.py and the command line below build
their bundles and games from. A small team bank from the pinned generator (fixed seeds), eight constructed games, bundle A
from the unchanged production preparation (v5_device_backend.prepare: the champion contract's masks with self_moves and
set-posterior law 3), the v5 calculator tables from v5_calc_model.build over the frozen K1 payload, and a small randomly
initialised v5 actor with the calculator layer declared. Needs the pinned Showdown checkout (POKEZERO_SHOWDOWN_ROOT) and
node on PATH.

Command line (the per-change check: run ``encode`` in the base tree and in the changed tree, then ``compare``):

    python -m gpu_engine.table_gate_world encode OUT.npz [--fixture tests/fixtures/table_gate/states.npz]
    python -m gpu_engine.table_gate_world compare BASE.npz HEAD.npz [--json REPORT.json]
    python -m gpu_engine.table_gate_world triggers BASE_REF HEAD_REF

``encode`` encodes the stored fixture's decision states with this tree's tables (encoder, calculator and actor);
``compare`` reports states, bytes and differing bytes per channel and exits 1 on any difference; ``triggers`` lists the
changed paths that require the full gate (table_gate.FULL_GATE_TRIGGERS).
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
        cls.catalog = catalog = v4_encoder.compile_encoder(public_belief.compile_source(source), dex, vocabulary,
                                                           checkpoint_sha256=contract.checkpoint_sha256,
                                                           feature_masks=contract.encoder_masks())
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
        digest (initial_sha256) is what pins the teams, their sets and the engine's starting state."""
        mine = cls.identity()
        stored = {k: v for k, v in header.items() if k != 'provenance'}
        return sorted(k for k in set(mine) | set(stored) if k != 'metadata_sha256' and mine.get(k) != stored.get(k))

    @classmethod
    def provenance(cls):
        """The fixture header's account of what produced it (not compared on load): source and Showdown commits, the
        tables, the seeds, the backend, and how to regenerate it."""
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


def main(argv=None):
    import argparse
    from gpu_engine import table_gate
    parser = argparse.ArgumentParser(prog='python -m gpu_engine.table_gate_world', description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    encode = sub.add_parser('encode', help="encode the stored fixture with this tree's tables")
    encode.add_argument('out')
    encode.add_argument('--fixture', default=str(FIXTURE))
    compare = sub.add_parser('compare', help='compare two encodings byte for byte')
    compare.add_argument('base')
    compare.add_argument('head')
    compare.add_argument('--json')
    triggers = sub.add_parser('triggers', help='the changed paths that require the full gate')
    triggers.add_argument('base')
    triggers.add_argument('head')
    args = parser.parse_args(argv)
    if args.command == 'encode':
        world = _Command
        world.build()
        try:
            snap, identity = table_gate.load_snapshot(args.fixture, *world.templates())
            if world.mismatches(identity):
                raise SystemExit('the fixture was not recorded from the games this tree builds: ' + json.dumps(identity))
            encoded = table_gate.encode_snapshot(snap, world.engine_tables, world.full_bundle_a(), params=world.params(),
                                                 config=world.config())
            table_gate.save_encoded(args.out, encoded)
            print(json.dumps(dict(states=encoded.states, census=encoded.census, sha256=table_gate.digest(encoded)), sort_keys=True))
        finally:
            world.cleanup()
        return 0
    if args.command == 'compare':
        report = table_gate.compare(table_gate.load_encoded(args.base), table_gate.load_encoded(args.head))
        print(report.text())
        if args.json:
            Path(args.json).write_text(json.dumps(report.summary(), indent=1, sort_keys=True, default=str) + '\n')
        return 0 if report.identical else 1
    changed = subprocess.check_output(['git', 'diff', '--name-only', f'{args.base}...{args.head}'], text=True).split()
    required = table_gate.full_gate_required(changed)
    print(json.dumps(dict(changed=len(changed), full_gate_required=bool(required), because=required), indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
