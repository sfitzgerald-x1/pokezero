"""The table gate's world: what tests/test_table_gate.py, tests/test_table_gate_full.py and the command line below build
their bundles and games from. A small team bank from the pinned generator (fixed seeds), eight constructed games, bundle A
from the unchanged production preparation (v5_device_backend.prepare: the champion contract's masks with self_moves and
set-posterior law 3), the v5 calculator tables from v5_calc_model.build over the frozen K1 payload, and a small randomly
initialised v5 actor with the calculator layer declared. Needs the pinned Showdown checkout (POKEZERO_SHOWDOWN_ROOT) and
node on PATH.

Command line. The per-change check runs INSIDE ONE JOB (docs/table_gate.md, the rule for computed floats): create the
job once and export it to every process, run ``encode`` in the base tree once and in the changed tree twice (two
processes), store the changed tree's self-comparison, then take the ``verdict``:

    export POKEZERO_TABLE_GATE_JOB="$(python -m gpu_engine.table_gate_world job)"     # once per job
    python -m gpu_engine.table_gate_world encode base.npz                 # base tree
    python -m gpu_engine.table_gate_world encode head-1.npz               # changed tree, first process
    python -m gpu_engine.table_gate_world encode head-2.npz               # changed tree, second process
    python -m gpu_engine.table_gate_world self-compare head-1.npz head-2.npz self-comparison.json
    python -m gpu_engine.table_gate_world verdict base.npz head-1.npz self-comparison.json [--json RECEIPT.json]

    python -m gpu_engine.table_gate_world job                             (a new job identity, JSON, for the variable)
    python -m gpu_engine.table_gate_world encode OUT.npz [--unpinned-fixture PATH]
    python -m gpu_engine.table_gate_world compare BASE.npz HEAD.npz [--json REPORT.json]
    python -m gpu_engine.table_gate_world self-compare FIRST.npz SECOND.npz OUT.json
    python -m gpu_engine.table_gate_world verdict BASE.npz HEAD.npz SELF_COMPARISON.json [--json RECEIPT.json]
    python -m gpu_engine.table_gate_world check-receipt RECEIPT.json BASE.npz HEAD.npz SELF_COMPARISON.json
    python -m gpu_engine.table_gate_world gate BASE_COMMIT HEAD_COMMIT --simulator-root PATH [--json REPORT.json]
    python -m gpu_engine.table_gate_world coverage [--unpinned-fixture PATH]
    python -m gpu_engine.table_gate_world admit-fixture                   (the committed fixture is the canonical corpus)
    python -m gpu_engine.table_gate_world manifest OUT.json --version N --mapping TEXT   (a layout change's new manifest)
    python -m gpu_engine.table_gate_world record RECORDING.npz [--encoded OUT.npz] [--coverage COVERAGE.json] [--corpus]
                                                                          (full gate; engine step, accelerator)
    python -m gpu_engine.table_gate_world replay RECORDING.npz OUT.npz [--corpus]   (full gate; engine step, accelerator)
    python -m gpu_engine.table_gate_world corpus-plan                     (the corpus's team choice; no engine)

``--corpus``: the broader corpus (CorpusWorld: 32 games from 600 generated teams, chosen to put every source species
and every branch family in BRANCH_FAMILIES on a team) instead of the eight games. The stored fixture holds the corpus;
``encode`` and ``coverage`` build the games its header names.

``encode`` and ``coverage`` admit only the canonical corpus (the committed fixture, pinned in CANONICAL_CORPUS: its
counts by name, then its stored bytes and its snapshot digest) unless given ``--unpinned-fixture PATH``, whose outputs
are labelled non-canonical (the encoding's header and the printed result; ``compare`` prints both sides' labels).
``admit-fixture`` checks the committed fixture alone, without the engine.
``encode`` encodes the stored fixture's decision states with this tree's tables (encoder, calculator and actor);
``job`` prints a new job identity (a 128-bit random nonce and this process's runtime fingerprint: device, driver,
CUDA, cuBLAS and cuDNN versions, which are recorded as absent on CPU, Python, jax, jaxlib, numpy, platform and
architecture, XLA flags). Every process given it in POKEZERO_TABLE_GATE_JOB checks its own runtime against it before
it encodes or writes, and records the nonce and fingerprint in every encoding it writes; outside a job an encoding
records none.
``compare`` admits two encodings only under the 'complete' profile (table_gate.PROFILES: the whole observation schema,
the calculator feature set and the three actor outputs, the same states and actor parameters) and only from one job
(both carry a nonce, the nonces are equal, the fingerprints are equal; no override), then reports states, bytes and
differing bytes per channel; it exits 0 when identical, 1 on any difference and 2 when it refuses.
``self-compare`` compares two encodings of the same tree made in two processes of the job and stores the record (job,
identical, bytes compared, differing bytes, the report's digest); it exits 0 when identical, 1 when not (the record is
still written) and 2 when it refuses. ``verdict`` is the base-against-head verdict: it refuses (exit 2), never passes,
unless the stored self-comparison is from the same job and bit-identical; then 0 when base and head are identical, 1
when they differ. ``--json`` writes its receipt (the verdict, the job's nonce and fingerprint, the self-comparison's
digest, the report), which ``check-receipt`` checks against the encodings and the self-comparison afterwards (exit 0,
or 2).
``gate`` (table_gate_rule.main; dispatched by ``_entry`` before anything else is imported) takes two commit ids and the
simulator checkout. It writes each commit's tree into a fresh temporary folder from the git objects of the repository it
runs from, verifies each file there against git ls-tree, builds and compares both trees' tables there (leg 1,
gpu_engine/table_gate_tables.py) and reports. It decides nothing about the full GPU gate. It exits 0 when the tables are
identical, 3 when they differ, and 2 when it refuses or fails for any reason. ``--json`` creates the report, last (an
existing file refuses; a run that fails leaves none). ``manifest`` writes this tree's leaf manifest. ``coverage`` states what the fixture's states contain. ``record`` plays the games once (in the base tree) and ``replay`` encodes that common
recording in each tree, all in one job: the base tree's replay once, the head tree's twice in separate processes for
its self-comparison. That is the full gate in base-versus-head form (tests/test_table_gate_full.py), which is
PROVISIONAL until its first clean run and not an admission criterion.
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
TEAM_SEED = 2_143_539_976      # the generated bank's first seed (assigned seeds: unscored, never trained on)
CANDIDATE_TEAMS = 24           # teams generated; the first 2 * GAMES with fully resolved genders are used
CONSTRUCTOR_SEED = 17
GENDER_SEED, GENDER_DOMAIN, GENDER_ROOT = 23, 29, 31
POLICY_SEED = 37
PARAM_SEED = 41
WIDTH = 32
ORACLE_STEPS = 12


def low_optimization():
    """The CompileSpec of the engine programs: on CPU, the XLA options CI's low-optimization cases compile the public
    engine step with; no options on an accelerator. Built once per run and handed to the gate's programs, the direct
    oracle and every identity measurement (table_gate.CompileSpec)."""
    import jax
    from gpu_engine import table_gate
    if jax.default_backend() != 'cpu':
        return table_gate.CompileSpec()
    from gpu_engine.effect_probe import LOW_OPTIMIZATION
    return table_gate.CompileSpec.of(LOW_OPTIMIZATION)


class OracleEngine:
    """The full gate's direct oracle's engine programs: ``transition.initialize_with_public`` and
    ``transition.step_with_public`` called here, not through the gate's programs, but lowered with the gate's argument
    layout (the observation tables' array leaves first, the other leaves static, then the state arguments; the engine
    tables closed over; the same outputs). The two lowerings are then the same module with the same compile-cache key
    (``table_gate.lowered_identity``; tests/test_table_gate_full.py checks it before compiling), so on an accelerator
    the persistent compilation cache serves the oracle the gate's executables instead of a second cold compile of the
    engine step. ``spec``: the recording's CompileSpec, the one the gate's programs compile with."""

    def __init__(self, engine_tables, tables, spec):
        import jax
        from gpu_engine import transition
        leaves, tree = jax.tree.flatten(tables)
        dynamic = [isinstance(x, (jax.Array, np.ndarray)) for x in leaves]
        statics = [None if d else x for d, x in zip(dynamic, leaves)]
        self.arrays = [x for d, x in zip(dynamic, leaves) if d]
        if type(spec) is not table_gate_spec():
            raise TypeError('a CompileSpec is required')
        self.spec = spec
        table = engine_tables

        def rebuild(arrays):
            it = iter(arrays)
            return jax.tree.unflatten(tree, [next(it) if d else s for d, s in zip(dynamic, statics)])

        def initialize_program():
            def run(arrays, *inner):
                (state,) = inner
                out = transition.initialize_with_public(state, table, belief_tables=rebuild(arrays).belief)
                return out.state, out.trackers
            return jax.jit(run)

        def step_program():
            def run(arrays, *inner):
                state, public, actions = inner
                out = transition.step_with_public(state, actions, table, public, belief_tables=rebuild(arrays).belief)
                return out.step.state, out.trackers, out.step.invalid_actions
            return jax.jit(run)
        self.jitted = dict(initialize=initialize_program(), advance=step_program())
        self.compiled = {}

    def lower(self, name, *args):
        return self.jitted[name].lower(self.arrays, *args)

    def compile(self, name, *args, expect):
        """Compile one program with the spec, after computing the cache key this compile is about to request: a key
        other than ``expect`` (the gate's, from its own compile) refuses before compiling. Returns the identity."""
        compiled, identity = self.spec.compile(self.lower(name, *args), expect=expect, label=f'oracle {name}')
        self.compiled[name] = compiled
        return identity

    def __call__(self, name, *args):
        return self.compiled[name](self.arrays, *args)


def table_gate_spec():
    from gpu_engine import table_gate
    return table_gate.CompileSpec


def reuse_evidence(gate_programs, oracle, args, tables, also=()):
    """For each program in ``args`` (name -> its positional arguments), nothing compiled:
    - ``gate``/``oracle``: the two lowerings' ``lowered_identity`` under THEIR OWN programs' CompileSpec (module name,
      canonical-module SHA-256, persistent compile-cache key), and whether their StableHLO text is equal;
    - ``requested``: the cache key each side's ACTUAL compile call requests (the gate's program called, the oracle's
      ``compile`` called with the gate's key as ``expect``, each stopped at the key by ``table_gate.stop_at_cache_key``),
      or the refusal the oracle's compile raised before compiling;
    - ``also``: (label, CompileSpec) pairs under which the same two lowerings are keyed again (the lowering does not
      depend on the options)."""
    import hashlib
    from gpu_engine import table_gate
    out = {}
    for name, call in args.items():
        program = getattr(gate_programs, name)
        mine = oracle.lower(name, *call)
        theirs = program.lower(*call, tables=tables)
        text = [hashlib.sha256(low.as_text().encode()).hexdigest() for low in (theirs, mine)]
        e = dict(gate=table_gate.lowered_identity(theirs, program.spec), oracle=table_gate.lowered_identity(mine, oracle.spec),
                 text_sha256=dict(gate=text[0], oracle=text[1]))
        gate_key = table_gate.stop_at_cache_key(lambda: program(*call, tables=tables))[0]
        try:
            oracle_key = table_gate.stop_at_cache_key(lambda: oracle.compile(name, *call, expect=gate_key))[0]
            refused = None
        except table_gate.Refused as refusal:
            oracle_key, refused = None, str(refusal)
        e['requested'] = dict(gate=gate_key, oracle=oracle_key, oracle_refused=refused)
        e['same'] = (e['gate'] == e['oracle'] and text[0] == text[1] and refused is None
                     and gate_key == oracle_key == e['gate']['cache_key'])
        for label, spec in also:
            e[label] = dict(gate=table_gate.lowered_identity(theirs, spec), oracle=table_gate.lowered_identity(mine, spec))
            e['same'] = e['same'] and e[label]['gate'] == e[label]['oracle']
        out[name] = e
    return out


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
    GAMES, TEAM_SEED, CANDIDATE_TEAMS, CONSTRUCTOR_SEED, POLICY_SEED = GAMES, TEAM_SEED, CANDIDATE_TEAMS, CONSTRUCTOR_SEED, POLICY_SEED
    FIXTURE_STEPS = (0, 2, 5, 9, 14, 20, 28, 38)      # the stored fixture's steps (those the recording reaches)
    design = None                                     # CorpusWorld: what the team choice was designed to cover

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
        team_pool.generate(folder / 'teams.npz', teams=cls.CANDIDATE_TEAMS, seed_start=cls.TEAM_SEED, node='node',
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
        # The constructed games: 2 * GAMES generated teams whose species all have a resolved gender law (the first ones;
        # CorpusWorld chooses them for coverage), paired in order.
        species_names = metadata['vocabulary']['species']
        script = ("const {buildPolicy}=require(process.argv[1]);"
                  "const {Dex}=require(require('path').join(process.argv[2],'dist/sim/dex.js'));"
                  "process.stdout.write(JSON.stringify(buildPolicy(Dex.mod('gen3'),JSON.parse(process.argv[3]))));")
        policy = json.loads(subprocess.check_output(['node', '-e', script, str(Path(gender.__file__).with_name('gender_policy.cjs')),
                                                     root, json.dumps(species_names)], text=True))
        codes = np.asarray(policy['codes'])
        resolved = [t for t in range(cls.CANDIDATE_TEAMS) if (codes[np.asarray(pool.arrays['species'][t], np.int64)] >= 0).all()]
        if len(resolved) < 2 * cls.GAMES:
            raise AssertionError('too few generated teams with a resolved gender law')
        chosen = cls.choose_teams(resolved, np.asarray(prepared.observation_tables.belief.source_species))
        cls.indices = np.asarray(chosen, np.int32).reshape(cls.GAMES, 2)
        raw = transition.state_from_pool(pool.arrays, cls.indices, seed=cls.CONSTRUCTOR_SEED)
        cls.initial = gender.initialize_genders(raw, policy, species_names, seed=GENDER_SEED, domain=GENDER_DOMAIN,
                                                root_ids=np.arange(cls.GAMES, dtype=np.uint32) + GENDER_ROOT)
        cls.bundle_a = table_gate.Bundle(prepared.observation_tables)

    @classmethod
    def choose_teams(cls, resolved, source_species):
        """The bank indices of the 2 * GAMES teams to play, in game order (two per game)."""
        return resolved[:2 * cls.GAMES]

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
                    team_seed=cls.TEAM_SEED, games=cls.GAMES, constructor_seed=cls.CONSTRUCTOR_SEED, policy_seed=cls.POLICY_SEED,
                    **({} if cls.design is None else dict(candidate_teams=cls.CANDIDATE_TEAMS,
                                                          teams=[int(t) for t in cls.indices.ravel()])))

    @classmethod
    def mismatches(cls, header):
        """The fields of a stored fixture header that differ from these games: every identity field except the bank's
        metadata digest, which also covers the checkout's compiled-tree digest (a build detail); the constructed games'
        digest (initial_sha256) is what pins the teams, their sets and the engine's starting state. The header's
        ``provenance`` is not compared: its values are recorded provenance, not enforced at run time (the tables the
        fixture was written under are pinned in tests/test_table_gate.py by a digest of their integer and boolean leaves
        only, and their float leaves are compared in-process)."""
        mine = cls.identity()
        stored = {k: v for k, v in header.items() if k != 'provenance'}
        return sorted(k for k in set(mine) | set(stored) if k != 'metadata_sha256' and mine.get(k) != stored.get(k))

    @classmethod
    def provenance(cls):
        """The fixture header's account of what produced it (not compared on load; recorded provenance): source and
        Showdown commits, table digests, the seeds, the random keys and where each is used, the backend, and how to
        regenerate it. The engine's per-battle keys derived from the constructor seed travel in the stored state arrays
        (state.keys), so a stored state carries the key its next step draws from."""
        import os
        import platform
        import jax
        from gpu_engine import table_gate
        from pokezero.set_posterior_tables import K1_PRIOR_SHA256, K1_TABLES_SHA256
        from pokezero.generator_weights import SHOWDOWN_PIN
        source = os.environ.get('V2_SOURCE_COMMIT') or subprocess.run(
            ['git', '-C', str(Path(__file__).resolve().parents[1]), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
        return dict(source_commit=source, showdown_commit=SHOWDOWN_PIN,
                    tables=dict(preparation='v5_device_backend.prepare', masks='champion contract, self_moves, set_posterior_law 3',
                                observation_tables_discrete_sha256=table_gate._digest(cls.bundle_a.observation),
                                discrete_digest_architecture=platform.machine(),
                                k1_prior_sha256=K1_PRIOR_SHA256, k1_tables_sha256=K1_TABLES_SHA256),
                    seeds=dict(team_seed_start=cls.TEAM_SEED, candidate_teams=cls.CANDIDATE_TEAMS, games=cls.GAMES,
                               constructor_seed=cls.CONSTRUCTOR_SEED, gender=[GENDER_SEED, GENDER_DOMAIN, GENDER_ROOT],
                               policy_seed=cls.POLICY_SEED,
                               use='assigned seeds for this identity-gate fixture: random-legal play, unscored, '
                                   'never trained on, never reused for a scored evaluation'),
                    random_keys=dict(engine=f'transition.state_from_pool(seed={cls.CONSTRUCTOR_SEED}): one legacy PRNG key '
                                            'per battle (state.keys), stored in the state arrays and advanced by each step',
                                     gender=dict(seed=GENDER_SEED, domain=GENDER_DOMAIN,
                                                 root_ids=[GENDER_ROOT, GENDER_ROOT + cls.GAMES - 1],
                                                 used_by='gender.initialize_genders, one root id per game'),
                                     policy=f'numpy default_rng({cls.POLICY_SEED}): the random-legal action choice; the '
                                            'common recording stores the chosen actions'),
                    recorded_on=dict(backend=jax.default_backend(), jax=jax.__version__),
                    regenerate=('' if cls.design is None else 'POKEZERO_TABLE_GATE_CORPUS=1 ')
                               + 'POKEZERO_TABLE_GATE_FIXTURE_OUT=<path> python -m unittest '
                               'tests.test_table_gate_full.TableGateFullTests.test_stored_fixture_is_these_states',
                    **({} if cls.design is None else dict(corpus_design=cls.design)))

    @classmethod
    def templates(cls):
        """(state, public tracker) shapes after initialisation, without compiling: a stored fixture's tree structure."""
        import jax
        from gpu_engine import transition
        table, belief = cls.engine_tables, cls.bundle_a.observation.belief
        out = jax.eval_shape(lambda s: transition.initialize_with_public(s, table, belief_tables=belief), cls.initial)
        return out.state, out.trackers


FIXTURE = Path(__file__).resolve().parents[1] / 'tests' / 'fixtures' / 'table_gate' / 'states.npz'

# The canonical corpus: the committed stored fixture, bound to its contents by constants here, not by the file. Both
# digests are of stored INPUT bytes (the arrays as written), so they are the same on every architecture; they are not
# digests of anything computed here. ``fixture_sha256`` covers every array in the file, the float ones and the header
# included; ``snapshot_sha256`` is table_gate.snapshot_digest of the loaded fixture (its steps, decision masks, states
# and tracker carries). The counts are checked first, so a truncated corpus is refused by name.
CANONICAL_CORPUS = dict(stored_steps=15, stored_rows=480, decision_states=657,
                        fixture_sha256='c754f58c164c8eaa0b76ee853e49f2b52886b78021ffc52f05698a607398ced9',
                        snapshot_sha256='45f096f307a1efd6d7e3c044cca62ff9574fb4fb954ae92259a1bfe6ca50d5ff')
CANONICAL = 'canonical'
NON_CANONICAL = 'NON-CANONICAL: an unpinned fixture, not the committed corpus'


def fixture_counts(path):
    """(stored steps, stored (step, game) rows, decision states) of a stored fixture file, read without templates."""
    with np.load(path, allow_pickle=False) as data:
        steps, requested = data['steps'], data['requested']
    return dict(stored_steps=int(len(steps)), stored_rows=int(requested.shape[0] * requested.shape[1]) if requested.ndim == 3 else -1,
                decision_states=int(np.asarray(requested).sum()))


def fixture_digest(path):
    """sha256 over every array a stored fixture file holds, in name order: name, shape, dtype and bytes."""
    h = hashlib.sha256()
    with np.load(path, allow_pickle=False) as data:
        for name in sorted(data.files):
            a = np.ascontiguousarray(data[name])
            h.update(f'{name}|{a.shape}|{a.dtype.str}|'.encode())
            h.update(a.tobytes())
    return h.hexdigest()


def admit_canonical(path):
    """Refuse (table_gate.Refused) unless ``path`` is the canonical corpus: its counts, each by name, then its stored
    bytes. Returns the counts."""
    from gpu_engine import table_gate
    counts = fixture_counts(path)
    for name in ('stored_steps', 'stored_rows', 'decision_states'):
        if counts[name] != CANONICAL_CORPUS[name]:
            raise table_gate.Refused(f'not the canonical corpus: {name} is {counts[name]}, the committed corpus has '
                                     f'{CANONICAL_CORPUS[name]}')
    found = fixture_digest(path)
    if found != CANONICAL_CORPUS['fixture_sha256']:
        raise table_gate.Refused(f'not the canonical corpus: its stored bytes (sha256 {found}) are not the committed '
                                 "corpus's")
    return counts


def admit_canonical_snapshot(snap):
    """Refuse unless a loaded snapshot is the canonical corpus's (table_gate.snapshot_digest against the pin)."""
    from gpu_engine import table_gate
    found = table_gate.snapshot_digest(snap)
    if found != CANONICAL_CORPUS['snapshot_sha256']:
        raise table_gate.Refused(f"not the canonical corpus: its snapshot digest {found} is not the committed corpus's")


def discrete_snapshot_digest(snap):
    """A snapshot's decision coordinates (its steps), decision masks and the exact integer, boolean and categorical
    state and tracker fields; a float leaf contributes its shape and dtype only (table_gate._digest). The check of a
    NEWLY GENERATED fixture, whose float tracker fields are computed in that run."""
    from gpu_engine import table_gate
    return table_gate._digest((snap.steps, snap.requested, snap.states, snap.publics))


def check_reproduction(new, canonical):
    """Refuse unless a newly generated snapshot reproduces the canonical corpus's discrete content (its coordinates,
    decision masks and integer, boolean and categorical fields; discrete_snapshot_digest). Its computed floats are not
    compared here: the same-process replay comparison compares the encodings built from them."""
    from gpu_engine import table_gate
    found, wanted = discrete_snapshot_digest(new), discrete_snapshot_digest(canonical)
    if found != wanted:
        raise table_gate.Refused(f'the newly generated fixture does not reproduce the canonical corpus: its discrete digest '
                                 f'{found} is not {wanted}')


def _id(name):
    return ''.join(c for c in str(name).lower() if c.isalnum())


# Conditional branch families of the encoder and the belief, each named by the moves, abilities or items that can
# activate it. The corpus puts at least one team carrying each family into the games; whether a random-legal game then
# reaches the branch is measured afterwards (coverage), not assumed.
BRANCH_FAMILIES = dict(
    weather=dict(abilities=('drizzle', 'drought', 'sandstream'), moves=('raindance', 'sunnyday', 'sandstorm', 'hail')),
    recharge=dict(moves=('hyperbeam', 'blastburn', 'hydrocannon', 'frenzyplant')),
    charge_turn=dict(moves=('solarbeam', 'skyattack', 'skullbash', 'razorwind', 'dig', 'fly', 'dive', 'bounce')),
    substitute=dict(moves=('substitute',)),
    transform=dict(moves=('transform',)),
    encore=dict(moves=('encore',)),
    hp_pinch_item=dict(items=('salacberry', 'petayaberry', 'liechiberry', 'ganlonberry', 'apicotberry', 'starfberry',
                              'lansatberry')),
    hp_pinch_ability=dict(abilities=('overgrow', 'blaze', 'torrent', 'swarm')),
    hp_move=dict(moves=('flail', 'reversal', 'endeavor')),
    ability_shown_trace=dict(abilities=('trace',)),
    ability_shown_pressure=dict(abilities=('pressure', 'intimidate')),
    item_removal=dict(moves=('knockoff', 'thief', 'covet', 'trick')),
    item_shown_leftovers=dict(items=('leftovers',)),
    spikes=dict(moves=('spikes',)),
    wish=dict(moves=('wish',)),
)


class CorpusWorld(World):
    """The broader corpus: the stored fixture's games (the gate's leg-2 corpus) and the full gate's run on an
    accelerator (the default of tests/test_table_gate_full.py, where POKEZERO_TABLE_GATE_CORPUS=0 plays the eight games
    instead; ``--corpus`` on the command line): 32 games chosen from a bank of 600 generated teams
    (assigned seeds; random-legal play only, unscored, never trained on). Teams are chosen greedily: first one team for
    each branch family in BRANCH_FAMILIES (the candidate adding the most uncovered source species), then the most
    uncovered source species until every source species in the bank is on a team, then the most branch families.
    ``design`` states what the choice covers on the teams; what the games reach is measured by ``coverage``."""
    _cache = {}
    GAMES = 32
    TEAM_SEED = 2_143_539_376
    CANDIDATE_TEAMS = 600
    FIXTURE_STEPS = (0, 2, 5, 9, 14, 20, 28, 38, 50, 64, 80, 98, 118, 140, 165, 195)

    @classmethod
    def choose_teams(cls, resolved, source_species):
        arrays, vocabulary = cls.pool.arrays, cls.metadata['vocabulary']
        names = {k: [_id(n) for n in vocabulary[k]] for k in ('moves', 'abilities', 'items')}

        def carried(t):
            moves = {names['moves'][m] for m in np.asarray(arrays['moves'][t]).ravel() if m}
            abilities = {names['abilities'][a] for a in np.asarray(arrays['ability'][t]).ravel() if a}
            items = {names['items'][i] for i in np.asarray(arrays['item'][t]).ravel() if i}
            return {f for f, need in BRANCH_FAMILIES.items()
                    if moves & set(need.get('moves', ())) or abilities & set(need.get('abilities', ()))
                    or items & set(need.get('items', ()))}
        species = {t: {int(source_species[s]) for s in np.asarray(arrays['species'][t]) if s and source_species[s]}
                   for t in resolved}
        families = {t: carried(t) for t in resolved}
        bank_species = set().union(*species.values())
        chosen, covered, present = [], set(), set()

        def take(pool, gain):
            best = max(pool, key=lambda t: (gain(t), -t))
            chosen.append(best)
            covered.update(species[best])
            present.update(families[best])
        for family in BRANCH_FAMILIES:
            holders = [t for t in resolved if family in families[t] and t not in chosen]
            if family not in present and holders and len(chosen) < 2 * cls.GAMES:
                take(holders, lambda t: len(species[t] - covered))
        while len(chosen) < 2 * cls.GAMES:
            rest = [t for t in resolved if t not in chosen]
            if covered >= bank_species:
                take(rest, lambda t: (len(families[t]), len(species[t] - covered)))
            else:
                take(rest, lambda t: (len(species[t] - covered), len(families[t])))
        cls.design = dict(candidate_teams=cls.CANDIDATE_TEAMS, gender_resolved_teams=len(resolved),
                          source_species_on_teams=len(covered), source_species_in_bank=len(bank_species),
                          source_species_total=int(len(set(source_species.tolist()) - {0})),
                          families_on_teams=sorted(present), families_missing=sorted(set(BRANCH_FAMILIES) - present))
        return chosen


class _Command(World):
    _cache = {}


class _Corpus(CorpusWorld):
    _cache = {}


def _fixture_games(path):
    """The number of games a stored fixture's header names (which world built it)."""
    with np.load(path, allow_pickle=False) as data:
        return int(json.loads(data['identity'].tobytes()).get('games', 0))


def coverage(snap, world):
    """What a stored fixture's states contain (over every stored step of every game, both sides): the species, moves,
    items and abilities on the constructed teams and how many of them the opponent's trackers revealed; the source
    species they map to, against the source's count; weather values (0 none, 1 rain, 2 sun, 3 sand, 4 hail); and the
    conditional features and belief evidence present: ``features``/``evidence`` count the stored (step, game) rows with
    at least one, ``features_decision``/``evidence_decision`` only those rows where a seat also has a decision (the
    rows whose encoding the gate compares). Measured, not assumed: a zero-difference report is evidence about these
    states and the branches they activate only."""
    belief = world.bundle_a.observation.belief
    source_species = np.asarray(belief.source_species)
    get = lambda trees, name: np.stack([np.asarray(_leaf(t, name)) for t in trees])
    states, publics = snap.states, snap.publics
    species = get(states, 'species')
    team_species = sorted(set(species[species > 0].tolist()))
    shown = lambda trees, name: sorted(set(v for v in get(trees, name).ravel().tolist() if v > 0))
    hp, max_hp = get(states, 'hp'), get(states, 'max_hp')
    decided = np.asarray(snap.requested).reshape(species.shape[0], species.shape[1], -1).any(-1)
    present = lambda mask: mask.reshape(mask.shape[0], mask.shape[1], -1).any(-1)
    rows = lambda mask: int(present(mask).sum())
    rows_decided = lambda mask: int((present(mask) & decided).sum())
    feature_masks = dict(
        weather=get(states, 'weather') != 0, recharge=get(states, 'recharge_counter') > 0,
        hp_below_max=(hp > 0) & (hp < max_hp), hp_at_most_half=(hp > 0) & (2 * hp <= max_hp),
        hp_at_most_third=(hp > 0) & (3 * hp <= max_hp), hp_at_most_quarter=(hp > 0) & (4 * hp <= max_hp),
        fainted=get(publics, 'fainted'), status=get(states, 'status') != 0,
        substitute=get(states, 'substitute_hp') > 0, transformed=get(states, 'transformed'),
        charge=get(states, 'charge_counter') > 0, encore=get(states, 'encore_counter') > 0,
        spikes=get(states, 'spikes') > 0, wish=get(states, 'wish_counter') > 0)
    evidence_masks = dict(
        move_revealed=get(publics, 'observed_moves') > 0, ability_shown=get(publics, 'shown_ability') > 0,
        item_shown=get(publics, 'shown_item') > 0, item_removed=get(publics, 'item_removed'),
        damage_dealt=get(publics, 'damage_exact_dealt') != 0, damage_taken=get(publics, 'damage_exact_taken') != 0,
        nonproc_item=get(publics, 'negative_items.known'), belief_pin=get(publics, 'visible_belief.pin_active'),
        visible_pin=get(publics, 'visible_belief.visible_pin_active'),
        excluded_abilities=get(publics, 'visible_belief.excluded_abilities') != 0,
        excluded_items=get(publics, 'visible_belief.excluded_items') != 0,
        belief_conflicts=get(publics, 'visible_belief.conflicts') != 0, law_evidence=get(publics, 'law.evid') != 0,
        law_conflict=get(publics, 'law.conflict'), law_stay_move=get(publics, 'law.stay_move') != 0,
        port_known=get(publics, 'public_port.known'))
    features = {k: rows(m) for k, m in feature_masks.items()}
    evidence = {k: rows(m) for k, m in evidence_masks.items()}
    weather = get(states, 'weather')
    active = np.take_along_axis(species, get(states, 'active')[..., None].astype(np.int64), axis=-1)[..., 0]
    return dict(
        stored_rows=int(species.shape[0] * species.shape[1]), decision_states=int(np.asarray(snap.requested).sum()),
        species=len(team_species),
        source_species=len(set(source_species[team_species].tolist()) - {0}),
        source_species_active=len(set(source_species[sorted(set(active[active > 0].tolist()))].tolist()) - {0}),
        source_species_total=int(len(set(source_species.tolist()) - {0})),
        moves=len(shown(states, 'moves')), moves_revealed=len(shown(publics, 'observed_moves')),
        items=len(shown(states, 'item')), items_shown=len(shown(publics, 'shown_item')),
        abilities=len(shown(states, 'ability')), abilities_shown=len(shown(publics, 'shown_ability')),
        weather_values=sorted(set(weather.ravel().tolist())),
        weather_values_decision=sorted(set(weather.reshape(weather.shape[0], weather.shape[1], -1)[decided].ravel().tolist())),
        features=features, evidence=evidence,
        features_decision={k: rows_decided(m) for k, m in feature_masks.items()},
        evidence_decision={k: rows_decided(m) for k, m in evidence_masks.items()})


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
    encode = sub.add_parser('encode', help="encode the canonical corpus (the committed fixture) with this tree's tables")
    encode.add_argument('out')
    encode.add_argument('--unpinned-fixture', metavar='PATH', help='encode another stored fixture instead; its outputs are '
                        'labelled non-canonical')
    compare = sub.add_parser('compare', help="compare two encodings byte for byte under the 'complete' profile")
    compare.add_argument('base')
    compare.add_argument('head')
    compare.add_argument('--json')
    sub.add_parser('job', help='print a new job identity (nonce and runtime fingerprint) for POKEZERO_TABLE_GATE_JOB')
    selfc = sub.add_parser('self-compare', help="store the self-comparison of two runs of one tree in one job")
    selfc.add_argument('first')
    selfc.add_argument('second')
    selfc.add_argument('out')
    judge = sub.add_parser('verdict', help='base against head, requiring the same job\'s bit-identical self-comparison')
    judge.add_argument('base')
    judge.add_argument('head')
    judge.add_argument('self_comparison')
    judge.add_argument('--json')
    receipt = sub.add_parser('check-receipt', help="check a verdict's receipt against its encodings and self-comparison")
    receipt.add_argument('receipt')
    receipt.add_argument('base')
    receipt.add_argument('head')
    receipt.add_argument('self_comparison')
    manifest = sub.add_parser('manifest', help="write this tree's leaf manifest (a layout change's new version)")
    manifest.add_argument('out')
    manifest.add_argument('--version', type=int, required=True)
    manifest.add_argument('--mapping', required=True, help='what each leaf of the previous version became')
    cover = sub.add_parser('coverage', help="what the canonical corpus's states contain")
    cover.add_argument('--unpinned-fixture', metavar='PATH', help='another stored fixture instead (labelled non-canonical)')
    sub.add_parser('admit-fixture', help='refuse (exit 2) unless the committed fixture is the canonical corpus (no engine)')
    rec = sub.add_parser('record', help='play the games once and save the common recording (engine step)')
    rec.add_argument('out')
    rec.add_argument('--encoded', help="also encode the recording with this tree's tables (as replay) and save it here")
    rec.add_argument('--coverage', help="also write the coverage of every recorded step (JSON) here")
    replay = sub.add_parser('replay', help="encode a common recording with this tree's tables (engine step)")
    replay.add_argument('recording')
    replay.add_argument('out')
    sub.add_parser('corpus-plan', help="the corpus's team choice and what it covers on the teams (no engine)")
    for command in (encode, cover, rec, replay):
        command.add_argument('--corpus', action='store_true', help='the broader corpus (CorpusWorld), not the eight games; '
                                                                    'encode and coverage follow the fixture header')
    args = parser.parse_args(argv)
    if args.command == 'manifest':
        from gpu_engine import table_gate_tables
        from pokezero.local_showdown import default_showdown_root
        with tempfile.TemporaryDirectory() as folder:
            table_gate_tables.dump_tree(table_gate_rule.ROOT, Path(folder) / 'tables.npz', simulator_root=str(default_showdown_root()))
            tables, _ = table_gate_tables.load(Path(folder) / 'tables.npz')
        written = table_gate_tables.make_manifest(tables, version=args.version, contract=MANIFEST_CONTRACT, mapping=args.mapping)
        Path(args.out).write_text(json.dumps(written, indent=1, sort_keys=True) + '\n')
        print(json.dumps(dict(version=args.version, counts=written['counts'], species_rows=written['species_axis']['rows']),
                         sort_keys=True))
        return 0
    if args.command == 'admit-fixture':
        print(json.dumps(dict(corpus=CANONICAL, **admit_canonical(FIXTURE)), sort_keys=True))
        return 0
    if args.command == 'job':
        print(table_gate.new_job())
        return 0
    if args.command == 'self-compare':
        record = table_gate.self_comparison(table_gate.load_encoded(args.first), table_gate.load_encoded(args.second))
        table_gate.save_self_comparison(args.out, record)
        print(json.dumps({k: record[k] for k in ('identical', 'states', 'bytes_compared', 'differing_bytes', 'sha256')},
                         sort_keys=True))
        return 0 if record['identical'] else 1
    if args.command in ('verdict', 'check-receipt'):
        a, b = table_gate.load_encoded(args.base), table_gate.load_encoded(args.head)
        record = table_gate.load_self_comparison(args.self_comparison)
        if args.command == 'check-receipt':
            try:
                written = json.loads(Path(args.receipt).read_text())
            except (OSError, ValueError) as error:
                raise table_gate.Refused(f'no readable receipt at {args.receipt}: {error}') from None
            table_gate.check_receipt(written, a, b, record)
            print('receipt checked: it matches its encodings and self-comparison')
            return 0
        report, receipt = table_gate.verdict(a, b, record)
        print(report.text())
        print('self-comparison: ' + json.dumps(receipt['self_comparison'], sort_keys=True))
        if args.json:
            with open(args.json, 'x') as stream:
                stream.write(json.dumps(receipt, indent=1, sort_keys=True) + '\n')
        return 0 if report.identical else 1
    if args.command == 'compare':
        a, b = table_gate.load_encoded(args.base), table_gate.load_encoded(args.head)
        report = table_gate.compare(a, b, profile='complete')
        labels = {side: e.header.get('corpus') or ('a recording, not a stored fixture' if e.header.get('kind') == 'replay'
                                                   else NON_CANONICAL) for side, e in (('base', a), ('head', b))}
        print(report.text())
        print('corpus: ' + json.dumps(labels, sort_keys=True))
        if args.json:
            Path(args.json).write_text(json.dumps(dict(report.summary(), corpus=labels), indent=1, sort_keys=True,
                                                  default=str) + '\n')
        return 0 if report.identical else 1
    if args.command in ('encode', 'record', 'replay'):
        table_gate.current_job()      # inside a job, refuse a process not on the job's runtime before building anything
    corpus = getattr(args, 'corpus', False) or args.command == 'corpus-plan'
    if args.command in ('encode', 'coverage'):
        unpinned = args.unpinned_fixture is not None
        args.fixture = args.unpinned_fixture if unpinned else str(FIXTURE)
        label = NON_CANONICAL if unpinned else CANONICAL
        if not unpinned:
            admit_canonical(args.fixture)                              # counts by name, then the stored bytes
        corpus = _fixture_games(args.fixture) == CorpusWorld.GAMES    # the stored fixture names the games it holds
    world = _Corpus if corpus else _Command
    world.build()
    try:
        if args.command == 'corpus-plan':
            print(json.dumps(dict(design=world.design, teams=world.indices.tolist(), identity=world.identity()),
                             indent=1, sort_keys=True))
            return 0
        if args.command in ('encode', 'coverage'):
            snap, identity = table_gate.load_snapshot(args.fixture, *world.templates())
            if world.mismatches(identity):
                raise table_gate.Refused('the fixture was not recorded from the games this tree builds: ' + json.dumps(identity))
            if label == CANONICAL:
                admit_canonical_snapshot(snap)
            if args.command == 'coverage':
                print(json.dumps(dict(coverage(snap, world), corpus=label), indent=1, sort_keys=True))
                return 0
            encoded = table_gate.encode_snapshot(snap, world.engine_tables, world.full_bundle_a(), params=world.params(),
                                                 config=world.config())
            encoded.header['corpus'] = label
        elif args.command == 'record':
            recording = table_gate.record(world.engine_tables, world.initial, world.bundle_a, policy_seed=world.POLICY_SEED,
                                          compile_spec=low_optimization(), progress=_progress)
            table_gate.save_recording(args.out, recording, **world.identity())
            print(json.dumps(dict(states=recording.states, steps=len(recording.actions), capped=int(recording.capped.sum()),
                                  recording=table_gate.recording_digest(recording)), sort_keys=True), flush=True)
            if args.coverage:
                snap = table_gate.snapshot(recording, world.bundle_a, list(range(len(recording.actions))), progress=_progress)
                measured = dict(coverage(snap, world), design=world.design, over='every recorded step')
                Path(args.coverage).write_text(json.dumps(measured, indent=1, sort_keys=True) + '\n')
                del snap
                _progress('record: coverage of every recorded step written')
            if not args.encoded:
                return 0
            encoded = table_gate.encode(recording, world.full_bundle_a(), params=world.params(), config=world.config(),
                                        progress=_progress)
            args.out = args.encoded
        else:
            recording, _ = table_gate.load_recording(args.recording, world.engine_tables, world.initial)
            encoded = table_gate.encode(recording, world.full_bundle_a(), params=world.params(), config=world.config(),
                                        progress=_progress)
        table_gate.validate(encoded, 'complete', 'this encoding')
        table_gate.save_encoded(args.out, encoded)
        print(json.dumps(dict(states=encoded.states, census=encoded.census, discrete_sha256=table_gate.discrete_digest(encoded),
                              header=encoded.header), sort_keys=True))
        return 0
    finally:
        world.cleanup()


def _entry(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ['gate']:
        # The gate command is dispatched before anything else is imported: the parent imports nothing from the engine
        # (table_gate_rule and table_gate_tables import only the standard library and numpy here).
        from gpu_engine import table_gate_rule
        return table_gate_rule.main(argv[1:])
    from gpu_engine import table_gate
    try:
        return main(argv)
    except table_gate.Refused as refusal:
        print(f'refused: {refusal}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(_entry())
