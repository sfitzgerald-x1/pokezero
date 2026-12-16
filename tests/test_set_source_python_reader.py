"""The Python reader (LocalShowdownEnv, and so live_protocol_actor.PythonBackend) on a DECLARED set source.

A DeclaredSourceConfig carries exactly what ``set_source.load`` returned; the env reads that source only after checking
it, by content, against the lineage record retrieved by name. Every other config loads the cached default source of its
checkout, as before. The tests on real checkouts need the default pin's checkout (POKEZERO_SHOWDOWN_ROOT, the mechanics)
and the sets-24c80eef checkout (POKEZERO_SEARCH_TABLES_ROOT_24C80EEF); without them they skip and say why.
"""
from __future__ import annotations

from collections import UserString
import contextlib
import dataclasses
from dataclasses import replace
import os
from types import SimpleNamespace
import unittest
from unittest import mock

from pokezero import set_source
from pokezero.local_showdown import DeclaredSourceConfig, LocalShowdownConfig, LocalShowdownEnv, _belief_source_of
from pokezero.set_source import SetSourceError

DEC = 'sets-24c80eef'
DEC_HASH = 'c77b19b6990ed2e5'   # the December source's hash, spelled out here (not read from the registry)
# A stand-in registered mechanics revision (the real registry is empty until the engine constant lands): 40 hex
# characters, spelled out here, never the champion's.
REV = '0123456789abcdef0123456789abcdef01234567'
DEC_COMMIT = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'   # the sets-24c80eef checkout's own Showdown commit
ROOT = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
DEC_ROOT = os.environ.get('POKEZERO_SEARCH_TABLES_ROOT_24C80EEF')
NEEDS_BOTH = ('needs built checkouts of the default pin (POKEZERO_SHOWDOWN_ROOT, the mechanics) and of sets-24c80eef '
              '(POKEZERO_SEARCH_TABLES_ROOT_24C80EEF)')
LINEAGE_REFUSAL = r"set source: (no declarable lineage|'pinned' is never declared)"


def _registered(*revisions):
    from pokezero import mechanics_revision
    return mock.patch.object(mechanics_revision, 'DECLARABLE', tuple(revisions))


def _reader_fields(contract, vocabulary):
    """The fields a Python reader's config has for ``contract`` (as v5_python_backend builds them)."""
    from pokezero.observation import ObservationFeatureMasks
    from pokezero.showdown import V4_REPLAY_OBSERVATION_SPEC
    masks = contract.encoder_masks()
    masks['opponent_tendency_stats_block'] = masks.pop('stats_block')
    return dict(showdown_root=ROOT, observation_spec=V4_REPLAY_OBSERVATION_SPEC,
                feature_masks=ObservationFeatureMasks(**masks), category_vocab=vocabulary, set_belief_source=True)


def _verified(root, contract):
    """``root`` verified as the mechanics checkout of ``contract`` by #2110's verifier (git HEAD and status, the compiled
    tree computed by the declared Node, the dex loaded fresh by it), with the runtime document recording what is there."""
    import hashlib, json, shutil, subprocess
    from pathlib import Path
    from pokezero.declared_binding import verify_mechanics_checkout
    node = str(Path(shutil.which('node')).resolve(strict=True))
    script = Path(set_source.__file__).resolve().parents[2] / 'gpu_engine' / 'gender_policy.cjs'
    code = "const p=require(process.argv[1]); console.log(JSON.stringify(p.compiledTree(process.argv[2])));"
    tree = json.loads(subprocess.check_output([node, '-e', code, str(script), str(Path(root) / 'dist')], text=True))
    runtime = dict(showdown=dict(root=str(Path(root).resolve()), commit=contract.showdown_revision,
                                 compiled_tree_sha256=tree['sha256'],
                                 node=dict(path=node, sha256=hashlib.sha256(Path(node).read_bytes()).hexdigest())))
    return verify_mechanics_checkout(runtime, contract, context='test')


def _backend(contract, config):
    from pokezero.live_protocol_actor import PythonBackend
    return PythonBackend(contract, config=config, battle_id='declared-reader', owner='p1', stream_id=1)


def _lines():
    """An authored opening (Blissey against Gengar) and p1's move request, as the owning stream delivers them."""
    from test_saved_player_projection import leads, request
    return list(leads()) + [request('p1', move='softboiled')]


def _play(backend):
    """The real reader's ingest and encode of the authored opening: (observation, targets)."""
    lines = _lines()
    backend.ingest(lines)
    return backend.encode(SimpleNamespace(own_request_line=lines[-1]))


def _snapshot_of(env):
    """A restorable LocalShowdownSnapshot of ``env``'s local Python state (no Node bridge)."""
    from pokezero.local_showdown import LocalShowdownSnapshot
    env._sync_incremental_state()
    return LocalShowdownSnapshot(
        battle_token='b1',
        battle_id=env._battle_id,
        format_id=env._format_id,
        observation_format_id=env._observation_format_id,
        bridge_snapshot={},
        protocol_lines=tuple(env._lines),
        latest_requests=dict(env._latest_requests),
        first_requests=dict(env._first_requests),
        request_history={player: tuple(items) for player, items in env._request_history.items()},
        replay=env._parser.snapshot(),
        belief_engine=env._belief_engine.clone(),
        latest_turn=env._latest_turn,
        terminal=env._terminal,
        annotation_cache=env._annotation_cache(),
    )


def _turn_two():
    from test_saved_player_projection import request
    return ['|move|p2a: Gengar|Thunderbolt|p1a: Blissey', '|-damage|p1a: Blissey|250/400', '|turn|2',
            request('p1', move='softboiled', hp='250/400')]


def _turn_three():
    from test_saved_player_projection import request
    return ['|move|p1a: Blissey|Soft-Boiled|p1a: Blissey', '|-heal|p1a: Blissey|400/400', '|turn|3',
            request('p1', move='seismictoss', hp='400/400')]


def _same_observation(test, one, two):
    import numpy as np
    for name in ('categorical_ids', 'numeric_features', 'token_type_ids', 'attention_mask', 'legal_action_mask'):
        test.assertTrue(np.array_equal(np.asarray(getattr(one, name)), np.asarray(getattr(two, name))), name)
    test.assertEqual(one.metadata['belief_view'], two.metadata['belief_view'])


def _opponent_belief(observation, species='Gengar'):
    return next(row for row in observation.metadata['belief_view']['opponent_pokemon'] if row['species'] == species)


def _always_pressure(source):
    """Independently of the reader: the species whose every set in ``source`` has Pressure."""
    return frozenset(key for key, universe in source.universes.items()
                     if universe.variants and all(v.ability == 'Pressure' for v in universe.variants))


def _possible_pressure(source):
    return frozenset(key for key, universe in source.universes.items() if any(v.ability == 'Pressure' for v in universe.variants))


def _redirected(vocabulary):
    """``vocabulary`` with one direct lookup row pointed at another row: tokens, spare rows, aliases and size unchanged."""
    keys = list(vocabulary._index)
    vocabulary._index[keys[0]] = vocabulary._index[keys[1]]
    return vocabulary


def _copy(vocabulary):
    from pokezero.category_vocab import CategoryVocabulary
    return CategoryVocabulary(tuple(vocabulary.tokens), vocabulary.oov_buckets, dict(vocabulary.aliases))


class _Subclass(DeclaredSourceConfig):
    pass


class DeclaredSourceConfigWithoutCheckoutsTests(unittest.TestCase):
    """Refusals that happen before any source is read, so they need no checkout."""

    def test_a_declared_config_names_a_declarable_set_source(self):
        for label, name in (('no name', None), ("the default's name", 'pinned'), ('a str-like name', UserString(DEC)),
                            ('an unregistered pin', 'sets-00000000'), ('an int', 3)):
            with self.subTest(name=label), self.assertRaisesRegex(SetSourceError, LINEAGE_REFUSAL):
                DeclaredSourceConfig(set_source=name, set_belief_source=True)

    def test_a_subclass_is_refused_at_construction_and_never_read_as_an_ordinary_config(self):
        with self.assertRaisesRegex(SetSourceError, 'exactly a DeclaredSourceConfig'):
            _Subclass(set_source=DEC, set_belief_source=True)
        made = object.__new__(_Subclass)   # one that skipped construction
        object.__setattr__(made, 'set_source', DEC)
        object.__setattr__(made, 'set_belief_source', True)
        default = object()
        with mock.patch('pokezero.local_showdown.load_gen3_randbat_source_cached', return_value=default) as load, \
                self.assertRaisesRegex(SetSourceError, 'exactly a DeclaredSourceConfig'):
            _belief_source_of(made)
        load.assert_not_called()

    def test_a_falsy_config_is_never_replaced_by_the_default(self):
        Falsy = type('FalsyConfig', (DeclaredSourceConfig,), {'__bool__': lambda self: False})
        made = object.__new__(Falsy)   # one that skipped construction
        for name, value in dict(set_source=DEC, set_belief_source=True).items():
            object.__setattr__(made, name, value)
        with mock.patch('pokezero.local_showdown.load_gen3_randbat_source_cached', return_value=object()) as load, \
                self.assertRaisesRegex(SetSourceError, 'exactly a DeclaredSourceConfig, not FalsyConfig'):
            LocalShowdownEnv(made)
        load.assert_not_called()

    def test_a_plain_config_cannot_carry_a_declared_source(self):
        with self.assertRaises(TypeError):
            LocalShowdownConfig(set_source=DEC)
        with self.assertRaises(TypeError):
            LocalShowdownConfig(set_source_tables=object())


@unittest.skipUnless(ROOT, 'needs a built checkout of the default pin (POKEZERO_SHOWDOWN_ROOT)')
class UndeclaredReaderTests(unittest.TestCase):
    def test_a_plain_config_loads_exactly_the_cached_default_source(self):
        from pokezero.randbat import load_gen3_randbat_source_cached
        env = LocalShowdownEnv(LocalShowdownConfig(showdown_root=ROOT, set_belief_source=True))
        self.assertIs(env._belief_set_source, load_gen3_randbat_source_cached(ROOT))
        self.assertIsNone(LocalShowdownEnv(LocalShowdownConfig(showdown_root=ROOT, set_belief_source=False))._belief_set_source)

    def test_an_undeclared_reader_never_reaches_a_declared_check(self):
        """The undeclared reader, construction to observation, and its restore path: no declared check runs, the source
        is the cached default object itself, and the restore path's own first refusal is unchanged."""
        from pokezero import local_showdown
        from pokezero.belief import PublicBattleBeliefEngine
        from pokezero.live_protocol_actor import ActorContract, _vocab_sha
        from pokezero.local_showdown import LocalShowdownError
        from pokezero.randbat import load_gen3_randbat_source_cached
        from pokezero.randbat_vocab import gen3_category_vocabulary
        vocabulary = gen3_category_vocabulary(ROOT, include_feature_pack_v4=True)
        contract = replace(ActorContract.champion(), category_vocab_sha256=_vocab_sha(vocabulary),
                           categorical_vocab_size=vocabulary.size)
        refuse = AssertionError('a declared check ran on the undeclared reader')
        names = ('check_declared_reader_pair', '_check_declared_config', '_check_declared_carrier', '_owned_source',
                 '_checked_mechanics')
        with contextlib.ExitStack() as stack:
            for name in names:
                stack.enter_context(mock.patch.object(local_showdown, name, side_effect=refuse))
            for name in ('_check_declared_reader', '_check_installed_engine', '_check_installed_trackers',
                         '_check_tier2_tracker', '_check_investment_tracker', '_refuse_declared_bridge',
                         '_checked_declared_dex', '_cb_whitelist_key'):
                stack.enter_context(mock.patch.object(LocalShowdownEnv, name, side_effect=refuse))
            # the dex and the Choice Band whitelist come from exactly today's calls: the path-keyed dex cache of the
            # resolved root, and the whitelist cache keyed by the source hash
            dex_cache = stack.enter_context(mock.patch.object(local_showdown, 'load_showdown_dex_cached',
                                                              wraps=local_showdown.load_showdown_dex_cached))
            whitelist = stack.enter_context(mock.patch.object(local_showdown, 'cb_whitelist_for_source',
                                                              wraps=local_showdown.cb_whitelist_for_source))
            config = LocalShowdownConfig(**_reader_fields(contract, vocabulary))
            backend = _backend(contract, config)
            self.assertIs(backend.env._belief_set_source, load_gen3_randbat_source_cached(ROOT))
            self.assertIsNone(backend.env._declared_source)
            observation, _ = _play(backend)
            self.assertEqual(_opponent_belief(observation)['species'], 'Gengar')
            root = config.resolved_showdown_root()
            self.assertTrue(dex_cache.call_args_list)
            self.assertTrue(all(call == mock.call(root) for call in dex_cache.call_args_list))
            self.assertTrue(backend.env.tier2_residuals_active())
            whitelist.assert_called_once_with(backend.env._belief_set_source, local_showdown.load_showdown_dex_cached(root))
            env = LocalShowdownEnv(config)
            foreign = SimpleNamespace(belief_engine=PublicBattleBeliefEngine(format_id='gen3randombattle'),
                                      format_id='gen3randombattle', observation_format_id='gen3randombattle')
            with self.assertRaisesRegex(LocalShowdownError, 'Cannot restore before reset'):
                env.restore(foreign)
            # public_materialization_state and local snapshot restore on an undeclared reader never touch declared checks
            state = backend.env.public_materialization_state('p1')
            self.assertEqual(state.player_id, 'p1')
            snap = _snapshot_of(backend.env)
            backend.env._restore_local_snapshot_state(snap)
            backend.env.observe('p1')


@unittest.skipUnless(ROOT and DEC_ROOT, NEEDS_BOTH)
class DeclaredSourceReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pokezero.live_protocol_actor import ActorContract
        cls.tables = set_source.load(DEC, set_source_root=DEC_ROOT, mechanics_root=ROOT)
        cls.source = cls.tables.world.source
        cls.vocabulary = cls.tables.category_vocabulary
        cls.contract = ActorContract.for_set_source(DEC)
        cls.checkout = _verified(ROOT, cls.contract)

    def config(self, **overrides):
        fields = dict(_reader_fields(self.contract, self.vocabulary), set_source=DEC, set_source_tables=self.tables,
                      mechanics_checkout=self.checkout)
        return DeclaredSourceConfig(**dict(fields, **overrides))

    def with_source(self, source):
        return replace(self.tables, world=replace(self.tables.world, source=source))

    # (a) ------------------------------------------------------------------------------------------------------------
    def test_a_declared_env_reads_the_december_source_and_the_python_reader_accepts_it(self):
        from pokezero.live_protocol_actor import ActorContract
        config = self.config()
        env = LocalShowdownEnv(config)
        self.assertEqual(env._belief_set_source.metadata.source_hash, DEC_HASH)
        # its own copy of the carried source, rebuilt from the checked content, and bound to its belief engine
        self.assertIsNot(env._belief_set_source, self.source)
        self.assertEqual(set_source.source_payload_sha256(env._belief_set_source), set_source.source_payload_sha256(self.source))
        self.assertIs(env._belief_engine.set_source, env._belief_set_source)
        self.assertIsNone(env._process)
        contract = ActorContract.for_set_source(DEC)   # the champion's mechanics: the verified checkout's revision
        self.assertEqual(contract.belief_set_source_hash, DEC_HASH)
        backend = _backend(contract, config)
        self.assertEqual(backend.env._belief_set_source.metadata.source_hash, DEC_HASH)
        backend._check_namespace()
        _play(backend)
        backend.close()
        # the same config under another mechanics revision is refused (DeclaredMechanicsTests reads a second real root)
        with _registered(REV), self.assertRaisesRegex(SetSourceError, "verified mechanics checkout is at "
                                                      "f76228a1354b5d0f307ca2d16101294ad3a2308b, the contract's Showdown "
                                                      f"revision is {REV}"):
            _backend(ActorContract.for_set_source(DEC, mechanics_revision=REV), config)

    # (b) ------------------------------------------------------------------------------------------------------------
    def test_an_april_source_under_the_december_declaration_is_refused(self):
        from pokezero.randbat import load_gen3_randbat_source_cached
        april = load_gen3_randbat_source_cached(ROOT)
        self.assertNotEqual(april.metadata.source_hash, DEC_HASH)
        with self.assertRaisesRegex(SetSourceError, "the carried source's hash 'f5a5265143d423af' is not the lineage's 'c77b19b6990ed2e5'"):
            self.config(set_source_tables=self.with_source(april))

    def test_a_source_with_the_lineage_hash_and_other_content_is_refused(self):
        changed = replace(self.source, species_metadata=dict(self.source.species_metadata, pokezerotestspecies={}))
        self.assertEqual(changed.metadata.source_hash, DEC_HASH)
        with self.assertRaisesRegex(SetSourceError, r"the carried source's content \(its payload digest, recomputed\)"):
            self.config(set_source_tables=self.with_source(changed))

    def test_a_december_source_under_no_declaration_is_refused(self):
        from pokezero.live_protocol_actor import ActorContract
        for label, name in (('no name', None), ("the default's name", 'pinned'), ('a str-like name', UserString(DEC))):
            with self.subTest(name=label), self.assertRaisesRegex(SetSourceError, LINEAGE_REFUSAL):
                self.config(set_source=name)
        # The undeclared (April) contract refuses a declared reader, by name, before any encoder check.
        with self.assertRaisesRegex(SetSourceError, "the config declares set source 'sets-24c80eef', but the contract declares none"):
            _backend(ActorContract.for_set_source(None), self.config())

    def test_a_source_changed_in_place_after_construction_is_refused_at_use(self):
        config = self.config()
        variant = next(iter(self.source.universes.values())).variants[0]
        item = variant.item
        object.__setattr__(variant, 'item', 'pokezerotestitem')
        try:
            for label, use in (('the env', LocalShowdownEnv), ('the reader', _belief_source_of)):
                with self.subTest(at=label), self.assertRaisesRegex(SetSourceError, "the carried source's content"):
                    use(config)
        finally:
            object.__setattr__(variant, 'item', item)
        metadata = self.source.metadata
        object.__setattr__(metadata, 'source_hash', '0' * 16)
        try:
            with self.assertRaisesRegex(SetSourceError, "the carried source's hash '0000000000000000' is not the lineage's"):
                LocalShowdownEnv(config)
        finally:
            object.__setattr__(metadata, 'source_hash', DEC_HASH)
        restored = LocalShowdownEnv(config)._belief_set_source   # restored, it is read (and copied) again
        self.assertEqual(set_source.source_payload_sha256(restored), set_source.source_payload_sha256(self.source))

    def test_a_config_changed_in_place_after_construction_is_refused_at_use(self):
        from pokezero.randbat import load_gen3_randbat_source_cached
        april = self.with_source(load_gen3_randbat_source_cached(ROOT))
        changes = {'vars().update to April tables': lambda c: vars(c).update(set_source_tables=april),
                   'object.__setattr__ of the name': lambda c: object.__setattr__(c, 'set_source', None),
                   'object.__setattr__ of the flag': lambda c: object.__setattr__(c, 'set_belief_source', None),
                   're-initialisation without tables': lambda c: c.__init__(set_source=DEC, set_belief_source=True)}
        for label, change in changes.items():
            with self.subTest(change=label):
                config = self.config()
                try:
                    change(config)
                except SetSourceError:   # re-initialisation is refused by construction itself
                    pass
                with self.assertRaises(SetSourceError):
                    LocalShowdownEnv(config)

    def test_the_belief_set_source_must_be_enabled(self):
        for flag in (None, False):
            with self.subTest(set_belief_source=flag), self.assertRaisesRegex(SetSourceError, r'set_belief_source=True'):
                self.config(set_belief_source=flag)

    def test_only_the_carriers_set_source_load_returns_are_read(self):
        from pokezero.randbat import Gen3RandbatSource, RandbatSourceMetadata
        foreign_source = type('ForeignSource', (Gen3RandbatSource,), {})(
            self.source.metadata, self.source.universes, self.source.move_metadata, self.source.species_metadata)
        metadata = self.source.metadata
        foreign_metadata = type('ForeignMetadata', (RandbatSourceMetadata,), {})(
            *(getattr(metadata, field.name) for field in dataclasses.fields(metadata)))
        cases = {'tables of another type': (SimpleNamespace(world=self.tables.world), 'exactly the tables set_source.load returned'),
                 'a world of another type': (replace(self.tables, world=SimpleNamespace(source=self.source)), 'no search-table world'),
                 'a source of a subclass': (self.with_source(foreign_source),
                                            'the carried source is a ForeignSource, not exactly a Gen3RandbatSource'),
                 'metadata of a subclass': (self.with_source(replace(self.source, metadata=foreign_metadata)),
                                            'its metadata is a ForeignMetadata, not exactly a RandbatSourceMetadata')}
        for label, (tables, refusal) in cases.items():
            with self.subTest(carrier=label), self.assertRaisesRegex(SetSourceError, refusal):
                self.config(set_source_tables=tables)

    def test_the_category_vocabulary_must_be_the_lineages(self):
        from pokezero.category_vocab import CategoryVocabulary
        v = self.vocabulary
        for label, vocabulary in (('none (the env would build it from the mechanics checkout)', None),
                                  ('one row short', CategoryVocabulary(tuple(v.tokens[:-1]), v.oov_buckets, dict(v.aliases))),
                                  ('fewer spare rows', CategoryVocabulary(tuple(v.tokens), v.oov_buckets - 1, dict(v.aliases)))):
            with self.subTest(vocabulary=label), self.assertRaisesRegex(SetSourceError, "category vocabulary is not the lineage's"):
                self.config(category_vocab=vocabulary)

    def test_a_subclass_with_the_right_fields_is_refused_at_use(self):
        made = object.__new__(_Subclass)
        for name, value in dict(_reader_fields(self.contract, self.vocabulary), set_source=DEC,
                                set_source_tables=self.tables, mechanics_checkout=self.checkout).items():
            object.__setattr__(made, name, value)
        with self.assertRaisesRegex(SetSourceError, 'exactly a DeclaredSourceConfig'):
            LocalShowdownEnv(made)

    # Finding 1: the lookup the reader actually uses ---------------------------------------------------------------
    def test_a_substituted_alias_is_refused(self):
        v = self.vocabulary
        alias, base = next(iter(v.aliases.items()))
        other = next(token for token in v.tokens if token.split(':')[0] == base.split(':')[0] and token != base)
        substituted = type(v)(tuple(v.tokens), v.oov_buckets, dict(v.aliases, **{alias: other}))
        # the tokens digest and the size the old check compared are the lineage's; the full binding is not
        from pokezero.live_protocol_actor import _vocab_sha
        self.assertEqual((_vocab_sha(substituted), substituted.size), (_vocab_sha(v), v.size))
        self.assertNotEqual(substituted.encode(alias), v.encode(alias))
        with self.assertRaisesRegex(SetSourceError, r"the config's category vocabulary is not the lineage's \(identities"):
            self.config(category_vocab=substituted)
        # and after construction, through the real reader's ingest and observation
        backend = _backend(self.contract, self.config())
        backend.env.config.category_vocab.aliases[alias] = other
        with self.assertRaisesRegex(SetSourceError, "the config's category vocabulary is not the lineage's"):
            backend.ingest(_lines())
        with self.assertRaisesRegex(SetSourceError, "the config's category vocabulary is not the lineage's"):
            backend.env.observe('p1')

    def test_a_redirected_lookup_row_is_refused(self):
        from pokezero.live_protocol_actor import _vocab_sha
        redirected = _redirected(_copy(self.vocabulary))
        self.assertEqual((_vocab_sha(redirected), redirected.size), (_vocab_sha(self.vocabulary), self.vocabulary.size))
        with self.assertRaisesRegex(SetSourceError, "the category vocabulary's lookup is not the one its rows and aliases define"):
            self.config(category_vocab=redirected)
        backend = _backend(self.contract, self.config())
        _redirected(backend.env.config.category_vocab)
        with self.assertRaisesRegex(SetSourceError, "lookup is not the one its rows and aliases define"):
            backend.ingest(_lines())
        with self.assertRaisesRegex(SetSourceError, "lookup is not the one its rows and aliases define"):
            backend.env.observe('p1')

    def test_a_moved_spare_row_offset_is_refused(self):
        moved = _copy(self.vocabulary)
        object.__setattr__(moved, '_oov_offset', moved._oov_offset - 1)
        with self.assertRaisesRegex(SetSourceError, "lookup is not the one its rows and aliases define"):
            self.config(category_vocab=moved)
        backend = _backend(self.contract, self.config())
        lines = _lines()
        backend.ingest(lines)
        vocabulary = backend.env.config.category_vocab
        object.__setattr__(vocabulary, '_oov_offset', vocabulary._oov_offset - 1)
        with self.assertRaisesRegex(SetSourceError, "lookup is not the one its rows and aliases define"):
            backend.encode(SimpleNamespace(own_request_line=lines[-1]))

    def test_the_config_holds_its_own_vocabulary_so_a_later_change_to_the_callers_never_reaches_the_reader(self):
        callers = _copy(self.vocabulary)
        config = self.config(category_vocab=callers)
        self.assertIsNot(config.category_vocab, callers)
        reference, _ = _play(_backend(self.contract, self.config()))
        backend = _backend(self.contract, config)
        _redirected(callers)
        callers.aliases.clear()
        observation, _ = _play(backend)
        _same_observation(self, observation, reference)

    # Finding 2: a matching source hash is not a declaration ---------------------------------------------------------
    def test_the_reviewers_probe_an_ordinary_config_with_a_matching_cached_source_is_refused(self):
        from pokezero.live_protocol_actor import ActorContract
        from pokezero.randbat import load_gen3_randbat_source_cached
        cached = load_gen3_randbat_source_cached(ROOT)   # the shared cached object a plain env reads
        plain = LocalShowdownConfig(**_reader_fields(self.contract, self.vocabulary))
        held = cached.metadata.source_hash
        object.__setattr__(cached.metadata, 'source_hash', DEC_HASH)
        try:
            # the probe's precondition: the plain env reads a source whose metadata carries the lineage's hash
            self.assertEqual(LocalShowdownEnv(plain)._belief_set_source.metadata.source_hash, DEC_HASH)
            with self.assertRaisesRegex(SetSourceError, "the contract declares set source 'sets-24c80eef', so the "
                                        "reader's config must be exactly a DeclaredSourceConfig, not LocalShowdownConfig"):
                _backend(ActorContract.for_set_source(DEC), plain)
        finally:
            object.__setattr__(cached.metadata, 'source_hash', held)

    def test_a_declared_reader_needs_the_declaration_on_both_sides(self):
        from pokezero.live_protocol_actor import ActorContract
        with self.assertRaisesRegex(SetSourceError, "the config declares set source 'sets-24c80eef', but the contract declares none"):
            _backend(ActorContract.for_set_source(None), self.config())
        backend = _backend(self.contract, self.config())
        backend.ingest(_lines())
        for label, change, refusal in (
                ('the config swapped for a plain one', lambda b: setattr(b.env, 'config', LocalShowdownConfig(
                    **_reader_fields(self.contract, self.vocabulary))), 'must be exactly a DeclaredSourceConfig'),
                ("the config's name changed in place", lambda b: object.__setattr__(b.env.config, 'set_source', 'pinned'),
                 LINEAGE_REFUSAL)):
            with self.subTest(change=label):
                config = backend.env.config
                change(backend)
                try:
                    with self.assertRaisesRegex(SetSourceError, refusal):
                        backend.ingest(['|'])
                    with self.assertRaisesRegex(SetSourceError, refusal):
                        backend.env.observe('p1')
                finally:
                    backend.env.config = config
                    object.__setattr__(config, 'set_source', DEC)
        backend.env.observe('p1')   # restored, it is read again

    def test_a_contract_declaring_another_lineage_is_refused_even_with_identical_identities(self):
        from types import MappingProxyType
        from pokezero.live_protocol_actor import ActorContract
        record = set_source.lineage(DEC)
        twin = record._replace(pin='sets-twin', lineage='randbat-twin-1')   # the same source, vocabulary and size
        with mock.patch.object(set_source, 'LINEAGES', MappingProxyType(dict(set_source.LINEAGES, **{'sets-twin': twin}))):
            contract = ActorContract.for_set_source('sets-twin')
            self.assertEqual((contract.belief_set_source_hash, contract.category_vocab_sha256, contract.categorical_vocab_size),
                             (self.contract.belief_set_source_hash, self.contract.category_vocab_sha256,
                              self.contract.categorical_vocab_size))
            with self.assertRaisesRegex(SetSourceError, "the config declares set source 'sets-24c80eef', the contract 'sets-twin'"):
                _backend(contract, self.config())

    def test_an_inconsistent_carried_lineage_or_pin_label_is_refused(self):
        record = self.tables.lineage
        other = record._replace(lineage='randbat-24c80eef-2')
        world = self.tables.world
        cases = {'another lineage record': (replace(self.tables, lineage=other), "lineage record is not the registered lineage"),
                 'no lineage record': (replace(self.tables, lineage=None), "lineage record is not the registered lineage"),
                 'a pin of another name': (replace(self.tables, world=replace(world, pin=replace(world.pin, name='sets-f5a52651'))),
                                           "search-table pin is not the registered pin 'sets-24c80eef'"),
                 'a pin with a str-like field': (replace(self.tables, world=replace(world, pin=replace(
                     world.pin, source_hash=UserString(DEC_HASH)))), "search-table pin is not the registered pin"),
                 'a pin of another type': (replace(self.tables, world=replace(world, pin=SimpleNamespace(**vars(world.pin)))),
                                           "search-table pin is not the registered pin")}
        for label, (tables, refusal) in cases.items():
            with self.subTest(carrier=label), self.assertRaisesRegex(SetSourceError, refusal):
                self.config(set_source_tables=tables)

    # Finding 3: the reader reads its own checked copy ---------------------------------------------------------------
    def test_a_species_universe_subclass_with_the_same_payload_is_refused(self):
        from pokezero.randbat import Gen3RandbatSpeciesUniverse, Gen3RandbatVariant
        Silent = type('SilentUniverse', (Gen3RandbatSpeciesUniverse,), {'filter_variants': lambda self, **_: ()})
        key = 'gengar'
        held = self.source.universes[key]
        silent = Silent(held.species, held.level, held.variants)
        source = replace(self.source, universes=dict(self.source.universes, **{key: silent}))
        self.assertEqual(set_source.source_payload_sha256(source), self.tables.lineage.source_payload_sha256)
        self.assertNotEqual(silent.filter_variants(), held.filter_variants())
        with self.assertRaisesRegex(SetSourceError, "its species universe 'gengar' is a SilentUniverse, not exactly a "
                                    "Gen3RandbatSpeciesUniverse"):
            self.config(set_source_tables=self.with_source(source))
        Variant = type('MatchingVariant', (Gen3RandbatVariant,), {'matches': lambda self, **_: True})
        variants = tuple(Variant(*(getattr(v, f.name) for f in dataclasses.fields(v))) for v in held.variants)
        source = replace(self.source, universes=dict(self.source.universes, **{key: replace(held, variants=variants)}))
        self.assertEqual(set_source.source_payload_sha256(source), self.tables.lineage.source_payload_sha256)
        with self.assertRaisesRegex(SetSourceError, "a variant of its species universe 'gengar' is a MatchingVariant"):
            self.config(set_source_tables=self.with_source(source))
        extra = replace(held)
        object.__setattr__(extra, 'filter_variants', lambda **_: ())
        source = replace(self.source, universes=dict(self.source.universes, **{key: extra}))
        with self.assertRaisesRegex(SetSourceError, r"carries attributes beyond its fields: \['filter_variants'\]"):
            self.config(set_source_tables=self.with_source(source))

    def test_a_change_to_the_callers_source_after_construction_never_reaches_ingest_or_observation(self):
        reference, _ = _play(_backend(self.contract, self.config()))
        backend = _backend(self.contract, self.config())
        variants = self.source.universes['gengar'].variants
        items = [variant.item for variant in variants]
        for variant in variants:
            object.__setattr__(variant, 'item', 'Choice Band')
        try:
            observation, _ = _play(backend)
        finally:
            for variant, item in zip(variants, items):
                object.__setattr__(variant, 'item', item)
        _same_observation(self, observation, reference)
        self.assertNotEqual(_opponent_belief(observation)['possible_items'], ['Choice Band'])

    def test_the_owned_source_changed_in_place_is_refused_at_ingest_and_observation(self):
        for at in ('ingest', 'observation'):
            with self.subTest(at=at):
                backend = _backend(self.contract, self.config())
                lines = _lines()
                if at == 'observation':
                    backend.ingest(lines)
                variant = backend.env._belief_set_source.universes['gengar'].variants[0]
                object.__setattr__(variant, 'item', 'Choice Band')
                use = (lambda: backend.ingest(lines)) if at == 'ingest' else (lambda: backend.env.observe('p1'))
                with self.assertRaisesRegex(SetSourceError, r"the carried source's content \(its payload digest, recomputed\)"):
                    use()
                if at == 'observation':
                    with self.assertRaisesRegex(SetSourceError, "the carried source's content"):
                        backend.encode(SimpleNamespace(own_request_line=lines[-1]))

    def test_a_belief_engine_or_env_reading_another_source_is_refused_at_use(self):
        for label, change in (('the belief engine', lambda env: setattr(env._belief_engine, 'set_source', self.source)),
                              ('the env', lambda env: setattr(env, '_belief_set_source', self.source)),
                              ('the recorded source', lambda env: setattr(env, '_declared_source', None))):
            with self.subTest(rebound=label):
                backend = _backend(self.contract, self.config())
                change(backend.env)   # the caller's source: the same content, but not the copy the env checked
                with self.assertRaisesRegex(SetSourceError, 'the env no longer reads the source it was built with'):
                    backend.ingest(_lines())
                with self.assertRaisesRegex(SetSourceError, 'the env no longer reads the source it was built with'):
                    backend.env.observe('p1')

    def test_materialization_and_restore_refuse_a_belief_engine_on_another_source_before_installing_it(self):
        from pokezero.belief import PublicBattleBeliefEngine
        env = LocalShowdownEnv(self.config())
        foreign = SimpleNamespace(belief_engine=PublicBattleBeliefEngine(format_id='gen3randombattle', set_source=self.source))
        engine, parser = env._belief_engine, env._parser
        uses = {'materialize_public_world': lambda s: env.materialize_public_world(state=s, start_override=None, seed=1),
                'restore': env.restore, 'restore_search_snapshot': env.restore_search_snapshot,
                'step_from_search_snapshot': lambda s: env.step_from_search_snapshot(s, {}),
                '_restore_local_snapshot_state': env._restore_local_snapshot_state}
        for label, use in uses.items():
            with self.subTest(path=label):
                with self.assertRaisesRegex(SetSourceError, "would install a belief engine that does not read this env's "
                                            "own declared source"):
                    use(foreign)
                self.assertIs(env._belief_engine, engine)
                self.assertIs(env._parser, parser)
                # the env's own engine passes this check and reaches the path's own first refusal
                own = SimpleNamespace(belief_engine=engine.clone())
                if label != '_restore_local_snapshot_state':
                    with self.assertRaises(Exception) as caught:
                        use(own)
                    self.assertNotIsInstance(caught.exception, SetSourceError)
        env._belief_set_source = self.source
        with self.assertRaisesRegex(SetSourceError, 'the env no longer reads the source it was built with'):
            env.materialize_scenario_state(scenario_state={})

    # Pressure ---------------------------------------------------------------------------------------------------------
    def test_pressure_witness_on_the_declared_source_the_reader_reads(self):
        from pokezero import own_moves
        from pokezero.randbat import load_gen3_randbat_source_cached
        env = LocalShowdownEnv(self.config())
        december = env._belief_set_source
        april = LocalShowdownEnv(LocalShowdownConfig(showdown_root=ROOT, set_belief_source=True))._belief_set_source
        self.assertIs(april, load_gen3_randbat_source_cached(ROOT))
        always = frozenset(("absol", "articuno", "deoxys", "deoxysattack", "deoxysdefense", "deoxysspeed", "dusclops",
                            "entei", "hooh", "lugia", "mewtwo", "moltres", "raikou", "suicune", "zapdos"))
        self.assertEqual(_always_pressure(december), always)
        self.assertEqual(_always_pressure(april), always)
        self.assertEqual(len(_possible_pressure(december)), 15)
        self.assertEqual(len(_possible_pressure(april)), 16)
        self.assertEqual(_possible_pressure(april) - _possible_pressure(december), {'aerodactyl'})
        self.assertEqual({v.ability for v in december.universes['aerodactyl'].variants}, {'Rock Head'})
        self.assertEqual({v.ability for v in april.universes['aerodactyl'].variants}, {'Pressure', 'Rock Head'})
        # what the reader uses: the switch-line ability of every species of the declared source, with the always-Pressure
        # species the reader takes from that source (own_moves.pressure_species; there is no module constant)
        species = own_moves.pressure_species(december)
        public = {key for key, universe in december.universes.items()
                  if own_moves.switch_in_ability(f'{universe.species}, L80', pressure_species=species) == 'pressure'}
        self.assertEqual(public, _always_pressure(december))
        self.assertEqual(own_moves.switch_in_ability('Aerodactyl, L80', pressure_species=species), '')

    def test_own_moves_always_pressure_species_are_the_declared_sources(self):
        # own_moves keeps no Pressure constant: the declared reader's own-move history takes the always-Pressure species
        # from the declared source it reads (own_moves.pressure_species), so there is no constant left to compare.
        from pokezero import own_moves
        self.assertFalse(hasattr(own_moves, 'PRESSURE_SPECIES'))
        backend = _backend(self.contract, self.config())
        species = own_moves.pressure_species(backend.env._belief_set_source)
        self.assertIs(type(species), frozenset)
        self.assertIn('absol', species)
        self.assertNotIn('aerodactyl', species)
        backend.ingest(_lines())

    # (d) ------------------------------------------------------------------------------------------------------------
    def test_an_undeclared_env_still_refuses_a_december_contract(self):
        from pokezero.live_protocol_actor import ActorContract
        plain = LocalShowdownConfig(**_reader_fields(self.contract, self.vocabulary))
        with _registered(REV):
            for label, contract in (("the champion's mechanics", ActorContract.for_set_source(DEC)),
                                    ('a registered mechanics revision', ActorContract.for_set_source(DEC, mechanics_revision=REV))):
                with self.subTest(mechanics=label):
                    for config in (plain, replace(plain, category_vocab=None)):
                        with self.assertRaisesRegex(SetSourceError, "the contract declares set source 'sets-24c80eef', so "
                                                    "the reader's config must be exactly a DeclaredSourceConfig, not "
                                                    "LocalShowdownConfig"):
                            _backend(contract, config)


@unittest.skipUnless(ROOT and DEC_ROOT, NEEDS_BOTH)
class DeclaredMechanicsTests(unittest.TestCase):
    """Finding 4: a declared reader's root and dex are its VERIFIED mechanics checkout's, consumed at every use, on two
    real checkouts at different Showdown revisions (the default pin's, the champion's mechanics; and 24c80eef's,
    registered here as a stand-in declarable mechanics revision)."""

    @classmethod
    def setUpClass(cls):
        from pokezero.live_protocol_actor import ActorContract
        cls.enterClassContext(_registered(DEC_COMMIT))
        cls.tables = set_source.load(DEC, set_source_root=DEC_ROOT, mechanics_root=ROOT)
        cls.vocabulary = cls.tables.category_vocabulary
        cls.april = ActorContract.for_set_source(DEC)                                  # the champion's mechanics
        cls.december = ActorContract.for_set_source(DEC, mechanics_revision=DEC_COMMIT)  # 24c80eef's mechanics
        cls.pin = _verified(ROOT, cls.april)
        cls.dec = _verified(DEC_ROOT, cls.december)

    def config(self, checkout, *, contract=None, **overrides):
        fields = dict(_reader_fields(self.april if contract is None else contract, self.vocabulary), showdown_root=None,
                      set_source=DEC, set_source_tables=self.tables, mechanics_checkout=checkout)
        return DeclaredSourceConfig(**dict(fields, **overrides))

    def test_a_declared_reader_consumes_its_own_verified_checkouts_dex_on_two_real_roots(self):
        from pathlib import Path
        from pokezero.declared_binding import dex_sha256
        self.assertNotEqual(Path(self.pin.root), Path(self.dec.root))
        self.assertNotEqual(self.pin.revision, self.dec.revision)
        roots = {}
        for label, checkout, contract in (('pin', self.pin, self.april), ('24c80eef', self.dec, self.december)):
            with self.subTest(root=label), mock.patch('pokezero.local_showdown.load_showdown_dex_cached',
                                                      side_effect=AssertionError('the path-keyed dex cache was read')):
                backend = _backend(contract, self.config(checkout, contract=contract))
                env = backend.env
                self.assertEqual(env.config.resolved_showdown_root(), Path(checkout.root))
                self.assertEqual(dex_sha256(env._declared_dex), checkout.identity()['dex_sha256'])
                self.assertIs(env._mechanics_dex(env.config.resolved_showdown_root()), env._declared_dex)
                observation, _ = _play(backend)
                roots[label] = (env.config.resolved_showdown_root(), dex_sha256(env._declared_dex))
                self.assertEqual(_opponent_belief(observation)['species'], 'Gengar')
        self.assertNotEqual(roots['pin'][0], roots['24c80eef'][0])

    def test_a_checkout_at_another_revision_than_the_contract_is_refused(self):
        for label, checkout, contract in (('the pin under 24c80eef mechanics', self.pin, self.december),
                                          ("24c80eef under the champion's mechanics", self.dec, self.april)):
            with self.subTest(case=label), self.assertRaisesRegex(
                    SetSourceError, f"verified mechanics checkout is at {checkout.revision}, the contract's Showdown "
                                    f"revision is {contract.showdown_revision}"):
                _backend(contract, self.config(checkout, contract=contract))
        # changed after construction: another verified checkout swapped into the config is refused at use
        backend = _backend(self.april, self.config(self.pin))
        object.__setattr__(backend.env.config, 'mechanics_checkout', self.dec)
        with self.assertRaisesRegex(SetSourceError, 'verified mechanics checkout is at'):
            backend.ingest(_lines())
        with self.assertRaisesRegex(SetSourceError, 'another mechanics checkout than the verified one this env was built with'):
            backend.env.observe('p1')

    def test_cross_convention_masks_on_genuine_verified_checkout_are_refused(self):
        # Genuine verified checkout, declared config and source, with ONLY feature_masks from the opposite convention.
        for label, checkout, contract, mask_contract in (
                ('December contract with April masks', self.dec, self.december, self.april),
                ('April contract with December masks', self.pin, self.april, self.december)):
            with self.subTest(case=label):
                with self.assertRaisesRegex(ValueError, r'^Python encoder contract differs$'):
                    _backend(contract, self.config(checkout, contract=mask_contract))

    def test_a_wrong_or_unverified_root_is_refused(self):
        with self.assertRaisesRegex(SetSourceError, "showdown_root .* is not its verified mechanics checkout's root"):
            self.config(self.pin, showdown_root=DEC_ROOT)
        for label, checkout in (('none', None), ('a copy', dataclasses.replace(self.pin)),
                                ('a stand-in', SimpleNamespace(**{f.name: getattr(self.pin, f.name)
                                                                  for f in dataclasses.fields(self.pin)}))):
            with self.subTest(checkout=label), self.assertRaisesRegex(SetSourceError, 'needs its verified mechanics checkout'):
                self.config(checkout)
        backend = _backend(self.april, self.config(self.pin))
        object.__setattr__(backend.env.config, 'showdown_root', DEC_ROOT)
        with self.assertRaisesRegex(SetSourceError, "is not its verified mechanics checkout's root"):
            backend.ingest(_lines())
        with self.assertRaisesRegex(SetSourceError, "is not its verified mechanics checkout's root"):
            backend.env.config.resolved_showdown_root()

    def test_a_changed_environment_never_moves_the_declared_root_or_dex(self):
        from pathlib import Path
        reference, _ = _play(_backend(self.april, self.config(self.pin)))
        with mock.patch.dict(os.environ, POKEZERO_SHOWDOWN_ROOT=DEC_ROOT):
            backend = _backend(self.april, self.config(self.pin))
            self.assertEqual(backend.env.config.resolved_showdown_root(), Path(self.pin.root))
            observation, _ = _play(backend)
        _same_observation(self, observation, reference)

    def test_a_stale_path_keyed_dex_cache_is_never_read_and_a_changed_own_dex_is_refused(self):
        from pokezero.dex import load_showdown_dex
        reference, _ = _play(_backend(self.april, self.config(self.pin)))
        stale = load_showdown_dex(DEC_ROOT)   # another checkout's dex, cached under this checkout's path
        with mock.patch('pokezero.local_showdown.load_showdown_dex_cached', return_value=stale) as cached:
            observation, _ = _play(_backend(self.april, self.config(self.pin)))
        cached.assert_not_called()
        _same_observation(self, observation, reference)
        backend = _backend(self.april, self.config(self.pin))
        lines = _lines()
        backend.ingest(lines)
        move = next(iter(backend.env._declared_dex.moves.values()))
        object.__setattr__(move, 'base_power', move.base_power + 1)
        with self.assertRaisesRegex(SetSourceError, "the env's mechanics dex is not the verified checkout's"):
            backend.ingest(['|'])
        with self.assertRaisesRegex(SetSourceError, "the env's mechanics dex is not the verified checkout's"):
            backend.encode(SimpleNamespace(own_request_line=lines[-1]))
        with self.assertRaisesRegex(SetSourceError, "the env's mechanics dex is not the verified checkout's"):
            backend.env._mechanics_dex(backend.env.config.resolved_showdown_root())

    def test_the_choice_band_whitelist_is_keyed_by_source_and_dex(self):
        from pokezero import local_showdown
        from pokezero.declared_binding import dex_sha256
        keys = {}
        with mock.patch('pokezero.local_showdown.cb_whitelist_for_source',
                        side_effect=AssertionError('the source-hash-keyed cache was read')):
            for label, checkout, contract in (('pin', self.pin, self.april), ('24c80eef', self.dec, self.december)):
                env = _backend(contract, self.config(checkout, contract=contract)).env
                dex = env._mechanics_dex(env.config.resolved_showdown_root())
                key = env._cb_whitelist_key(dex)
                self.assertEqual(key, (self.tables.lineage.source_payload_sha256, dex_sha256(dex)))
                whitelist = env._cb_whitelist(dex)
                self.assertIs(local_showdown._DECLARED_CB_WHITELISTS[key], whitelist)
                with self.assertRaises(TypeError):
                    whitelist['pokezerotest'] = frozenset()
                keys[label] = key
                with self.assertRaisesRegex(SetSourceError, "only from this env's own source and checked dex"):
                    env._cb_whitelist(dataclasses.replace(dex))
                variant = env._belief_set_source.universes['gengar'].variants[0]
                item = variant.item
                object.__setattr__(variant, 'item', 'Choice Band')
                try:
                    with self.assertRaisesRegex(SetSourceError, r"the carried source's content \(its payload digest"):
                        env._cb_whitelist_key(dex)
                finally:
                    object.__setattr__(variant, 'item', item)
        self.assertEqual(keys['pin'][0], keys['24c80eef'][0])
        self.assertEqual(keys['pin'][1], dex_sha256(self.pin.dex))
        self.assertEqual(keys['24c80eef'][1], dex_sha256(self.dec.dex))

    def test_the_engine_stacks_simulator_revision_must_be_the_verified_checkouts(self):
        backend = _backend(self.april, self.config(self.pin))
        backend.env._simulator_revision = DEC_COMMIT
        with self.assertRaisesRegex(SetSourceError, f"replays simulator revision '{DEC_COMMIT}', not its verified "
                                                    f"mechanics checkout's {self.pin.revision}"):
            backend.ingest(_lines())
        backend.env._simulator_revision = self.pin.revision
        _play(backend)

    # Restored trackers, repeated ingest/observe, Node bridge refusal, cross-env materialization ---------------------
    def test_restored_trackers_from_other_mechanics_or_substituted_inputs_are_refused_before_installation(self):
        from pokezero.investment import InvestmentLiveTracker
        from pokezero.local_showdown import SnapshotAnnotationCache
        from pokezero.tier2 import Tier2LiveTracker
        backend_pin = _backend(self.april, self.config(self.pin))
        backend_dec = _backend(self.december, self.config(self.dec, contract=self.december))
        _play(backend_pin)
        _play(backend_dec)
        env = backend_pin.env
        self.assertIn('p1', env._tier2_trackers)
        self.assertIn('p1', env._investment_trackers)
        snap_pin = _snapshot_of(env)
        snap_dec = _snapshot_of(backend_dec.env)
        # tracker clones carrying substituted dex / whitelist / subclasses
        t2_other_dex = snap_pin.annotation_cache.tier2_trackers['p1'].clone()
        t2_other_dex._dex = dataclasses.replace(env._declared_dex)
        t2_other_wl = snap_pin.annotation_cache.tier2_trackers['p1'].clone()
        t2_other_wl._whitelist = dict(t2_other_wl._whitelist)
        inv_other_dex = snap_pin.annotation_cache.investment_trackers['p1'].clone()
        inv_other_dex._dex = self.dec.dex
        T2Sub = type('ForeignTier2', (Tier2LiveTracker,), {})
        t2_sub = T2Sub.__new__(T2Sub)
        t2_sub.__dict__.update(snap_pin.annotation_cache.tier2_trackers['p1'].__dict__)
        InvSub = type('ForeignInvestment', (InvestmentLiveTracker,), {})
        inv_sub = InvSub.__new__(InvSub)
        inv_sub.__dict__.update(snap_pin.annotation_cache.investment_trackers['p1'].__dict__)
        cases = (
            ('trackers from another mechanics checkout', snap_dec.annotation_cache,
             "Tier-2 tracker whose dex is not this env's verified mechanics dex"),
            ('Tier-2 tracker with detached dex copy',
             SnapshotAnnotationCache(tier2_trackers={'p1': t2_other_dex},
                                     investment_trackers=snap_pin.annotation_cache.investment_trackers),
             "Tier-2 tracker whose dex is not this env's verified mechanics dex"),
            ('Tier-2 tracker with substituted whitelist',
             SnapshotAnnotationCache(tier2_trackers={'p1': t2_other_wl},
                                     investment_trackers=snap_pin.annotation_cache.investment_trackers),
             "Tier-2 tracker whose Choice Band whitelist is not this env's declared whitelist"),
            ('investment tracker with other mechanics dex',
             SnapshotAnnotationCache(tier2_trackers=snap_pin.annotation_cache.tier2_trackers,
                                     investment_trackers={'p1': inv_other_dex}),
             "investment tracker whose dex is not this env's verified mechanics dex"),
            ('Tier-2 tracker subclass',
             SnapshotAnnotationCache(tier2_trackers={'p1': t2_sub},
                                     investment_trackers=snap_pin.annotation_cache.investment_trackers),
             'not exactly a Tier2LiveTracker'),
            ('investment tracker subclass',
             SnapshotAnnotationCache(tier2_trackers=snap_pin.annotation_cache.tier2_trackers,
                                     investment_trackers={'p1': inv_sub}),
             'not exactly an InvestmentLiveTracker'),
            ('non-SnapshotAnnotationCache object',
             SimpleNamespace(tier2_trackers={}, investment_trackers={}),
             'not exactly a SnapshotAnnotationCache'),
        )
        before_engine, before_parser = env._belief_engine, env._parser
        before_t2, before_inv = dict(env._tier2_trackers), dict(env._investment_trackers)
        before_lines = list(env._lines)
        restore_paths = (
            ('_restore_local_snapshot_state', env._restore_local_snapshot_state),
            ('restore', env.restore),
            ('restore_search_snapshot', env.restore_search_snapshot),
            ('step_from_search_snapshot', lambda s: env.step_from_search_snapshot(s, {})),
        )
        for label, cache, refusal in cases:
            bad = replace(snap_pin, annotation_cache=cache, battle_id='tampered-battle')
            for path_name, use in restore_paths:
                with self.subTest(case=label, path=path_name):
                    with self.assertRaisesRegex(SetSourceError, refusal):
                        use(bad)
                    self.assertEqual(env._battle_id, 'declared-reader')
                    self.assertIs(env._belief_engine, before_engine)
                    self.assertIs(env._parser, before_parser)
                    self.assertEqual(env._tier2_trackers, before_t2)
                    self.assertEqual(env._investment_trackers, before_inv)
                    self.assertEqual(env._lines, before_lines)
        # cached tracker reuse also refuses a substituted dex or whitelist before returning the cached tracker
        env._tier2_trackers['p1']._dex = self.dec.dex
        with self.assertRaisesRegex(SetSourceError, "cached Tier-2 tracker.*dex is not this env's verified mechanics dex"):
            env.observe('p1')
        env._tier2_trackers['p1']._dex = env._declared_dex
        env._tier2_trackers['p1']._whitelist = dict(env._tier2_trackers['p1']._whitelist)
        with self.assertRaisesRegex(SetSourceError, "cached Tier-2 tracker.*whitelist is not this env's declared whitelist"):
            env.observe('p1')
        env._tier2_trackers['p1']._whitelist = env._cb_whitelist(env._declared_dex)
        env._investment_trackers['p1']._dex = self.dec.dex
        with self.assertRaisesRegex(SetSourceError, "cached investment tracker.*dex is not this env's verified mechanics dex"):
            env.observe('p1')

    def test_valid_snapshot_restore_then_continued_ingest_and_observation_succeeds(self):
        backend = _backend(self.april, self.config(self.pin))
        lines1 = _lines()
        backend.ingest(lines1)
        obs1, _ = backend.encode(SimpleNamespace(own_request_line=lines1[-1]))
        env = backend.env
        self.assertIn('p1', env._tier2_trackers)
        self.assertIn('p1', env._investment_trackers)
        snap = _snapshot_of(env)
        # advance to turn 2
        lines2 = _turn_two()
        backend.ingest(lines2)
        obs2, _ = backend.encode(SimpleNamespace(own_request_line=lines2[-1]))
        self.assertIn('Thunderbolt', _opponent_belief(obs2)['revealed_moves'])
        # restore turn 1 snapshot into the declared reader
        env._restore_local_snapshot_state(snap)
        self.assertIsNot(env._tier2_trackers['p1'], snap.annotation_cache.tier2_trackers['p1'])
        self.assertIs(env._tier2_trackers['p1']._dex, env._declared_dex)
        self.assertIs(env._tier2_trackers['p1']._whitelist, env._cb_whitelist(env._declared_dex))
        self.assertIs(env._investment_trackers['p1']._dex, env._declared_dex)
        obs1_restored, _ = backend.encode(SimpleNamespace(own_request_line=lines1[-1]))
        _same_observation(self, obs1_restored, obs1)
        # continue ingest and observation after restore across multiple turns
        backend.ingest(lines2)
        obs2_after, _ = backend.encode(SimpleNamespace(own_request_line=lines2[-1]))
        _same_observation(self, obs2_after, obs2)
        lines3 = _turn_three()
        backend.ingest(lines3)
        obs3, _ = backend.encode(SimpleNamespace(own_request_line=lines3[-1]))
        self.assertIn('Thunderbolt', _opponent_belief(obs3)['revealed_moves'])

    def test_repeated_ingest_and_observation_cycles_recheck_source_and_dex(self):
        backend = _backend(self.april, self.config(self.pin))
        # three valid ingest/observe cycles
        for turn_lines in (_lines(), _turn_two(), _turn_three()):
            backend.ingest(turn_lines)
            obs, _ = backend.encode(SimpleNamespace(own_request_line=turn_lines[-1]))
            self.assertEqual(_opponent_belief(obs)['species'], 'Gengar')
        # mutate owned source between cycles -> refused at next ingest and observation
        variant = backend.env._belief_set_source.universes['gengar'].variants[0]
        held_item = variant.item
        object.__setattr__(variant, 'item', 'Choice Band')
        try:
            with self.assertRaisesRegex(SetSourceError, "the carried source's content"):
                backend.ingest(['|turn|4'])
            with self.assertRaisesRegex(SetSourceError, "the carried source's content"):
                backend.env.observe('p1')
        finally:
            object.__setattr__(variant, 'item', held_item)
        # once restored, cycle 4 succeeds
        req4 = _turn_three()[-1]
        backend.ingest(['|turn|4', req4])
        backend.encode(SimpleNamespace(own_request_line=req4))
        # mutate owned dex between cycles -> refused at next ingest and observation
        move = next(iter(backend.env._declared_dex.moves.values()))
        held_bp = move.base_power
        object.__setattr__(move, 'base_power', held_bp + 1)
        try:
            with self.assertRaisesRegex(SetSourceError, "the env's mechanics dex is not the verified checkout's"):
                backend.ingest(['|turn|5'])
            with self.assertRaisesRegex(SetSourceError, "the env's mechanics dex is not the verified checkout's"):
                backend.encode(SimpleNamespace(own_request_line=req4))
            with self.assertRaisesRegex(SetSourceError, "the env's mechanics dex is not the verified checkout's"):
                backend.env.observe('p1')
        finally:
            object.__setattr__(move, 'base_power', held_bp)

    def test_simulator_owning_node_operations_are_refused_by_name_on_a_declared_carrier(self):
        import shutil, subprocess
        env = LocalShowdownEnv(self.config(self.pin))
        before_engine, before_parser, before_lines = env._belief_engine, env._parser, list(env._lines)
        ops = (
            ('_start_bridge', env._start_bridge),
            ('_validate_runtime', env._validate_runtime),
            ('reset', lambda: env.reset(seed=1)),
            ('reset_with_start_override', lambda: env.reset_with_start_override(
                seed=1, start_override=SimpleNamespace(format_id='gen3randombattle', observation_format_id=None))),
            ('generate_scenario_team', lambda: env.generate_scenario_team(seed=1)),
            ('generate_reference_set', lambda: env.generate_reference_set(seed=1, species='Gengar')),
        )
        with mock.patch.object(subprocess, 'Popen', side_effect=AssertionError('Node was launched')), \
                mock.patch.object(shutil, 'which', side_effect=AssertionError('Node was resolved from PATH')):
            for label, call in ops:
                with self.subTest(operation=label):
                    with self.assertRaisesRegex(SetSourceError, 'never launches a Node simulator bridge'):
                        call()
                    self.assertIsNone(env._process)
                    self.assertIs(env._belief_engine, before_engine)
                    self.assertIs(env._parser, before_parser)
                    self.assertEqual(env._lines, before_lines)

    def test_cross_environment_public_materialization_between_declared_envs_is_refused_by_name(self):
        import subprocess
        config = self.config(self.pin)
        backend_a = _backend(self.april, config)
        backend_a.ingest(_lines())
        state = backend_a.env.public_materialization_state('p1')
        env_b = LocalShowdownEnv(config)
        self.assertIsNot(backend_a.env._declared_source, env_b._declared_source)
        self.assertEqual(set_source.source_payload_sha256(backend_a.env._declared_source),
                         set_source.source_payload_sha256(env_b._declared_source))
        before_engine, before_parser = env_b._belief_engine, env_b._parser
        before_lines, before_requests = list(env_b._lines), dict(env_b._latest_requests)
        with mock.patch.object(subprocess, 'Popen', side_effect=AssertionError('Node was launched')), \
                self.assertRaisesRegex(SetSourceError,
                                       r'cross-environment public-world materialization \(unsupported on a declared reader\)'):
            env_b.materialize_public_world(state=state, start_override=None, seed=1)
        self.assertIs(env_b._belief_engine, before_engine)
        self.assertIs(env_b._parser, before_parser)
        self.assertEqual(env_b._lines, before_lines)
        self.assertEqual(env_b._latest_requests, before_requests)
        self.assertIsNone(env_b._process)
        # public_materialization_state itself re-checks the declared reader before exporting state
        variant = backend_a.env._belief_set_source.universes['gengar'].variants[0]
        held = variant.item
        object.__setattr__(variant, 'item', 'Choice Band')
        try:
            with self.assertRaisesRegex(SetSourceError, "the carried source's content"):
                backend_a.env.public_materialization_state('p1')
        finally:
            object.__setattr__(variant, 'item', held)


if __name__ == '__main__':
    unittest.main()
