"""The include_gen3_universe latch: rows for all of Gen 3, appended after the spare block; default vocabularies and
April encodings unchanged.

Row checks compare against the independent legacy oracle of test_category_vocab_extension (rows from 1, legacy alias
rule, legacy spare-row hash), and member checks against the hand-written lists of test_gen3_universe, never against the
code under test."""
import json
import random
import string
import unittest
from pathlib import Path

from pokezero import vocab_extension_inspection
from _showdown_root import showdown_root
from test_category_vocab_extension import legacy_row, _normalize
from test_gen3_universe import EXPECTED_BATTLE_ITEMS

ROOT = showdown_root()
CAPTURE_ROOT = Path(__file__).parent / "fixtures" / "showdown" / "capture"
LATCHES = [(turn, v4) for turn in (False, True) for v4 in (False, True)]


def _random_strings(n, seed=0):
    rng = random.Random(seed)
    alphabet = string.ascii_lowercase + ':_ -'
    return ['x' + ''.join(rng.choice(alphabet) for _ in range(rng.randint(1, 24))) for _ in range(n)]


def encode(vocabulary, value):
    """A latched vocabulary's row for ``value``, through the inspection builder: its own lookups always refuse."""
    return vocabulary_rows(vocabulary, (value,))[0]


def vocabulary_rows(vocabulary, values):
    return vocab_extension_inspection.rows(vocabulary, values)


def enumerated(vocabulary, value):
    return vocab_extension_inspection.enumerated(vocabulary, (value,))[0]


@unittest.skipUnless((ROOT / 'dist' / 'sim' / 'index.js').exists(), f'needs a built Showdown checkout under {ROOT}')
class Gen3UniverseLatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pokezero.randbat_vocab import gen3_category_vocabulary
        cls.base = {k: gen3_category_vocabulary(ROOT, include_turn_merged=k[0], include_feature_pack_v4=k[1]) for k in LATCHES}
        cls.full = {k: gen3_category_vocabulary(ROOT, include_turn_merged=k[0], include_feature_pack_v4=k[1],
                                                include_gen3_universe=True) for k in LATCHES}

    def test_default_keeps_its_pre_latch_cache_key(self):
        from pokezero.randbat_vocab import _cached_category_vocabulary, gen3_category_vocabulary
        root = str(ROOT.expanduser().resolve())
        for turn, v4 in LATCHES:
            self.assertIs(gen3_category_vocabulary(ROOT, include_turn_merged=turn, include_feature_pack_v4=v4),
                          _cached_category_vocabulary(root, 16, turn, (), v4))

    def test_every_row_equals_the_legacy_oracle(self):
        from pokezero.category_vocab import copy_category_vocabulary
        for key in LATCHES:
            base = self.base[key]
            full = copy_category_vocabulary(self.full[key])   # private copy: unknown strings are recorded as drift
            extension = set(full.extension)
            aliases = dict(base.aliases)
            probes = [*base.tokens, *aliases, *_random_strings(3000)]
            for value in probes:
                if _normalize(value) in extension:
                    continue
                self.assertEqual(encode(full, value), legacy_row(base.tokens, aliases, base.oov_buckets, value),
                                 (key, value))

    def test_default_is_unchanged(self):
        from pokezero.live_protocol_actor import _vocab_sha
        from pokezero.recorded_mirror_roots import CHAMPION_CONTRACT
        for key, v in self.base.items():
            self.assertEqual(v.extension, (), key)
        self.assertIn(CHAMPION_CONTRACT['category_vocab_sha256'], {_vocab_sha(v) for v in self.base.values()})

    def test_base_part_is_the_default_vocabulary(self):
        for key in LATCHES:
            self.assertEqual(self.full[key].without_extension(), self.base[key], key)
            self.assertEqual(self.full[key].base_size, self.base[key].size, key)

    def test_every_default_row_is_unchanged(self):
        from pokezero.category_vocab import copy_category_vocabulary
        for key in LATCHES:
            # Private copies: encoding unknown strings records them as drift on the (process-cached) vocabularies,
            # which other tests in the same process check is empty.
            base = copy_category_vocabulary(self.base[key])
            full = copy_category_vocabulary(self.full[key])
            for token in (*base.tokens, *base.aliases):
                self.assertEqual(encode(full, token), base.encode(token), (key, token))
            extension = set(full.extension)
            for value in _random_strings(3000):
                if value not in extension:
                    self.assertEqual(encode(full, value), base.encode(value), (key, value))

    def test_extension_is_sorted_new_and_after_the_spare_block(self):
        for key in LATCHES:
            base, full = self.base[key], self.full[key]
            self.assertEqual(list(full.extension), sorted(set(full.extension)))
            for position, token in enumerate(full.extension):
                self.assertFalse(base.is_enumerated(token), token)
                self.assertEqual(encode(full, token), base.size + position)

    def test_whole_universe_is_enumerated(self):
        from pokezero.gen3_universe import load_gen3_universe
        u = load_gen3_universe(ROOT)
        for key in LATCHES:
            v = self.full[key]
            for move in (*u.moves, *u.hidden_power_types):
                self.assertTrue(enumerated(v, f'move:{move}'), move)
                self.assertTrue(enumerated(v, f'move:{u.names[move]}'), move)
                self.assertTrue(enumerated(v, f'belief:possible_move:{move}'), move)
                if key[0]:
                    self.assertTrue(enumerated(v, f'tt2_move:{move}'), move)
            for ability in u.abilities:
                self.assertTrue(enumerated(v, f'belief:possible_ability:{ability}'), ability)
                if key[1]:
                    self.assertTrue(enumerated(v, f'ability:{ability}'), ability)
            for item in u.battle_items:
                self.assertTrue(enumerated(v, f'belief:possible_item:{item}'), item)
            for species in u.species:
                self.assertTrue(enumerated(v, f'species:{u.names[species]}'), species)
                if key[0]:
                    self.assertTrue(enumerated(v, f'tt2_species:{u.names[species]}'), (key, species))
            self.assertEqual(v.observed_oov_tokens, frozenset())

    def test_new_label_families_are_complete(self):
        # Priorities straight from the pinned Gen 3 dex in Node (not through the code under test), and the recorded
        # numbers of new effect and priority rows the latch adds (34 and 3 at the pin), under every latch combination.
        from pokezero.gen3_universe import load_gen3_universe
        from pokezero.node_json import run_node_json
        u = load_gen3_universe(ROOT)
        script = ("const {Dex} = require(process.argv[1] + '/dist/sim'); const g = Dex.forGen(3);"
                  "const ids = JSON.parse(process.argv[2]); console.log(JSON.stringify(ids.map(id => g.moves.get(id).priority)));")
        ids = [*u.moves, *u.hidden_power_types]
        priorities = set(run_node_json(script, str(ROOT), json.dumps(ids), what='Gen 3 move priorities'))
        self.assertEqual(priorities, {-6, -5, -4, -3, -1, 0, 1, 3, 4, 5})
        for key in LATCHES:
            v = self.full[key]
            for priority in priorities:
                self.assertTrue(enumerated(v, f'move_priority:{priority}'), (key, priority))
            new = [t for t in v.extension if t.startswith('move_effect:')]
            self.assertEqual(len(new), 34, key)
            self.assertEqual(len([t for t in v.extension if t.startswith('move_priority:')]), 3, key)


    def test_every_move_token_label_has_a_row(self):
        # Every categorical label the encoder's move-token writer emits (showdown.py move token: type, category,
        # priority, effect; gpu_engine/private_actions.py does the same for both Curse forms), for every Gen 3 move.
        from pokezero.dex import load_showdown_dex_cached, resolve_move_effect
        from pokezero.gen3_universe import load_gen3_universe
        u = load_gen3_universe(ROOT)
        dex = load_showdown_dex_cached(ROOT)
        missing = set()
        for key in LATCHES:
            v = self.full[key]
            for move in (*u.moves, *u.hidden_power_types):
                info = dex.move_info(move)
                self.assertIsNotNone(info, move)
                for user_types in ((), ('Ghost',)):
                    effect, _, _ = resolve_move_effect(info, user_types)
                    labels = [f"type:{'???' if info.id == 'struggle' else info.type}",
                              f'move_category:{info.gen3_category}', f'move_priority:{info.priority}']
                    if effect:
                        labels.append(f'move_effect:{effect}')
                    missing |= {(key, label) for label in labels if not enumerated(v, label)}
        self.assertEqual(missing, set())

    def test_every_battle_item_has_a_row(self):
        for key in LATCHES:
            for item in EXPECTED_BATTLE_ITEMS:
                self.assertTrue(enumerated(self.full[key], f'belief:possible_item:{item}'), (key, item))
        for item in ('mail', 'quickclaw'):
            self.assertIn(f'belief:possible_item:{item}', self.full[(False, False)].extension)

    def test_known_extension_members(self):
        v = self.full[(False, False)]
        for token in ('move:psybeam', 'belief:possible_move:psybeam', 'move:hiddenpowerwater',
                      'belief:possible_ability:damp', 'belief:possible_item:chestoberry', 'species:caterpie'):
            self.assertIn(token, v.extension)
        for token in ('move:surf', 'species:mr. mime', 'belief:possible_item:leftovers'):
            self.assertNotIn(token, v.extension)

    def test_identities_differ_only_with_the_latch(self):
        from pokezero.v5_phasec import category_binding
        for key in LATCHES:
            self.assertNotEqual(category_binding(self.full[key]), category_binding(self.base[key]))

    def test_april_corpus_encodes_bit_identically(self):
        """Five recorded April-format games, both seats, every turn boundary, v2, v2.1 and v2.2 schemas: 810 observations
        encoded with the default vocabulary. Every category string those encodings looked up has the same row in the
        whole-Gen-3 vocabulary (read through the inspection builder), and the whole-Gen-3 vocabulary refuses to encode
        every one of these states: the latched observation path is closed."""
        from pokezero.belief import PublicBattleBeliefEngine
        from pokezero.category_vocab import CategoryVocabulary
        from pokezero.dex import load_showdown_dex_cached
        from pokezero.randbat import load_gen3_randbat_source_cached
        from pokezero.showdown import (
            V2_1_REPLAY_OBSERVATION_SPEC,
            V2_2_REPLAY_OBSERVATION_SPEC,
            V2_REPLAY_OBSERVATION_SPEC,
            _ReplayParser,
            normalize_for_player,
            observation_from_player_state,
        )

        class Recording(CategoryVocabulary):
            """The default vocabulary, unchanged, recording every non-empty string the encoder looks up."""
            def seen(self):
                return self.__dict__.setdefault('_seen', set())

            def encode(self, value):
                if _normalize(value):
                    self.seen().add(_normalize(value))
                return super().encode(value)

            def is_enumerated(self, value):
                if _normalize(value):
                    self.seen().add(_normalize(value))
                return super().is_enumerated(value)

        dex = load_showdown_dex_cached(ROOT)
        source = load_gen3_randbat_source_cached(ROOT)
        paths = sorted(CAPTURE_ROOT.glob('lines-*.log'))
        self.assertEqual(len(paths), 5)
        compared = refused = 0
        for turn_merged, specs in ((False, (V2_REPLAY_OBSERVATION_SPEC, V2_1_REPLAY_OBSERVATION_SPEC)),
                                   (True, (V2_2_REPLAY_OBSERVATION_SPEC,))):
            base, full = self.base[(turn_merged, False)], self.full[(turn_merged, False)]
            plain = Recording(tokens=base.tokens, oov_buckets=base.oov_buckets, aliases=dict(base.aliases))
            for path in paths:
                lines = [line for line in path.read_text(encoding='utf-8').splitlines() if line]
                engines = {slot: PublicBattleBeliefEngine(format_id='gen3randombattle', set_source=source)
                           for slot in ('p1', 'p2')}
                parser = _ReplayParser(battle_id=path.stem)
                fed = 0
                for line in lines:
                    parser.feed([line])
                    for event in parser.public_events[fed:]:
                        for engine in engines.values():
                            engine.ingest_event(event)
                    fed = len(parser.public_events)
                    if not (line.startswith('|turn|') or line.startswith('|win|')):
                        continue
                    replay = parser.snapshot()
                    for slot in ('p1', 'p2'):
                        state = normalize_for_player(replay, player_id=slot, configured_showdown_slot=slot,
                                                     format_id='gen3randombattle', belief_engine=engines[slot],
                                                     include_turn_merged=turn_merged, simulator_revision=None)
                        for spec in specs:
                            observation = observation_from_player_state(state, category_vocab=plain, spec=spec, dex=dex)
                            self.assertEqual(len(observation.categorical_ids), spec.token_count)
                            compared += 1
                            with self.assertRaisesRegex(ValueError, 'extended category vocabulary refused'):
                                observation_from_player_state(state, category_vocab=full, spec=spec, dex=dex)
                            refused += 1
            seen = sorted(plain.seen())
            self.assertGreater(len(seen), 100, turn_merged)
            self.assertEqual(list(vocabulary_rows(full, seen)), [base.encode(value) for value in seen], turn_merged)
            self.assertEqual([value for value in seen if enumerated(full, value) != base.is_enumerated(value)], [])
        self.assertEqual(compared, 810)   # 5 games x every turn boundary x 2 seats x 3 schemas, as recorded
        self.assertEqual(refused, 810)
        print(f'april-corpus parity: {compared} plain observations; every looked-up string keeps its row with the latch')


if __name__ == '__main__':
    unittest.main()
