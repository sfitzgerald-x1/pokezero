"""Codex #7: a law-3 protocol search root (phase_d_live_worlds.from_b2) carries the owner's host fold as its device fold.

- Real fixtures (the pinned source and dex; the set_posterior prefixes, informative hits included): at each prefix's
  decision the device fold seeded from the host fold (phase_d_live_worlds._law_seed, from the HostFold state B2 encoded
  the root from) gives, with B2's public mask, the host's support and lanes on every revealed foe slot (the device's
  support ladder, device_public_worlds._law_rows, which the encoder cross-check pins), and the device's own settle (the
  only fold update of a step without a strike, a move or an arrival) leaves it unchanged, so a no-new-strike leaf equals
  the root.
- Authored B2 fixture: from_b2 attaches the seed under a law-3 catalog (the root view's law fields read it, the first leaf
  clone keeps it, the peer's half is redacted) and attaches none without the law.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple
import unittest

import numpy as np

from _showdown_root import requires_showdown, showdown_root_str
from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION

FIXTURES = Path(__file__).parent / 'fixtures' / 'set_posterior'


def bits(words, n):
    words = np.asarray(words)
    return tuple(bool(int(words[i // 32]) >> (i % 32) & 1) for i in range(n))


def decision(line):
    if not line.startswith('|request|'):
        return None
    try:
        request = json.loads(line[len('|request|'):])
    except ValueError:
        return None
    return request if isinstance(request, dict) and request.get('side') and not request.get('wait') else None


class Carry(NamedTuple):
    """The tracker leaves engine_device_law.settled reads."""
    species: object
    belief_mask: object
    visible_belief: object
    shown_item: object
    mon_features: object
    law: object


@requires_showdown('the host fold needs the pinned gen3 randbats source and dex')
class RealFixtureSeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pokezero.category_vocab import CategoryVocabulary
        from pokezero.dex import load_showdown_dex_cached, normalize_id, resolve_move_effect
        from pokezero.randbat import load_gen3_randbat_source_cached
        from pokezero.recorded_mirror_roots import CHAMPION_CONTRACT
        from gpu_engine import public_active, public_belief, v4_encoder as E
        root = showdown_root_str()
        cls.dex = load_showdown_dex_cached(root)
        cls.source = load_gen3_randbat_source_cached(root)
        labels = {'field', 'stats', 'pokemon:opponent'}
        labels |= {'request_kind:' + n for n in ('none', 'wait', 'team_preview', 'force_switch', 'move', 'unknown')}
        labels |= {'weather:' + n for n in ('raindance', 'sunnyday', 'sandstorm', 'hail')}
        labels |= {'volatile:' + n for n in public_active.NAMES if n}
        labels |= {'type:' + n for n in ('Normal', 'Fighting', 'Flying', 'Poison', 'Ground', 'Rock', 'Bug', 'Ghost', 'Steel',
                                         'Fire', 'Water', 'Grass', 'Electric', 'Psychic', 'Ice', 'Dragon', 'Dark', '???')}
        labels |= {'status:' + n for n in ('none', 'slp', 'par', 'brn', 'frz', 'psn', 'tox', 'fnt')}
        for name, info in cls.dex.moves.items():
            labels |= {'move:' + name, 'move_category:' + info.gen3_category, 'move_priority:' + str(info.priority)}
            effect, _, _ = resolve_move_effect(info, ())
            if effect:
                labels.add('move_effect:' + effect)
        labels |= {'species:' + normalize_id(n) for n in cls.dex.species}
        for universe in cls.source.universes.values():
            for v in universe.variants:
                labels |= {'belief:possible_move:' + normalize_id(m) for m in v.moves if m}
                if v.ability:
                    labels |= {'ability:' + normalize_id(v.ability), 'belief:possible_ability:' + normalize_id(v.ability)}
                if v.item:
                    labels |= {'item:' + normalize_id(v.item), 'belief:possible_item:' + normalize_id(v.item)}
        masks = dict(CHAMPION_CONTRACT['feature_masks'], self_moves=False, set_posterior_law=3)
        cls.catalog = E.compile_encoder(public_belief.compile_source(cls.source), cls.dex, CategoryVocabulary(tuple(sorted(labels))),
                                        checkpoint_sha256=CHAMPION_CONTRACT['checkpoint_sha256'], feature_masks=masks, simulator_revision=ENGINE_MECHANICS_REVISION)
        # The seed maps names through the vocabulary the carry uses; here B2's own (from_b2 maps B2 ids to it by name).
        c = cls.catalog
        cls.vocab = dict(species=list(c.species.names), items=list(c.items.names), moves=list(c.moves.names))

    def root(self, data):
        """The B2 adapter at the prefix's decision, inside the literal owning history (as the protocol constructor holds
        it), with the seed from the host fold its encode used."""
        from pokezero.recorded_encoder_runner import JaxRecordedAdapter, literal_history
        from gpu_engine import phase_d_live_worlds as live
        owner = 0 if data['owner'] == 'p1' else 1
        lines = tuple(data['request']['lines'])
        adapter = JaxRecordedAdapter(self.catalog, owner_side=owner)
        adapter.reset(stream_id=1, battle_id=data['name'])
        buffer = []
        for line in lines[:-1]:
            if line.startswith('|request|'):
                if decision(line) is not None and (adapter.bindings is not None or buffer):
                    adapter.feed(tuple(buffer));buffer = []
            else:
                buffer.append(line)
        adapter.feed(tuple(buffer))
        request = decision(lines[-1])
        with literal_history(adapter, lines):
            adapter.encode(request, owner_side=owner)
            species = np.asarray(adapter.state.mons.species)
            seed = live._law_seed(adapter, species, self.vocab, owner, False)
        fold, history = adapter.last_law_fold
        return adapter, owner, species, seed, fold, fold.views(history)

    def tables(self, fold):
        """engine_device_law.settled's tables over B2's vocabulary, as the device compiles them: the species' source pool,
        its source species, K1's valid variants and the variants holding each item."""
        from pokezero.dex import normalize_id
        from pokezero.randbat import canonical_gen3_randbat_species_id as canonical
        import jax.numpy as j
        src = self.catalog.source
        index = {canonical(name): sid for sid, name in enumerate(src.species_names) if sid}
        names, items = self.vocab['species'], [normalize_id(n or '') for n in self.vocab['items']]
        pool = np.zeros((len(names), 2), np.uint32);source_species = np.zeros(len(names), np.int32)
        item_mask = np.zeros((len(names), len(items), 2), np.uint32)
        valid = np.zeros((len(src.species_names), 2), np.uint32)
        for vid, name in enumerate(names):
            sid = index.get(canonical(name)) if vid else None
            if sid is None:continue
            variants = src.variants[sid];source_species[vid] = sid
            for k, variant in enumerate(variants):
                pool[vid, k // 32] |= np.uint32(1 << k % 32)
                held = normalize_id(variant.item or '')
                if held in items:item_mask[vid, items.index(held), k // 32] |= np.uint32(1 << k % 32)
            row = fold.reference.prior.get(canonical(name))
            for k, p in enumerate(row or ()):
                if p > 0:valid[sid, k // 32] |= np.uint32(1 << k % 32)
        return SimpleNamespace(species_initial_mask=j.asarray(pool), source_species=j.asarray(source_species),
                               law_valid=j.asarray(valid), item_mask=j.asarray(item_mask))

    def test_seeded_root_reads_the_host_fold_and_settles_to_itself(self):
        import jax.numpy as j
        from pokezero import set_posterior_law as LAW
        from pokezero.randbat import canonical_gen3_randbat_species_id as canonical
        from gpu_engine import device_public_worlds as worlds, engine_device_law as law
        from gpu_engine.phase_d_live_worlds import _lookup as live_lookup
        names = sorted(p.stem for p in FIXTURES.glob('*.json'))
        self.assertTrue(names)
        informative = slots = stays = 0
        for name in names:
            data = json.loads((FIXTURES / (name + '.json')).read_text())
            data['name'] = name
            with self.subTest(fixture=name):
                adapter, owner, species, seed, fold, views = self.root(data)
                foe = 1 - owner
                by = {canonical(v.species): v for v in views.values()}
                state = adapter.state
                mask = np.asarray(state.beliefs.hard)[0, owner]          # the root's public mask of the foe's six
                rows, revealed = {}, []
                for slot in range(6):
                    sid = int(species[0, foe, slot])
                    view = by.get(canonical(self.vocab['species'][sid])) if sid else None
                    if view is None:
                        continue
                    key = canonical(view.species);n = len(view.hard);prior = fold.reference.prior[key]
                    rows[key] = (tuple(p > 0 for p in prior), LAW.logp_row(prior))
                    revealed.append((slot, self.source.universe_for(view.species), (), None, view.species))
                    # The seed holds the host's state on the device's axis.
                    self.assertEqual(bits(seed.hard[0, foe, slot], n), view.hard)
                    self.assertEqual(bits(seed.evid[0, foe, slot], n), view.evid)
                    np.testing.assert_array_equal(np.asarray(seed.loglik[0, foe, slot, :n]), view.loglik)
                    self.assertEqual(bool(seed.conflict[0, foe, slot]), view.conflict)
                    self.assertEqual(int(seed.original[0, foe, slot]) > 0, bool(view.original_item))
                    stay = view.stay_move
                    self.assertEqual(int(seed.stay_move[0, foe, slot]), 0 if not stay or stay.startswith('hiddenpower') else
                                     live_lookup(self.vocab['moves'], stay))
                    stays += bool(int(seed.stay_move[0, foe, slot]))
                    hv = [h and p > 0 for h, p in zip(view.hard, prior)]
                    slots += 1
                    informative += any(h and not e for h, e in zip(hv, view.evid)) or any(view.loglik)
                self.assertTrue(revealed)
                # The device ladder over the root readout is the host's support and lanes.
                foe_fold = dict(belief_mask=mask[None], law_hard=np.asarray(seed.hard[:, foe]),
                                law_evid=np.asarray(seed.evid[:, foe]), law_loglik=np.asarray(seed.loglik[:, foe]))
                got = worlds._law_rows(SimpleNamespace(view=foe_fold), SimpleNamespace(law=worlds.LawSource(3, 'x', rows)),
                                       tuple(revealed))
                for slot, universe, _, _, species_name in revealed:
                    view = by[canonical(species_name)]
                    self.assertEqual(got[slot][0], view.support, (name, slot))
                    self.assertEqual(got[slot][1], tuple(view.weights), (name, slot))
                # The device's own settle (B2's carry: shown items and the item ledger) leaves the foe's fold unchanged.
                ctx = state.context
                carry = Carry(j.asarray(species), j.asarray(np.asarray(state.beliefs.hard)[:, ::-1]), None,
                              ctx.items.revealed, dict(item_mutated=ctx.items.mutated.astype(j.int32),
                                                       item_original=ctx.items.original), seed)
                settled = law.settled(seed, carry, self.tables(fold))
                for field in ('hard', 'evid', 'loglik', 'conflict', 'original', 'previous'):
                    np.testing.assert_array_equal(np.asarray(getattr(settled, field))[0, foe],
                                                  np.asarray(getattr(seed, field))[0, foe], err_msg=f'{name} {field}')
        self.assertGreater(informative, 0)
        self.assertGreater(stays, 0)
        print(json.dumps(dict(fixtures=len(names), foe_slots=slots, informative_slots=int(informative), stay_moves=stays)))


class AuthoredFromB2Tests(unittest.TestCase):
    """from_b2 on the authored B2 fixture (test_phase_d_device_worlds) under a law-3 catalog."""

    @classmethod
    def setUpClass(cls):
        from fractions import Fraction
        from gpu_engine import device_set_posterior, public_belief, v4_encoder
        from pokezero.category_vocab import CategoryVocabulary
        from pokezero.dex import MoveInfo, SpeciesInfo, ShowdownDex
        from pokezero.randbat import canonical_gen3_randbat_species_id as canonical
        import test_phase_d_device_worlds as base
        base.WorldsTests.setUpClass()
        cls.base = base.WorldsTests()
        cls.source, cls.metadata = cls.base.source, cls.base.metadata
        original = cls.source.original
        moves = {n: MoveInfo(n, n, 'Normal', 'Physical', 'Physical', 50, 100, 0, False, False, False, None, {}, 'normal', False, pp=10)
                 for n in ('tackle', 'surf', 'rest', 'protect', 'struggle')}
        dex = ShowdownDex(moves, {u.species.lower(): SpeciesInfo(u.species.lower(), u.species, ('Normal',), dict(
            hp=100, atk=100, **{'def': 100}, spa=100, spd=100, spe=100)) for u in original.universes.values()}, {})
        labels = {'field', 'stats', 'pokemon:self', 'pokemon:opponent', 'status:none', 'type:Normal'}
        labels |= {'species:' + u.species.lower() for u in original.universes.values()}
        labels |= {'belief:possible_' + kind + ':' + name for kind, names in (('ability', ('insomnia', 'pressure')),
                   ('item', ('oranberry', 'leftovers'))) for name in names}
        labels |= {'move:' + n for n in moves}
        masks = dict(exact_state=True, feature_pack_last_move=True, investment_belief_narrowing=False, item_belief_narrowing=False,
                     stats_block=True, tier2_investment=True, tier2_residuals=True, transition_token_budget=0)
        compile_catalog = lambda law:v4_encoder.compile_encoder(public_belief.compile_source(original), dex,
            CategoryVocabulary(tuple(sorted(labels))), checkpoint_sha256='a' * 64,
            feature_masks=masks if law is None else dict(masks, set_posterior_law=law), simulator_revision=ENGINE_MECHANICS_REVISION)
        cls.off, cls.on = compile_catalog(None), compile_catalog(3)
        device_set_posterior.register_source(original)
        cls.prior = {canonical(u.species): (Fraction(1, 4), Fraction(3, 4)) for u in original.universes.values()}

    def adapter(self, catalog, owner):
        from pokezero.recorded_encoder_runner import JaxRecordedAdapter
        a = JaxRecordedAdapter(catalog, owner_side=owner, law_prior=self.prior);a.reset(stream_id=1, battle_id='authored')
        a.feed((f'|switch|p{owner + 1}a: Alpha|Alpha, L80|291/291', f'|switch|p{2 - owner}a: Beta|Beta, L80|100/100', '|turn|1'))
        return a

    def test_from_b2_attaches_the_host_fold_under_law_3_only(self):
        import jax.numpy as j
        from pokezero import v5_contract
        from pokezero.randbat import canonical_gen3_randbat_species_id as canonical
        from gpu_engine import device_public_worlds as worlds, engine_device_law as law, phase_d_live_worlds as live
        for owner in (0, 1):
            foe = 1 - owner
            with self.subTest(owner=owner):
                off = live.from_b2(self.adapter(self.off, owner), self.base.request(owner), self.source, self.metadata,
                                   address=v5_contract.DecisionAddress(1, 0, owner))
                self.assertIsNone(off.public.law)
                self.assertIsNone(off.view['law_evid'])
                a = self.adapter(self.on, owner)
                root = live.from_b2(a, self.base.request(owner), self.source, self.metadata,
                                    address=v5_contract.DecisionAddress(1, 0, owner))
                fold, history = a.last_law_fold
                (view,) = fold.views(history).values()
                self.assertEqual(canonical(view.species), 'beta')
                got = root.public.law
                slot = int(np.flatnonzero(np.asarray(root.public.species)[0, foe])[0])
                self.assertEqual(bits(got.hard[0, foe, slot], 2), view.hard)
                self.assertEqual(bits(got.evid[0, foe, slot], 2), view.evid)
                self.assertEqual(bits(got.previous[0, foe, slot], 2), tuple(h for h in view.hard))
                # The peer's half is the empty fold; no fresh Substitute without protocol facts.
                empty = law.empty(1)
                for name in ('hard', 'evid', 'loglik', 'conflict', 'original', 'stay_move', 'previous'):
                    np.testing.assert_array_equal(np.asarray(getattr(got, name))[0, owner], np.asarray(getattr(empty, name))[0, owner])
                np.testing.assert_array_equal(got.fresh_sub, False)
                # The root view reads the owner's fold; the first leaf clone carries it unchanged.
                for name, field in (('law_hard', 'hard'), ('law_evid', 'evid'), ('law_loglik', 'loglik'), ('law_conflict', 'conflict')):
                    np.testing.assert_array_equal(root.view[name][0], np.asarray(getattr(got, field))[0, foe])
                leaf = worlds.public.clone_for_worlds(root.public, j.asarray([0, 0], j.int32))
                readout = worlds.public.readout(leaf, j.asarray([owner, owner], j.int32))
                for name in ('law_hard', 'law_evid', 'law_loglik', 'law_conflict'):
                    np.testing.assert_array_equal(np.asarray(getattr(readout, name)), np.repeat(root.view[name], 2, axis=0))


    def test_sample_worlds_draws_from_the_law_under_a_law_source(self):
        """Item 3b: the 16/32 route (sample_worlds) under a law-declaring source draws each revealed variant from the law's
        weights over its support (the plan_starts law route: gender, then one weighted draw), replayed world by world."""
        import random
        from pokezero import v5_contract
        from pokezero.determinization import _sample_gender
        from gpu_engine import device_public_world_state as materializer, device_public_worlds as worlds, phase_d_live_worlds as live
        import test_gpu_engine_device_public_worlds as fixtures
        # The same literal source the fixture compiled (test_gpu_engine_device_public_teacher.facts), fresh: a compiled
        # source's frozen copy does not round-trip through compile_source.
        raw, _ = fixtures.source_fixture()
        for info in raw.species_metadata.values():
            info.update(baseStats={name: 100 for name in ('hp', 'atk', 'def', 'spa', 'spd', 'spe')}, types=['Normal'])
        law_source = worlds.compile_source(raw, self.metadata, expected_source_hash=self.source.source_hash,
                                           expected_source_rows_sha256=self.source.source_rows_sha256,
                                           set_posterior_law=3, law_prior={u.species.lower(): self.prior[u.species.lower()]
                                                                           for u in raw.universes.values()})
        tables = materializer.compile_tables(law_source, self.metadata)
        abilities = [n.lower() for n in self.metadata['vocabulary']['abilities']]
        for owner in (0, 1):
            foe = 1 - owner
            with self.subTest(owner=owner):
                root = live.from_b2(self.adapter(self.on, owner), self.base.request(owner), law_source, self.metadata,
                                    address=v5_contract.DecisionAddress(1, 0, owner))
                result = live.sample_worlds(root, law_source, tables, count=32, seed=9)
                self.assertTrue(result.fully_constructed)
                revealed = worlds._revealed(root, law_source, law=True)
                rows = worlds._law_rows(root, law_source, revealed)
                ((slot, universe, _, shown_gender, name),) = revealed
                self.assertEqual(rows[slot][0], (True, True))
                drawn = []
                for world_seed, world in zip(result.seeds, result.worlds):
                    rng = random.Random(world_seed)
                    shown_gender or _sample_gender(name, set_source=law_source.original, rng=rng)
                    index, variant = worlds._law_draw(tuple(enumerate(universe.variants)), *rows[slot], rng)
                    drawn.append(index)
                    species = np.asarray(world.state.species)[0, foe]
                    at = int(np.flatnonzero(species == int(np.asarray(root.public.species)[0, foe, slot]))[0])
                    self.assertEqual(abilities[int(np.asarray(world.state.ability)[0, foe, at])], variant.ability.lower())
                self.assertEqual(set(drawn), {0, 1})


if __name__ == '__main__':
    unittest.main()
