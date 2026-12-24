"""Gen 3 batch W22 (I6): Metal Powder's public consequences. No reveal line; the only public effect is damage taken.

- Host parity: pokezero.tier2._strike_damage (the core shared by tier2, investment and set_posterior) applies the same
  Defense factor as gpu_engine.items.defense_modifier, roll for roll against mechanics.gen3_damage.
- The transformed-strike posterior refusal is kept: every strike producer passes the 'transform' caller refusal when
  either active is transformed, and reduce / law_reduce refuse such a row, which is why the two device kernels pass
  transformed=False (the proven untransformed domain). The battle itself is never refused.
"""
import importlib.util
import inspect
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))

ITEMS = ['_none', 'metalpowder']
SPECIES = ['_none', 'ditto', 'mew']
POWDER, DITTO, MEW = 1, 1, 2


def _move(move_id, name, move_type, category, base_power):
    return {"id": move_id, "name": name, "type": move_type, "category": category, "basePower": base_power, "accuracy": 100,
            "priority": 0, "recoil": False, "drain": False, "heal": False, "status": None, "boosts": {}, "target": "normal",
            "selfdestruct": move_id in {"explosion", "selfdestruct"}, "secondaries": []}


def _dex():
    from pokezero.dex import showdown_dex_from_payload
    species = lambda sid, name, types, stats: {"id": sid, "name": name, "types": types, "baseStats": stats}
    return showdown_dex_from_payload({
        "moves": {"bodyslam": _move("bodyslam", "Body Slam", "Normal", "Physical", 85),
                  "explosion": _move("explosion", "Explosion", "Normal", "Physical", 250),
                  "flamethrower": _move("flamethrower", "Flamethrower", "Fire", "Special", 95)},
        "species": {"snorlax": species("snorlax", "Snorlax", ["Normal"],
                                       {"hp": 160, "atk": 110, "def": 65, "spa": 65, "spd": 110, "spe": 30}),
                    "ditto": species("ditto", "Ditto", ["Normal"],
                                     {"hp": 48, "atk": 48, "def": 48, "spa": 48, "spd": 48, "spe": 48}),
                    "mew": species("mew", "Mew", ["Psychic"],
                                   {"hp": 100, "atk": 100, "def": 100, "spa": 100, "spd": 100, "spe": 100})},
        "typeChart": {"normal": {"fighting": 1, "ghost": 3}},
    })


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class HostParityTests(unittest.TestCase):
    """tier2._strike_damage versus the device helper and mechanics.gen3_damage over the 16 rolls."""

    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        from gpu_engine import items, mechanics as m
        cls.j, cls.m, cls.items = j, m, items
        cls.table = items.from_metadata({'vocabulary': dict(items=ITEMS, species=SPECIES)})
        cls.dex = _dex()

    def host(self, move, *, item='metalpowder', species='ditto', transformed=False, crit=False, def_boost=0):
        from pokezero.tier2 import StrikeContext, StrikeParticipant, _strike_damage
        attacker = StrikeParticipant(species_key='snorlax', level=100,
                                     stats={'hp': 482, 'atk': 277, 'def': 187, 'spa': 187, 'spd': 277, 'spe': 117},
                                     ability='immunity', item='', moves=(move,))
        defender = StrikeParticipant(species_key=species, level=100,
                                     stats={'hp': 500, 'atk': 159, 'def': 153, 'spa': 153, 'spd': 153, 'spe': 153},
                                     ability='limber', item=item)
        token = SimpleNamespace(crit=crit, weather='', pursuit_intercept=False)
        context = StrikeContext('Snorlax', species.title(), defender_boosts={'def': def_boost},
                                defender_transformed=transformed)
        result = _strike_damage(attacker=attacker, defender=defender, defender_types=('Normal',), observed_move=move,
                                token=token, context=context, dex=self.dex, require_move_in_set=True,
                                pinch_ambiguity_band=0.04, split_choice_band_baseline=False)
        return list(result.rolls)

    def device(self, *, power, physical, item=POWDER, species=DITTO, transformed=False, crit=False, def_boost=0,
               halve=False):
        j = self.j
        num, den = self.items.defense_modifier(self.table, j.asarray(item), j.asarray(species), physical,
                                               transformed=transformed)
        rolls = self.m.gen3_damage(level=100, power=power, attack=277 if physical else 187, defense=153,
            defense_stage=def_boost if physical else 0, physical=physical, critical=crit, stab=True,
            defense_num=num, defense_den=den, halve_defense=halve, roll=j.arange(85, 101))
        return [int(x) for x in rolls]

    def test_physical_hit_on_an_untransformed_ditto_matches(self):
        host = self.host('bodyslam')
        self.assertEqual(host, self.device(power=85, physical=True))
        self.assertNotEqual(host, self.host('bodyslam', item=''))
        self.assertEqual(self.host('bodyslam', item=''), self.device(power=85, physical=True, item=0))

    def test_non_ditto_holder_and_transformed_flag_get_no_factor(self):
        self.assertEqual(self.host('bodyslam', species='mew'), self.device(power=85, physical=True, species=MEW))
        self.assertEqual(self.host('bodyslam', species='mew'), self.host('bodyslam', item=''))
        self.assertEqual(self.host('bodyslam', transformed=True), self.device(power=85, physical=True, transformed=True))
        self.assertEqual(self.host('bodyslam', transformed=True), self.host('bodyslam', item=''))

    def test_special_hit_is_unchanged_on_both(self):
        self.assertEqual(self.host('flamethrower'), self.host('flamethrower', item=''))

    def test_crit_through_positive_def_stages_keeps_the_factor_on_both(self):
        host = self.host('bodyslam', crit=True, def_boost=2)
        self.assertEqual(host, self.device(power=85, physical=True, crit=True, def_boost=2))
        self.assertEqual(host, self.host('bodyslam', crit=True))
        self.assertNotEqual(host, self.host('bodyslam', crit=True, def_boost=2, item=''))

    def test_explosion_halves_after_the_factor_on_both(self):
        self.assertEqual(self.host('explosion'), self.device(power=250, physical=True, halve=True))


class HostRefusalSourceTests(unittest.TestCase):
    """Every host caller of the shared core refuses a transformed defender before it reaches the core."""

    def test_each_caller_names_the_transformed_defender_refusal(self):
        text = lambda name: (ROOT / 'src' / 'pokezero' / name).read_text(encoding='utf-8')
        self.assertIn('disqualifiers=("transformed-defender",)', text('tier2.py'))
        self.assertIn('disqualifiers=("transformed-defender",)', text('investment.py'))
        self.assertIn('if context.attacker_transformed or context.defender_transformed:', text('set_posterior.py'))
        # The core itself also reads the flag before applying the factor.
        self.assertIn('and not context.defender_transformed', text('tier2.py'))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DevicePosteriorRefusalTests(unittest.TestCase):
    def test_transform_precondition_refuses_and_fits_nothing(self):
        import jax.numpy as j
        import numpy as np
        from gpu_engine import device_set_posterior as dsp
        lanes = dsp.LANES
        result = dsp.StrikeResult(rolls=j.zeros((1, lanes, dsp.ROLLS), j.int32), counts=j.ones((1, lanes), j.int32),
            unsupported=j.zeros((1, lanes), bool), ambiguous=j.zeros((1, lanes), bool), immune=j.zeros((1, lanes), bool),
            effdis=j.zeros((1, lanes), bool), typeboost=j.zeros((1, lanes), bool), move_bits=j.zeros((1,), j.int32))
        hard = dsp.pack(j.ones((1, lanes), bool))
        pre = j.asarray([dsp.bit('transform')], j.int32)
        reduced = dsp.reduce(result, hard, pre, guard=True)
        self.assertEqual(int(reduced.reason[0]), dsp.CODE['transform'])
        self.assertFalse(np.asarray(reduced.fit).any())
        verdict = dsp.law_reduce(result, hard, pre, normal=j.asarray([True]))
        self.assertEqual(int(verdict.reason[0]), dsp.CODE['transform'])
        self.assertFalse(bool(verdict.admitted[0]))
        self.assertFalse(np.asarray(verdict.counts).any())
        # Control: the same strike without the refusal is admitted.
        clean = dsp.reduce(result, hard, j.zeros((1,), j.int32), guard=True)
        self.assertEqual(int(clean.reason[0]), 0)

    def test_every_strike_producer_passes_the_transform_refusal(self):
        from gpu_engine import device_set_posterior as dsp, engine_device_law as law
        in_tree = inspect.getsource(dsp.in_tree)
        self.assertIn('transformed = j.any(state.transformed, axis=-1)', in_tree)
        self.assertIn("j.where(transformed, bit('transform'), 0)", in_tree)
        strike = inspect.getsource(law.strike)
        self.assertIn('transformed = j.any(state.transformed, axis=-1)', strike)
        self.assertIn("j.where(transformed, dsp.bit('transform'), 0)", strike)
        # D7 and D8 both start from `common`.
        self.assertIn('pre_in = (common', strike)
        self.assertIn('pre_out = (common', strike)

    def test_both_kernels_pass_false_only_with_the_domain_comment(self):
        from gpu_engine import device_set_posterior as dsp, device_set_posterior_out as out
        for source in (inspect.getsource(dsp.strike), inspect.getsource(out.strike_out)):
            self.assertIn('transformed=False', source)
            self.assertIn('proven untransformed domain', source)


if __name__ == '__main__':
    unittest.main()
