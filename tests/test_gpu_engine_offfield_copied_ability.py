"""A copied ability held for an off-field Pokemon never reaches the observation encoder.

When a Pokemon running a copied ability (a Trace copy) leaves the field, Showdown prints nothing and the simulator
reverts it to its own ability. The public fold keeps the copy in public_abilities' running ledger for that slot until
the same Pokemon returns; the device public carry clears it at departure. That difference is tracker-only because the
encoder never reads a copied ability for an off-field slot. This pins it: with a tracer benched or fainted and replaced,
every output of the v4 encode, for both owners, is byte-identical whether the off-field slot holds the copy, a trapping
ability, or nothing. If the encoder ever starts reading that ledger off the field, the observations differ and this
fails.
"""
import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec('jax'), 'requires isolated JAX')
class OffFieldCopiedAbilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_gpu_engine_v4_encoder import V4EncoderTests
        V4EncoderTests.setUpClass()
        cls.f = V4EncoderTests()
        cls.f.shared_jit = True

    def test_off_field_copied_ability_never_changes_the_encoded_observation(self):
        import jax
        import numpy as np
        f = self.f
        start = [*f.public.prefix, '|turn|1',
                 '|switch|p2a: Gardevoir|Gardevoir, L80|100/100',
                 '|-ability|p2a: Gardevoir|Immunity|[from] ability: Trace|[of] p1a: Snorlax',
                 '|move|p1a: Snorlax|Body Slam|p2a: Gardevoir', '|-damage|p2a: Gardevoir|60/100',
                 '|', '|upkeep', '|turn|2']
        cases = {
            'switched out': [*start, '|switch|p2a: Absol|Absol, L80|100/100',
                             '|move|p1a: Snorlax|Body Slam|p2a: Absol', '|-damage|p2a: Absol|75/100',
                             '|', '|upkeep', '|turn|3'],
            # Asleep on the bench: the exact-state sleep features read a known ability (Early Bird) for off-field mons.
            'switched out asleep': [*start, '|move|p2a: Gardevoir|Rest|p2a: Gardevoir',
                                    '|-status|p2a: Gardevoir|slp|[from] move: Rest',
                                    '|-heal|p2a: Gardevoir|100/100 slp|[silent]',
                                    '|move|p1a: Snorlax|Body Slam|p2a: Gardevoir', '|-damage|p2a: Gardevoir|80/100 slp',
                                    '|', '|upkeep', '|turn|3', '|switch|p2a: Absol|Absol, L80|100/100',
                                    '|move|p1a: Snorlax|Body Slam|p2a: Absol', '|-damage|p2a: Absol|75/100',
                                    '|', '|upkeep', '|turn|4'],
            'fainted and replaced': [*start, '|move|p1a: Snorlax|Body Slam|p2a: Gardevoir',
                                     '|-damage|p2a: Gardevoir|0 fnt', '|faint|p2a: Gardevoir', '|', '|upkeep',
                                     '|switch|p2a: Absol|Absol, L80|100/100', '|turn|3'],
        }
        copy = f.catalog.abilities.ability_id('Immunity')
        # Also hold a trapping ability: the exact-state features key a benched foe's trap flag on its known ability.
        trapper = f.catalog.abilities.ability_id('Arena Trap')
        encode = f.shared()[1]
        for name, lines in cases.items():
            with self.subTest(case=name):
                state = f.ingest(lines)
                species = np.asarray(state.mons.species)[0, 1]
                slot = int(np.flatnonzero(species == f.catalog.species.species_id('Gardevoir'))[0])
                # The premise: the tracer is present on its side's public slot and not the active Pokemon.
                self.assertGreater(int(np.asarray(state.mons.encounter)[0, 1, slot]), 0)
                self.assertNotEqual(int(np.asarray(state.mons.active)[0, 1]), slot)
                # The fold either keeps the copy there or clears it; the encoder must not tell the two apart.
                self.assertIn(int(np.asarray(state.context.abilities.running)[0, 1, slot]), (0, copy))
                def holding(value):
                    a = state.context.abilities
                    return state._replace(context=state.context._replace(
                        abilities=a._replace(running=a.running.at[0, 1, slot].set(value))))
                for owner in (0, 1):
                    own = f.e.parse_own_requests(f.catalog, [f.request(owner)], owner_sides=[owner])
                    side = f.j.array([owner], f.j.int32)
                    cleared = encode(holding(0), own, side)
                    self.assertEqual(np.asarray(cleared.observation.admitted).tolist(), [True])
                    right = jax.tree_util.tree_leaves(cleared)
                    for held in (copy, trapper):
                        kept = encode(holding(held), own, side)
                        self.assertEqual(np.asarray(kept.observation.admitted).tolist(), [True])
                        left = jax.tree_util.tree_leaves(kept)
                        self.assertEqual(len(left), len(right))
                        for index, (x, y) in enumerate(zip(left, right)):
                            x, y = np.asarray(x), np.asarray(y)
                            where = f'owner {owner} held {held} leaf {index}'
                            self.assertEqual((x.dtype, x.shape), (y.dtype, y.shape), where)
                            self.assertEqual(x.tobytes(), y.tobytes(), where + ' differs')


if __name__ == '__main__':
    unittest.main()
