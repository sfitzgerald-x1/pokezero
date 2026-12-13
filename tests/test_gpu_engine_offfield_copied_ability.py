"""A valid copied ability held for an off-field Pokemon does not contribute to observation features.

When a Trace holder leaves the field, Showdown prints nothing and the simulator reverts it to its own ability. The host
public fold keeps the copy in public_abilities' running ledger for that slot until the same Pokemon returns; the device
public carry clears it at the departure. For observation inputs (and so for raw-policy decisions) the difference does not
matter, because valid off-field copies do not contribute to observation features; this module pins that for both
encoders. It makes no claim about search: search worlds built from the host fold carry the copy onto benched slots
(see the note at the trace entries of gpu_engine/effect_probe_device.py ALLOWLIST).

- The host fold's v4 encode (the play-time adapter and the retained collector): with a tracer switched out, switched out
  asleep, or fainted and replaced, every output for both owners is byte-identical whether the off-field slot holds the
  copy, a trapping ability, Early Bird, or nothing.
- The device collector's encoder (engine_device_observation.encode): a borrowed ability held on a present off-field
  slot, own or foe, leaves every output unchanged, while the same value on the active slot is a written input.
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
        """The host fold's v4 encode: the play-time adapter (JaxRecordedAdapter) and the retained collector's encoder."""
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
        # Also hold a trapping ability and Early Bird: the exact-state features key a benched foe's trap flag and a
        # sleeping foe's wake certainty on its known ability.
        trapper = f.catalog.abilities.ability_id('Arena Trap')
        early_bird = f.catalog.abilities.ability_id('Early Bird')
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
                    for held in (copy, trapper, early_bird):
                        kept = encode(holding(held), own, side)
                        self.assertEqual(np.asarray(kept.observation.admitted).tolist(), [True])
                        left = jax.tree_util.tree_leaves(kept)
                        self.assertEqual(len(left), len(right))
                        for index, (x, y) in enumerate(zip(left, right)):
                            x, y = np.asarray(x), np.asarray(y)
                            where = f'owner {owner} held {held} leaf {index}'
                            self.assertEqual((x.dtype, x.shape), (y.dtype, y.shape), where)
                            self.assertEqual(x.tobytes(), y.tobytes(), where + ' differs')

    def test_device_encoder_masks_off_field_borrowed_abilities(self):
        """The device collector's encoder (engine_device_observation.encode): a borrowed ability held on a present,
        off-field slot, own or foe, leaves every output unchanged; the same value on the active slot is written."""
        import jax
        import numpy as np
        import jax.numpy as j
        from gpu_engine import engine_device_observation as e
        from test_gpu_engine_device_observation import DeviceObservationTests
        DeviceObservationTests.setUpClass()
        fixture = DeviceObservationTests()
        state, public, owners, legal = fixture.facts(b=2)
        # A second present, living, off-field foe (public slot 1) beside the active foe (public slot 0).
        public = public._replace(species=public.species.at[:, 1].set(2), level=public.level.at[:, 1].set(80),
                                 present=public.present.at[:, 1].set(True))
        tables = DeviceObservationTests.tables
        zero = j.zeros((2, 6), j.int32)
        def run(foe, own):
            return e.encode(state, public._replace(borrowed_ability=foe, own_borrowed_ability=own), tables,
                            observer_sides=owners, legal_action_mask=legal)
        def leaves(x):
            return [np.asarray(v) for v in jax.tree_util.tree_leaves(x)]
        cleared = leaves(run(zero, zero))
        # Own tokens are in request order: token 0 is the active (own_order puts physical 1, the active, first).
        off_field = j.zeros((2, 6), bool).at[:, 1:].set(True)
        for held in (1, 2):   # the fixture's engine abilities: immunity, pressure
            with self.subTest(held=held):
                value = j.where(off_field, held, 0)
                kept = leaves(run(value, value))
                self.assertEqual(len(kept), len(cleared))
                for index, (x, y) in enumerate(zip(kept, cleared)):
                    self.assertEqual((x.dtype, x.shape), (y.dtype, y.shape), f'held {held} leaf {index}')
                    self.assertEqual(x.tobytes(), y.tobytes(), f'held {held} leaf {index} differs')
                # Positive control, each side on its own: on the active slot the same value is a written input.
                for side, (foe, own) in (('foe', (zero.at[:, 0].set(held), zero)), ('own', (zero, zero.at[:, 0].set(held)))):
                    active = leaves(run(foe, own))
                    self.assertTrue(any(x.tobytes() != y.tobytes() for x, y in zip(active, cleared)), f'{side} active not written')


if __name__ == '__main__':
    unittest.main()
