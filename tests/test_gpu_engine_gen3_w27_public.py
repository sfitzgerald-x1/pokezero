"""Gen 3 batch W27 public / adapter surface: the simulator adapter, the tape writers and the lifecycle trace.

WIRE-RULINGS M15.R6 / G9: the bounced copy's numeric accuracy roll is ChanceInputs.bounce_accuracy[holder]; on the
simulator side gpu_engine/chance_hooks.cjs answers that copy's tryMoveHit randomChance from the tape's optional
bounce_accuracy [2] (role 'bounce_accuracy', one read per holder per nonce), never from draws[holder][6]. Gen 3 useMove
sets activePokemon to the holder, so the adapter's seat(this) is the reflecting seat (data/mods/gen4/moves.ts magiccoat
:814-823; sim/battle-actions.ts useMove).

Source level (no Node run), as tests/test_gpu_engine_gen3_w15.py ChanceHookMappingTests, plus effect_probe's pure tape
helpers. The device-public hooks are left unchanged (they have no refusal facility); the lifecycle trace marks every
stolen / bounced / setter lane UNKNOWN (status_callbacks.unknown), so no public receipt is claimed for the new lines.
"""
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ChanceHookAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = (ROOT / 'gpu_engine' / 'chance_hooks.cjs').read_text(encoding='utf-8')

    def test_bound_and_tape_validation(self):
        self.assertIn('const BOUNCE_ACCURACY_BOUND=100;', self.source)
        self.assertIn('&&(c.bounce_accuracy===undefined||row(c.bounce_accuracy,[BOUNCE_ACCURACY_BOUND,BOUNCE_ACCURACY_BOUND]))',
                      self.source)

    def test_the_bounced_branch_reads_the_holders_column_before_the_generic_accuracy(self):
        head = "if(from.includes('tryMoveHit')&&d===100&&this.activeMove?.hasBounced){"
        generic = "if(from.includes('tryMoveHit')&&d===100)return accuracyRoll(this,c,s,n);"      # W05's generic branch
        start, end = self.source.index(head), self.source.index(generic)
        self.assertLess(start, end)
        self.assertEqual(self.source.count(head), 1)
        body = self.source[start:end]
        self.assertIn("if(!Array.isArray(c.bounce_accuracy))return unknown('BOUNCE_ACCURACY_STREAM_ABSENT',{side:s});", body)
        self.assertIn("return take(c,'bounce_accuracy',s,c.bounce_accuracy[s],undefined,n)<n;", body)
        for absent in ('draws[', '1-s', 'secondary', 'random_power'):
            self.assertNotIn(absent, body.split('\n', 1)[1])

    def test_engine_side_decode_is_the_same_roll(self):
        """The engine reads roll < accuracy_count (mechanics.accuracy_hit), the adapter random(100) < n with n the
        simulator's modified accuracy: the same predicate on the same raw value."""
        engine = (ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8')
        self.assertIn('bounce_accuracy_draws[rows,_w27_holder]', engine)
        self.assertIn('BOUNCE_ACCURACY_BOUND = 100', engine)


class TapeWriterTests(unittest.TestCase):
    def test_fidelity_tape_carries_the_stream_and_the_saved_copy(self):
        src = (ROOT / 'gpu_engine' / 'fidelity.py').read_text(encoding='utf-8')
        self.assertIn('BOUNCE_ACCURACY_SALT,BOUNCE_ACCURACY_BOUND=4582575,100', src)
        self.assertIn("if hasattr(state,'bounce_accuracy_draws'):bounce_accuracy=state.bounce_accuracy_draws", src)
        self.assertIn('bounce_accuracy=np.asarray(bounce_accuracy)[0].tolist())', src)

    def test_effect_probe_carries_the_pair_only_where_a_scenario_names_it(self):
        """An optional bank, as W05's multihit: a tape recorded before W27 (the kernel witnesses') still steps, a scenario
        that names or requires the pair carries it, and each optional bank is decided on its own."""
        from gpu_engine import effect_probe as ep
        self.assertNotIn('bounce_accuracy', ep.DEFAULT_TAPE)
        self.assertEqual((ep.OPTIONAL_TAPE['bounce_accuracy'], ep.BOUNDS['bounce_accuracy']), ([0, 0], 100))
        self.assertIn('bounce_accuracy', ep.REQUIRABLE)
        case = dict(case_id='base', assignment={})
        plain, _ = ep.step_inputs({}, case, 0)
        self.assertEqual(set(plain), set(ep.DEFAULT_TAPE))
        for scenario, want in ((dict(tape={'bounce_accuracy.1': 85}), [0, 85]),
                               (dict(tape_steps={'0': {'bounce_accuracy.0': 7}}), [7, 0]),
                               (dict(require_fields=['bounce_accuracy']), [0, 0])):
            with self.subTest(scenario=scenario):
                tape, aux = ep.step_inputs(scenario, case, 0)
                self.assertEqual(tape['bounce_accuracy'], want)
                self.assertNotIn('multihit', tape)
                self.assertEqual(aux, ep.DEFAULT_AUX)
        multihit, _ = ep.step_inputs(dict(require_fields=['multihit']), case, 0)
        self.assertNotIn('bounce_accuracy', multihit)
        self.assertEqual(ep.OPTIONAL_TAPE['bounce_accuracy'], [0, 0])          # the neutral bank is copied, never edited
        for field, value in (('bounce_accuracy.0', 100), ('bounce_accuracy.0', -1), ('bounce_accuracy.2', 0)):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                ep._check_value(field, value)

    def test_move_proof_draws_the_pair_last(self):
        """Appended, but drawn after W05's optional bank, so every earlier draw keeps its value for every seed."""
        from gpu_engine import effect_probe as ep, move_proof as mp
        self.assertEqual(mp.APPENDED_TAPE_STREAMS, ('random_power', 'residual_ties', 'lock_fatigue', 'crit_third'))
        self.assertEqual(mp.LATE_TAPE_STREAMS, ('conversion_type', 'bounce_accuracy'))
        src = (ROOT / 'gpu_engine' / 'move_proof.py').read_text(encoding='utf-8')
        self.assertIn("('bounce_accuracy', (2,), transition.BOUNCE_ACCURACY_BOUND)", src)
        rows = (('random_power', (2,), ep.BOUNDS['random_power']), ('residual_ties', (8,), ep.BOUNDS['residual_ties']))
        banks = (('multihit', (2, 20), ep.MULTIHIT_BOUNDS),)
        scenario = dict(move='toxic', name='w27', lane_cases=[])
        before, aux = mp._random_tape(ep, scenario, 0, 0, (rows, ()), banks)
        after, aux2 = mp._random_tape(ep, scenario, 0, 0, ((*rows, ('bounce_accuracy', (2,), 100)), ()), banks)
        self.assertEqual({k: v for k, v in after.items() if k != 'bounce_accuracy'}, before)
        self.assertEqual(aux, aux2)
        self.assertTrue(all(0 <= v < 100 for v in after['bounce_accuracy']))


class LifecycleTraceTests(unittest.TestCase):
    """No owning public receipt exists for a steal, a bounce, the copy's lines or the setter's -singleturn line: each such
    lane is UNKNOWN on the lifecycle trace (fail closed), and the W27 blocks write no device-public feature."""
    @classmethod
    def setUpClass(cls):
        cls.src = (ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8')

    def block(self, head, until):
        start = self.src.index(head)
        return self.src[start:self.src.index(until, start)]

    def test_unknown_on_every_new_lane(self):
        self.assertIn('if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w27_stolen)', self.src)
        self.assertIn('if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w27_bounced)', self.src)

    def test_the_new_blocks_write_no_device_public_feature(self):
        snatch = self.block('SNATCH PREPAREHIT: X7 POSITION 5.1', "X7 POSITION 5.2, THE ORIGINAL MOVE'S TRY GATES")
        coat = self.block('MAGIC COAT TRYHIT: X7 POSITION 8.2',
                          'device_public.reveal_ability(_device_public,work,foe,acts & hit & _wonder)')
        for body in (snatch, coat):
            self.assertNotIn('device_public.feature(', body)
            self.assertNotIn('device_public.move(', body)

    def test_declaration_bookkeeping_is_the_original_actors(self):
        for line in ('device_public.move(_device_public,work,_w27_actor,move,_called_line',
                     'public_callbacks.move(_public_trace,_w27_actor,work.active[rows,_w27_actor],',
                     "locked = _active(work.choice_move,work,_w27_actor)"):
            self.assertIn(line, self.src)


if __name__ == '__main__':
    unittest.main()
