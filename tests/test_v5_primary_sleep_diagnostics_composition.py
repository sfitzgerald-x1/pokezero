"""Exact reviewed source composition and pure B8 diagnostic transport only."""
from pathlib import Path
import subprocess
import unittest
import jax.numpy as j
import numpy as np
from gpu_engine import engine_outcome_diagnostics as diag,v5_hypothetical_batch as batch

# (original bytes, replacement bytes) over the reviewed engine_status_residual_callbacks.py; each occurs exactly once.
STATUS_RESIDUAL_DECLARED_DELTAS=(
    # Showdown pin move: Battle.prototype.faintMessages was renamed resolveFaints upstream.
    (b'faintMessages:Battle.prototype.faintMessages',b'resolveFaints:Battle.prototype.resolveFaints'),
    # Showdown pin move: reviewed callback-source hashes recomputed against the target simulator.
    (b"fieldEvent='5ada727300458c9350861313d56328944a13360b80efba54eca9bcdee979a879'",
     b"fieldEvent='831eda2173d74fdcd1fce4e5a17febf9436ce265fe224b7b91ad084289f390ba'"),
    (b"runAction='6c36c083886cd9f924699a934ba43e3aee101c4c435fdb00a811b476bc9f23df'",
     b"runAction='faeea4f18454d5f11a179d6e561955aa99851cff2b13357dfb1f293b7b701b3a'"),
    (b"spreadDamage='aeefec5d8ad3851ec46a5d1bf73bfffcd74924aa36eda154873de9129a29a7bb'",
     b"spreadDamage='09a8b470f2e4ddee59f59391f1f2370b7a61b3fc151c80bf1c8fa9d724e54062'"),
    (b"faintMessages='62f5ba2782de2f0716c5071a3555ac238a430105b1e2e04e8b96b9cb6c9e5c4b'",
     b"resolveFaints='0b91de41a53324b21267f40a9f31d29dfea1e6410cbccb704ce62b9cbad18255'"),
    # The reader refuses an origin whose revision is not the engine's, by name, before running anything.
    (b'origin=source._rules_origin(source_rules)\n',b'origin=source.require_engine_origin(source._rules_origin(source_rules))\n'),
)

class PrimarySleepCompositionTests(unittest.TestCase):
    def test_reviewed_ordinary_components_and_distinct_private_origins_unchanged(self):
        from gpu_engine import transition
        self.assertEqual(transition.EFFECT_BOUNDS,(16,16,4,2,2))
        groups=(('2b0ec76a',('engine_sleep_powder_callbacks.py','engine_outcome_diagnostics.py','engine_kernel_frame_risk.py','benchmark_retained_games.py')),
            ('c3166bdc',('v5_hypothetical_profile.py','v5_public_branch.py','v5_hypothetical_batch.py','engine_weather_speed_profile.py',
                'engine_leftovers_callbacks.py','engine_leftovers_no_output.py','engine_status_residual_callbacks.py','engine_weather_hp_segment.py')))
        for original,names in groups:
            for name in names:
                path='gpu_engine/'+name
                # Keep the original composition proof at its assembly commit.
                self.assertEqual(subprocess.check_output(['git','show','40228424:'+path]),
                    subprocess.check_output(['git','show',original+':'+path]))
                expected=subprocess.check_output(['git','show','6caf071b:'+path])
                if name=='v5_hypothetical_batch.py':
                    # Only the reviewed fifth-coordinate extension may differ
                    # from this branch's base; every other byte stays bound.
                    for before,after,count in ((b'(1,2,4)',b'(1,2,len(transition.EFFECT_BOUNDS))',2),
                            (b'np.array([16,16,4,2])',b'np.array(transition.EFFECT_BOUNDS)',1)):
                        self.assertEqual(expected.count(before),count)
                        expected=expected.replace(before,after)
                if name=='engine_status_residual_callbacks.py':
                    # Declared deltas, each exactly once; every other byte stays bound to the original:
                    # the Showdown pin move (April f76228a1 -> 24c80eef) renames Battle.prototype.faintMessages
                    # to resolveFaints and changes four reviewed callback-source hashes; and the reader refuses
                    # an origin whose revision is not the engine's, by name, before running its checkout.
                    for before,after in STATUS_RESIDUAL_DECLARED_DELTAS:
                        self.assertEqual(expected.count(before),1,before)
                        expected=expected.replace(before,after)
                    self.assertNotEqual(Path(path).read_bytes().replace(b'resolveFaints:',b'faintMessages:',1),expected)
                self.assertEqual(Path(path).read_bytes(),expected)

    def test_two_literal_outcome_slots_stack_and_take_as_rows_at_b8(self):
        rows=[]
        for n in range(8):
            value=diag.empty(1)
            value=value._replace(words=value.words.at[0,0].set(j.arange(len(diag.FIELDS),dtype=j.int32)+n*100),
                valid=value.valid.at[0,0].set(True),count=j.ones(1,j.int32),overflow=j.array([n==7]))
            rows.append(value)
        stacked,layout=batch._stack(rows)
        self.assertEqual(stacked.words.shape,(8,2,len(diag.FIELDS)))
        self.assertEqual(stacked.count.tolist(),[1]*8)
        for row,original in enumerate(rows):
            result=batch._take(stacked,layout,row,8)
            for before,after in zip(original,result,strict=True):np.testing.assert_array_equal(before,after)
        refused=diag.refused_rows(stacked,np.array([False,True,False,True,False,False,False,True]))
        self.assertEqual([r['row']for r in refused['rows']],[1,3,7])
        self.assertEqual([r['overflow']for r in refused['rows']],[False,False,True])
