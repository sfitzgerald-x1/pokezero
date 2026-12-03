"""Remote replay of the second constructor batch's retained roots; no new games or model forwards.

A live public retype (r4a3's Kecleon after Color Change, Castform under Forecast) and Pressure's PP floor (an opponent move
charged its max PP + 1 under our Pressure; the same root with one more use is still refused). For a retyped root each world's
completed public carry (constructor_worlds.fill_shown_types, as prepare_roots completes it) shows the live type, as the device's
color_change and forecast hooks write it. The trap fixtures of the same batch replay in phase_d_trap_walls_replay.py.

usage: python tests/phase_d_constructor_walls_batch2_replay.py --metadata .. --vocabulary .. --showdown-root .. --node-binary ..
       --expected-metadata-sha256 .. --expected-vocabulary-sha256 .. [--baseline]
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
from gpu_engine import constructor_worlds
from gpu_engine.phase_d_protocol_constructor import ProtocolConstructor, load_inputs

FIXTURES = Path(__file__).parent / 'fixtures' / 'phase_d_constructor_walls_batch2'


class Batch2Replay(unittest.TestCase):
    constructor = None
    baseline = False
    outcomes = []
    tables = None

    def setUp(self):
        shared = type(self).constructor
        self.constructor = ProtocolConstructor(catalog=shared.catalog, source=shared.source, metadata=shared.metadata,
            owning_config=shared.owning_config, count=16, seed=20261103, functions=shared.functions)

    def replay(self, name):
        data = json.loads((FIXTURES / (name + '.json')).read_text())
        request = data['request']
        self.assertEqual(hashlib.sha256(''.join(x + '\n' for x in request['lines']).encode()).hexdigest(), data['prefix_sha256'])
        owner = int(request['owner'][1]) - 1;foe = 1 - owner
        vocab = self.constructor.metadata['vocabulary']
        made = error = None
        try:_, made, _ = self.constructor.prepare(request, request['decision_index'])
        except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:error = type(exc).__name__ + ':' + str(exc)
        worlds = () if made is None else made.worlds
        outcome = dict(built=sum(w.state is not None for w in worlds), error=error,
                       refusals=dict(Counter(r for w in worlds for r in w.refusals)))
        self.outcomes.append(dict(fixture=name, **outcome))
        self.assertEqual(outcome, data['main' if self.baseline else 'patched'])
        if self.baseline or not outcome['built']:return
        self.assertEqual(len(worlds), 16)
        names = lambda row:[vocab['types'][int(x)] if int(x) else None for x in row]
        if type(self).tables is None:type(self).tables = constructor_worlds.carry_tables(self.constructor.metadata, self.constructor.catalog)
        for w, expected in zip(worlds, data['checks']['per_world'], strict=True):
            state = w.state
            self.assertEqual(w.index, expected['world'])
            facts = {}
            if 'species' in expected:
                side = owner if name.startswith('castform') else foe
                active = int(state.active[0, side])
                facts['species'] = vocab['species'][int(state.species[0, side, active])]
                for key in ('types', 'base_types'):facts[key] = names(np.asarray(getattr(state, key))[0, side, active])
                filled = constructor_worlds.fill_shown_types(state, w.public, type(self).tables)
                public = int(np.asarray(w.public.physical_to_public)[0, side, active])
                self.assertEqual(names(np.asarray(filled.shown_types)[0, side, public]), facts['types'])
            if 'pp' in expected:
                slot = expected['slot'];matches = [i for i, m in enumerate(np.asarray(state.moves)[0, foe, slot]) if vocab['moves'][int(m)] == expected['move']]
                self.assertEqual(len(matches), 1)
                facts.update(slot=slot, move=expected['move'], pp=int(state.pp[0, foe, slot, matches[0]]))
                checks = next(x['checks'] for x in made.mapper_diagnostics if x['world'] == w.index)
                self.assertTrue(any(x.get('pressure_floor') and x['status'] == 'CLEAR' for x in checks))
            self.assertEqual(facts, {k: v for k, v in expected.items() if k != 'world'})

    def test_kecleon(self):self.replay('kecleon_color_change')
    def test_castform(self):self.replay('castform_forecast')
    def test_pressure_floor(self):self.replay('pressure_pp_floor')
    def test_pressure_overflow_refused(self):self.replay('pressure_pp_floor_plus_one_use')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('metadata', 'vocabulary', 'showdown-root', 'node-binary', 'expected-metadata-sha256', 'expected-vocabulary-sha256'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--baseline', action='store_true')
    args = parser.parse_args()
    catalog, source, metadata, config = load_inputs(args)
    Batch2Replay.constructor = ProtocolConstructor(catalog=catalog, source=source, metadata=metadata, owning_config=config, count=16, seed=20261103)
    Batch2Replay.baseline = args.baseline
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Batch2Replay))
    print(json.dumps(dict(passed=result.wasSuccessful(), outcomes=Batch2Replay.outcomes), sort_keys=True))
    raise SystemExit(0 if result.wasSuccessful() else 1)
