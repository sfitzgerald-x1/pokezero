"""Exercise the full host range inside the existing production-transport fixture."""
from contextlib import ExitStack
import copy
import os
import random
from types import SimpleNamespace
from unittest.mock import patch

import test_depthn_prepare_host_worlds as transport
from gpu_engine import phase_d_protocol_constructor as pc
from gpu_engine import phase_d_protocol_world as protocol
from gpu_engine import prepare_pool
from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION


SWITCH = 'POKEZERO_SEARCH_REUSE_MATERIALIZATION_FACTS'


class MaterializationFacts(transport.EndToEndMaterialize):
    # The inherited test supplies the host BattleState, genuine carry and stubbed bridge.
    def check_search_range(self, public, start, inputs):
        public.context.battle_id = 'materialization-facts'
        con = pc.ProtocolConstructor(catalog=inputs.catalog, functions=SimpleNamespace(catalog=inputs.catalog),
            # the bound world source: each world's own-PP carry reads its always-Pressure species (the fixture's own source)
            source=SimpleNamespace(binding_sha256=inputs.root.source_binding_sha256, original=inputs.source.original),
            metadata=inputs.metadata, owning_config=None, rung='DN2W32', count=32, seed=17,
            actor_contract=pc.ActorContract.for_set_source('sets-24c80eef', mechanics_revision=ENGINE_MECHANICS_REVISION))
        prepared = pc.PreparedRoot(public, inputs.root, inputs.lines, (True, False), 32, 17)
        physical = protocol.map_spec.return_value.state
        before = copy.deepcopy(public.materialization_payload)

        def run(enabled):
            draws = []
            starts = []
            origins = []

            class Random(random.Random):
                def getrandbits(self, n):
                    value = super().getrandbits(n)
                    draws.append((n, value))
                    return value

                def random(self):
                    value = super().random()
                    draws.append(('uniform', value.hex()))
                    return value

            def sample(*, rng, **kwargs):
                starts.append(rng.getrandbits(64))
                return (None, 'sample refused') if len(starts) in (1, 17) else (start, None)

            project = protocol._project_effects

            def project_after_refusal(*args):
                if len(starts) == 2:
                    raise ValueError('early projection refusal')
                return project(*args)

            lookup = protocol.transform_facts.public_slots

            def slots_after_refusal(*args):
                if len(starts) == 3:
                    raise IndexError('late transform refusal')
                return lookup(*args)

            def map_world(spec, *, arrays, **kwargs):
                return SimpleNamespace(state=physical._replace(keys=arrays()['keys']))

            native = protocol.materialize_protocol

            def observe(*args, **kwargs):
                world = native(*args, **kwargs)
                origins.append(world.origin_sha256)
                return world

            with ExitStack() as stack:
                def mock(obj, name, fn):
                    return stack.enter_context(patch.object(obj, name, side_effect=fn))

                stack.enter_context(patch.dict(os.environ, {SWITCH: str(int(enabled)),
                    'POKEZERO_SEARCH_BATCH_HOST_STATES': '1'}))
                stack.enter_context(patch.object(protocol, 'random', SimpleNamespace(Random=Random)))
                mock(protocol, '_gen3_randbat_belief_start_override_result', sample)
                mock(protocol, 'map_spec', map_world)
                mock(protocol, 'materialize_protocol', observe)
                projections = mock(protocol, '_project_effects', project_after_refusal)
                slots = mock(protocol.transform_facts, 'public_slots', slots_after_refusal)
                late = [mock(protocol, name, getattr(protocol, name))
                        for name in ('_perish_counts', '_own_pressure', '_leppa_side')]
                part = con.sample_range(prepared, 0, 32)
            self.assertEqual(public.materialization_payload, before)
            self.assertEqual([(w.index, w.refusals) for w in part.worlds if w.state is None],
                             [(0, ('sample refused',)), (1, ('early projection refusal',)),
                              (2, ('late transform refusal',)), (16, ('sample refused',))])
            self.assertEqual(len(set(starts)), 32)
            self.assertEqual(len({x for x in origins if x is not None}), 28)
            self.assertEqual((projections.call_count, slots.call_count, *(m.call_count for m in late)),
                             (2, 2, 1, 1, 1) if enabled else (30, 29, 28, 28, 28))
            return starts, draws, origins, prepare_pool.digest(part)

        control = run(False)
        self.assertEqual(run(True), control)
        self.assertEqual(run(True), control)  # a new range must compute its own facts

        with patch.dict(os.environ, {SWITCH: '1'}), patch.object(protocol, 'world_range') as build:
            for rung, host, stop in [('DN2W32', True, 31), ('other', True, 32), ('DN2W32', False, 32)]:
                with patch.object(con, 'rung', rung), patch.object(protocol, 'HOST_WORLDS', host):
                    con.sample_range(prepared, 0, stop)
                self.assertNotIn('reuse_materialization_facts', build.call_args.kwargs)
