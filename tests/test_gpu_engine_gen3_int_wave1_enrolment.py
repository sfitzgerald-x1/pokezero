"""Gen 3 wave-1 integration (verdict section 1, "Missing enrolment"): residual_volatiles.py is a live kernel and planner
dependency (transition.py and baton.py import it; both planners import its FAINT_CLEAR for the residual_ties holder
proof), so it is enrolled like every other transition-domain module:

- `residual_volatiles` sits right after `residual_order` in chance_consumers.DOMAIN_MODULES, phase_d_chance.DOMAIN_MODULES
  and conditional_law.KERNEL_MODULES;
- 'residual_volatiles.py' is pinned at the seven sites S + D + W: chance_consumers_pins.SOURCE_PINS,
  phase_d_chance.SOURCE_PINS (S); chance_consumers_pins.DOMAIN_PINS, phase_d_chance.DOMAIN_PINS, ordinary_law.DOMAIN_PINS,
  conditional_law.KERNEL_PINS (D); engine_source_frame_witness.SOURCE_PINS (W).

A mutation of residual_volatiles.py's bytes, made in a temporary copy of gpu_engine (scratch_engine, the way
tests/test_gpu_engine_source_pin_refresh.py builds one) and served to the gates that read their own package directory
(the Path.read_bytes redirection tests/test_gpu_engine_source_pin_gates.py uses), must trip each gate by its own
refusal code, naming the module: one test per gate.

Before the enrolment none of these could fail: no gate read residual_volatiles.py, so a mutated copy was admitted.

The pins were seeded with the string '0' and are written by scripts/refresh_source_pins.py in the reviewed refresh, as
every pin value is. Until that refresh (and while any other held pin is stale) the positive controls here fail, and a
gate names the first drifting module rather than this one: that is a failure, not a skip, and it is the point.
"""
from contextlib import contextmanager
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from gpu_engine import chance_consumers as cc, conditional_law as cl, ordinary_law as ol, phase_d_chance as pd  # noqa: E402
from gpu_engine import future_state as mapping  # noqa: E402
from tests import _source_pins as pins  # noqa: E402
from tests.test_gpu_engine_source_pin_refresh import scratch_engine  # noqa: E402
from test_gpu_engine_source_pin_gates import ENGINE, READ, plan  # noqa: E402
from test_gpu_engine_chance_consumers import fixture  # noqa: E402

MODULE = 'residual_volatiles'
TARGET = MODULE + '.py'
# The seven sites the verdict names (S + D + W), as (file, table).
SITES = (('chance_consumers_pins.py', 'SOURCE_PINS'), ('phase_d_chance.py', 'SOURCE_PINS'),
         ('chance_consumers_pins.py', 'DOMAIN_PINS'), ('phase_d_chance.py', 'DOMAIN_PINS'),
         ('ordinary_law.py', 'DOMAIN_PINS'), ('conditional_law.py', 'KERNEL_PINS'),
         ('engine_source_frame_witness.py', 'SOURCE_PINS'))


@contextmanager
def mutated_residual_volatiles():
    """A temporary copy of gpu_engine whose residual_volatiles.py has one appended line; while open, the gates that
    read gpu_engine/residual_volatiles.py from their own directory read the copy's mutated bytes. Yields (the copy's
    gpu_engine directory, the mutated bytes)."""
    with tempfile.TemporaryDirectory() as scratch:
        engine = scratch_engine(scratch) / 'gpu_engine'
        path = engine / TARGET
        path.write_bytes(READ(path) + b'\n# a mutation of the newly enrolled module\n')
        mutated = READ(path)
        assert mutated != READ(ENGINE / TARGET)

        def read(self):
            return mutated if self.name == TARGET and self.parent == ENGINE else READ(self)

        with patch.object(Path, 'read_bytes', read):
            yield engine, mutated


class ResidualVolatilesEnrolmentTests(unittest.TestCase):
    def test_residual_volatiles_is_listed_after_residual_order_and_pinned_at_all_seven_sites(self):
        for holder, listing in (('chance_consumers.py', 'DOMAIN_MODULES'), ('phase_d_chance.py', 'DOMAIN_MODULES'),
                                ('conditional_law.py', 'KERNEL_MODULES')):
            with self.subTest(listing=f'{holder}:{listing}'):
                names = pins.modules(holder, listing)
                self.assertEqual(names.count(MODULE), 1)
                self.assertEqual(names[names.index('residual_order') + 1], MODULE)
        self.assertEqual(cc.DOMAIN_MODULES, pd.DOMAIN_MODULES)
        self.assertEqual(cc.DOMAIN_MODULES, cl.KERNEL_MODULES)
        for file, var in SITES:
            with self.subTest(site=f'{file}:{var}'):
                loaded = pins.table(file, var)
                self.assertIn(TARGET, loaded)
                self.assertEqual(len(loaded), pins.PIN_COUNTS[(file, var)])
        # The planners' source pins name it because both import FAINT_CLEAR from it.
        for planner in (cc, pd):
            self.assertIs(planner.RESIDUAL_VOLATILE_BITS, __import__('gpu_engine.residual_volatiles', fromlist=['FAINT_CLEAR']).FAINT_CLEAR)

    def test_the_planner_source_gate_refuses_a_mutated_residual_volatiles(self):
        for planner in (cc, pd):
            with self.subTest(gate=planner.__name__):
                data, meta = fixture()
                self.assertIsInstance(plan(planner, data, meta), planner.ConsumerPlan)   # the tree as it is
                with mutated_residual_volatiles() as (_, mutated):
                    out = plan(planner, data, meta)
                self.assertIsInstance(out, mapping.Refused)
                self.assertEqual(out.gaps[0].code, 'CONSUMER_SOURCE_DRIFT')
                self.assertIn(repr((TARGET, hashlib.sha256(mutated).hexdigest())), out.gaps[0].detail)

    def test_the_domain_gates_refuse_a_mutated_residual_volatiles(self):
        self.assertIsNone(cc._domain_drift(ENGINE))
        self.assertIsNone(pd._domain_drift(ENGINE))
        with mutated_residual_volatiles() as (engine, mutated):
            # The temporary tree itself, through the gate's own root argument.
            self.assertEqual(cc._domain_drift(engine), TARGET)
            self.assertEqual(pd._domain_drift(engine), TARGET)
            # End to end through each planner, with its source pin admitting the mutated bytes, so the refusal is the
            # domain gate's own.
            for planner in (cc, pd):
                with self.subTest(gate=planner.__name__), patch.dict(planner.SOURCE_PINS, {TARGET: hashlib.sha256(mutated).hexdigest()}):
                    data, meta = fixture()
                    out = plan(planner, data, meta)
                    self.assertIsInstance(out, mapping.Refused)
                    self.assertEqual((out.gaps[0].code, out.gaps[0].detail), ('CONSUMER_DOMAIN_DRIFT', TARGET))
            # ordinary_law hashes chance_consumers.DOMAIN_MODULES against its own DOMAIN_PINS.
            with self.assertRaisesRegex(ValueError, r'^ORDINARY_CONSUMER_DOMAIN_DRIFT: residual_volatiles\.py$'):
                ol._source_certificate()

    def test_the_kernel_gate_refuses_a_mutated_residual_volatiles(self):
        cl._source_certificate()   # the tree as it is
        with mutated_residual_volatiles(), \
                self.assertRaisesRegex(ValueError, r'^CONSUMER_DOMAIN_DRIFT: residual_volatiles\.py$'):
            cl._source_certificate()

    def test_the_frame_witness_refuses_a_mutated_residual_volatiles(self):
        from gpu_engine import engine_source_frame_witness as witness
        witness._source()   # the tree as it is
        with mutated_residual_volatiles(), \
                self.assertRaisesRegex(ValueError, r'^ACTUAL_KERNEL_SOURCE_DRIFT: residual_volatiles\.py$'):
            witness._source()


if __name__ == '__main__':
    unittest.main()
