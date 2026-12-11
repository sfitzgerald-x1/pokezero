"""Damage-calculator input layer (V2 next-run recipe item 3).

- the vectorized calculator against the scalar reference (gen3_damage_rolls + brute-force KO enumeration) on
  synthetic rows built from the gen3 randbats pool, in the numpy, Torch and JAX backends;
- backend parity of the normalized features;
- reachability of every table entry against data/random-battles/gen3/sets.json;
- model wiring: zero projection is the identity, warm start / resume, world-size branch, checkpoint and archive
  round trip, and flag OFF leaves checkpoints and archives unchanged.
CPU only (CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu).
"""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from pokezero import damage_calc as dc, damage_calc_model as calc_model, damage_calc_reference as ref
from _showdown_root import requires_showdown, showdown_root

try:
    import torch
except ImportError:
    torch = None
try:
    import jax  # noqa: F401
except ImportError:
    jax = None

ITEMS = ('leftovers', 'choiceband', 'lumberry', 'salacberry', 'petayaberry', 'liechiberry', 'whiteherb', 'thickclub',
         'stick', 'souldew', 'silkscarf', 'lightball', 'twistedspoon')
_CACHE = {}


def pool():
    if 'pool' not in _CACHE:
        sets = json.loads((showdown_root() / 'data/random-battles/gen3/sets.json').read_text())
        _CACHE['pool'] = sets
    return _CACHE['pool']


def dex():
    if 'dex' not in _CACHE:
        from pokezero.dex import load_showdown_dex_cached
        _CACHE['dex'] = load_showdown_dex_cached(showdown_root())
    return _CACHE['dex']


def synthetic(rows, seed):
    """(cats [R,29,41] int32, nums [R,29,132] float32, tables, text) from the gen3 randbats pool."""
    from pokezero.dex import normalize_id
    sets = pool()
    moves = sorted({m for v in sets.values() for s in v['sets'] for m in s['movepool']})
    species = sorted(sets)
    abilities = sorted({normalize_id(a) for v in sets.values() for s in v['sets'] for a in s.get('abilities', [])})
    tokens = ([f'species:{s}' for s in species] + [f'move:{m}' for m in moves if not m.startswith('hiddenpower')]
              + ['move:hiddenpower'] + [f'belief:possible_move:{m}' for m in moves]
              + [f'belief:possible_ability:{a}' for a in abilities] + [f'belief:possible_item:{i}' for i in ITEMS]
              + [f'type:{t}' for t in dc.TYPE_NAMES] + [f'status:{s}' for s in dc.STATUS_NAMES[1:]]
              + ['weather:raindance', 'weather:sunnyday', 'weather:sandstorm', 'volatile:flashfire',
                 'volatile:transform', 'volatile:substitute'])
    tables, meta = dc.build_tables(tokens, dex())
    row = {t: i for i, t in enumerate(tokens, start=1)}
    rng = np.random.default_rng(seed)
    L = dc.LAYOUT
    cats = np.zeros((rows, 29, 41), np.int32)
    nums = np.zeros((rows, 29, 132), np.float32)

    def mon(tc, tn, name, opponent, active):
        info = dex().species_info(name)
        for k, t in enumerate([t for t in info.types if normalize_id(t) in dc.TY][:2]):
            tc[L['CAT_TYPE'][k]] = row[f'type:{normalize_id(t)}']
        tc[0] = row[f'species:{name}']
        tn[L['LEVEL']] = int(rng.integers(60, 101)) / 100
        tn[L['PRESENT']] = 1
        tn[L['ACTIVE']] = 1.0 if active else 0.0
        if rng.random() < 0.25:
            tc[L['CAT_STATUS']] = row['status:' + str(rng.choice(dc.STATUS_NAMES[1:]))]
        if active:
            for c in L['BOOST']:
                tn[c] = int(rng.integers(-2, 3)) / 6 if rng.random() < 0.3 else 0.0
            if tc[L['CAT_STATUS']] == row['status:tox']:
                tn[L['TOXIC_STAGE']] = int(rng.integers(1, 6)) / 15
            if rng.random() < 0.1:
                tc[L['VOLATILE'][0]] = row['volatile:flashfire']
        abil = [normalize_id(a) for s in sets[name]['sets'] for a in s.get('abilities', [])]
        movepool = sorted({m for s in sets[name]['sets'] for m in s['movepool']})
        if not opponent:
            stats = [int(rng.integers(80, 400)) for _ in range(6)]
            for c, v in zip(L['ACTUAL'], stats):
                tn[c] = v / 714
            tn[L['HP_FRACTION']] = 0.0 if rng.random() < 0.08 else int(rng.integers(1, stats[0] + 1)) / stats[0]
            tc[L['CAT_ABILITY']] = row[f'belief:possible_ability:{abil[0]}']
            tc[L['CAT_ITEM']] = row[f'belief:possible_item:{rng.choice(ITEMS)}']
            if rng.random() < 0.6:
                for k, m in enumerate(sorted(rng.choice(movepool, size=min(4, len(movepool)), replace=False))):
                    tc[L['CAT_MOVE'] + k] = row[f'belief:possible_move:{m}']
                    tn[L['PP_VALID'] + k] = 1.0
            return movepool
        tn[L['HP_FRACTION']] = 0.0 if rng.random() < 0.08 else int(rng.integers(1, 101)) / 100
        for k, a in enumerate(sorted(set(abil))[:2]):
            tc[L['CAT_ABILITY'] + k] = row[f'belief:possible_ability:{a}']
        if rng.random() < 0.3:
            tc[L['CAT_ABILITY'] + 1] = 0
            tn[L['REVEALED_ABILITY']] = 1.0
        for k, it in enumerate(sorted(rng.choice(ITEMS, size=int(rng.integers(1, 4)), replace=False))):
            tc[L['CAT_ITEM'] + k] = row[f'belief:possible_item:{it}']
        if rng.random() < 0.3:
            tc[L['CAT_ITEM'] + 1:L['CAT_ITEM'] + 6] = 0
            tn[L['REVEALED_ITEM']] = 1.0
        for k, m in enumerate(sorted(rng.choice(movepool, size=min(len(movepool), int(rng.integers(1, 7))),
                                                replace=False))):
            tc[L['CAT_MOVE'] + k] = row[f'belief:possible_move:{m}']
            if rng.random() < 0.5:
                tn[L['PP_VALID'] + k] = 1.0
        return movepool

    for b in range(rows):
        if rng.random() < 0.4:
            cats[b, 0, L['FIELD_WEATHER']] = row[str(rng.choice(['weather:raindance', 'weather:sunnyday',
                                                                 'weather:sandstorm']))]
        own = list(rng.choice(species, size=6, replace=False))
        opp = list(rng.choice(species, size=int(rng.integers(1, 7)), replace=False))
        me = int(rng.integers(0, 6))
        pools = [mon(cats[b, 1 + i], nums[b, 1 + i], s, False, i == me) for i, s in enumerate(own)]
        them = int(rng.integers(0, len(opp)))
        for j, s in enumerate(opp):
            mon(cats[b, 7 + j], nums[b, 7 + j], s, True, j == them)
        for k, m in enumerate(sorted(rng.choice(pools[me], size=min(4, len(pools[me])), replace=False))):
            cats[b, 13 + k, 0] = row['move:hiddenpower' if m.startswith('hiddenpower') else f'move:{m}']
            if m.startswith('hiddenpower'):
                cats[b, 13 + k, L['CAT_TYPE'][0]] = row[f'type:{m[11:]}']
            nums[b, 13 + k, L['PRESENT']] = 1.0
        for k, i in enumerate([i for i in range(6) if i != me][:5]):
            cats[b, 17 + k, 0] = cats[b, 1 + i, 0]
            nums[b, 17 + k, L['PRESENT']] = 1.0
    return cats, nums, tables, meta['text']


def to_numpy(tree):
    if isinstance(tree, dict):
        return {k: to_numpy(v) for k, v in tree.items()}
    if isinstance(tree, (tuple, list)):
        return type(tree)(to_numpy(v) for v in tree)
    if torch is not None and torch.is_tensor(tree):
        return tree.detach().cpu().numpy()
    return np.asarray(tree)


@requires_showdown()
class CalculatorReferenceTests(unittest.TestCase):
    def check_backend(self, ops, cats, nums, tables, text, rows):
        T = dc.device_tables(tables, ops)
        _, _, raw = dc.compute(ops.asarray(cats), ops.asarray(nums), T, ops, want_raw=True)
        raw = to_numpy(raw)
        totals = dict(pairs=0, rolls=0, ko=0, hit=0)
        bad = []
        for b in range(rows):
            counts, mismatches, _ = ref.check_row(cats, nums, text, dex(), raw, b)
            for k in totals:
                totals[k] += counts[k]
            bad += mismatches
        self.assertEqual(bad[:3], [])
        self.assertGreater(totals['rolls'], 5000)
        self.assertGreater(totals['ko'], 100)
        return totals

    def test_numpy_backend_matches_scalar_reference(self):
        cats, nums, tables, text = synthetic(120, seed=1)
        self.check_backend(dc.NumpyOps(), cats, nums, tables, text, 120)

    @unittest.skipIf(torch is None, 'requires torch')
    def test_torch_backend_matches_scalar_reference(self):
        cats, nums, tables, text = synthetic(80, seed=2)
        self.check_backend(dc.TorchOps('cpu'), cats, nums, tables, text, 80)

    @unittest.skipIf(jax is None, 'requires jax')
    def test_jax_backend_matches_scalar_reference(self):
        cats, nums, tables, text = synthetic(80, seed=3)
        self.check_backend(dc.JaxOps(), cats, nums, tables, text, 80)

    @unittest.skipIf(torch is None or jax is None, 'requires torch and jax')
    def test_backends_agree_on_normalized_features(self):
        cats, nums, tables, _ = synthetic(200, seed=4)
        outs = {}
        for ops in (dc.NumpyOps(), dc.TorchOps('cpu'), dc.JaxOps()):
            T = dc.device_tables(tables, ops)
            outs[ops.name] = to_numpy(dc.features(ops.asarray(cats), ops.asarray(nums), T, ops))
        for name in ('torch', 'jax'):
            np.testing.assert_allclose(outs[name], outs['numpy'], rtol=0, atol=2e-6)
        self.assertTrue(np.isfinite(outs['numpy']).all())
        self.assertEqual(outs['numpy'].shape, (200, 29, dc.K))

    @unittest.skipIf(torch is None, 'requires torch')
    def test_store_features_are_chunk_invariant(self):
        cats, nums, tables, _ = synthetic(150, seed=6)
        c, x = torch.as_tensor(cats).long()[:, None], torch.as_tensor(nums)[:, None]
        T = calc_model.tables_to_torch(tables, 'cpu')
        whole = calc_model.store_features(c, x, T, chunk=150)
        self.assertTrue(torch.equal(whole, calc_model.store_features(c, x, T, chunk=64)))
        self.assertEqual(tuple(whole.shape), (150, 1, 29, dc.K))

    @unittest.skipIf(torch is None or not torch.cuda.is_available(), 'requires CUDA')
    def test_cudagraph_precompute_is_bitwise_eager(self):
        cats, nums, tables, _ = synthetic(150, seed=7)
        c, x = torch.as_tensor(cats, device='cuda').long()[:, None], torch.as_tensor(nums, device='cuda')[:, None]
        T = calc_model.tables_to_torch(tables, 'cuda')
        eager = calc_model.store_features(c, x, T, chunk=64)
        for _ in range(2):   # capture, then replay; three chunks, the last one padded
            self.assertTrue(torch.equal(eager, calc_model.store_features(c, x, T, chunk=64, graphed=True)))

    def test_reachability_of_table_entries(self):
        """Every pool move is classified; screens, hail and 2-5 hit moves are absent from the pool."""
        sets = pool()
        moves = {m for v in sets.values() for s in v['sets'] for m in s['movepool']}
        for unreachable in ('reflect', 'lightscreen', 'hail', 'safeguard', 'mist', 'weatherball', 'sandstorm'):
            self.assertNotIn(unreachable, moves)
        multi = [m for m in moves if dc.move_record(m, dex()) and dc.move_record(m, dex())['hits'] > 1]
        self.assertEqual(multi, ['bonemerang'])
        self.assertFalse(moves & {'doubleslap', 'cometpunch', 'furyattack', 'furyswipes', 'pinmissile', 'spikecannon',
                                  'barrage', 'bonerush', 'armthrust', 'bulletseed', 'iciclespear', 'rockblast'})
        for m in sorted(moves):
            info = dex().move_info(m)
            damaging = info is not None and info.gen3_category in ('Physical', 'Special')
            if damaging and not dc.computable(m, dex()):
                self.assertIn(m, dc.NOT_COMPUTED | {'counter', 'mirrorcoat', 'seismictoss'}, m)
        for name in dc.HIGH_CRIT & moves:
            self.assertTrue(dc.move_record(name, dex())['high_crit'])

    def test_layout_matches_encoder(self):
        dc.check_layout()


class FloorDivisionTests(unittest.TestCase):
    """dc._fdiv's short forms (a power-of-two constant as an arithmetic shift; JAX's truncate-and-correct for any other
    positive divisor) equal floor division bitwise over the int32 range, negatives included, in every backend; float
    operands keep plain floor division."""
    DIVISORS = (1, 2, 3, 4, 5, 8, 16, 24, 50, 100, 4096)

    @staticmethod
    def dividends():
        rng = np.random.default_rng(0)
        edge = np.array([-2 ** 31, -2 ** 31 + 1, 2 ** 31 - 1, 2 ** 31 - 2], np.int64)
        return np.concatenate([np.arange(-70000, 70001), rng.integers(-2 ** 31, 2 ** 31, 200000), edge]).astype(np.int32)

    def test_numpy(self):
        a = self.dividends()
        for b in self.DIVISORS:
            np.testing.assert_array_equal(dc._fdiv(a, b), np.floor_divide(a, b), err_msg=str(b))
        var = np.random.default_rng(1).integers(1, 5000, a.shape).astype(np.int32)
        np.testing.assert_array_equal(dc._fdiv(a, var), np.floor_divide(a, var))
        x = np.linspace(-9.5, 9.5, 77, dtype=np.float32)
        np.testing.assert_array_equal(dc._fdiv(x, 4), x // 4)
        self.assertEqual([dc._fdiv(v, 4) for v in (-9, -4, -1, 0, 7)], [-3, -1, -1, 0, 1])

    @unittest.skipIf(torch is None, 'requires torch')
    def test_torch(self):
        a = torch.as_tensor(self.dividends())
        for b in self.DIVISORS:
            self.assertTrue(torch.equal(dc._fdiv(a, b), torch.div(a, b, rounding_mode='floor')), str(b))
        x = torch.linspace(-9.5, 9.5, 77)
        self.assertTrue(torch.equal(dc._fdiv(x, 4), x // 4))

    @unittest.skipIf(jax is None, 'requires jax')
    def test_jax(self):
        import jax.numpy as jnp
        a = jnp.asarray(self.dividends())
        var = jnp.asarray(np.random.default_rng(1).integers(1, 5000, a.shape).astype(np.int32))
        fn = jax.jit(lambda a_, v_: [dc._fdiv(a_, b) for b in self.DIVISORS] + [dc._fdiv(a_, v_), dc._fdiv(a_[:7, None], v_[None, :9])])
        want = [jnp.floor_divide(a, b) for b in self.DIVISORS] + [jnp.floor_divide(a, var),
                                                                   jnp.floor_divide(a[:7, None], var[None, :9])]
        for got in (fn(a, var), [dc._fdiv(a, b) for b in self.DIVISORS] + [dc._fdiv(a, var), dc._fdiv(a[:7, None], var[None, :9])]):
            for g, w in zip(got, want):
                self.assertEqual(g.dtype, w.dtype)
                np.testing.assert_array_equal(np.asarray(g), np.asarray(w))
        x = jnp.linspace(-9.5, 9.5, 77, dtype=jnp.float32)
        np.testing.assert_array_equal(np.asarray(dc._fdiv(x, 4)), np.asarray(x // 4))


class FakeDex:
    def move_info(self, move):
        return None

    def species_info(self, species):
        return None

    def effectiveness(self, move_type, types):
        return 1.0


def fake_tables(rows):
    return dc.build_tables([], FakeDex(), rows=rows)[0]


@unittest.skipIf(torch is None, 'requires torch')
class ModelWiringTests(unittest.TestCase):
    def setUp(self):
        import test_v2_trainer as trainer_fixture
        self.fx = trainer_fixture
        self.model, self.loss, self.train = trainer_fixture.configurations(epochs=1, batch_size=3,
                                                                           schedule='mit-thesis', dropout=0.)
        self.tables = fake_tables(self.model.category_vocab_size)
        self.calc = (self.tables, calc_model.declaration(self.tables))
        from pokezero import v2_trainer as v2, v5_training as v5
        self.v2, self.v5 = v2, v5

    def store(self, batch, with_features):
        store = self.fx.store_of(batch, self.model, self.loss, store_id='fixture')
        if with_features:
            calc_model.add_store_features(store, calc_model.tables_to_torch(self.tables, 'cpu'))
        return store

    def test_off_checkpoint_has_no_calc_keys(self):
        runtime = self.v2.create(self.model, self.loss, self.train, self.v2.V2Config(order='shuffled'), enable_v5=True)
        self.assertFalse(calc_model.has_projection(runtime.model))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'off.pt'
            self.v2.save_checkpoint(path, runtime)
            payload = torch.load(path, weights_only=True)
        self.assertNotIn('damage_calc', payload['metadata'])
        self.assertNotIn(calc_model.TABLES_KEY, payload)
        self.assertFalse(any(k.startswith('calc_') for k in payload['state_dict']))

    def test_zero_projection_is_the_identity(self):
        batch = self.fx.varied_batch(rows=6, seed=3)
        off = self.v2.create(self.model, self.loss, self.train, self.v2.V2Config(order='ordered'), enable_v5=True,
                             self_moves=True)
        on = self.v2.create(self.model, self.loss, self.train, self.v2.V2Config(order='ordered'), enable_v5=True,
                            self_moves=True, damage_calc=self.calc)
        self.assertTrue(calc_model.has_projection(on.model))
        on.model.load_state_dict(off.model.state_dict(), strict=False)
        tensors = self.store(batch, True).tensors
        tensors = dict(tensors, calc_features=torch.randn_like(tensors['calc_features']))
        for model in (off.model, on.model):
            model.eval()
        with torch.no_grad():
            experts = self.v2.expert_indices(off.model, 'cpu')
            plain = {k: v for k, v in tensors.items() if k != 'calc_features'}
            a = self.v2.forward_unchecked(off.model, plain, include_auxiliary=True, experts=experts)
            b = self.v2.forward_unchecked(on.model, tensors, include_auxiliary=True, experts=experts)
        self.assertTrue(torch.equal(a.policy_logits, b.policy_logits))
        self.assertTrue(torch.equal(a.value, b.value))
        with torch.no_grad():
            on.model.calc_projection.bias.add_(1.0)
            c = self.v2.forward_unchecked(on.model, tensors, include_auxiliary=True, experts=experts)
        self.assertFalse(torch.equal(a.policy_logits, c.policy_logits))

    def test_warm_start_resume_and_refusals(self):
        batch = self.fx.varied_batch(rows=7, seed=5)
        window = self.v5.DeclaredGameWindow(0, 4, 8)
        with tempfile.TemporaryDirectory() as directory:
            off = self.v2.create(self.model, self.loss, self.train, self.v2.V2Config(order='shuffled'), enable_v5=True,
                                 self_moves=True)
            self.v2.Trainer(off).train(self.store(batch, False), window=window)
            path = Path(directory) / 'off.pt'
            self.v2.save_checkpoint(path, off)
            with self.assertRaisesRegex(ValueError, 'not a warm-start branch'):
                self.v2.load_checkpoint(path, enable_v5=True, damage_calc=self.calc)
            warm = self.v2.load_checkpoint(path, enable_v5=True, damage_calc=self.calc, calc_warm_start=True)
            for name, value in off.model.state_dict().items():
                self.assertTrue(torch.equal(value, warm.model.state_dict()[name]), name)
            self.assertEqual(float(warm.model.calc_projection.weight.abs().sum()), 0.)
            saved = off.optimizer.state_dict()['state']
            loaded = warm.optimizer.state_dict()['state']
            self.assertEqual(set(loaded), set(saved))
            for key in saved:
                self.fx.fixture.assert_tree_equal(self, saved[key], loaded[key])
            window2 = self.v5.DeclaredGameWindow(4, 8, 8)
            report = self.v2.Trainer(warm).train(self.store(batch, True), window=window2)
            self.assertTrue(report['updates'])
            self.assertGreater(float(warm.model.calc_projection.bias.abs().sum()), 0.)
            on_path = Path(directory) / 'on.pt'
            self.v2.save_checkpoint(on_path, warm)
            payload = torch.load(on_path, weights_only=True)
            self.assertEqual(payload['metadata']['damage_calc'], self.calc[1])
            again = self.v2.load_checkpoint(on_path, enable_v5=True, damage_calc=self.calc)
            self.fx.fixture.assert_tree_equal(self, warm.model.state_dict(), again.model.state_dict())
            self.fx.fixture.assert_tree_equal(self, warm.optimizer.state_dict(), again.optimizer.state_dict())
            with self.assertRaisesRegex(ValueError, 'damage-calc declaration differs'):
                self.v2.load_checkpoint(on_path, enable_v5=True)

    def test_resume_with_calc_is_bitwise_uninterrupted_run(self):
        batch = self.fx.varied_batch(rows=7, seed=11)
        model, loss, train = self.fx.configurations(epochs=3, batch_size=2, schedule='mit-thesis')
        tables = fake_tables(model.category_vocab_size)
        calc = (tables, calc_model.declaration(tables))
        config = self.v2.V2Config(order='shuffled', check_interval=3, optimizer='fused')
        window = self.v5.DeclaredGameWindow(0, 5, 10)
        store = self.fx.store_of(batch, model, loss, store_id='fixture')
        store.tensors['calc_features'] = torch.randn((store.rows, 1, 29, dc.K), generator=torch.Generator().manual_seed(1))
        full = self.v2.create(model, loss, train, config, enable_v5=True, self_moves=True, damage_calc=calc)
        with torch.no_grad():
            full.model.calc_projection.weight.normal_(generator=torch.Generator().manual_seed(2))
        start = {k: v.clone() for k, v in full.model.state_dict().items()}
        expected = self.v2.Trainer(full).train(store, window=window)
        partial = self.v2.create(model, loss, train, config, enable_v5=True, self_moves=True, damage_calc=calc)
        partial.model.load_state_dict(start)
        first = self.v2.Trainer(partial).train(store, window=window, max_updates=5)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'v2.pt'
            self.v2.save_checkpoint(path, partial)
            resumed = self.v2.load_checkpoint(path, enable_v5=True, expected_train_config=train, damage_calc=calc)
        rest = self.v2.Trainer(resumed).train(store, window=window)
        self.assertEqual(first['updates'] + rest['updates'], expected['updates'])
        self.fx.fixture.assert_tree_equal(self, full.model.state_dict(), resumed.model.state_dict())

    def test_world_size_change_only_when_allowed(self):
        from pokezero.v2_trainer import _v2_digest
        runtime = self.v2.create(self.model, self.loss, self.train, self.v2.V2Config(order='shuffled'), enable_v5=True,
                                 self_moves=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'ws.pt'
            self.v2.save_checkpoint(path, runtime)
            payload = torch.load(path, weights_only=True)
            section = dict(payload['v2'], world_size=4, rng_by_rank=[payload['v2']['rng_by_rank'][0]] * 4)
            payload = dict(payload, v2=section, v2_sha256=_v2_digest(section))
            forged = Path(directory) / 'ws4.pt'
            torch.save(payload, forged)
            with self.assertRaisesRegex(ValueError, 'original world size'):
                self.v2.load_checkpoint(forged, enable_v5=True)
            loaded = self.v2.load_checkpoint(forged, enable_v5=True, allow_world_size_change=True)
        self.assertEqual(loaded.world_size, 1)

    @unittest.skipIf(jax is None, 'requires jax')
    def test_archive_round_trip_matches_the_learner(self):
        from gpu_engine import v5_model as actor
        batch = self.fx.varied_batch(rows=6, seed=8)
        runtime = self.v2.create(self.model, self.loss, self.train, self.v2.V2Config(order='shuffled'), enable_v5=True,
                                 self_moves=True, damage_calc=self.calc)
        with torch.no_grad():
            runtime.model.calc_projection.weight.normal_(generator=torch.Generator().manual_seed(3))
            runtime.model.calc_projection.bias.normal_(generator=torch.Generator().manual_seed(4))
        store = self.store(batch, True)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'v2.pt'; archive = Path(directory) / 'actor.npz'
            saved = self.v2.save_checkpoint(checkpoint, runtime)
            receipt = self.v2.export_actor(checkpoint, archive)
            params, config, metadata = actor.load(archive, expected_archive_sha256=receipt['weights_archive_sha256'],
                expected_checkpoint_sha256=saved['sha256'],
                expected_category_vocabulary_sha256=self.model.category_vocabulary_sha256,
                expected_label_vocabulary_sha256=self.model.label_vocabulary.sha256, enable_v5=True)
        self.assertEqual(metadata['damage_calc'], self.calc[1])
        self.assertIn('calc_projection.weight', params)
        columns = {k: (v.numpy() if torch.is_tensor(v) else v) for k, v in store.tensors.items()}
        columns.update(store.bindings)
        inputs = actor.prepare_inputs(columns, config)
        output = actor.forward(params, inputs, config)
        runtime.model.eval()
        with torch.no_grad():
            expected = self.v2.forward_unchecked(runtime.model, store.tensors, include_auxiliary=False,
                                                 experts=self.v2.expert_indices(runtime.model, 'cpu'))
        np.testing.assert_allclose(np.asarray(output.policy_logits), expected.policy_logits.numpy(), rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(np.asarray(output.value), expected.value.numpy(), rtol=1e-4, atol=1e-5)
        base, calc = calc_model.split_params(params)
        off = actor.forward(base, inputs, config)
        padded = actor.forward(calc_model.with_zero_projection(base, self.tables, config.width), inputs, config)
        np.testing.assert_array_equal(np.asarray(off.policy_logits), np.asarray(padded.policy_logits))
        np.testing.assert_array_equal(np.asarray(off.value), np.asarray(padded.value))


if __name__ == '__main__':
    unittest.main()
