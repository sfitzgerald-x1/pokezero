"""The calculator's extended path (pokezero.damage_calc_extension): selected only by tables that carry it.

What these tests establish, exactly:
- Plain path. The four default vocabularies (turn-merged x feature pack v4) give v1, v5 and K1 class tables whose
  digests equal those pinned from main's code (computed by the same digest function); the extension module's builders
  return the same bytes for them; the tables of those four vocabularies, and the plain build of a vocabulary whose base
  tokens are every token of the Gen 3 universe vocabulary, hold no extension code; for those tables the selector
  returns the plain modules themselves; building the extended namespaces leaves the plain modules' functions and
  globals as they were. Main-against-head identity of source files and traced programs is checked outside this file.
- Selection. Tables with an extension code select the extended namespaces, with single-code tables on both sides of
  each threshold (first item code, first ability code, first species code) in v1, v5 and merged form; their functions
  are the plain modules' own code objects except the overrides and the two replaced v5 functions; damage_calc.compute
  and v5_calc.compute in a rebound namespace reach the overriding damage and crit_chance (a counting spy); on the
  synthetic v1 and v5 states below, the extended namespaces give the plain modules' values bit for bit; the rebinding
  refuses the cases listed in test_rebinding_refuses_what_it_cannot_rebind and shares no mutable object with the plain
  module; this module's mappings are read-only.
- The extension's damage, crit_chance, scalar reference, and v5 cell_block and mix are the plain functions' source plus
  the lines marked '# extension', and nothing else.
- Extended vocabulary (the Gen 3 universe latch, the configuration without turn-merged rows and feature pack v4): every
  table row below the extension is byte-equal to the plain vocabulary's; each extension token sits at its real row,
  after the spare block; the spare rows stay empty; each extension row holds its own token's entry; the class tables
  take the vocabulary itself (no key vector: they derive it) and refuse a text list and a key input.
- Move registry: the committed file equals the pinned simulator's Gen 3 records walked to every leaf, with their digests
  and verdicts; a leaf or value outside the allow-list makes a move not computed (no exception), and changes its
  digest; a record edited without its digest, or a verdict that is not its record's, is refused on load; every key's
  verdict and record agree with an oracle written here from the simulator's raw move data; every extension move row of
  the v1 and v5 tables carries that oracle's values, with KO within n uses off on every one; a registry that disagrees
  with the dex in the fields both carry is refused. The pinned simulator confirms: Double Kick and Twineedle hit
  twice, Bind deals direct and trapping damage, Take Down and Submission recoil 1/4 of the damage dealt.
- Items and abilities: each of the 61 Gen 3 battle items and each of the 5 abilities outside the pool is classified;
  each new item code's damage and Defense effect is checked against the pinned simulator, against gen3_damage_rolls
  with the modifier written out here, against the extension's scalar reference and in every installed array backend;
  the critical-hit items against the simulator's critical-hit stage, the scalar reference and every backend; Damp
  against simulated turns, the scalar reference, every backend, and full v5 cells (Explosion and Self-Destruct, Damp on
  the attacker, the defender, both, and neither), and the class mixture of self_ko when classes disagree.
CPU only.
"""
import hashlib
import inspect
import json
import types
import unittest

import numpy as np

from pokezero import damage_calc as dc, damage_calc_reference as ref, v5_calc as v5, v5_calc_classes as cl
from pokezero import damage_calc_extension as ext, damage_calc_extension_reference as extref
from pokezero import damage_calc_extension_v5 as ext5
from _showdown_root import requires_showdown, showdown_root, showdown_root_str
from test_gen3_universe import EXPECTED_BATTLE_ITEMS

try:
    import torch
except ImportError:
    torch = None
try:
    import jax  # noqa: F401
except ImportError:
    jax = None

# Digests of the tables main's code builds for the default vocabularies (dc.build_tables(tokens, dex, rows=size),
# v5.extend_tables, cl.build with the K1 fixture), with the digest function below.
PLAIN_DIGESTS = {
    (False, False): dict(size=842, v1='0318ead8c9ad529ee8d04dd4fd6e7d0e549c6f6a1ab5038f83b083a9f93d460b',
                         v5='83f8c088bab55e3f4f385dcf7c83234391d913a7fb9a898fe6d6eab0fb6ed83a',
                         classes='27499999cbecaf7f0b655acad18948dd0445f828e3a26e30f97904b9dd0d994d'),
    (False, True): dict(size=916, v1='2105b255556c4eeef03e100c2dc6160c4cd38f837c6791ba93ea0ed8c558efe5',
                        v5='bf13bb869569a7c1a16730df21f1c110eac2f54a1aad454c8cec5981fa30f130',
                        classes='730fe1de1f5a4ec3345e3408cd1d27f3f253b6484610985689e9b82fe70d770a'),
    (True, False): dict(size=1234, v1='40bfaf88fd8ef164c73badb829b70aa6052b6c851dbd75ff9a93b2c7e742c5b2',
                        v5='103b5f51e1f0474fc15ae2c70e30541b81a1c1bc423501aa7eb1ae1ae8169059',
                        classes='a62a0acc7e4be4b1f9df38c407b3391c5d4ec8a5d283fb68b78258e0e8246706'),
    (True, True): dict(size=1308, v1='b874059ff10f75640c5486d3ec315fa6761e2173a58a12a9e8799ee235ea7fca',
                       v5='463d8fee6c584d79dab7ea03557a904c9dea8f2227e6144ce89254e2b3f2a444',
                       classes='798eef1ae2457203fb505cf6ad4d95382bdc57e898d71c692c05b6dfb5bc39ff'),
}


def _array_digest(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(f'{a.dtype.str}|{a.shape}|'.encode() + a.tobytes()).hexdigest()


def _digest(tables):
    h = hashlib.sha256()
    for k in sorted(tables):
        h.update(k.encode() + b'=' + _array_digest(tables[k]).encode() + b';')
    return h.hexdigest()


_CACHE = {}


def dex():
    if 'dex' not in _CACHE:
        from pokezero.dex import load_showdown_dex_cached
        _CACHE['dex'] = load_showdown_dex_cached(showdown_root())
    return _CACHE['dex']


def k1():
    if 'k1' not in _CACHE:
        from pathlib import Path
        _CACHE['k1'] = json.loads((Path(__file__).parent / 'fixtures' / 'k1_tables_subset.json').read_text())
    return _CACHE['k1']


def vocabulary(turn=False, v4=False, universe=False):
    from pokezero.randbat_vocab import gen3_category_vocabulary
    kw = dict(include_turn_merged=turn, include_feature_pack_v4=v4)
    if universe:
        kw['include_gen3_universe'] = True
    return gen3_category_vocabulary(showdown_root_str(), **kw)


def plain_layers(v1, text):
    """{'v1', 'v5', 'classes'} with main's builders for one vocabulary's text."""
    x = v5.extend_tables(v1, text, dex())
    return dict(v1=v1, v5=x, classes=cl.build(k1(), text, dex(), mv_key=x['mv_key']))


def extended_layers(vocab):
    """{'v1', 'v5', 'classes'} with the extension module's builders for a vocabulary (plain or extended), and meta."""
    v1, meta = ext.build_vocabulary_tables(vocab, dex())
    x, _ = ext.build_vocabulary_v5_tables(vocab, dex())
    return dict(v1=v1, v5=x, classes=ext.build_class_tables(k1(), vocab, dex())), meta


def without_marked_lines(function):
    lines = inspect.getsource(function).splitlines(True)
    marked = [line for line in lines if line.rstrip().endswith('# extension')]
    return ''.join(line for line in lines if line not in marked), len(marked)


# ----------------------------------------------------------------------------------------------------------------------

@requires_showdown()
class PlainPathTests(unittest.TestCase):
    def test_default_vocabulary_tables_match_main(self):
        for (turn, v4), pinned in PLAIN_DIGESTS.items():
            v = vocabulary(turn, v4)
            self.assertEqual(type(v).__name__, 'CategoryVocabulary')
            self.assertEqual(v.size, pinned['size'])
            T, meta = dc.build_tables(v.tokens, dex(), rows=v.size)
            got = {k: _digest(t) for k, t in plain_layers(T, meta['text']).items()}
            self.assertEqual(got, {k: pinned[k] for k in ('v1', 'v5', 'classes')}, (turn, v4))
            # the extension module's builders give the same bytes for a plain vocabulary
            layers, xmeta = extended_layers(v)
            self.assertNotIn('extension', xmeta)
            self.assertEqual({k: _digest(t) for k, t in layers.items()}, got, (turn, v4))
            X, _ = ext.build_v5_tables(v.tokens, dex(), rows=v.size)
            self.assertEqual(_digest(X), pinned['v5'])

    def test_plain_tables_select_the_plain_modules(self):
        for turn, v4 in PLAIN_DIGESTS:
            v = vocabulary(turn, v4)
            T, meta = dc.build_tables(v.tokens, dex(), rows=v.size)
            X = v5.extend_tables(T, meta['text'], dex())
            merged = {'c.' + k: a for k, a in X.items()}
            for tables in (T, X, merged):
                self.assertFalse(ext.has_extension_codes(tables), (turn, v4))
            self.assertIs(ext.calculator_for(T), dc)
            self.assertIs(ext.v5_calculator_for(X), v5)
            self.assertIs(ext.v5_calculator_for(merged), v5)

    def test_no_plain_table_carries_an_extension_code(self):
        """Extension codes are unreachable from plain tables: the plain build of a vocabulary whose base tokens are all
        of the universe vocabulary's (extension strings included) holds none, from either builder."""
        u = vocabulary(universe=True)
        tokens = tuple(u.tokens) + tuple(u.extension)
        for build in (dc.build_tables, ext.build_tables):
            T, _ = build(tokens, dex())
            self.assertFalse(ext.has_extension_codes(T), build.__module__)
            self.assertTrue((T['it'] < ext.FIRST_ITEM_CODE).all() and (T['ab'] < ext.FIRST_ABILITY_CODE).all())
            self.assertTrue((T['sp_special'] < ext.FIRST_SPECIES_CODE).all())
            self.assertIs(ext.calculator_for(T), dc)

    def test_the_plain_modules_are_untouched(self):
        ext._EXTENDED.clear()   # build the extended namespaces again, after the snapshot
        plain = ((dc, 'pokezero.damage_calc'), (v5, 'pokezero.v5_calc'))
        before = [dict(vars(m)) for m, _ in plain]
        try:
            ext.extended_calculators()
            failure = None
        except Exception as error:   # a build that fails must not hide a write into the plain modules
            failure = repr(error)
        for (m, name), snapshot in zip(plain, before):
            self.assertEqual(m.__name__, name)
            self.assertEqual(sorted(vars(m)), sorted(snapshot), name)
            for k, value in snapshot.items():
                self.assertIs(vars(m)[k], value, (name, k))
                if isinstance(value, types.FunctionType) and value.__module__ == name:
                    self.assertIs(value.__globals__, vars(m), (name, k))
        self.assertIsNone(failure)
        self.assertIs(v5.dc, dc)
        self.assertEqual(dc.damage.__code__.co_filename, dc.__file__)
        self.assertEqual(dc.crit_chance.__code__.co_filename, dc.__file__)
        self.assertEqual(v5.DEF_MOD_CODES, tuple(dc.AB[a] for a in sorted(dc.DEF_MOD_ABILITIES) if a in dc.AB))
        self.assertNotIn('damp', dc.AB)
        self.assertEqual(set(dc.IT) & set(ext.EXTENSION_ITEMS), set())


@requires_showdown()
class SelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ext = vocabulary(universe=True)
        cls.T, cls.meta = ext.build_vocabulary_tables(cls.ext, dex())

    def test_extended_tables_select_the_extended_namespaces(self):
        dc_ext, v5_ext = ext.extended_calculators()
        self.assertTrue(ext.has_extension_codes(self.T))
        self.assertIs(ext.calculator_for(self.T), dc_ext)
        X = v5.extend_tables(self.T, self.meta['text'], dex())
        self.assertIs(ext.v5_calculator_for(X), v5_ext)
        self.assertIs(ext.v5_calculator_for({'c.' + k: a for k, a in X.items()}), v5_ext)
        self.assertIs(dc_ext.damage, ext.damage)
        self.assertIs(dc_ext.crit_chance, ext.crit_chance)
        self.assertIs(v5_ext.dc, dc_ext)
        self.assertIn(ext.AB['damp'], v5_ext.DEF_MOD_CODES)
        self.assertEqual(set(v5_ext.DEF_MOD_CODES) - {ext.AB['damp']}, set(v5.DEF_MOD_CODES))

    def test_selection_thresholds_with_single_code_tables(self):
        """Tables built from one token each, in v1, v5 and merged ('c.') form: the first code of each kind (Sea
        Incense 9, Damp 27, Clamperl 5) alone selects the extended namespaces; the last plain code (Stick 8, the last
        v1 ability 26, Farfetch'd 4) alone selects the plain modules."""
        dc_ext, v5_ext = ext.extended_calculators()
        self.assertEqual((ext.FIRST_ITEM_CODE, ext.FIRST_ABILITY_CODE, ext.FIRST_SPECIES_CODE), (9, 27, 5))
        cases = (('belief:possible_item:seaincense', 'it', 9, True), ('belief:possible_item:stick', 'it', 8, False),
                 ('belief:possible_ability:damp', 'ab', 27, True),
                 (f'belief:possible_ability:{dc.ABILITIES[-1]}', 'ab', 26, False),
                 ('species:clamperl', 'sp_special', 5, True), ('species:farfetchd', 'sp_special', 4, False))
        for token, table, code, extended in cases:
            T, X, row = extension_tables([token])
            self.assertEqual(int(T[table][row[token]]), code, token)
            for name, tables in (('v1', T), ('v5', X), ('merged', {'c.' + k: a for k, a in X.items()})):
                self.assertEqual(ext.has_extension_codes(tables), extended, (token, name))
                self.assertIs(ext.calculator_for(tables), dc_ext if extended else dc, (token, name))
                self.assertIs(ext.v5_calculator_for(tables), v5_ext if extended else v5, (token, name))

    def test_rebound_functions_are_the_plain_code(self):
        dc_ext, v5_ext = ext.extended_calculators()
        for plain, space, overrides in ((dc, dc_ext, {'damage', 'crit_chance'}), (v5, v5_ext, set())):
            own = [k for k, f in vars(plain).items()
                   if isinstance(f, types.FunctionType) and f.__globals__ is vars(plain)]
            self.assertGreater(len(own), 40)
            replaced = {'cell_block': ext5.cell_block, 'mix': ext5.mix} if plain is v5 else {}
            for k in own:
                if k in overrides:
                    continue
                f = getattr(space, k)
                self.assertIs(f.__code__, (replaced[k] if k in replaced else getattr(plain, k)).__code__, k)
                self.assertIs(f.__globals__, vars(space), k)

    def test_compute_reaches_the_overrides(self):
        """A rebound damage_calc and v5_calc, with counting wrappers of the plain damage and crit_chance as overrides:
        both computes call them, and give the plain modules' values."""
        from test_damage_calc import synthetic, to_numpy
        calls = {'damage': 0, 'crit_chance': 0}

        def counted(name):
            def wrapper(*args, **kwargs):
                calls[name] += 1
                return getattr(dc, name)(*args, **kwargs)
            return wrapper
        spy = ext.rebound(dc, 'spy.v1', dict(damage=counted('damage'), crit_chance=counted('crit_chance')))
        spy5 = ext.rebound(v5, 'spy.v5', dict(dc=spy))
        o = dc.NumpyOps()
        cats, nums, tables, text = synthetic(16, 7)
        T = dc.device_tables(tables, o)
        self.assertTrue(_same(to_numpy(spy.compute(cats, nums, T, o)), to_numpy(dc.compute(cats, nums, T, o))))
        self.assertGreater(calls['damage'], 0)
        self.assertGreater(calls['crit_chance'], 0)
        calls.update(damage=0, crit_chance=0)
        from test_v5_calc import synthetic5
        cats, nums, tables, text = synthetic5(8, 11)
        T = dc.device_tables(v5.extend_tables(tables, text, dex()), o)
        a = to_numpy(spy5.compute(cats, nums, T, o, law_lanes=True))
        b = to_numpy(v5.compute(cats, nums, T, o, law_lanes=True))
        self.assertTrue(_same(a, b))
        self.assertGreater(calls['damage'], 0)
        self.assertGreater(calls['crit_chance'], 0)

    def test_extended_namespaces_equal_plain_without_extension_codes(self):
        from test_damage_calc import synthetic, to_numpy
        from test_v5_calc import synthetic5, with_boosts, with_field, with_pp, with_state
        dc_ext, v5_ext = ext.extended_calculators()
        for o in _ops():
            cats, nums, tables, text = synthetic(24, 5)
            T = dc.device_tables(tables, o)
            c, n = o.asarray(cats), o.asarray(nums)
            self.assertTrue(_same(to_numpy(dc_ext.compute(c, n, T, o)), to_numpy(dc.compute(c, n, T, o))), o.name)
            cats, nums, tables, text = synthetic5(24, 53)
            nums = with_pp(cats, with_field(cats, nums, 53), 53)
            cats = with_boosts(cats, nums, text, 53)
            cats, nums = with_state(cats, nums, text, 53)
            T = dc.device_tables(v5.extend_tables(tables, text, dex()), o)
            c, n = o.asarray(cats), o.asarray(nums)
            a = v5_ext.features(v5_ext.compute(c, n, T, o, law_lanes=True), o)
            b = v5.features(v5.compute(c, n, T, o, law_lanes=True), o)
            self.assertTrue(_same(to_numpy(a), to_numpy(b)), o.name)

    def test_rebinding_refuses_what_it_cannot_rebind(self):
        def module(source):
            m = types.ModuleType('probe')
            exec(source, vars(m))
            return m
        good = module('def f(x):\n    return g(x)\ndef g(x):\n    return x + 1\n')
        self.assertEqual(ext.rebound(good, 'p', dict(g=lambda x: x + 2)).f(1), 3)
        self.assertEqual(good.f(1), 2)
        cases = (('def f():\n    return g()\ndef g():\n    return 1\nTABLE = (g,)\n',
                  'holds a module function outside the module globals'),
                 ('def g():\n    return 1\ndef f(h=g):\n    return h()\n', 'holds a module function in a default'),
                 ('def g():\n    return 1\ndef make():\n    x = 1\n    def f():\n        return x\n    return f\n'
                  'f = make()\n', 'is a closure'),
                 ('def g():\n    return 1\nclass C:\n    def m(self):\n        return g()\n',
                  'has a method that reads a name the overrides change'),
                 ('def g():\n    return 1\nclass C:\n    @property\n    def p(self):\n        return g()\n',
                  'has a method that reads a name the overrides change'),
                 ('import functools\ndef g():\n    return 1\nclass C:\n    @functools.cached_property\n'
                  '    def p(self):\n        return g()\n', 'has a method that reads a name the overrides change'),
                 ('def g():\n    return 1\nclass C:\n    class D:\n        @staticmethod\n        def s():\n'
                  '            return g()\n', 'has a method that reads a name the overrides change'),
                 ('import functools\ndef g():\n    return 1\nclass C:\n    m = functools.partialmethod(print)\n',
                  'the rebinding cannot inspect'),
                 ('def g():\n    return 1\nDEEP = [g]\nfor _ in range(40):\n    DEEP = [DEEP]\n',
                  'holds a module function outside the module globals'),
                 ('def g():\n    return 1\nimport fractions\nHALF = fractions.Fraction(1, 2)\n',
                  'which the rebinding cannot copy'),
                 ('def g():\n    return 1\nLOOP = []\nLOOP.append(LOOP)\n', 'holds a reference cycle'),
                 ('def g():\n    return 1\ndef f(table={"k": [g]}):\n    return 1\n',
                  'holds a module function in a default'))
        for source, message in cases:
            with self.assertRaises(Exception, msg=source) as caught:
                ext.rebound(module(source), 'p', dict(g=lambda: 2))
            self.assertIn(message, str(caught.exception))
        with self.assertRaises(Exception) as caught:
            ext.rebound(good, 'p', dict(missing=None))
        self.assertIn('overrides name no global', str(caught.exception))
        with self.assertRaises(Exception) as caught:
            ext.rebound(good, 'p', {}, replace=dict(f=len))
        self.assertIn('a replacement must name a function of the module', str(caught.exception))
        # a replaced function runs its own code, bound to the namespace
        def f(x):
            return g(x) * 10   # noqa: F821  (g is the probe module's)
        self.assertEqual(ext.rebound(good, 'p', {}, replace=dict(f=f)).f(1), 20)

    def test_rebound_namespaces_share_no_mutable_object(self):
        """Every module-level value of a rebound damage_calc and v5_calc that holds a mutable object is a private
        copy all the way down: equal to the plain module's, sharing no dict, list, set or array with it, and a write
        into it leaves the plain module unchanged."""
        def mutables(value, out):
            if isinstance(value, (dict, list, set, np.ndarray)):
                out.append(value)
            if isinstance(value, (dict, types.MappingProxyType)):
                for k, v in value.items():
                    mutables(k, out)
                    mutables(v, out)
            elif isinstance(value, (list, tuple, set, frozenset)):
                for v in value:
                    mutables(v, out)
            return out
        for plain in (dc, v5):
            space = ext.rebound(plain, 'probe', {})
            checked = 0
            for k, value in vars(plain).items():
                if k.startswith('__') or isinstance(value, (types.FunctionType, types.ModuleType, type)):
                    continue
                mine = vars(space)[k]
                self.assertTrue(_same_value(value, mine), (plain.__name__, k))
                theirs = {id(x) for x in mutables(value, [])}
                for x in mutables(mine, []):
                    self.assertNotIn(id(x), theirs, (plain.__name__, k))
                    checked += 1
            self.assertGreater(checked, 10, plain.__name__)
        space = ext.rebound(dc, 'probe', {})
        space.AB['written'] = 1
        space.SPECIAL_MOVES['tackle'] = 6
        space.ROLL_NUMERATORS[0] = 0
        self.assertNotIn('written', dc.AB)
        self.assertNotIn('tackle', dc.SPECIAL_MOVES)
        self.assertEqual(int(dc.ROLL_NUMERATORS[0]), 85)

    def test_this_modules_mappings_are_read_only(self):
        registry = ext.move_registry()
        for mapping in (ext.AB, ext.IT, ext.EXTENSION_SPECIES_SPECIAL, ext.ITEMS_NOT_MODELLED,
                        ext.ABILITIES_OUTSIDE_POOL, ext.ALLOW_LIST, registry, registry['moves'],
                        registry['moves']['takedown'], registry['moves']['takedown']['census'],
                        registry['moves']['takedown']['record']):
            with self.assertRaises(TypeError):
                mapping['written'] = 1
        self.assertIsInstance(registry['moves']['pursuit']['failing'], tuple)

    def test_extension_functions_are_the_plain_source_plus_marked_lines(self):
        for extended, plain, least in ((ext.damage, dc.damage, 5), (ext.crit_chance, dc.crit_chance, 2),
                                       (extref.rolls, ref.rolls, 7), (extref.crit_chance, ref.crit_chance, 2),
                                       (ext5.cell_block, v5.cell_block, 3), (ext5.mix, v5.mix, 5)):
            source, marked = without_marked_lines(extended)
            self.assertEqual(source, inspect.getsource(plain), extended.__qualname__)
            self.assertGreaterEqual(marked, least, extended.__qualname__)


def _same(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if a is None or isinstance(a, (bool, int, float, str)):
        return type(a) is type(b) and a == b
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _same_value(a, b):
    """Equal content, compared through containers and arrays (dtype and bytes for arrays)."""
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    if isinstance(a, (dict, types.MappingProxyType)):
        return (type(a) is type(b) and a.keys() == b.keys() and all(_same_value(a[k], b[k]) for k in a))
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same_value(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def _ops():
    out = [dc.NumpyOps()]
    if torch is not None:
        out.append(dc.TorchOps('cpu'))
    if jax is not None:
        out.append(dc.JaxOps())
    return out


@requires_showdown()
class ExtensionRowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ext = vocabulary(universe=True)
        cls.base = cls.ext.without_extension()
        T, meta = dc.build_tables(cls.base.tokens, dex(), rows=cls.base.size)
        cls.plain = plain_layers(T, meta['text'])
        cls.extended, cls.meta = extended_layers(cls.ext)
        cls.text = cls.meta['text']
        cls.start = 1 + len(cls.ext.tokens) + 16

    def test_the_extended_vocabulary_is_extended(self):
        self.assertEqual(type(self.ext).__name__, 'ExtendedCategoryVocabulary')
        self.assertGreater(len(self.ext.extension), 800)
        self.assertEqual(_digest(self.plain['v1']), PLAIN_DIGESTS[(False, False)]['v1'])
        self.assertEqual(self.meta['V'], self.ext.size)
        self.assertEqual(self.meta['extension'], len(self.ext.extension))
        self.assertEqual(self.meta['tokens'], len(self.ext.tokens))
        self.assertEqual(self.meta['first_extension_row'], self.start)
        V5, v5meta = ext.build_v5_tables(self.ext.tokens, dex(), rows=self.ext.size, extension=self.ext.extension,
                                         oov_buckets=self.ext.oov_buckets)
        self.assertEqual(_digest(V5), _digest(self.extended['v5']))
        self.assertEqual(v5meta.get('first_extension_row'), self.start)
        self.assertTrue(ext.has_extension_codes(V5))
        self.assertTrue(ext.has_extension_codes(self.extended['v5']))

    def test_old_rows_are_byte_equal(self):
        """Every row-keyed table (v1, v5, class) agrees with the plain build on every row below the extension, and
        every table that is not keyed by row is equal outright."""
        P, X, n = self.plain, self.extended, self.base.size
        row_keyed = 0
        for layer in ('v1', 'v5', 'classes'):
            self.assertEqual(sorted(P[layer]), sorted(X[layer]), layer)
            for k in sorted(P[layer]):
                p, x = np.asarray(P[layer][k]), np.asarray(X[layer][k])
                self.assertEqual(p.dtype, x.dtype, (layer, k))
                if p.ndim and p.shape[0] == n:
                    self.assertEqual(x.shape, (self.ext.size,) + p.shape[1:], (layer, k))
                    self.assertEqual(x[:n].tobytes(), p.tobytes(), (layer, k))
                    row_keyed += 1
                else:
                    self.assertEqual(x.shape, p.shape, (layer, k))
                    self.assertEqual(x.tobytes(), p.tobytes(), (layer, k))
        self.assertGreater(row_keyed, 60)

    def test_extension_rows_repeat_base_moves(self):
        """The universe extension names moves that earlier rows already name in the class build's terms (typed Hidden
        Powers), so the rule that an extension row never replaces an earlier entry is exercised by
        test_old_rows_are_byte_equal."""
        def name(r):   # typed Hidden Powers share the class build's 'hiddenpower' entry
            n = dc.normalize_id(self.text[r].rsplit(':', 1)[-1])
            return 'hiddenpower' if n.startswith('hiddenpower') else n
        family = lambda r: ('species' if self.text[r].startswith('species:') else
                            'move' if self.text[r].startswith(('move:', 'belief:possible_move:')) else None)
        earlier = {(family(r), name(r)) for r in range(1, self.start) if family(r)}
        repeats = [r for r in range(self.start, len(self.text)) if family(r) and (family(r), name(r)) in earlier]
        self.assertGreater(len(repeats), 0)

    def test_extension_rows_sit_after_the_spare_block(self):
        """Row of extension token i = 1 + len(tokens) + 16 + i (counted here, not asked of the code), the vocabulary
        resolves it there (read through the inspection module: an extended vocabulary refuses encode), and the 16 spare
        rows carry no text and padding values."""
        from pokezero import vocab_extension_inspection as inspection
        start = self.start
        self.assertEqual(self.ext.oov_buckets, 16)
        resolved = inspection.rows(self.ext, self.ext.extension)
        for i, token in enumerate(self.ext.extension):
            self.assertEqual(self.text[start + i], token)
            self.assertEqual(resolved[i], start + i)
        self.assertEqual(len(self.text), start + len(self.ext.extension))
        X = self.extended
        spare = range(1 + len(self.ext.tokens), start)
        self.assertEqual(len(spare), 16)
        for r in spare:
            self.assertEqual(self.text[r], '')
            for layer in ('v1', 'v5'):
                for k, a in X[layer].items():
                    a = np.asarray(a)
                    if a.ndim and a.shape[0] == self.ext.size:
                        self.assertEqual(a[r].tobytes(), a[0].tobytes(), (layer, k, r))
            self.assertEqual(int(X['classes']['cl_species'][r]), 0)

    def test_each_extension_row_holds_its_own_entry(self):
        """Every extension row equals the entry its token gets as the extension of an empty base (rows 2..E+1), in
        every v1 table and every v5 table except the order-dependent move key; extension move rows carry content."""
        tokens = self.ext.extension
        C, cmeta = ext.build_tables((), dex(), extension=tokens, oov_buckets=1)
        Cx, _ = ext.build_v5_tables((), dex(), extension=tokens, oov_buckets=1)
        E = len(tokens)
        for layer, own in (('v1', C), ('v5', Cx)):
            for k, a in self.extended[layer].items():
                a = np.asarray(a)
                if k == 'mv_key' or not (a.ndim and a.shape[0] == self.ext.size):
                    continue
                self.assertEqual(a[self.start:self.start + E].tobytes(), np.asarray(own[k])[2:2 + E].tobytes(),
                                 (layer, k))
        X = self.extended['v1']
        rows = {t: self.start + i for i, t in enumerate(tokens)}
        for token in ('belief:possible_move:psybeam', 'belief:possible_move:hiddenpowerwater', 'species:clamperl',
                      'belief:possible_item:seaincense', 'belief:possible_ability:damp'):
            self.assertIn(token, rows)
        self.assertTrue(X['mv_computed'][rows['belief:possible_move:psybeam']])
        self.assertEqual(int(X['mv_bp'][rows['belief:possible_move:psybeam']]), 65)
        self.assertEqual(int(X['mv_hp_type'][rows['belief:possible_move:hiddenpowerwater']]), dc.TY['water'])
        self.assertEqual(int(X['sp_special'][rows['species:clamperl']]), 5)
        self.assertEqual(int(X['it'][rows['belief:possible_item:seaincense']]), ext.IT['seaincense'])
        self.assertEqual(int(X['ab'][rows['belief:possible_ability:damp']]), ext.AB['damp'])
        self.assertTrue(X['ab_def_mod'][rows['belief:possible_ability:damp']])
        # v5's move keys: extension moves get their own keys after the base keys; base keys are unchanged
        key = np.asarray(self.extended['v5']['mv_key'])
        base_max = int(np.asarray(self.plain['v5']['mv_key']).max())
        self.assertGreater(int(key[rows['belief:possible_move:psybeam']]), base_max)

    def test_class_tables_take_the_vocabulary(self):
        """The class build reads the extension boundary from the vocabulary (its base_size, where the vocabulary's own
        index puts the first extension token): a text list (the old call, whose boundary could be omitted) and a
        missing or mis-sized move key are refused; the extension rows the build leaves out are exactly those that repeat
        an earlier species or move entry, found here from the vocabulary's index; the plain vocabulary gives main's
        class tables."""
        from pokezero import vocab_extension_inspection as inspection
        x = self.extended['v5']
        with self.assertRaises(Exception) as caught:
            ext.build_class_tables(k1(), self.text, dex())
        self.assertIn('CategoryVocabulary or ExtendedCategoryVocabulary is required', str(caught.exception))
        with self.assertRaises(Exception) as caught:   # there is no key input: the keys come from the vocabulary
            ext.build_class_tables(k1(), self.ext, dex(), mv_key=x['mv_key'])
        self.assertIn('mv_key', str(caught.exception))
        # the keys the class build must use: plain v5_calc.extend_tables over this vocabulary's own v1 tables
        T, meta = ext.build_vocabulary_tables(self.ext, dex())
        keys = v5.extend_tables(T, meta['text'], dex())['mv_key']
        self.assertTrue(np.asarray(keys).any())
        first = inspection.rows(self.ext, self.ext.extension[:1])[0]
        self.assertEqual((first, self.ext.base_size), (self.start, self.start))
        entry = lambda t: (('species', dc.normalize_id(t.split(':', 1)[1])) if t.startswith('species:') else
                           ('move', 'hiddenpower' if dc.normalize_id(t.rsplit(':', 1)[-1]).startswith('hiddenpower')
                            else dc.normalize_id(t.rsplit(':', 1)[-1]))
                           if t.startswith(('move:', 'belief:possible_move:')) else None)
        seen, masked = set(), list(self.text)
        for r, t in enumerate(self.text):
            key = entry(t)
            if key is None:
                continue
            if r >= first and key in seen:
                masked[r] = ''
            seen.add(key)
        self.assertGreater(sum(1 for a, b in zip(masked, self.text) if a != b), 0)
        self.assertEqual(_digest(self.extended['classes']), _digest(cl.build(k1(), masked, dex(), mv_key=keys)))
        self.assertEqual(_digest(self.plain['classes']), PLAIN_DIGESTS[(False, False)]['classes'])

    def test_rows_beyond_the_tokens_fail_closed(self):
        with self.assertRaises(Exception) as caught:
            ext.build_tables(('move:tackle',), dex(), extension=('move:psybeam',), oov_buckets=0)
        self.assertIn('keeps at least one spare row', str(caught.exception))
        T, meta = ext.build_tables(('move:tackle',), dex(), extension=('move:psybeam',), oov_buckets=2)
        self.assertEqual(meta['V'], 5)
        self.assertEqual(meta['text'], ['', 'move:tackle', '', '', 'move:psybeam'])
        self.assertTrue(T['mv_computed'][4] and not T['mv_valid'][2] and not T['mv_valid'][3])


# ----------------------------------------------------------------------------------------------------------------------
# Moves, against Showdown's Gen 3 move data

_MOVES_SCRIPT = r"""
const root = process.argv[1];
const {Moves} = require(root + '/dist/data/moves.js');
const {Dex} = require(root + '/dist/sim');
const gen3 = Dex.forGen(3);
const out = [];
const fn = v => typeof v === 'function';
for (const key of Object.keys(Moves).sort()) {
  const m = gen3.moves.get(key);
  if (!m || !m.exists || m.isNonstandard || m.num < 1 || m.num > 354) continue;
  const callbacks = Object.keys(m).filter(k => fn(m[k]));
  if (m.self && fn(m.self.onHit)) callbacks.push('self.onHit');
  for (const s of (m.secondaries || [])) if (fn(s.onHit)) callbacks.push('secondary.onHit');
  if (m.condition) callbacks.push('condition');
  out.push({key, id: m.id, type: m.type, category: m.category, basePower: m.basePower, accuracy: m.accuracy,
    critRatio: m.critRatio || 1, multihit: m.multihit === undefined ? null : m.multihit, recoil: m.recoil || null,
    drain: m.drain || null, selfdestruct: m.selfdestruct || null, damage: m.damage === undefined ? null : m.damage,
    ohko: !!m.ohko, hasCrashDamage: !!m.hasCrashDamage, struggleRecoil: !!m.struggleRecoil,
    multiaccuracy: !!m.multiaccuracy, ignoreImmunity: m.ignoreImmunity === true, sleepUsable: !!m.sleepUsable,
    target: m.target, volatileStatus: m.volatileStatus || null, realMove: m.realMove || null,
    selfVolatile: (m.self && m.self.volatileStatus) || null, selfBoosts: (m.self && m.self.boosts) || {},
    flags: {charge: !!m.flags.charge, recharge: !!m.flags.recharge, sound: !!m.flags.sound,
            minimize: !!m.flags.minimize, futuremove: !!m.flags.futuremove},
    callbacks: callbacks.sort(),
    secondaries: (m.secondaries || []).map(s => ({status: s.status || null, volatileStatus: s.volatileStatus || null,
      boosts: s.boosts || {}, selfBoosts: (s.self && s.self.boosts) || {}}))});
}
console.log(JSON.stringify(out));
"""

# The oracle, written here from the simulator's raw move data (not from ALLOW_LIST): a damaging move passes when it
# carries no callback or condition object at all, at most one secondary effect, a single hit, no self-destruct, no
# recoil, no plain special code, is not of the Hidden Power family, and carries none of the fields below. An extension
# row of it is computed only when it also is in VERIFIED_MOVES (checked by VerificationTests); KO within n uses and
# recoil are never computed there.
SINGLE_TARGETS = ('normal', 'any', 'randomNormal', 'allAdjacentFoes', 'allAdjacent')


def oracle(m):
    """(allowed, record or None) of one move from its raw simulator data."""
    key = m['key']
    allowed = (m['category'] != 'Status' and not m['callbacks'] and m['multihit'] is None
               and m['recoil'] is None and m['realMove'] is None and m['drain'] is None and m['damage'] is None
               and not any(m[k] for k in ('ohko', 'hasCrashDamage', 'struggleRecoil', 'multiaccuracy',
                                          'ignoreImmunity', 'sleepUsable'))
               and 0 < m['basePower'] <= 250 and (m['accuracy'] is True or 1 <= m['accuracy'] <= 100)
               and not any(m['flags'].values()) and m['target'] in SINGLE_TARGETS
               and m['volatileStatus'] is None and m['selfVolatile'] is None and len(m['secondaries']) <= 1
               and m['selfdestruct'] is None and dc.SPECIAL_MOVES.get(key, 0) == 0)
    if not allowed:
        return False, None
    drops = [(1 if s == 'atk' else 2, -v) for s, v in m['selfBoosts'].items() if s in ('atk', 'spa') and v < 0]
    record = dict(bp=m['basePower'], type=dc.TY[m['type'].lower()], phys=m['category'] == 'Physical', special=0,
                  hits=1, acc=101 if m['accuracy'] is True else m['accuracy'], high_crit=m['critRatio'] == 2,
                  ko_n=False, drop_stat=drops[0][0] if drops else 0, drop=drops[0][1] if drops else 0,
                  recoil_num=0, recoil_den=0)
    return True, record


def gen3_moves():
    if 'moves' not in _CACHE:
        from pokezero.node_json import run_node_json
        rows = run_node_json(_MOVES_SCRIPT, showdown_root_str(), what='Gen 3 moves')
        _CACHE['moves'] = {r['key']: r for r in rows}   # the base key: typed Hidden Powers have their own
    return _CACHE['moves']


def v1_fields(record):
    return {k: record[k] for k in ('bp', 'type', 'phys', 'special', 'hits', 'acc', 'high_crit', 'ko_n', 'drop_stat',
                                   'drop')}


def census():
    if 'census' not in _CACHE:
        _CACHE['census'] = ext.move_census(showdown_root())
    return _CACHE['census']


def universe_extension_moves():
    """{move key} of the Gen 3 universe vocabulary's extension move rows."""
    if 'ext_moves' not in _CACHE:
        _CACHE['ext_moves'] = {k for k in map(ext._move_key, vocabulary(universe=True).extension) if k is not None}
    return _CACHE['ext_moves']


@requires_showdown()
class MoveRegistryTests(unittest.TestCase):
    def test_the_committed_registry_is_the_pinned_dex_record(self):
        """The committed file is the pinned simulator's records, walked to every leaf, with their digests and verdicts;
        the walk reaches nested callbacks (Pursuit's condition), which are marker objects."""
        c = census()
        self.assertEqual(len(c), 370)
        self.assertEqual(len({fields['id'] for fields in c.values()}), 354)
        self.assertEqual(c['pursuit'].get('condition.onBeforeSwitchOut'), ext.callback_marker())
        self.assertEqual(c['pursuit'].get('condition.duration'), 1)
        self.assertEqual(ext.registry_text(ext.build_move_registry(c)), ext.MOVE_REGISTRY_PATH.read_text(encoding='utf-8'))
        self.assertEqual(set(c), set(gen3_moves()))

    def test_anything_outside_the_allow_list_is_not_computed(self):
        """A leaf, or a value, the allow-list does not name, a missing required leaf or an incomplete group makes the
        move not allowed (no exception), and a changed record changes its digest. The reviewer's cases: a callback at
        'desc', a one-element recoil array, a missing accuracy, a missing critical-hit ratio."""
        c = census()
        record, failing = ext.classify_move('tackle', c['tackle'])
        self.assertIsNotNone(record)
        self.assertEqual(failing, [])
        without = lambda key: {k: v for k, v in c['tackle'].items() if k != key}
        cases = (('tackle', dict(c['tackle'], accuracy=532), ['accuracy', 532]),
                 ('tackle', dict(c['tackle'], desc=ext.callback_marker()), ['desc', ext.callback_marker()]),
                 ('tackle', dict(c['tackle'], **{'recoil[0]': 1}), ['(incomplete group)', ['recoil[0]', 'recoil[1]']]),
                 ('tackle', without('accuracy'), ['(missing)', 'accuracy']),
                 ('tackle', without('critRatio'), ['(missing)', 'critRatio']),
                 ('tackle', dict(c['tackle'], **{'condition.onTestNewDamage': ext.callback_marker()}),
                  ['condition.onTestNewDamage', ext.callback_marker()]),
                 ('tackle', dict(c['tackle'], onFoo=ext.callback_marker()), ['onFoo', ext.callback_marker()]),
                 ('tackle', dict(c['tackle'], name={'$empty': 'object'}), ['name', {'$empty': 'object'}]),
                 ('tackle', dict(c['tackle'], **{'flags.contact': True}), ['flags.contact', True]),
                 ('tackle', dict(c['tackle'], **{'flags.newflag': 1}), ['flags.newflag', 1]),
                 ('tackle', dict(c['tackle'], **{'secondaries[1].chance': 10}), ['secondaries[1].chance', 10]),
                 ('tackle', dict(c['tackle'], **{'recoil[0]': 1, 'recoil[1]': 3}), ['recoil[1]', 3]),
                 ('tackle', dict(c['tackle'], basePower=0), ['basePower', 0]),
                 ('tackle', dict(c['tackle'], multihit=2), ['multihit', 2]),
                 ('tackle', dict(c['tackle'], selfdestruct='always'), ['selfdestruct', 'always']),
                 ('tackle', dict(c['tackle'], **{'recoil[0]': 1, 'recoil[1]': 4}), ['recoil[1]', 4]),
                 ('tackle', dict(c['tackle'], realMove='Hidden Power'), ['realMove', 'Hidden Power']))
        for move, fields, leaf in cases:
            try:
                record, failing = ext.classify_move(move, fields)
            except Exception as error:   # "not computed" is a verdict, never an exception
                self.fail(f'{leaf}: classify_move raised {error!r}')
            self.assertIsNone(record, leaf)
            self.assertIn(leaf, failing, leaf)
            self.assertNotEqual(ext.census_digest(fields), ext.census_digest(c[move]), leaf)
        # the shape checks on their own: a one-element recoil array is an incomplete group, a missing leaf is reported
        self.assertIn(['(incomplete group)', ['recoil[0]', 'recoil[1]']], ext._structure(dict(c['tackle'], **{'recoil[0]': 1})))
        self.assertIn(['(missing)', 'critRatio'], ext._structure({k: v for k, v in c['tackle'].items() if k != 'critRatio'}))
        changed = {k: v for k, v in c['pursuit'].items() if k != 'condition.onBeforeSwitchOut'}
        self.assertNotEqual(ext.census_digest(changed), ext.move_registry()['moves']['pursuit']['digest'])

    def test_the_allow_list_is_deeply_immutable(self):
        """The policy mapping and every rule in it are read-only (the reviewer's fourth case): a rule is a tuple, its
        re-initialisation raises, attribute assignment raises, the class cannot be called, and every value in it is
        text, an integer, a boolean or None."""
        with self.assertRaises(TypeError):
            ext.ALLOW_LIST['newfield'] = None
        for path, spec in ext.ALLOW_LIST.items():
            self.assertIsInstance(spec, tuple, path)
            before = tuple(spec)
            with self.assertRaises(TypeError, msg=path):
                spec.__init__(1, 532)
            with self.assertRaises(TypeError, msg=path):
                spec.__init__('ints', 1, 532)
            for name in ('values', 'lo', 'hi', 'anything'):
                with self.assertRaises((AttributeError, TypeError), msg=(path, name)):
                    setattr(spec, name, (532,))
            with self.assertRaises(TypeError, msg=path):
                type(spec)('ints', 1, 532)
            self.assertEqual(tuple(spec), before, path)
            flat = [v for part in spec for v in (part if isinstance(part, tuple) else (part,))]
            self.assertTrue(all(v is None or type(v) in (str, int, bool) for v in flat), path)
        self.assertFalse(ext.ALLOW_LIST['basePower'](532))
        self.assertFalse(ext.ALLOW_LIST['accuracy'](532))
        self.assertFalse(ext.ALLOW_LIST['desc'](ext.callback_marker()))

    def test_the_committed_file_is_checked_on_load(self):
        """A record edited without its digest, and a verdict that is not its record's, are refused."""
        import tempfile
        from pathlib import Path
        document = json.loads(ext.MOVE_REGISTRY_PATH.read_text(encoding='utf-8'))
        self.assertEqual(ext.load_move_registry(ext.MOVE_REGISTRY_PATH)['summary']['allowed'], 109)

        def refused(edit, message):
            doc = json.loads(json.dumps(document))
            edit(doc['moves'])
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'registry.json'
                path.write_text(ext.registry_text(doc), encoding='utf-8')
                with self.assertRaises(Exception) as caught:
                    ext.load_move_registry(path)
                self.assertIn(message, str(caught.exception))

        def accuracy_without_digest(moves):
            moves['tackle']['census']['accuracy'] = 532

        def accuracy_with_digest(moves):
            moves['tackle']['census']['accuracy'] = 532
            moves['tackle']['digest'] = ext.census_digest(moves['tackle']['census'])

        def pursuit_marked_allowed(moves):
            moves['pursuit'].update(allowed=True, failing=[], record=moves['tackle']['record'])
        refused(accuracy_without_digest, 'does not match its digest')
        refused(accuracy_with_digest, "is not its census's")
        refused(pursuit_marked_allowed, "is not its census's")

    def test_every_key_against_the_dex_oracle(self):
        """Every Gen 3 move key: the registry's verdict and record against the oracle above."""
        registry = ext.move_registry()['moves']
        moves = gen3_moves()
        self.assertEqual(set(registry), set(moves))
        for key, m in sorted(moves.items()):
            allowed, record = oracle(m)
            entry = registry[key]
            self.assertEqual(entry['allowed'], allowed, (key, entry['failing']))
            self.assertEqual(None if entry['record'] is None else dict(entry['record']), record, key)
            self.assertEqual(bool(entry['failing']), not allowed, key)
        summary = ext.move_registry()['summary']
        self.assertEqual((summary['keys'], summary['damaging_keys'], summary['allowed'], summary['allowed_with_recoil']),
                         (370, 232, 109, 0))
        self.assertTrue(ext.VERIFIED_MOVES <= {k for k, e in registry.items() if e['allowed']})

    def test_extension_move_rows_carry_the_oracle_values(self):
        """The v1 and v5 tables of the extended vocabulary at every extension move row: computed exactly for a move the
        oracle allows and VERIFIED_MOVES holds, with the oracle's record, KO within n uses off and no recoil; else the
        defaults. v5's by-name rules (fixed damage, the pool's recoil) do not survive on extension rows. The meta count
        of computed rows is each layer's own."""
        ext_vocab = vocabulary(universe=True)
        moves = gen3_moves()
        counts = {}
        for layer in ('v1', 'v5'):
            build = ext.build_vocabulary_tables if layer == 'v1' else ext.build_vocabulary_v5_tables
            T, meta = build(ext_vocab, dex())
            self.assertEqual(meta['computed_move_rows'], int(np.asarray(T['mv_computed']).sum()), layer)
            start = 1 + len(ext_vocab.tokens) + ext_vocab.oov_buckets
            self.assertEqual(meta.get('first_extension_row'), start, layer)
            computed = 0
            for i, token in enumerate(ext_vocab.extension):
                r, key = start + i, ext._move_key(token)
                if key is None:
                    continue
                self.assertFalse(T['mv_ko_n'][r] or T['mv_generic_hp'][r], (layer, key))
                if key not in moves:
                    self.assertFalse(T['mv_computed'][r], (layer, key))
                    continue
                allowed, record = oracle(moves[key])
                on = allowed and key in ext.VERIFIED_MOVES
                self.assertEqual(bool(T['mv_computed'][r]), on, (layer, key))
                want = v1_fields(record) if on else dict(ext._RECORD_DEFAULTS)
                got = {k: T['mv_' + k][r].item() for k in want}
                self.assertEqual(got, want, (layer, key))
                computed += on
                if layer == 'v5':
                    self.assertFalse(T['mv_fixed_level'][r], key)
                    self.assertEqual((int(T['mv_recoil_num'][r]), int(T['mv_recoil_den'][r])), (0, 0), key)
            counts[layer] = computed
        self.assertEqual(counts['v1'], counts['v5'])
        self.assertGreater(counts['v1'], len(ext.VERIFIED_MOVES))   # rows: a verified move can sit on more than one row

    def test_named_moves(self):
        """Computed and not computed on extension rows, KO within n uses and recoil off on every one."""
        computed = ('aeroblast', 'feintattack', 'ember', 'tackle', 'slash', 'shadowpunch', 'vitalthrow')
        not_computed = {'doublekick': 'two hits', 'twineedle': 'two hits', 'bind': 'trapping', 'clamp': 'trapping',
                        'blastburn': 'recharge', 'outrage': 'lock-in', 'gigadrain': 'drain', 'pursuit': 'callbacks',
                        'doubleedge': 'recoil', 'takedown': 'recoil', 'submission': 'recoil',
                        'explosion': 'self-destruct', 'hiddenpowerwater': 'Hidden Power',
                        'hiddenpowerice': 'Hidden Power', 'megahorn': 'not verified', 'psychoboost': 'not verified'}
        T, X, row = extension_tables([f'belief:possible_move:{m}' for m in computed + tuple(not_computed)])
        for m in computed + tuple(not_computed):
            r = row[f'belief:possible_move:{m}']
            self.assertEqual(bool(X['mv_computed'][r]), m in computed, (m, not_computed.get(m)))
            self.assertEqual(bool(T['mv_computed'][r]), m in computed, (m, not_computed.get(m)))
            self.assertFalse(X['mv_ko_n'][r] or T['mv_ko_n'][r], m)
            self.assertEqual((int(X['mv_recoil_num'][r]), int(X['mv_recoil_den'][r])), (0, 0), m)
            self.assertEqual(int(X['mv_hits'][r]), 1, m)
        self.assertEqual(int(X['mv_acc'][row['belief:possible_move:feintattack']]), 101)
        for m in ('megahorn', 'psychoboost'):   # allowed, but no extension row of the universe holds them
            self.assertTrue(ext.move_registry()['moves'][m]['allowed'], m)
            self.assertNotIn(m, ext.VERIFIED_MOVES)

    def test_generic_hidden_power_extension_rows_are_not_computed(self):
        """A real ExtendedCategoryVocabulary whose extension carries 'move:hiddenpower': its row has no generic flag
        (the decoder's generic path would otherwise compute it from the observed type), is not computed, and has KO
        within n uses off, in the v1 and v5 tables."""
        from pokezero.category_vocab import ExtendedCategoryVocabulary
        v = ExtendedCategoryVocabulary(tokens=('species:snorlax', 'move:tackle'), oov_buckets=2,
                                       extension=('move:hiddenpower', 'move:ember'))
        plain, _ = dc.build_tables(('move:hiddenpower',), dex())
        self.assertTrue(plain['mv_generic_hp'][1])   # the plain build's generic row: the bypass this guards
        for build in (ext.build_vocabulary_tables, ext.build_vocabulary_v5_tables):
            T, meta = build(v, dex())
            r = meta['first_extension_row']
            self.assertEqual(meta['text'][r], 'move:hiddenpower')
            self.assertFalse(T['mv_generic_hp'][r] or T['mv_computed'][r] or T['mv_ko_n'][r], build.__name__)
            self.assertTrue(T['mv_computed'][r + 1], build.__name__)


@requires_showdown()
class CandidateViewTests(unittest.TestCase):
    """The v5 attacker classes' candidate views (v5_calc.candidate_moves) never turn an extension move's computed flag
    on: for every pool move of every class species whose describing row is an extension row, the view's computed flag
    in every attacker class equals the row's own verdict, and no extension Hidden Power row is computed. Checked in the
    universe vocabulary under each of its four layouts (turn-merged and feature-pack v4 on or off) and in vocabularies
    whose base holds no Hidden Power row, with generic and typed Hidden Power rows only in the extension (the reviewer's
    case: generic 'move:hiddenpower', the unverified 'belief:possible_move:hiddenpowerice' and Hidden Power Water), in
    each order."""

    @staticmethod
    def views(vocab):
        X, meta = ext.build_vocabulary_v5_tables(vocab, dex())
        CT = ext.build_class_tables(k1(), vocab, dex())
        S1, P = CT['pool_row'].shape
        s = np.arange(1, S1)
        species = np.repeat(s[:, None], 6, 1).astype(np.int32)
        cand = dict(cp=np.broadcast_to(np.arange(P, dtype=np.int32), (S1 - 1, 6, P)).copy(),
                    row=np.repeat(CT['pool_row'][s][:, None, :], 6, 1),
                    in_pool=np.repeat(CT['pool_valid'][s][:, None, :], 6, 1))
        view = v5.candidate_moves(dc.NumpyOps(), X, CT, species, cand)
        return X, meta, CT, s, np.asarray(view['computed'])[:, 0]          # [S, P, Ca]

    def check(self, vocab):
        X, meta, CT, s, computed = self.views(vocab)
        first = int(vocab.base_size)
        text = meta['text']
        ext_entries = hp_entries = 0
        for i, species in enumerate(s):
            for p in range(CT['pool_row'].shape[1]):
                r = int(CT['pool_row'][species, p])
                if not CT['pool_valid'][species, p] or r < first:
                    continue
                ext_entries += 1
                verdict = bool(X['mv_computed'][r])
                self.assertTrue((computed[i, p] == verdict).all(), (text[r], int(species), p))
                if ext._move_key(text[r]).startswith('hiddenpower'):
                    hp_entries += 1
                    self.assertFalse(verdict or computed[i, p].any(), (text[r], int(species), p))
        return ext_entries, hp_entries

    def test_universe_layouts(self):
        for turn in (False, True):
            for v4 in (False, True):
                self.check(vocabulary(turn=turn, v4=v4, universe=True))

    def test_hidden_power_only_in_the_extension(self):
        from pokezero.category_vocab import ExtendedCategoryVocabulary
        species = tuple(f'species:{name}' for name in sorted(k1()['species']))
        hp = ('move:hiddenpower', 'belief:possible_move:hiddenpowerice', 'belief:possible_move:hiddenpowerwater')
        for k in range(len(hp)):
            order = hp[k:] + hp[:k]
            v = ExtendedCategoryVocabulary(tokens=species + ('move:tackle',), oov_buckets=2,
                                           extension=order + ('belief:possible_move:ember',))
            ext_entries, hp_entries = self.check(v)
            self.assertGreaterEqual(hp_entries, 9, order)   # the fixture's nine species with Hidden Power in the pool


@requires_showdown()
class VerificationTests(unittest.TestCase):
    """VERIFIED_MOVES, reproduced: every extension move of the Gen 3 universe vocabulary that passes the allow-list,
    against the pinned simulator in two fixed matchups (level 100, neutral natures, 31 IVs, no EVs, no items; Mew into
    Snorlax and into Starmie): all 16 normal and all 16 critical damage rolls of one landed hit (or immunity on both
    sides), accuracy, critical-hit stage, priority and hit count. The moves that match everywhere are VERIFIED_MOVES;
    and the ACTUAL built v1 and v5 extension rows of every verified move give the same rolls, accuracy, critical-hit
    stage and hit count (v5 also priority) as the simulator."""

    MATCHUPS = (('mew', 'Synchronize', 'snorlax', 'Immunity'), ('mew', 'Synchronize', 'starmie', 'Natural Cure'))

    def test_verified_moves_match_the_simulator(self):
        from pokezero.node_json import run_node_json
        registry = ext.move_registry()['moves']
        candidates = sorted(k for k in universe_extension_moves() if k in registry and registry[k]['allowed'])
        cases = [dict(att=a, att_ability=aa, move=m, def_=d, def_ability=da) for m in candidates
                 for a, aa, d, da in self.MATCHUPS]
        for c in cases:
            c['def'] = c.pop('def_')
        rows = run_node_json(_VERIFY_SCRIPT, showdown_root_str(), json.dumps(cases), what='Gen 3 move verification')
        # the actual built rows: every candidate as an extension move row, in v1 and v5 tables
        T, X, row = extension_tables([f'belief:possible_move:{m}' for m in candidates])
        o = dc.NumpyOps()
        W = np.zeros(1, np.int32)

        def compare(mv, got, att, dfn):
            wrong, landed = [], False
            for crit, key in ((False, 'rolls'), (True, 'crit_rolls')):
                out = dc.damage(o, T, att, mv, dfn, W, crit=crit)
                calc = [None] * 16 if bool(out['immune'][0]) else [int(x) for x in np.asarray(dc.rolls16(o, out['base']))[0]]
                if calc != got[key]:
                    wrong.append(key)
                landed = landed or calc[0] is not None
            acc = float(dc.hit_chance(o, mv, att, dfn, W, np.array([False]))[0])
            if acc != (1.0 if got['accuracy'] is True else float(np.float32(got['accuracy'] / 100))):
                wrong.append('accuracy')
            if int(mv['acc'][0]) != (101 if got['accuracy'] is True else got['accuracy']):
                wrong.append('accuracy field')
            if float(dc.crit_chance(o, mv, att, dfn)[0]) != dc.CRIT_PROBABILITY_F32[min(got['crit_ratio'], 5)]:
                wrong.append('critical-hit stage')
            if bool(mv['high_crit'][0]) != (got['crit_ratio'] >= 2):
                wrong.append('critical-hit field')
            if int(mv['hits'][0]) != got['hits']:
                wrong.append('hit count')
            return wrong, landed

        failed, landed = {}, set()
        built_failed = {}
        for c, got in zip(cases, rows):
            m = c['move']
            att, dfn = sim_mon(got['att']), sim_mon(got['def'])
            # the registry's record: which candidates match the simulator (this derives the verified set)
            record = registry[m]['record']
            mv = {k: np.array([record[k]]) for k in dc.MOVE_KEYS if k in record}
            mv['computed'] = np.array([True])
            wrong, hit = compare(mv, got, att, dfn)
            if int(dex().move_info(m).priority) != got['priority']:
                wrong.append('priority')
            if wrong:
                failed.setdefault(m, []).append((c['def'], wrong))
            if hit:
                landed.add(m)
            # the built rows of a verified move: computed, and equal to the simulator in v1 and in v5
            if m in ext.VERIFIED_MOVES:
                r = row[f'belief:possible_move:{m}']
                for layer, tab in (('v1', T), ('v5', X)):
                    built = {k: np.asarray(tab['mv_' + k][[r]]) for k in dc.MOVE_KEYS}
                    bad, _ = compare(built, got, att, dfn)
                    if not bool(built['computed'][0]):
                        bad.append('not computed')
                    if layer == 'v5' and int(tab['mv_priority'][r]) != got['priority']:
                        bad.append('priority')
                    if bad:
                        built_failed.setdefault(m, []).append((layer, c['def'], bad))
        verified = {m for m in candidates if m not in failed and m in landed}
        self.assertEqual(sorted(verified), sorted(ext.VERIFIED_MOVES), failed)
        self.assertEqual(built_failed, {})
        self.assertEqual(len(ext.VERIFIED_MOVES), 70)
        self.assertIn(-1, {int(X['mv_priority'][row[f'belief:possible_move:{m}']]) for m in ext.VERIFIED_MOVES})


_VERIFY_SCRIPT = r"""
const root = process.argv[1], cases = JSON.parse(process.argv[2]);
const {Battle} = require(root + '/dist/sim/battle');
const {Teams} = require(root + '/dist/sim/teams');
const mon = (species, ability, move) => ({name: species, species, item: '', ability, moves: [move], nature: 'Hardy',
  evs: {hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0}, ivs: {hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31},
  level: 100, gender: ''});
const view = p => ({stats: p.storedStats, hp: p.hp, maxhp: p.maxhp, types: p.getTypes(), species: p.species.id});
const out = [];
for (const c of cases) {
  const battle = new Battle({formatid: 'gen3customgame', seed: [1, 2, 3, 4]});
  battle.setPlayer('p1', {name: 'a', team: Teams.pack([mon(c.att, c.att_ability, c.move)])});
  battle.setPlayer('p2', {name: 'b', team: Teams.pack([mon(c.def, c.def_ability, 'splash')])});
  const a = battle.p1.active[0], d = battle.p2.active[0];
  const move = battle.dex.getActiveMove(c.move);
  const row = {att: view(a), def: view(d), hits: move.multihit === undefined ? 1 : move.multihit,
    priority: battle.runEvent('ModifyPriority', a, null, move, move.priority),
    crit_ratio: battle.runEvent('ModifyCritRatio', a, d, move, move.critRatio || 0),
    accuracy: move.accuracy === true ? true : battle.runEvent('ModifyAccuracy', d, a, move, move.accuracy)};
  for (const crit of [false, true]) {
    const rolls = [];
    for (let k = 15; k >= 0; k--) {     // the randomizer's 16 draws: numerators 85..100
      battle.random = () => k;
      battle.randomChance = () => crit;
      const dmg = battle.actions.getDamage(a, d, battle.dex.getActiveMove(c.move));
      rolls.push(typeof dmg === 'number' ? dmg : null);
    }
    row[crit ? 'crit_rolls' : 'rolls'] = rolls;
  }
  out.push(row);
}
console.log(JSON.stringify(out));
"""


def sim_mon(view):
    """A simulator mon view as the v1 damage arrays (no item, no ability code, no boosts, no status)."""
    s = view['stats']
    t = [dc.TY[x.lower()] for x in view['types']] + [-1]
    one = lambda x: np.array([x], np.int32)
    return dict(level=one(100), atk=one(s['atk']), spa=one(s['spa']), b_atk=one(0), b_spa=one(0), ability=one(0),
                item=one(0), it_type=one(-1), sp_special=one(0), status=one(0), hp=one(view['hp']),
                max_hp=one(view['maxhp']), flashfire=np.array([False]), t1=one(t[0]), t2=one(t[1]), d1=one(t[0]),
                d2=one(t[1]), b_def=one(0), b_spd=one(0), **{'def': one(s['def']), 'spd': one(s['spd'])})


@requires_showdown()
class MoveRegistryDexTests(unittest.TestCase):
    def test_a_registry_that_disagrees_with_the_dex_is_refused(self):
        class Shifted:
            def __init__(self, inner):
                self.inner = inner

            def move_info(self, move_id):
                import dataclasses
                info = self.inner.move_info(move_id)
                return dataclasses.replace(info, base_power=info.base_power + 5) if move_id == 'tackle' else info

            def __getattr__(self, name):
                return getattr(self.inner, name)
        with self.assertRaises(Exception) as caught:
            ext.move_record('tackle', Shifted(dex()))
        self.assertIn('the move registry does not match the dex', str(caught.exception))
        self.assertIsNotNone(ext.move_record('tackle', dex()))
        self.assertIsNone(ext.move_record('notamove', dex()))


_SIM_SCRIPT = r"""
const root = process.argv[1], cases = JSON.parse(process.argv[2]);
const {Battle} = require(root + '/dist/sim/battle');
const {Teams} = require(root + '/dist/sim/teams');
const mon = (species, ability, move) => ({name: species, species, item: '', ability, moves: [move], nature: 'Hardy',
  evs: {hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0}, ivs: {hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31},
  level: 100, gender: ''});
const out = [];
for (const c of cases) {
  let row = null;
  for (let seed = 1; seed <= 40 && !row; seed++) {   // the first seed whose turn lands the move
    const b = new Battle({formatid: 'gen3customgame', seed: [seed, 2, 3, 4]});
    b.setPlayer('p1', {name: 'a', team: Teams.pack([mon(c.att, c.att_ability, c.move)])});
    b.setPlayer('p2', {name: 'b', team: Teams.pack([mon(c.def, c.def_ability, 'splash')])});
    const a = b.p1.active[0], d = b.p2.active[0];
    const att0 = a.hp, def0 = d.hp;
    b.makeChoices('move 1', 'move 1');
    const lines = b.log.filter((l, i) => i === 0 || !b.log[i - 1].startsWith('|split|'));   // one copy of each split line
    const hits = lines.filter(l => l.startsWith('|-damage|p2a') && !l.includes('[from]')).length;
    if (!hits) continue;
    row = {seed, hits, hitcount: lines.filter(l => l.startsWith('|-hitcount|')).map(l => +l.split('|')[3]),
           trap: lines.filter(l => l.startsWith('|-damage|p2a') && l.includes('[from]')).length,
           def_maxhp: d.maxhp, def_lost: def0 - d.hp, att_lost: att0 - a.hp, att_fainted: !!a.fainted,
           damage_lines: lines.filter(l => l.startsWith('|-damage|'))};
  }
  out.push(row);
}
console.log(JSON.stringify(out));
"""


@requires_showdown()
class SimulatorConfirmationTests(unittest.TestCase):
    """The pinned simulator plays one turn of each reviewer case (the first seed of 1-40 whose move lands)."""

    @classmethod
    def setUpClass(cls):
        from pokezero.node_json import run_node_json
        moves = ('doublekick', 'twineedle', 'bind', 'takedown', 'submission')
        cases = [dict(att='snorlax', att_ability='Immunity', move=m, def_='snorlax', def_ability='Immunity')
                 for m in moves]
        for c in cases:
            c['def'] = c.pop('def_')
        cls.rows = dict(zip(moves, run_node_json(_SIM_SCRIPT, showdown_root_str(), json.dumps(cases),
                                                 what='Gen 3 reviewer cases')))
        cls.T, cls.X, cls.row = extension_tables([f'belief:possible_move:{m}' for m in moves])

    def test_double_kick_and_twineedle_hit_twice(self):
        """Two hits in one use (effects can land between them): not computed on extension rows."""
        for m in ('doublekick', 'twineedle'):
            got = self.rows[m]
            self.assertIsNotNone(got, m)
            self.assertEqual(got['hits'], 2, m)
            self.assertEqual(got['hitcount'], [2], m)
            r = self.row[f'belief:possible_move:{m}']
            self.assertFalse(self.X['mv_computed'][r] or self.T['mv_computed'][r] or self.X['mv_ko_n'][r], m)

    def test_bind_deals_direct_and_trapping_damage(self):
        got = self.rows['bind']
        self.assertIsNotNone(got)
        self.assertEqual((got['hits'], got['trap']), (1, 1))
        self.assertGreater(got['def_lost'], got['def_maxhp'] // 16)   # the hit plus 1/16 at the end of the turn
        r = self.row['belief:possible_move:bind']
        self.assertFalse(self.X['mv_computed'][r] or self.X['mv_ko_n'][r])

    def test_take_down_and_submission_recoil_a_quarter(self):
        """The simulator charges floor(damage / 4) recoil, at least 1. Extension rows withhold these moves (not
        computed) until recoil has its own validity signal."""
        for m in ('takedown', 'submission'):
            got = self.rows[m]
            self.assertIsNotNone(got, m)
            self.assertEqual(got['att_lost'], max(got['def_lost'] // 4, 1), m)
            r = self.row[f'belief:possible_move:{m}']
            # withheld: recoil has no validity signal of its own, so a computed row would report recoil 0, the value
            # of a move without recoil
            self.assertFalse(self.X['mv_computed'][r] or self.T['mv_computed'][r], m)
            self.assertEqual((int(self.X['mv_recoil_num'][r]), int(self.X['mv_recoil_den'][r])), (0, 0), m)


# ----------------------------------------------------------------------------------------------------------------------
# Items and abilities

POOL_ITEM_CODES = frozenset({'choiceband', 'thickclub', 'lightball', 'souldew', 'leftovers', 'stick', 'salacberry',
                             'petayaberry', 'liechiberry'})
TYPE_BOOSTERS = frozenset('''blackbelt blackglasses charcoal dragonfang hardstone magnet metalcoat miracleseed mysticwater
nevermeltice poisonbarb sharpbeak silkscarf silverpowder softsand spelltag twistedspoon'''.split())
NEW_CODES = frozenset({'seaincense', 'deepseatooth', 'deepseascale', 'luckypunch', 'scopelens'})
V5_READ = frozenset({'lumberry', 'whiteherb'})
# Items that may raise the holder's attacking stat (the possible-offensive-item flag of an extension row), and the
# abilities that may change the damage a holder takes (the possible-defensive-ability flag), written out here.
OFFENSIVE_ITEMS = TYPE_BOOSTERS | {'choiceband', 'thickclub', 'lightball', 'souldew', 'seaincense', 'deepseatooth'}


def plain_move(ops, move):
    """The plain calculator's record of a move (damage_calc.move_record, computed) as one-element backend arrays."""
    record = dc.move_record(move, dex())
    assert record is not None, move
    return dict({k: ops.asarray(np.asarray([record[k]])) for k in record}, computed=ops.asarray(np.asarray([True])))


def extension_tables(tokens):
    """(v1 tables, v5 tables, {token: row}) of these tokens as the extension of an empty base (rows 2..)."""
    T, meta = ext.build_tables((), dex(), extension=tokens, oov_buckets=1)
    X, _ = ext.build_v5_tables((), dex(), extension=tokens, oov_buckets=1)
    return T, X, {t: r for r, t in enumerate(tokens, start=2)}


@requires_showdown()
class ClassificationTests(unittest.TestCase):
    def test_every_gen3_battle_item_is_classified(self):
        not_modelled = [i for items in ext.ITEMS_NOT_MODELLED.values() for i in items]
        self.assertEqual(len(not_modelled), len(set(not_modelled)))
        groups = (POOL_ITEM_CODES, TYPE_BOOSTERS, NEW_CODES, V5_READ, frozenset(not_modelled))
        self.assertEqual(sum(map(len, groups)), len(EXPECTED_BATTLE_ITEMS))
        self.assertEqual(frozenset().union(*groups), EXPECTED_BATTLE_ITEMS)
        self.assertEqual(len(EXPECTED_BATTLE_ITEMS), 61)
        self.assertIn('quickclaw', ext.ITEMS_NOT_MODELLED['speed or turn order'])
        tokens = [f'belief:possible_item:{i}' for i in sorted(EXPECTED_BATTLE_ITEMS)]
        T, X, row = extension_tables(tokens)
        for token, r in row.items():
            item = token.split(':')[-1]
            coded = item in POOL_ITEM_CODES | TYPE_BOOSTERS | NEW_CODES
            self.assertEqual(int(T['it'][r]) != 0, coded, item)
            self.assertEqual(int(T['it'][r]) >= ext.FIRST_ITEM_CODE, item in NEW_CODES, item)
            self.assertEqual(bool(T['it_off_mod'][r]), item in OFFENSIVE_ITEMS, item)
            self.assertEqual(bool(X['it_lum'][r] or X['it_whiteherb'][r]), item in V5_READ, item)
        self.assertEqual(set(NEW_CODES), set(ext.EXTENSION_ITEMS))

    def test_every_gen3_ability_outside_the_pool_is_classified(self):
        from pokezero.gen3_universe import load_gen3_universe
        from pokezero.dex import normalize_id
        sets = json.loads((showdown_root() / 'data/random-battles/gen3/sets.json').read_text())
        pool = {normalize_id(a) for v in sets.values() for s in v['sets'] for a in s.get('abilities', [])}
        outside = set(load_gen3_universe(showdown_root()).abilities) - pool
        self.assertEqual(outside, set(ext.ABILITIES_OUTSIDE_POOL))
        self.assertEqual(len(outside), 5)
        self.assertEqual(ext.EXTENSION_ABILITIES, ('damp',))
        T, _, row = extension_tables([f'belief:possible_ability:{a}' for a in sorted(outside)])
        for token, r in row.items():
            a = token.split(':')[-1]
            self.assertEqual(int(T['ab'][r]), ext.AB['damp'] if a == 'damp' else 0, a)
            self.assertEqual(bool(T['ab_def_mod'][r]), a == 'damp', a)
        # the v1 contract lists (recorded in spec_document) are unchanged; the new codes follow them
        self.assertEqual(len(dc.ABILITIES), 27)
        self.assertEqual(len(dc.ITEMS), 9)
        self.assertEqual(ext.AB['damp'], 27)
        self.assertEqual([ext.IT[i] for i in ext.EXTENSION_ITEMS], list(range(9, 14)))
        self.assertEqual({k: v for k, v in ext.AB.items() if k != 'damp'}, dc.AB)
        self.assertEqual({k: v for k, v in ext.IT.items() if k not in NEW_CODES}, dc.IT)


_BATTLE_SCRIPT = r"""
const root = process.argv[1], cases = JSON.parse(process.argv[2]);
const {Battle} = require(root + '/dist/sim/battle');
const {Teams} = require(root + '/dist/sim/teams');
const mon = (species, item, ability, move) => ({name: species, species, item, ability, moves: [move], nature: 'Hardy',
  evs: {hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0}, ivs: {hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31},
  level: 100, gender: ''});
const view = p => ({stats: p.storedStats, hp: p.hp, maxhp: p.maxhp, level: p.level, types: p.getTypes(),
  ability: p.ability, item: p.item, species: p.species.id});
const out = [];
for (const c of cases) {
  const battle = new Battle({formatid: 'gen3customgame', seed: [1, 2, 3, 4]});
  battle.setPlayer('p1', {name: 'a', team: Teams.pack([mon(c.att, c.att_item, c.att_ability, c.move)])});
  battle.setPlayer('p2', {name: 'b', team: Teams.pack([mon(c.def, c.def_item, c.def_ability, 'splash')])});
  const a = battle.p1.active[0], d = battle.p2.active[0];
  const row = {att: view(a), def: view(d)};
  const move = battle.dex.getActiveMove(c.move);
  row.crit_ratio = battle.runEvent('ModifyCritRatio', a, d, move, move.critRatio || 0);
  battle.random = () => 0;              // the randomizer's 100 roll
  battle.randomChance = () => false;    // no critical hit
  const dmg = battle.actions.getDamage(a, d, battle.dex.getActiveMove(c.move));
  row.max_roll = typeof dmg === 'number' ? dmg : null;
  if (c.turn) {                         // play the turn: does the move hit, and does the user faint?
    const b2 = new Battle({formatid: 'gen3customgame', seed: [1, 2, 3, 4]});
    b2.setPlayer('p1', {name: 'a', team: Teams.pack([mon(c.att, c.att_item, c.att_ability, c.move)])});
    b2.setPlayer('p2', {name: 'b', team: Teams.pack([mon(c.def, c.def_item, c.def_ability, 'splash')])});
    b2.makeChoices('move 1', 'move 1');
    row.turn = {def_hp: b2.p2.active[0].hp, def_maxhp: b2.p2.active[0].maxhp, att_fainted: !!b2.p1.active[0].fainted};
  }
  out.push(row);
}
console.log(JSON.stringify(out));
"""

# (attacker, item, ability, move, defender, item, ability, expected attack mods, expected defense mods)
DAMAGE_CASES = (
    ('clamperl', 'Deep Sea Tooth', 'Shell Armor', 'surf', 'snorlax', '', 'Immunity', ((2, 1),), ()),
    ('clamperl', 'Leftovers', 'Shell Armor', 'surf', 'snorlax', '', 'Immunity', (), ()),
    ('huntail', 'Deep Sea Tooth', 'Swift Swim', 'surf', 'snorlax', '', 'Immunity', (), ()),
    ('starmie', 'Sea Incense', 'Natural Cure', 'surf', 'snorlax', '', 'Immunity', ((1.05, 1),), ()),
    ('starmie', 'Sea Incense', 'Natural Cure', 'psychic', 'snorlax', '', 'Immunity', (), ()),
    ('starmie', '', 'Natural Cure', 'psychic', 'clamperl', 'Deep Sea Scale', 'Shell Armor', (), ((2, 1),)),
    ('starmie', '', 'Natural Cure', 'psychic', 'clamperl', '', 'Shell Armor', (), ()),
    ('snorlax', '', 'Immunity', 'bodyslam', 'clamperl', 'Deep Sea Scale', 'Shell Armor', (), ()),
)
# (attacker, item, ability, move, Gen 3 crit stage)
CRIT_CASES = (
    ('chansey', 'Lucky Punch', 'Natural Cure', 'pound', 3),
    ('blissey', 'Lucky Punch', 'Natural Cure', 'pound', 1),
    ('snorlax', 'Scope Lens', 'Immunity', 'bodyslam', 2),
    ('snorlax', 'Scope Lens', 'Immunity', 'slash', 3),
    ('farfetchd', 'Stick', 'Keen Eye', 'slash', 4),
)
# (attacker, ability, defender, ability, blocked)
DAMP_CASES = (
    ('snorlax', 'Immunity', 'golduck', 'Damp', True),
    ('golduck', 'Damp', 'snorlax', 'Immunity', True),
    ('snorlax', 'Immunity', 'golduck', 'Cloud Nine', False),
)


@requires_showdown()
class NewCodeTests(unittest.TestCase):
    """Each new code against the pinned simulator (an independent oracle), gen3_damage_rolls with the modifier written
    out here, the extension's scalar reference and the extended path's vectorized functions in every installed backend.
    The tables are an extension's (every token on an extension row), and the functions are the ones the selector
    returns for them."""

    @classmethod
    def setUpClass(cls):
        from pokezero.node_json import run_node_json
        from pokezero.dex import normalize_id
        case = lambda a, ai, aa, m, d, di, da, turn=False: {'att': a, 'att_item': ai, 'att_ability': aa, 'move': m,
                                                            'def': d, 'def_item': di, 'def_ability': da, 'turn': turn}
        cases = [case(a, ai, aa, m, d, di, da) for a, ai, aa, m, d, di, da, _, _ in DAMAGE_CASES]
        cases += [case(a, ai, aa, m, 'snorlax', '', 'Immunity') for a, ai, aa, m, _ in CRIT_CASES]
        cases += [case(a, '', aa, 'explosion', d, '', da, True) for a, aa, d, da, _ in DAMP_CASES]
        ref._DEX[0] = dex()
        cls.rows = run_node_json(_BATTLE_SCRIPT, showdown_root_str(), json.dumps(cases), what='Gen 3 item battles')
        cls.normalize = staticmethod(normalize_id)
        species = {c['att'] for c in cases} | {c['def'] for c in cases}
        items = {normalize_id(c[k]) for c in cases for k in ('att_item', 'def_item') if c[k]}
        abilities = {normalize_id(c[k]) for c in cases for k in ('att_ability', 'def_ability')}
        moves = {c['move'] for c in cases}
        tokens = ([f'species:{s}' for s in sorted(species)] + [f'belief:possible_item:{i}' for i in sorted(items)]
                  + [f'belief:possible_ability:{a}' for a in sorted(abilities)]
                  + [f'belief:possible_move:{m}' for m in sorted(moves)])
        cls.T, _, cls.row = extension_tables(tokens)
        cls.calc = ext.calculator_for(cls.T)

    def test_the_selector_returns_the_extended_functions(self):
        self.assertIs(self.calc, ext.extended_calculators()[0])
        self.assertIs(self.calc.damage, ext.damage)
        self.assertIs(self.calc.crit_chance, ext.crit_chance)

    def mon_arrays(self, view, item, ability):
        n = self.normalize
        T, row = self.T, self.row
        types_ = [dc.TY[t.lower()] for t in view['types']] + [-1]
        code = lambda table, token: np.array([T[table][row[token]] if token in row else 0], np.int32)
        it = code('it', f'belief:possible_item:{n(item)}') if item else np.zeros(1, np.int32)
        z = np.zeros(1, np.int32)
        s = view['stats']
        return dict(level=np.array([view['level']], np.int32), atk=np.array([s['atk']], np.int32),
                    spa=np.array([s['spa']], np.int32), spd=np.array([s['spd']], np.int32),
                    b_atk=z, b_spa=z, b_def=z, b_spd=z, ability=code('ab', f'belief:possible_ability:{n(ability)}'),
                    item=it, it_type=np.full(1, -1, np.int32),
                    sp_special=code('sp_special', f"species:{view['species']}"), status=z,
                    hp=np.array([view['hp']], np.int32), max_hp=np.array([view['maxhp']], np.int32),
                    flashfire=np.zeros(1, np.bool_), t1=np.array([types_[0]], np.int32),
                    t2=np.array([types_[1]], np.int32), d1=np.array([types_[0]], np.int32),
                    d2=np.array([types_[1]], np.int32), **{'def': np.array([s['def']], np.int32)})

    def ref_mon(self, view, item, ability):
        n = self.normalize
        return dict(species=view['species'], ability=n(ability), item=n(item), hp=view['hp'], max_hp=view['maxhp'],
                    status='none', stats=dict(view['stats'], hp=view['maxhp']), level=view['level'],
                    boosts={'atk': 0, 'def': 0, 'spa': 0, 'spd': 0, 'spe': 0},
                    types=[t.lower() for t in view['types']], flashfire=False)

    def vector(self, ops, att, move, dfn, *, damage=True):
        T = dc.device_tables(self.T, ops)
        mv = plain_move(ops, move)
        a = {k: ops.asarray(v) for k, v in att.items()}
        d = {k: ops.asarray(v) for k, v in dfn.items()}
        if damage:
            out = self.calc.damage(ops, T, a, mv, d, ops.asarray(np.zeros(1, np.int32)), crit=False)
            # the 100 roll of a pre-roll base is the base itself (0 when no damage)
            return int(np.asarray(out['base'])[0]), bool(np.asarray(out['immune'])[0])
        return float(np.asarray(self.calc.crit_chance(ops, mv, a, d))[0])

    def test_damage_items(self):
        from pokezero.gen3_damage import Gen3DamageContext, gen3_damage_rolls
        for case, got in zip(DAMAGE_CASES, self.rows):
            a, ai, aa, move, d, di, da, att_mods, def_mods = case
            label = case[:7]
            self.assertIsNotNone(got['max_roll'], label)
            info = dex().move_info(move)
            phys = info.gen3_category == 'Physical'
            stat, dstat = ('atk', 'def') if phys else ('spa', 'spd')
            eff = dex().effectiveness(info.type, tuple(got['def']['types']))
            context = Gen3DamageContext(level=100, base_power=int(info.base_power), category=info.gen3_category,
                                        attack=got['att']['stats'][stat], defense=got['def']['stats'][dstat],
                                        attack_mods=att_mods, defense_mods=def_mods,
                                        stab=info.type in got['att']['types'], effectiveness=eff)
            self.assertEqual(gen3_damage_rolls(context)[-1], got['max_roll'], label)
            r = extref.rolls(self.ref_mon(got['att'], ai, aa), move, self.ref_mon(got['def'], di, da), '', dex(),
                             crit=False)
            self.assertEqual(r[-1], got['max_roll'], label)
            for ops in _ops():
                dmg, immune = self.vector(ops, self.mon_arrays(got['att'], ai, aa), move,
                                          self.mon_arrays(got['def'], di, da))
                self.assertEqual((dmg, immune), (got['max_roll'], False), (ops.name, label))

    def test_critical_hit_items(self):
        rows = self.rows[len(DAMAGE_CASES):len(DAMAGE_CASES) + len(CRIT_CASES)]
        for case, got in zip(CRIT_CASES, rows):
            a, ai, aa, move, stage = case
            self.assertEqual(got['crit_ratio'], stage, case)
            p = float(np.float32(dc.CRIT_PROBABILITY[min(stage, 5)]))
            self.assertEqual(extref.crit_chance(self.ref_mon(got['att'], ai, aa), move,
                                                self.ref_mon(got['def'], '', 'Immunity')), p, case)
            for ops in _ops():
                self.assertEqual(self.vector(ops, self.mon_arrays(got['att'], ai, aa), move,
                                             self.mon_arrays(got['def'], '', 'Immunity'), damage=False), p,
                                 (ops.name, case))

    def test_damp(self):
        rows = self.rows[len(DAMAGE_CASES) + len(CRIT_CASES):]
        for case, got in zip(DAMP_CASES, rows):
            a, aa, d, da, blocked = case
            turn = got['turn']
            self.assertEqual(turn['def_hp'] == turn['def_maxhp'] and not turn['att_fainted'], blocked, case)
            r = extref.rolls(self.ref_mon(got['att'], '', aa), 'explosion', self.ref_mon(got['def'], '', da), '',
                             dex(), crit=False)
            self.assertEqual(r == (), blocked, case)
            for ops in _ops():
                dmg, immune = self.vector(ops, self.mon_arrays(got['att'], '', aa), 'explosion',
                                          self.mon_arrays(got['def'], '', da))
                self.assertEqual(immune, blocked, (ops.name, case))
                self.assertEqual(dmg == 0, blocked, (ops.name, case))


# (attacker, ability, defender, ability, Damp on the field)
DAMP_CELL_CASES = (('golduck', 'Damp', 'snorlax', 'Immunity', True), ('snorlax', 'Immunity', 'golduck', 'Damp', True),
                   ('golduck', 'Damp', 'golduck', 'Damp', True), ('snorlax', 'Immunity', 'golduck', 'Cloud Nine', False))


@requires_showdown()
class DampCellTests(unittest.TestCase):
    """Full v5 cells of Explosion and Self-Destruct with Damp on the attacker, the defender, both, and neither (the
    control), in the extended v5 namespace the selector returns, against simulated turns and every installed backend."""

    @classmethod
    def setUpClass(cls):
        from pokezero.node_json import run_node_json
        cls.cases = [(move,) + c for move in ('explosion', 'selfdestruct') for c in DAMP_CELL_CASES]
        cases = [{'att': a, 'att_item': '', 'att_ability': aa, 'move': m, 'def': d, 'def_item': '', 'def_ability': da,
                  'turn': True} for m, a, aa, d, da, _ in cls.cases]
        cls.rows = run_node_json(_BATTLE_SCRIPT, showdown_root_str(), json.dumps(cases), what='Gen 3 Damp turns')
        tokens = ['species:golduck', 'species:snorlax', 'belief:possible_ability:damp',
                  'belief:possible_ability:immunity', 'belief:possible_ability:cloudnine',
                  'belief:possible_move:explosion', 'belief:possible_move:selfdestruct']
        cls.T, cls.X, cls.row = extension_tables(tokens)
        cls.v5x = ext.v5_calculator_for(cls.X)

    def inputs(self, ops, att_view, att_ability, move, dfn_view, dfn_ability):
        from pokezero.dex import normalize_id
        X, row = self.X, self.row
        one = lambda v, dt=np.int32: ops.asarray(np.array([v], dt))
        ab = lambda a: int(X['ab'][row[f'belief:possible_ability:{normalize_id(a)}']])
        ab5 = lambda a: int(X['ab5'][row[f'belief:possible_ability:{normalize_id(a)}']])
        types_ = lambda v: [dc.TY[t.lower()] for t in v['types']] + [-1]
        sp = lambda v: int(X['sp_special'][row[f"species:{v['species']}"]])
        s, t = att_view['stats'], types_(att_view)
        att = dict(level=one(100), atk=one(s['atk']), spa=one(s['spa']), b_atk=one(0), b_spa=one(0),
                   ability=one(ab(att_ability)), item=one(0), it_type=one(-1), sp_special=one(sp(att_view)),
                   status=one(0), hp=one(att_view['hp']), max_hp=one(att_view['maxhp']),
                   flashfire=one(False, np.bool_), t1=one(t[0]), t2=one(t[1]), white_herb=one(False, np.bool_),
                   ability5=one(ab5(att_ability)))
        s, t = dfn_view['stats'], types_(dfn_view)
        dfn = {'def': one(s['def']), 'spd': one(s['spd']), 'b_def': one(0), 'b_spd': one(0),
               'ability': one(ab(dfn_ability)), 'item': one(0), 'sp_special': one(sp(dfn_view)), 'status': one(0),
               'd1': one(t[0]), 'd2': one(t[1]), 'hp': one(dfn_view['hp']), 'max_hp': one(dfn_view['maxhp']),
               'tox_stage': one(0), 'leftovers': one(False, np.bool_), 'sub_hp': one(dfn_view['maxhp'] // 4),
               'ability5': one(ab5(dfn_ability))}
        r = row[f'belief:possible_move:{move}']
        # the move's plain record (Explosion and Self-Destruct are pool moves: their extension rows are not computed),
        # with v5's other move fields from the tables
        mv = dict({k: ops.asarray(np.asarray(X['mv_' + k][[r]])) for k in v5.V5_MOVE_KEYS}, **plain_move(ops, move))
        weather = dict(code=one(0), remaining=one(0), permanent=one(False, np.bool_))
        return dc.device_tables(X, ops), att, mv, dfn, weather, one(True, np.bool_)

    def test_damp_cells(self):
        from test_damage_calc import to_numpy
        self.assertIs(self.v5x, ext.extended_calculators()[1])
        for case, got in zip(self.cases, self.rows):
            move, a, aa, d, da, damp = case
            turn = got['turn']
            self.assertEqual(turn['att_fainted'], not damp, case)
            self.assertEqual(turn['def_hp'] == turn['def_maxhp'], damp, case)
            for ops in _ops():
                args = self.inputs(ops, got['att'], aa, move, got['def'], da)
                cell = {k: float(np.asarray(v)[0]) for k, v in to_numpy(self.v5x.cell_block(ops, *args)).items()}
                self.assertEqual(sorted(cell), sorted(v5.CELL_COLUMNS), case)
                if damp:
                    stab = 1.0 if 'Normal' in got['att']['types'] else 0.0
                    want = {k: 0.0 for k in v5.CELL_COLUMNS}
                    want.update(computed=1.0, log2_eff=-3.0, immune=1.0, stab=stab, hit_chance=1.0,
                                crit_chance=float(np.float32(1 / 16)), hits_to_ko_min=float(v5.HITS_CAP),
                                hits_to_ko_max=float(v5.HITS_CAP))
                    self.assertEqual(cell, want, (ops.name, case))
                else:   # the control: the plain module's cell, bit for bit, with the user fainting
                    plain = to_numpy(v5.cell_block(ops, *args))
                    self.assertTrue(_same(to_numpy(self.v5x.cell_block(ops, *args)), plain), (ops.name, case))
                    self.assertEqual((cell['self_ko'], cell['immune'], cell['ko_n_computed']), (1.0, 0.0, 0.0), case)
                    self.assertGreater(cell['max_frac'], 0.0, case)

    def test_self_ko_mixes_when_classes_disagree(self):
        """v5's class mixture takes self_ko from the likeliest class, which assumes every class agrees. The extended
        mix keeps that value while they agree (bit for bit) and takes the weighted mean when they do not."""
        o = dc.NumpyOps()
        rng = np.random.default_rng(3)
        cols = {k: rng.random((2, 3)).astype(np.float32) for k in v5.CELL_COLUMNS}
        q = np.array([[0.5, 0.3, 0.2], [0.2, 0.5, 0.3]], np.float32)
        valid = np.ones((2, 3), np.bool_)
        cols['self_ko'] = np.ones((2, 3), np.float32)
        self.assertTrue(_same(self.v5x.mix(o, cols, q, valid), v5.mix(o, cols, q, valid)))
        cols['self_ko'] = np.array([[1, 0, 1], [0, 0, 0]], np.float32)
        a, ok = self.v5x.mix(o, cols, q, valid)
        b, _ = v5.mix(o, cols, q, valid)
        self.assertAlmostEqual(float(a['self_ko'][0]), 0.7, places=6)
        self.assertEqual(float(b['self_ko'][0]), 1.0)
        self.assertEqual(float(a['self_ko'][1]), 0.0)
        self.assertTrue(all(_same(a[k], b[k]) for k in a if k != 'self_ko'))

    def test_class_tables_carry_no_damp(self):
        """Today no class representative can hold Damp: the class build maps abilities with the plain codes. So the
        plain likeliest-class rule cannot meet Damp in a class mixture; the extended mix above covers it if it could."""
        v = vocabulary(universe=True)
        x, _ = ext.build_vocabulary_v5_tables(v, dex())
        C = ext.build_class_tables(k1(), v, dex())
        reps = [k for k in C if k.endswith('_ability') or k.endswith('rep_ability')]
        self.assertGreater(len(reps), 2)
        for k in reps:
            self.assertTrue((np.asarray(C[k]) < ext.FIRST_ABILITY_CODE).all(), k)


if __name__ == '__main__':
    unittest.main()


class PackagingTests(unittest.TestCase):
    def test_the_move_registry_ships_with_the_package(self):
        import re
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        text = (root / 'pyproject.toml').read_text(encoding='utf-8')
        block = re.search(r'\[tool\.setuptools\.package-data\](.*?)(?:\n\[|\Z)', text, re.S)
        self.assertIsNotNone(block, 'pyproject.toml has no package-data table')
        self.assertIn('"data/gen3_move_mechanics.json"', block.group(1))
        self.assertTrue((root / 'src' / 'pokezero' / 'data' / 'gen3_move_mechanics.json').is_file())
