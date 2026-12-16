"""Serving a committed V2 (v5) actor archive in the live depth-N search: the evaluator and what the server checks at start.

- V2ArchiveEvaluator: its own identity (program keys never shared with another archive or the champion), no view (the pricers
  hand it the V2 inputs unchanged), a forward called without calc_features (the archive computes its own calculator features);
- check_v2_declarations: the archive's law (version and hash) against the served law and the search encoder catalog's law, and
  its v5 calculator declaration against the served K1 payload under that law (exact; every mismatch refused by name);
- read_k1: the K1 payload's file bytes held to the run's sha256 binding;
- v5_calc_model.k1_declaration: the calculator declaration's K1 entry (build's own), law off and law 3.
No JAX, no archive on disk: the declarations are documents (the archive's own consistency is v5_model.load's, tested there).
"""
import copy
import functools
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from gpu_engine import champion_evaluator as evaluators
from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
from pokezero import mechanics_revision as _mechanics_revision, set_source as _set_source

ARCHIVE = 'a' * 64
CHECKPOINT = 'c' * 64
DEC_SET_SOURCE = 'sets-24c80eef'
_DEC_LINEAGE = _set_source.lineage(DEC_SET_SOURCE)


@functools.lru_cache(maxsize=1)
def _real_december_k1_payload():
    dec_root = os.environ.get('POKEZERO_ENGINE_SHOWDOWN_ROOT') or os.environ.get('POKEZERO_SEARCH_TABLES_ROOT_24C80EEF')
    if not dec_root:
        raise RuntimeError(
            'POKEZERO_ENGINE_SHOWDOWN_ROOT or POKEZERO_SEARCH_TABLES_ROOT_24C80EEF is required to build the '
            'real sets-24c80eef K1 class-table payload'
        )
    return _set_source.lineage_files(DEC_SET_SOURCE, set_source_root=dec_root, mechanics_root=dec_root)['k1-tables.json']


def k1_payload(**over):
    return dict(copy.deepcopy(_real_december_k1_payload()), **over)


def calc_declaration(k1, law, *, version=None, width=512):
    """A v5 calculator layer declaration as an archive records it (v5_calc_model.declaration of build's calc entry)."""
    from pokezero import v5_calc as v5, v5_calc_model as cm
    calc = dict(version=version or v5.VERSION, rung=dict(cm.RUNG_DEFAULT), normalisation_sha256=v5.normalisation_sha256(),
                tables_sha256='f' * 64, k1=cm.k1_declaration(k1, set_posterior_law=law, set_source=DEC_SET_SOURCE),
                source=dict(showdown=ENGINE_MECHANICS_REVISION))
    return cm.declaration(calc, width=width)


def meta(law=None, calc=None, **extra):
    """Archive metadata: December set_source & mechanics_revision, law key pair only when declared, calculator's when on."""
    from pokezero.posterior_law_flag import run_declaration, write_declaration
    out = dict(weights_archive_sha256=ARCHIVE, checkpoint_sha256=CHECKPOINT, **extra)
    _set_source.write_declaration(out, DEC_SET_SOURCE)
    _mechanics_revision.write_declaration(out, ENGINE_MECHANICS_REVISION)
    write_declaration(out, *run_declaration(law, set_source=DEC_SET_SOURCE))
    if calc is not None:
        out['v5_calc'] = calc
    return out


SOURCE_HASH = _DEC_LINEAGE.source_hash


def catalog(law=None, self_moves=False, source_hash=SOURCE_HASH):
    return NS(masks=NS(set_posterior_law=law, self_moves=self_moves), source=NS(source_hash=source_hash))


def evaluator(m):
    return evaluators.V2ArchiveEvaluator(params={}, config=NS(category_vocab_size=_DEC_LINEAGE.category_vocab_size), meta=m)


class EvaluatorTests(unittest.TestCase):
    def test_identity_view_and_forward_seam(self):
        e = evaluator(meta())
        self.assertEqual(e.identity, ('v2-archive', ARCHIVE, 'bfloat16'))
        self.assertEqual(evaluators.identity(e), ('v2-archive', ARCHIVE, 'bfloat16'))
        self.assertEqual(evaluators.program_suffix(e), (('evaluator', 'v2-archive', ARCHIVE, 'bfloat16'),))
        self.assertIsNone(evaluators.digest_view(e))   # the V2 inputs are hashed unchanged
        other = evaluators.V2ArchiveEvaluator(params={}, config=NS(), meta=dict(meta(), weights_archive_sha256='b' * 64))
        self.assertNotEqual(evaluators.program_suffix(e), evaluators.program_suffix(other))   # two archives never share a program
        self.assertNotEqual(evaluators.identity(e)[0], 'champion')
        seen = []
        from gpu_engine import v5_model
        with patch.object(v5_model, 'forward', lambda params, inputs, config, **kw: seen.append(kw) or 'out'):
            self.assertEqual(e({'p': 1}, {'x': 2}), 'out')
        self.assertEqual(seen, [dict(compute_dtype='bfloat16')])   # never calc_features: the archive computes its own at every call
        with self.assertRaisesRegex(ValueError, 'precision'):evaluators.V2ArchiveEvaluator({}, NS(), meta(), 'float16')
        with self.assertRaisesRegex(ValueError, 'weights_archive_sha256'):evaluators.V2ArchiveEvaluator({}, NS(), dict(meta(), weights_archive_sha256='x'))
        with self.assertRaisesRegex(ValueError, 'self_moves'):evaluators.V2ArchiveEvaluator({}, NS(), dict(meta(), self_moves='yes'))

    def test_declarations_for_the_run_header(self):
        k1 = k1_payload();calc = calc_declaration(k1, 3)
        got = evaluator(meta(3, calc, self_moves=True)).declarations()
        from pokezero.posterior_law_flag import run_declaration
        self.assertEqual(got, dict(self_moves=True, set_posterior_law=3,
                                   set_posterior_law_sha256=run_declaration(3, set_source=DEC_SET_SOURCE)[1], v5_calc=calc,
                                   damage_calc=None))
        self.assertEqual(evaluator(meta()).declarations(), dict(self_moves=False, set_posterior_law=None, set_posterior_law_sha256=None,
                                                                 v5_calc=None, damage_calc=None))


class DeclarationTests(unittest.TestCase):
    def test_law_off_archive_on_a_law_off_server(self):
        self.assertTrue(evaluators.check_v2_declarations(evaluator(meta()), catalog()))

    def test_law_must_match_the_served_law_and_the_catalog(self):
        e = evaluator(meta(3))
        self.assertTrue(evaluators.check_v2_declarations(e, catalog(3), set_posterior_law=3))
        with self.assertRaisesRegex(ValueError, 'set_posterior_law declaration'):evaluators.check_v2_declarations(e, catalog(3))   # served off
        with self.assertRaisesRegex(ValueError, 'set_posterior_law declaration'):evaluators.check_v2_declarations(e, catalog(2), set_posterior_law=2)
        with self.assertRaisesRegex(ValueError, 'catalog encodes set_posterior_law None'):
            evaluators.check_v2_declarations(e, catalog(None), set_posterior_law=3)   # the constructor does not encode the law
        with self.assertRaisesRegex(ValueError, 'set_posterior_law declaration'):
            evaluators.check_v2_declarations(evaluator(meta()), catalog(3), set_posterior_law=3)   # a law-off archive on a law-3 server
        wrong = dict(meta(3), set_posterior_law_sha256='0' * 64)   # the version right, its hash not the served one
        with self.assertRaisesRegex(ValueError, 'set_posterior_law declaration'):
            evaluators.check_v2_declarations(evaluator(wrong), catalog(3), set_posterior_law=3)
        with self.assertRaisesRegex(ValueError, 'must be absent or one of'):
            evaluators.check_v2_declarations(evaluator(meta()), catalog(), set_posterior_law=4)
        with self.assertRaisesRegex(ValueError, 'against the search encoder catalog'):   # a catalog over another belief source
            evaluators.check_v2_declarations(e, catalog(3, source_hash='0123456789abcdef'), set_posterior_law=3)
        from pokezero.live_protocol_actor import ActorContract
        self.assertEqual(SOURCE_HASH, ActorContract.for_set_source(DEC_SET_SOURCE, mechanics_revision=ENGINE_MECHANICS_REVISION).belief_set_source_hash)
        from pokezero.posterior_law_flag import run_declaration
        self.assertEqual(evaluators.catalog_law_declaration(catalog(3)), run_declaration(3, set_source=DEC_SET_SOURCE))   # the served source: the run's hash
        self.assertEqual(evaluators.catalog_law_declaration(catalog()), (None, None))

    def test_calculator_must_match_the_served_k1_payload_under_the_law(self):
        from pokezero import v5_calc_model as cm
        k1 = k1_payload();on = evaluator(meta(3, calc_declaration(k1, 3)))
        self.assertTrue(evaluators.check_v2_declarations(on, catalog(3), set_posterior_law=3, k1=k1))
        with self.assertRaisesRegex(ValueError, '--v5-calc-k1 and --v5-calc-k1-sha256 required'):
            evaluators.check_v2_declarations(on, catalog(3), set_posterior_law=3)
        # Tampered served K1 payloads are refused at lineage content verification before comparison.
        for bad_k1 in (
            k1_payload(sha256='1' * 64),
            k1_payload(declared=dict(Ca=6, Cd=6, Cs=4, pool=12)),
            k1_payload(source_hash='0' * 16),
            k1_payload(prior_sha256='0' * 64),
        ):
            with self.assertRaisesRegex(_set_source.SetSourceError, 'does not hash to the lineage'):
                evaluators.check_v2_declarations(on, catalog(3), set_posterior_law=3, k1=bad_k1)
        # Archive K1 declaration mismatches against the verified served K1 payload name each differing field.
        def archive_with_k1(**over):
            declared = copy.deepcopy(calc_declaration(k1, 3))
            declared['calc']['k1'].update(over)
            return evaluator(meta(3, declared))
        with self.assertRaisesRegex(ValueError, r"differs .* in \['sha256'\]"):
            evaluators.check_v2_declarations(archive_with_k1(sha256='1' * 64), catalog(3), set_posterior_law=3, k1=k1)
        with self.assertRaisesRegex(ValueError, r"in \['declared'\]"):
            evaluators.check_v2_declarations(archive_with_k1(declared=dict(Ca=6, Cd=6, Cs=4, pool=12)), catalog(3), set_posterior_law=3, k1=k1)
        with self.assertRaisesRegex(ValueError, r"in \['source_hash'\]"):
            evaluators.check_v2_declarations(archive_with_k1(source_hash='0' * 16), catalog(3), set_posterior_law=3, k1=k1)
        with self.assertRaisesRegex(ValueError, r"in \['prior_sha256'\]"):
            evaluators.check_v2_declarations(archive_with_k1(prior_sha256='0' * 64), catalog(3), set_posterior_law=3, k1=k1)
        with self.assertRaisesRegex(ValueError, 'different prior'):
            cm.k1_declaration(k1_payload(prior_sha256='0' * 64), set_posterior_law=3)
        # the calculator's own law entry: a calc archive whose K1 entry was built law-off, served under law 3 (and the reverse)
        off_calc = evaluator(meta(3, calc_declaration(k1, None)))
        with self.assertRaisesRegex(ValueError, r"in \['held_column', 'law', 'law_sha256'\]"):
            evaluators.check_v2_declarations(off_calc, catalog(3), set_posterior_law=3, k1=k1)
        plain = evaluator(meta(None, calc_declaration(k1, None)))
        self.assertTrue(evaluators.check_v2_declarations(plain, catalog(), k1=k1))   # calc on, law off: K1 entry law None
        with self.assertRaisesRegex(ValueError, 'declares no v5 calculator layer'):
            evaluators.check_v2_declarations(evaluator(meta(3)), catalog(3), set_posterior_law=3, k1=k1)

    def test_calculator_version_and_layer_contract(self):
        k1 = k1_payload()
        old = evaluator(meta(3, calc_declaration(k1, 3, version='pokezero.v5_calc.1')))
        with self.assertRaisesRegex(ValueError, 'calculator declaration: v5 calculator declaration names a different calculator contract'):
            evaluators.check_v2_declarations(old, catalog(3), set_posterior_law=3, k1=k1)
        layer = dict(calc_declaration(k1, 3), version='pokezero.v5_calc_model.0')
        with self.assertRaisesRegex(ValueError, 'layer declaration must be'):
            evaluators.check_v2_declarations(evaluator(meta(3, layer)), catalog(3), set_posterior_law=3, k1=k1)
        with self.assertRaisesRegex(ValueError, 'v1 damage-calc archive'):
            evaluators.check_v2_declarations(evaluator(meta(damage_calc=dict(version='x'))), catalog())

    def test_self_moves_archive_flag_and_catalog_agree(self):
        on, off = evaluator(meta(self_moves=True)), evaluator(meta())
        self.assertTrue(evaluators.check_v2_self_moves(on, catalog(self_moves=True), True))
        self.assertTrue(evaluators.check_v2_self_moves(off, catalog(), False))
        with self.assertRaisesRegex(ValueError, 'declares self_moves=True; the server serves self_moves=False'):
            evaluators.check_v2_self_moves(on, catalog(self_moves=True), False)
        with self.assertRaisesRegex(ValueError, 'catalog encodes self_moves=False'):evaluators.check_v2_self_moves(on, catalog(), True)
        with self.assertRaisesRegex(ValueError, 'declares self_moves=False'):evaluators.check_v2_self_moves(off, catalog(self_moves=True), True)

    def test_read_k1_holds_the_file_bytes_to_the_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'tables.json';blob = json.dumps(k1_payload()).encode();path.write_bytes(blob)
            sha = hashlib.sha256(blob).hexdigest()
            self.assertEqual(evaluators.read_k1(path, sha), k1_payload())
            self.assertNotEqual(sha, k1_payload()['sha256'])   # the binding is the file's bytes, not the payload's own sha256 field
            with self.assertRaisesRegex(ValueError, 'differ from --v5-calc-k1-sha256'):evaluators.read_k1(path, '0' * 64)
            with self.assertRaisesRegex(ValueError, '64-hex'):evaluators.read_k1(path, 'x')
            path.write_bytes(b'[1]')
            with self.assertRaisesRegex(ValueError, 'payload object'):evaluators.read_k1(path, hashlib.sha256(b'[1]').hexdigest())

    def test_k1_declaration_is_builds_entry(self):
        from pokezero import v5_calc as v5, v5_calc_model as cm
        from pokezero.posterior_law_flag import run_declaration
        k1 = k1_payload()
        self.assertEqual(cm.k1_declaration(k1, set_source=DEC_SET_SOURCE), dict(sha256=k1['sha256'], prior_sha256=k1['prior_sha256'], source_hash=k1['source_hash'],
                                                     declared=k1['declared'], law=None))
        self.assertEqual(cm.k1_declaration(k1, set_posterior_law=3, set_source=DEC_SET_SOURCE), dict(sha256=k1['sha256'], prior_sha256=k1['prior_sha256'],
            source_hash=k1['source_hash'], declared=k1['declared'], law=3,
            law_sha256=run_declaration(3, set_source=DEC_SET_SOURCE)[1], held_column=v5.HELD_ITEM_COLUMN))
        with self.assertRaisesRegex(ValueError, 'must be absent or one of'):cm.k1_declaration(k1, set_posterior_law=1, set_source=DEC_SET_SOURCE)


class ArgumentTests(unittest.TestCase):
    def parse(self, argv):
        import argparse
        p = argparse.ArgumentParser();evaluators.add_arguments(p);evaluators.add_v2_arguments(p)
        args = p.parse_args(argv);evaluators.check_arguments(p, args);evaluators.check_v2_arguments(p, args)
        return args

    def test_v2_flags_go_together_and_exclude_the_champion(self):
        from contextlib import redirect_stderr
        import io
        v2 = ['--v2-archive', 'a.npz', '--v2-archive-sha256', 'a' * 64, '--v2-checkpoint-sha256', 'c' * 64, '--v2-label-vocabulary-sha256', 'd' * 64]
        k1 = ['--v5-calc-k1', 't.json', '--v5-calc-k1-sha256', 'e' * 64]
        args = self.parse(v2 + ['--set-posterior-law', '3'] + k1)
        self.assertEqual((args.v2_precision, args.set_posterior_law, args.v5_calc_k1_sha256), ('bf16', 3, 'e' * 64))
        self.assertIsNone(self.parse(v2).set_posterior_law)
        champion = ['--champion-archive', 'c.npz', '--champion-archive-sha256', 'c' * 64, '--champion-checkpoint-sha256', 'd' * 64]
        for bad in (v2[:2], v2 + champion, v2 + k1[:2], v2 + ['--set-posterior-law', '1'], ['--set-posterior-law', '3'], k1,
                    v2[:6] + ['--v2-label-vocabulary-sha256', 'x'], v2 + k1[:2] + ['--v5-calc-k1-sha256', 'y'], ['--v2-precision', 'f32']):
            with self.subTest(bad=bad), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):self.parse(bad)

    def test_load_checks_declarations_before_the_binding(self):
        calls = []
        args = NS(v2_archive='a.npz', v2_archive_sha256='a' * 64, v2_checkpoint_sha256='c' * 64, v2_label_vocabulary_sha256='d' * 64,
                  v2_precision='bf16', set_posterior_law=3, v5_calc_k1=None, v5_calc_k1_sha256=None)
        cat = NS(vocabulary='vocab', masks=NS(set_posterior_law=None, self_moves=False), source=NS(source_hash=SOURCE_HASH))
        from pokezero import v5_phasec
        with patch.object(v5_phasec, 'category_binding', lambda v: 'b' * 64), \
                patch.object(evaluators, 'load_v2', lambda *a, **k: calls.append(('load', k)) or evaluator(meta(3))), \
                patch.object(evaluators, 'check_v2_binding', lambda e, c: calls.append('binding')):
            with self.assertRaisesRegex(ValueError, 'catalog encodes set_posterior_law None'):evaluators.load_v2_from_arguments(args, cat)
        self.assertEqual([c[0] if isinstance(c, tuple) else c for c in calls], ['load'])   # refused before the binding check
        self.assertEqual(calls[0][1]['expected_category_vocabulary_sha256'], 'b' * 64)
        self.assertIsNone(evaluators.load_v2_from_arguments(NS(), cat))


if __name__ == '__main__':
    unittest.main()
