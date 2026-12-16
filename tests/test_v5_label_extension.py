"""Label identity for extra opponent-move classes (pokezero.v5_label_extension): a record that existing consumers refuse.

Oracles are independent of the code under test: file and object digests computed from main's unchanged code before
this module existed and pinned here, class lists and the identity formula written out here, and the index of each
plain class read back through the existing semantic encoder (``OpponentAction.index``) on the plain vocabulary.

``ConsumerRefusalTests`` hands the record to each existing entry point in the slot where that entry point takes a
label vocabulary or model configuration and asserts it fails before doing work; each has a plain control that gets
past the same point. ``SourceScanTests`` shows that no existing source reads any attribute name the record exposes.
"""
import ast
import dataclasses
import hashlib
import importlib.util
import json
import pickle
import re
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import patch

import numpy as np

from pokezero import v5_contract as c
from pokezero import v5_label_extension as ext
from pokezero.v5_model import V5ModelConfig
from _showdown_root import showdown_root

HAS_TORCH = importlib.util.find_spec('torch') is not None
HAS_JAX = importlib.util.find_spec('jax') is not None
ROOT = showdown_root()
HAS_SHOWDOWN = (ROOT / 'dist' / 'sim' / 'index.js').exists()
REPO = Path(__file__).resolve().parent.parent

# sha256 of the three frozen v5 sources on main before this module existed.
MAIN_SOURCE_SHA256 = {'src/pokezero/v5_model.py': 'eee095f5894a11bcf47ea0fb6ef7b8e1ed3e775158f0e81359d1a279222dc16b',
                      'src/pokezero/v5_contract.py': '92713c2b3d0b2860973ef5e522a3e5da47419c3ed37cf0d5f242f580fb10765f',
                      'gpu_engine/v5_model.py': '4db0c2f0d4146e90cc9f3d9e163c3bc6e073fbafe3c90d17d03d9bd318ce42e5'}
# The actor loader's recorded and accepted source digests on main.
MAIN_ACTOR_DIGESTS = dict(
    TORCH_SOURCE_SHA256='eee095f5894a11bcf47ea0fb6ef7b8e1ed3e775158f0e81359d1a279222dc16b',
    CONTRACT_SOURCE_SHA256='92713c2b3d0b2860973ef5e522a3e5da47419c3ed37cf0d5f242f580fb10765f',
    ACCEPTED_ARCHIVE_TORCH_SOURCE_SHA256=['eee095f5894a11bcf47ea0fb6ef7b8e1ed3e775158f0e81359d1a279222dc16b',
                                          'f593bc5f41fa72d12d78fa57c8ff94b9cadff824f3a3a52cc026743fbd6e3d9b'],
    ACCEPTED_ARCHIVE_CONTRACT_SOURCE_SHA256=['92713c2b3d0b2860973ef5e522a3e5da47419c3ed37cf0d5f242f580fb10765f',
                                             'b6a823195350ff3fed68699ea70bd925c4e9df1ff4f65e222928098d75080170'])
# Digests of the plain synthetic vocabulary below, computed from main's code.
MAIN_PLAIN = {
    'sha256': '8d4238e42402d05aa7c69d8feb1ec99bded996ba44914aaca63c50f98f5322a3',
    'repr': '925cf37b3aae262950e0995ceb002c88cc5a1c2210441327a97c46b4cd62c9e3',
    'pickle': '3438d1a1f62c7854255257858cb781676817763301afb8f7f79d83ea6b515198',
    'posterior_asdict': 'fbd213cb47c6ad21bb93b7653e40dce898af54e0d1a3372f5c60c16020e6b3f1',
    'posterior_pickle': '7074f36294c5ddbdea844603d37abb9065d15df432bb7c58687ab0a565fef2e9',
    'metadata': {'A': '278d4523a2147fd0d8b05ef833c8235919b5b503e3b678201822a51d623e5407',
                 'B': '7c66e3e7860778f5d2fdcca356152977da6f05cfd60408d3a43e743d58c2d10b',
                 'D': 'b4bb44afccd3af1803fa1fa0328036f9ae200fcccc405538635db017a5751ab4'},
    'config_asdict': {'A': 'd2e19fb058cedb20a9920b07fe6ea21a98dc83474605be67e8538a70b6ee2a9b',
                      'B': 'b43c24a39f3b0ededbd81b8f4c676256ac0f66fa94922dadc37ee85f73cb2e12',
                      'D': '2301e8b28cdc61c7dbf962f9c33bc53dbafc429ce5551b892c6b94edcf797c64'},
    'config_pickle': {'A': '96c0bb7bc7f90a96f043c2db9efb529f8c87f935728bdc5a54b34de756d60fec',
                      'B': '79e2b550bc349fb5ea61099d727c992d4f47a2c2cd64caca0bef9f69c94b5e09',
                      'D': 'fb93f366a49382aeb01254269a6e15f7f9619af4c9dfad0a17caf69943c44ff3'},
    'shapes': {'A': 'ee8de7a61523b00c81423bca1da591c3f330230b18e435d1c7c766f9765ea4f1',
               'B': 'e2c44227c94092ef8378f5064ca4d10c950ab75857cefced60fc126def89b128',
               'D': 'e2c44227c94092ef8378f5064ca4d10c950ab75857cefced60fc126def89b128'},
    'shapes_auxiliary': {'A': 'ee8de7a61523b00c81423bca1da591c3f330230b18e435d1c7c766f9765ea4f1',
                         'B': 'a179a539564cbfcf74559c2cf9e58d164f65b0dafe5c03ede600e0cb210bf6a0',
                         'D': 'a179a539564cbfcf74559c2cf9e58d164f65b0dafe5c03ede600e0cb210bf6a0'},
    'torch_small_B_state_shapes': '1c0b085e64f527524cdf1b209de70b120cf8abfa1347d7a24473fa82320e487c',
}
# The real set-source label vocabulary (s0_transfer_harness.scratch_label_vocabulary at the pinned set source), on main.
MAIN_REAL = {'sha256': 'c74255810884a05bb93809245320e3c010bf2310a924da2b033bc05605d846cd',
             'classes': 'cd111c4337a66edd9b6c599f0c1523a886468c8d314fc8cc8e8e22fbd4039e59',
             'class_count': 334, 'move_count': 114, 'species_count': 220,
             'switch_indices': 'ccc4daa060975fb53721950d59245e0850ee450e91713b4523c372e746df1608',
             'metadata_B': 'a82beff123eaf413bf3cd22901ce9aac58d50be013e2096439e5b7602472ba5e'}
SMALL = dict(width=8, layers=1, attention_heads=2, expert_width=8, value_hidden=(8, 8))
NOT_ACCEPTED = "'AppendedMoveLabels' object has no attribute"


def js(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), default=str).encode()).hexdigest()


def plain():
    return c.LabelVocabulary('a' * 64, ('surf', 'rest'), (('blissey', 3), ('swalot', 2)))


def appended(extra=('psybeam', 'aircutter'), vocabulary=None):
    return ext.append_move_labels(plain() if vocabulary is None else vocabulary, extra)


def config(vocabulary=None, arm='B', **kw):
    return V5ModelConfig(category_vocab_size=1000, category_vocabulary_sha256='b' * 64,
                         label_vocabulary=plain() if vocabulary is None else vocabulary, arm=arm, **kw)


def real_vocabulary():
    from pokezero.randbat import load_gen3_randbat_source_cached
    from pokezero.s0_transfer_harness import scratch_label_vocabulary
    return scratch_label_vocabulary(load_gen3_randbat_source_cached(ROOT), 'f5a5265143d423af')


def columns(label_sha256, b=2):
    """Valid public v5 actor columns for the small plain configuration's namespaces."""
    from pokezero.v5_model import TOKEN_ROLES
    rng = np.random.default_rng(7)
    return dict(schema=c.TRAINING_CONTRACT_SCHEMA, observation_schema=c.OBSERVATION_SCHEMA_VERSION_V5,
                category_vocabulary_sha256='b' * 64, label_vocabulary_sha256=label_sha256, view='PUBLIC',
                categorical_ids=rng.integers(0, 1000, (b, 1, 29, 41)).astype(np.int64),
                numeric_features=rng.normal(0, .2, (b, 1, 29, 132)).astype(np.float32),
                token_type_ids=np.broadcast_to(np.asarray(TOKEN_ROLES, np.int64), (b, 1, 29)).copy(),
                attention_mask=np.ones((b, 1, 29), bool), history_mask=np.ones((b, 1), bool),
                legal_action_mask=np.ones((b, 9), bool))


def column_variants():
    """Columns naming the plain vocabulary, and columns naming the record's own identity."""
    return (columns(plain().sha256), columns(appended().appended_identity_sha256))


def listing(directory):
    return sorted(p.name for p in Path(directory).iterdir())


from _torch_state import torch_state_module_setup

# Restores Torch's thread count, deterministic mode, mkldnn flag and default dtype after this module, and refuses a
# changed inter-op thread count or float32 matmul precision (see _torch_state).
setUpModule = torch_state_module_setup()


class FrozenSourceTests(unittest.TestCase):
    def test_frozen_sources_equal_main(self):
        for path, digest in MAIN_SOURCE_SHA256.items():
            self.assertEqual(hashlib.sha256((REPO / path).read_bytes()).hexdigest(), digest, path)
        import pokezero.v5_model as torch_source
        self.assertEqual(Path(torch_source.__file__).resolve(), (REPO / 'src/pokezero/v5_model.py').resolve())
        self.assertEqual(Path(c.__file__).resolve(), (REPO / 'src/pokezero/v5_contract.py').resolve())

    def test_actor_digests_unchanged(self):
        from gpu_engine import v5_model as actor
        self.assertEqual(Path(actor.__file__).resolve(), (REPO / 'gpu_engine/v5_model.py').resolve())
        self.assertEqual(dict(TORCH_SOURCE_SHA256=actor.TORCH_SOURCE_SHA256, CONTRACT_SOURCE_SHA256=actor.CONTRACT_SOURCE_SHA256,
                              ACCEPTED_ARCHIVE_TORCH_SOURCE_SHA256=sorted(actor.ACCEPTED_ARCHIVE_TORCH_SOURCE_SHA256),
                              ACCEPTED_ARCHIVE_CONTRACT_SOURCE_SHA256=sorted(actor.ACCEPTED_ARCHIVE_CONTRACT_SOURCE_SHA256)),
                         MAIN_ACTOR_DIGESTS)
        actor._sources()   # the installed sources are the recorded ones


class PlainPathTests(unittest.TestCase):
    def test_plain_identity_and_serializers_equal_main(self):
        v = plain()
        self.assertEqual([f.name for f in dataclasses.fields(v)], ['source_binding_sha256', 'moves', 'species_variants'])
        self.assertEqual(v.sha256, MAIN_PLAIN['sha256'])
        self.assertEqual(v.sha256, js(dict(source_binding_sha256='a' * 64, moves=['surf', 'rest'],
                                           species_variants=[['blissey', 3], ['swalot', 2]])))
        self.assertEqual(hashlib.sha256(repr(v).encode()).hexdigest(), MAIN_PLAIN['repr'])
        self.assertEqual(hashlib.sha256(pickle.dumps(v, protocol=4)).hexdigest(), MAIN_PLAIN['pickle'])
        post = c.PublicPosterior(vocabulary=v, species='blissey', effective_mask=1, prior_weights=(1.0,) * 3)
        self.assertEqual(js(dataclasses.asdict(post)), MAIN_PLAIN['posterior_asdict'])
        self.assertEqual(hashlib.sha256(pickle.dumps(post, protocol=4)).hexdigest(), MAIN_PLAIN['posterior_pickle'])
        self.assertEqual(v.opponent_classes, ('MOVE:surf', 'MOVE:rest', 'SWITCH:blissey', 'SWITCH:swalot'))

    def test_plain_model_metadata_and_shapes_equal_main(self):
        from gpu_engine import v5_model as actor
        for arm in ('A', 'B', 'D'):
            cfg = config(plain(), arm)
            self.assertEqual(js(cfg.metadata()), MAIN_PLAIN['metadata'][arm], arm)
            self.assertEqual(js(dataclasses.asdict(cfg)), MAIN_PLAIN['config_asdict'][arm], arm)
            self.assertEqual(hashlib.sha256(pickle.dumps(cfg, protocol=4)).hexdigest(), MAIN_PLAIN['config_pickle'][arm], arm)
            self.assertEqual(js({k: list(s) for k, s in actor.shapes(cfg).items()}), MAIN_PLAIN['shapes'][arm], arm)
            self.assertEqual(js({k: list(s) for k, s in actor.shapes(cfg, include_auxiliary=True).items()}),
                             MAIN_PLAIN['shapes_auxiliary'][arm], arm)

    def test_building_a_record_leaves_the_plain_objects_alone(self):
        v, cfg = plain(), config(plain())
        before = (v.sha256, v.opponent_classes, cfg.metadata())
        labels = appended(vocabulary=v)
        ext.appended_head_shapes(labels, cfg)
        self.assertEqual((v.sha256, v.opponent_classes, cfg.metadata()), before)
        self.assertEqual(v, plain())

    @unittest.skipUnless(HAS_SHOWDOWN, f'needs a built Showdown checkout under {ROOT}')
    def test_real_source_vocabulary_equals_main(self):
        v = real_vocabulary()
        self.assertIs(type(v), c.LabelVocabulary)
        self.assertEqual(v.sha256, MAIN_REAL['sha256'])
        self.assertEqual(js(v.opponent_classes), MAIN_REAL['classes'])
        self.assertEqual((len(v.opponent_classes), len(v.moves), len(v.species)),
                         (MAIN_REAL['class_count'], MAIN_REAL['move_count'], MAIN_REAL['species_count']))
        self.assertEqual(js({k: i for i, k in enumerate(v.opponent_classes) if k.startswith('SWITCH:')}),
                         MAIN_REAL['switch_indices'])
        self.assertEqual(js(config(v).metadata()), MAIN_REAL['metadata_B'])


class LabelIdentityTests(unittest.TestCase):
    def test_record_fields(self):
        labels = appended()
        self.assertEqual(labels.appended_base_vocabulary_sha256, MAIN_PLAIN['sha256'])
        self.assertEqual(labels.appended_base_classes, ('MOVE:surf', 'MOVE:rest', 'SWITCH:blissey', 'SWITCH:swalot'))
        self.assertEqual(labels.appended_move_ids, ('psybeam', 'aircutter'))

    def test_extra_moves_follow_every_switch_class(self):
        self.assertEqual(appended().appended_class_order,
                         ('MOVE:surf', 'MOVE:rest', 'SWITCH:blissey', 'SWITCH:swalot', 'MOVE:psybeam', 'MOVE:aircutter'))

    def test_every_plain_index_is_preserved(self):
        base, labels = plain(), appended()
        for name in base.opponent_classes:
            kind, identity = name.split(':')
            self.assertEqual(ext.appended_label_index(labels, name), c.OpponentAction(kind, identity).index(base), name)
        self.assertEqual(ext.appended_label_index(labels, 'MOVE:psybeam'), 4)
        self.assertEqual(ext.appended_label_index(labels, 'MOVE:aircutter'), 5)
        for bad in ('MOVE:thunder', 'SWITCH:psybeam', 'psybeam'):
            with self.subTest(label=bad), self.assertRaises(ValueError):
                ext.appended_label_index(labels, bad)
        with self.assertRaises(ValueError):
            ext.appended_label_index(base, 'MOVE:surf')

    @unittest.skipUnless(HAS_SHOWDOWN, f'needs a built Showdown checkout under {ROOT}')
    def test_real_source_indices_are_preserved(self):
        base = real_vocabulary()
        labels = ext.append_move_labels(base, ('psybeam', 'aircutter'))
        n = MAIN_REAL['class_count']
        order = labels.appended_class_order
        self.assertEqual(labels.appended_base_vocabulary_sha256, MAIN_REAL['sha256'])
        self.assertEqual(js(order[:n]), MAIN_REAL['classes'])
        self.assertEqual(js({k: i for i, k in enumerate(order) if k.startswith('SWITCH:')}), MAIN_REAL['switch_indices'])
        self.assertEqual(order[n:], ('MOVE:psybeam', 'MOVE:aircutter'))
        self.assertEqual(max(i for i, k in enumerate(order) if k.startswith('SWITCH:')), 333)
        self.assertEqual(ext.appended_label_index(labels, 'MOVE:psybeam'), 334)
        self.assertEqual(ext.appended_label_index(labels, 'MOVE:aircutter'), 335)
        for name in base.opponent_classes:   # read back through the existing encoder on the plain vocabulary
            kind, identity = name.split(':')
            self.assertEqual(ext.appended_label_index(labels, name), c.OpponentAction(kind, identity).index(base))
        self.assertEqual(ext.appended_head_shapes(labels, config(base)),
                         {'opponent_semantic_head.weight': (336, 512), 'opponent_semantic_head.bias': (336,)})

    def test_identity_includes_the_extra_moves_in_order(self):
        labels = appended()
        expected = js(dict(schema='pokezero.v5.appended_move_labels.v1', base_vocabulary_sha256=MAIN_PLAIN['sha256'],
                           base_classes=['MOVE:surf', 'MOVE:rest', 'SWITCH:blissey', 'SWITCH:swalot'],
                           appended_moves=['psybeam', 'aircutter']))
        self.assertEqual(labels.appended_identity_sha256, expected)
        self.assertNotEqual(labels.appended_identity_sha256, MAIN_PLAIN['sha256'])
        self.assertNotEqual(labels.appended_identity_sha256, appended(('aircutter', 'psybeam')).appended_identity_sha256)
        self.assertNotEqual(labels.appended_identity_sha256, appended(('psybeam',)).appended_identity_sha256)
        other = c.LabelVocabulary('a' * 64, ('surf', 'rest'), (('blissey', 3), ('swalot', 1)))
        self.assertNotEqual(labels.appended_identity_sha256, appended(vocabulary=other).appended_identity_sha256)
        self.assertEqual(labels, appended())
        self.assertEqual(hash(labels), hash(appended()))

    def test_invalid_extra_moves_refuse(self):
        for extra in ((), [], ('surf',), ('psybeam', 'psybeam'), ('Psybeam',), ('psy beam',), ('psy-beam',), ('',),
                      (3,), 'psybeam'):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                appended(extra)
        for vocabulary in (appended(), config(), None, dataclasses.asdict(plain())):
            with self.subTest(vocabulary=type(vocabulary)), self.assertRaises(ValueError):
                ext.append_move_labels(vocabulary, ('thunder',))

    def test_direct_construction_checks_the_plain_identity(self):
        base = plain()
        good = dict(appended_base_vocabulary_sha256=base.sha256, appended_base_source_binding_sha256='a' * 64,
                    appended_base_moves=('surf', 'rest'), appended_base_species_variants=(('blissey', 3), ('swalot', 2)),
                    appended_move_ids=('psybeam',))
        record = ext.AppendedMoveLabels(**good)
        self.assertEqual(record, appended(('psybeam',)))
        self.assertEqual(record.appended_class_order,
                         ('MOVE:surf', 'MOVE:rest', 'SWITCH:blissey', 'SWITCH:swalot', 'MOVE:psybeam'))
        for bad in (dict(appended_base_vocabulary_sha256='x'), dict(appended_base_vocabulary_sha256='c' * 64),
                    dict(appended_base_moves=('rest',)),                          # a dropped class
                    dict(appended_base_moves=('rest', 'surf')),                   # a count-preserving reorder
                    dict(appended_base_species_variants=(('swalot', 2), ('blissey', 3))),
                    dict(appended_base_species_variants=(('blissey', 3),)),
                    dict(appended_base_species_variants=(('blissey', 3), ('swalot', 1))),
                    dict(appended_base_source_binding_sha256='d' * 64),
                    dict(appended_base_moves='surf'), dict(appended_move_ids=()),
                    dict(appended_move_ids=('surf',)), dict(appended_move_ids='psybeam')):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ext.AppendedMoveLabels(**dict(good, **bad))

    def test_a_copy_cannot_disagree_with_its_plain_vocabulary(self):
        labels = appended()
        moves, rows = labels.appended_base_moves, labels.appended_base_species_variants
        for change in (dict(appended_base_moves=moves[1:]),                       # first switch would move 2 -> 1
                       dict(appended_base_moves=(moves[1], moves[0]) + moves[2:]),  # first two moves swapped
                       dict(appended_base_species_variants=rows[1:]),
                       dict(appended_base_species_variants=(rows[1], rows[0]))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                dataclasses.replace(labels, **change)
        with self.assertRaises(TypeError):   # the classes are derived, not a field
            dataclasses.replace(labels, appended_base_classes=labels.appended_base_classes[1:])

    def test_only_an_exact_plain_vocabulary_is_accepted(self):
        class Subclass(c.LabelVocabulary):
            pass
        sub = Subclass('a' * 64, ('surf', 'rest'), (('blissey', 3), ('swalot', 2)))
        self.assertEqual(sub.sha256, plain().sha256)   # otherwise valid plain fields
        with self.assertRaises(ValueError):
            ext.append_move_labels(sub, ('psybeam',))

    def test_head_shapes_for_a_plain_configuration(self):
        from gpu_engine import v5_model as actor
        labels = appended()
        for arm in ('A', 'B', 'D'):
            cfg = config(arm=arm, **SMALL)
            shapes = ext.appended_head_shapes(labels, cfg)
            plain_shapes = actor.shapes(cfg, include_auxiliary=True)
            if arm == 'A':
                self.assertEqual(shapes, {})
                self.assertNotIn('opponent_semantic_head.weight', plain_shapes)
            else:
                self.assertEqual(plain_shapes['opponent_semantic_head.weight'], (4, 8))
                self.assertEqual(shapes, {'opponent_semantic_head.weight': (6, 8), 'opponent_semantic_head.bias': (6,)})
        other = c.LabelVocabulary('a' * 64, ('surf',), (('blissey', 3),))
        for bad in ((labels, config(other)), (labels, labels), (plain(), config()), (labels, config().metadata())):
            with self.subTest(bad=type(bad[1])), self.assertRaises(ValueError):
                ext.appended_head_shapes(*bad)
        forged = appended()   # bypass construction: a stale class list under the right identity
        object.__setattr__(forged, 'appended_base_moves', forged.appended_base_moves[1:])
        for arm in ('A', 'B'):
            with self.subTest(forged=arm), self.assertRaises(ValueError):
                ext.appended_head_shapes(forged, config(arm=arm, **SMALL))


MODULE_NAME = 'v5_label_extension'
# Mentions of the module name in source text that are NOT imports: (file, the whole physical line holding the one
# mention, character for character, indentation and quotes included; reason). The file must contain the name exactly
# once, on exactly that line. Any other mention, in any file, fails the scan; add an entry here, with a reason, only
# for a line that cannot import the module.
NON_IMPORT_MENTIONS = (
    ('src/pokezero/v6_contract.py',
     "                  'classes follow every plain switch class (v5_label_extension.AppendedMoveLabels)'),",
     'the labels.appended block rule text names the class this module defines; a plain string, never executed'),
)


class SourceScanTests(unittest.TestCase):
    EXPOSED = ['appended_base_classes', 'appended_base_moves', 'appended_base_source_binding_sha256',
               'appended_base_species_variants', 'appended_base_vocabulary_sha256', 'appended_class_order',
               'appended_identity_sha256', 'appended_move_ids']
    # Names the existing consumers read on a label vocabulary or a model configuration.
    CONSUMER_NAMES = ('opponent_classes', 'moves', 'species', 'species_variants', 'source_binding_sha256', 'sha256',
                      'variant_count', 'label_vocabulary', 'label_vocabulary_sha256', 'category_vocabulary_sha256',
                      'category_vocab_size', 'metadata', 'from_metadata', 'treatment', 'arm', 'replicate', 'width',
                      'layers', 'value_bins', 'value_sigma_ratio', 'value_hidden', 'expert_width', 'attention_heads',
                      'norm_epsilon', 'dropout', 'base', 'extra_moves', 'config')

    def exposed(self):
        return sorted(name for name in dir(appended()) if not name.startswith('_'))

    def sources(self):
        mine = (REPO / 'src/pokezero/v5_label_extension.py').resolve()
        for top in ('src', 'gpu_engine', 'scripts'):
            for path in sorted((REPO / top).rglob('*.py')):
                if path.resolve() != mine:
                    yield path

    def test_the_record_exposes_only_its_own_names(self):
        names = self.exposed()
        self.assertEqual(names, self.EXPOSED)
        for name in self.CONSUMER_NAMES:
            self.assertFalse(hasattr(appended(), name), name)
        self.assertNotIsInstance(appended(), c.LabelVocabulary)
        self.assertNotIsInstance(appended(), V5ModelConfig)

    def test_no_existing_source_reads_an_exposed_name(self):
        names = self.exposed()
        pattern = re.compile(r'\b(' + '|'.join(map(re.escape, names)) + r')\b')
        scanned, hits = 0, []
        for path in self.sources():
            scanned += 1
            for number, line in enumerate(path.read_text(encoding='utf-8', errors='replace').splitlines(), 1):
                if pattern.search(line):
                    hits.append(f'{path.relative_to(REPO)}:{number}: {line.strip()}')
        self.assertGreater(scanned, 500)
        self.assertEqual(hits, [])

    def test_no_existing_source_imports_the_module(self):
        """LITERAL coverage of the module's name in source text, by raw text only: no source file contains the name,
        except a file listed in NON_IMPORT_MENTIONS, which must contain it exactly once, on a line equal to the
        committed line character for character. This catches every import that spells the name in source, without
        enumerating the ways Python can import; it does not catch a name computed at run time from other text."""
        allowed = {}
        for file, line, _ in NON_IMPORT_MENTIONS:
            self.assertNotIn(file, allowed)
            allowed[file] = line
        hits, mismatched = [], []
        for path in self.sources():
            text = path.read_text(errors='replace')
            rel = str(path.relative_to(REPO))
            count = text.count(MODULE_NAME)
            if rel not in allowed:
                if count:
                    hits.append((rel, count))
                continue
            lines = [line for line in text.splitlines() if MODULE_NAME in line]
            if count != 1 or lines != [allowed[rel]]:
                mismatched.append((rel, count, lines))
        for file in allowed:   # an entry whose file is gone is stale
            self.assertTrue((REPO / file).is_file(), file)
        self.assertEqual(hits, [])
        self.assertEqual(mismatched, [])

    def test_no_existing_source_imports_the_module_by_any_static_import(self):
        """A second, independent check: no import statement, at any depth, names the module (the substring scan above
        is the primary, fail-closed one)."""
        def imports_it(path):
            for node in ast.walk(ast.parse(path.read_text(errors='replace'))):
                if isinstance(node, ast.Import) and any(a.name.split('.')[-1] == MODULE_NAME for a in node.names):
                    return True
                if isinstance(node, ast.ImportFrom) and (
                        (node.module or '').split('.')[-1] == MODULE_NAME or any(a.name == MODULE_NAME for a in node.names)):
                    return True
            return False
        self.assertEqual([str(p.relative_to(REPO)) for p in self.sources() if imports_it(p)], [])

class ConsumerRefusalTests(unittest.TestCase):
    """The record in each existing entry point's vocabulary or configuration slot fails there; the plain control passes."""

    def test_semantic_action_encoder(self):
        labels = appended()
        for name in labels.appended_class_order:
            kind, identity = name.split(':')
            with self.subTest(label=name), self.assertRaises((AttributeError, ValueError)):
                c.OpponentAction(kind, identity).index(labels)
        self.assertEqual(c.OpponentAction('SWITCH', 'swalot').index(plain()), 3)

    def test_public_posterior(self):
        c.PublicPosterior(vocabulary=plain(), species='swalot', effective_mask=1, prior_weights=(1.0, 1.0))
        with self.assertRaisesRegex(ValueError, 'original public posterior fields required'):
            c.PublicPosterior(vocabulary=appended(), species='swalot', effective_mask=1, prior_weights=(1.0, 1.0))

    def test_model_configuration_and_metadata(self):
        with self.assertRaisesRegex(ValueError, 'initial arms are A,B,D'):
            config(appended())
        meta = json.loads(json.dumps(config().metadata()))
        for payload in (dict(meta, label_vocabulary=dataclasses.asdict(appended())),
                        dict(meta, label_vocabulary_sha256=appended().appended_identity_sha256)):
            with self.assertRaises((TypeError, ValueError)):
                V5ModelConfig.from_metadata(payload)

    def test_actor_shapes(self):
        from gpu_engine import v5_model as actor
        actor.shapes(config())
        for slot in (appended(), SimpleNamespace(label_vocabulary=appended())):
            with self.assertRaisesRegex(ValueError, 'explicit v5 model configuration required'):
                actor.shapes(slot)
            with self.assertRaisesRegex(ValueError, 'explicit v5 model configuration required'):
                actor.shapes(slot, include_auxiliary=True)

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_actor_prepare_inputs_and_forward(self):
        from gpu_engine import v5_model as actor
        cfg = config(**SMALL)
        rng = np.random.default_rng(5)
        params = {k: rng.normal(0, .1, s).astype(np.float32) for k, s in actor.shapes(cfg).items()}
        inputs = actor.prepare_inputs(columns(plain().sha256), cfg)   # control
        out = actor.forward(params, inputs, cfg)
        self.assertEqual(tuple(out.policy_logits.shape), (2, 9))
        for cols in column_variants():
            with self.assertRaisesRegex(AttributeError, NOT_ACCEPTED):
                actor.prepare_inputs(cols, appended())
        with self.assertRaisesRegex(ValueError, 'explicit v5 config and float32/bfloat16 precision required'):
            actor.forward(params, inputs, appended())
        with self.assertRaisesRegex(ValueError, 'explicit v5 config and float32/bfloat16 precision required'):
            actor.forward(params, inputs, appended(), compute_dtype='bfloat16')

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_device_label_compiler_bindings_and_collectors(self):
        from gpu_engine import v2_collector, v5_device_rollout as rollout
        metadata = {'vocabulary': {'moves': ['surf', 'rest', 'psybeam'], 'species': ['blissey', 'swalot']}}
        labels = rollout.compile_labels(metadata, plain())   # control
        self.assertEqual(np.asarray(labels[0]).tolist(), [0, 1, -1])
        with self.assertRaisesRegex(ValueError, 'full label namespace required'):
            rollout.compile_labels(metadata, appended())
        binding_args = dict(category_sha256='b' * 64, source_sha256='d' * 64, actor_archives=('e' * 64, 'f' * 64),
                            learner_sides=(True, False), declaration_sha256='0' * 64)
        bindings = rollout.Bindings(label_vocabulary=plain(), **binding_args)
        with self.assertRaisesRegex(ValueError, 'original full label vocabulary required'):
            rollout.Bindings(label_vocabulary=appended(), **binding_args)
        # V5 collector: the plain control gets past the configuration checks to the chunk bounds (chunk_steps=0).
        with self.assertRaisesRegex(ValueError, 'finite chunk/request bounds'):
            rollout.make_collector(None, None, config(), None, bindings, sampling_seed=1, chunk_steps=0)
        with self.assertRaisesRegex(ValueError, 'explicit model/config bindings required'):
            rollout.make_collector(None, None, appended(), None, bindings, sampling_seed=1, chunk_steps=0)
        # V2 refill collector: the plain control gets past the configuration checks to the roster type check.
        roster = SimpleNamespace(bindings=bindings)
        with self.assertRaisesRegex(ValueError, 'declared refill roster required'):
            v2_collector.RefillCollector(None, None, config(), None, roster, lanes=1)
        with self.assertRaisesRegex(ValueError, 'explicit model/config bindings required'):
            v2_collector.RefillCollector(None, None, appended(), None, roster, lanes=1)

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_evaluation_batch_factory_refuses_on_first_use(self):
        """make_batch validates nothing when built (it returns a callable for any object); its first call refuses."""
        import jax
        import jax.numpy as jnp
        from gpu_engine import v2_engine_evaluation_device as device

        class State(NamedTuple):
            done: object
            winner: object

        seats = jnp.array([0, 1])
        legal = jnp.ones((2, 2, 9), bool)
        observation = SimpleNamespace(legal_action_mask=legal[:, 0], error=jnp.zeros(2, int))
        reached = []

        def actor_inputs(_):
            reached.append('inputs')
            return {}

        def run(model_config):
            with ExitStack() as stack:
                stack.enter_context(jax.disable_jit())
                for mod, name, impl in (
                        (device.transition, 'initialize_with_public', lambda raw, engine, *, belief_tables: (raw, 0)),
                        (device.transition, 'action_mask', lambda *_: legal),
                        (device.request_view, 'shown_mask', lambda *_: legal),
                        (device.sampling, 'request_seats', lambda _: jnp.ones((2, 2), bool)),
                        (device.sampling, 'refused_boundaries', lambda _: jnp.zeros(2, bool)),
                        (device, '_observe', lambda *_: observation),
                        (device.encoder, 'actor_inputs', actor_inputs)):
                    stack.enter_context(patch.object(mod, name, impl))
                from tests.test_gpu_engine_v2_collector import admitted_tables
                play = device.make_batch(*admitted_tables(), model_config, None, max_requests=3)
                self.assertTrue(callable(play))
                return play(State(jnp.zeros(2, bool), seats), seats, seats, jnp.ones(2, bool), None, None)

        with self.assertRaises(KeyError):   # control: the plain configuration reaches the actor's input checks
            run(config(**SMALL))
        self.assertEqual(reached, ['inputs'])
        with self.assertRaisesRegex(ValueError, 'explicit v5 config and float32/bfloat16 precision required'):
            run(appended())
        self.assertEqual(reached, ['inputs', 'inputs'])

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_search_step_factory_refuses_on_first_use(self):
        """make_step validates nothing when built (it returns callables for any object); its default forward refuses."""
        import jax
        import jax.numpy as jnp
        from gpu_engine import v2_search_head_to_head as h2h
        from gpu_engine import transition, engine_device_trackers as trackers, engine_device_observation as encoder
        from gpu_engine import benchmark_device_selfplay as sampling
        from gpu_engine.v5_device_rollout import RUNNING

        class State(NamedTuple):
            done: object

        b = 2
        carry = SimpleNamespace(state=State(jnp.zeros(b, bool)), streams=np.arange(1, b + 1), public=None,
                                status=jnp.full(b, RUNNING))
        reached = []

        def actor_inputs(_):
            reached.append('inputs')
            return {'numeric_features': jnp.zeros((b, 1, 29, 132), jnp.float32)}

        from gpu_engine import request_view
        from gpu_engine.mechanics_guard import EngineMechanicsMismatch
        from tests.test_gpu_engine_v2_collector import admitted_tables
        eng_tables, obs_tables = admitted_tables()
        with self.assertRaisesRegex(EngineMechanicsMismatch,
                                    r"^v2_search_head_to_head\.make_step:.*refuses player-view \('request'\) tables"):
            h2h.make_step(eng_tables, obs_tables, config(**SMALL), sampling_seed=1, max_requests=3)
        real_req = request_view.require_execution_view

        def allow_this_step(obs, *, context):
            if obs is obs_tables and context == 'v2_search_head_to_head.make_step':
                return 'execution'
            return real_req(obs, context=context)

        def run(model_config):
            with ExitStack() as stack:
                stack.enter_context(jax.disable_jit())
                for mod, name, impl in (
                        (request_view, 'require_execution_view', allow_this_step),
                        (sampling, 'request_seats', lambda _: jnp.ones((b, 2), bool)),
                        (transition, 'action_mask', lambda *_: jnp.ones((b, 2, 9), bool)),
                        (trackers, 'readout', lambda *_: None),
                        (encoder, 'encode', lambda *_, **__: SimpleNamespace()),
                        (encoder, 'actor_inputs', actor_inputs)):
                    stack.enter_context(patch.object(mod, name, impl))
                decide, apply = h2h.make_step(eng_tables, obs_tables, model_config, sampling_seed=1, max_requests=3)
                self.assertTrue(callable(decide) and callable(apply))
                return decide(carry, (None, None), 0)

        with self.assertRaises(KeyError):   # control: the plain configuration reaches the actor's input checks
            run(config(**SMALL))
        self.assertEqual(reached, ['inputs', 'inputs'])
        with self.assertRaisesRegex(ValueError, 'explicit v5 config and float32/bfloat16 precision required'):
            run(appended())
        self.assertEqual(reached, ['inputs'] * 4)


@unittest.skipUnless(HAS_TORCH, 'requires Torch')
class TorchConsumerRefusalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(1)

    def configurations(self, arm='B'):
        from pokezero import v5_training as training
        from pokezero.v5_loss import V5LossConfig
        return (config(arm=arm, **SMALL), V5LossConfig(arm=arm),
                training.TrainConfig(37, batch_size=1, epochs=1, learning_rate=.001, max_grad_norm=1.))

    def test_plain_build_equals_main(self):
        from pokezero.v5_model import build_v5_model
        model = build_v5_model(config(**SMALL), enable_v5=True)
        self.assertEqual(js({k: list(t.shape) for k, t in model.state_dict().items()}),
                         MAIN_PLAIN['torch_small_B_state_shapes'])
        with self.assertRaisesRegex(ValueError, 'explicit v5 model configuration/enablement required'):
            build_v5_model(appended(), enable_v5=True)

    def test_trainer_creation(self):
        from pokezero import v2_trainer, v5_training as training
        model, loss, train = self.configurations()
        self.assertIs(type(training.create(model, loss, train, enable_v5=True)), training.Runtime)   # controls
        self.assertIs(type(v2_trainer.create(model, loss, train, enable_v5=True)), v2_trainer.Runtime)
        with self.assertRaisesRegex(ValueError, 'same-arm explicit v5 model/loss/train configuration required'):
            training.create(appended(), loss, train, enable_v5=True)
        with self.assertRaisesRegex(ValueError, 'same-arm explicit v5 model/loss/train configuration required'):
            v2_trainer.create(appended(), loss, train, enable_v5=True)

    def tensors_and_output(self):
        from pokezero.v5_loss import v5_batch_to_torch
        from pokezero.v5_model import build_v5_model, forward_v5
        cfg = config(**SMALL)
        model = build_v5_model(cfg, enable_v5=True).eval()
        tensors = v5_batch_to_torch(columns(plain().sha256), cfg)
        return cfg, model, tensors, forward_v5(model, tensors, include_auxiliary=True)

    def test_batch_adapter(self):
        from pokezero.v5_loss import v5_batch_to_torch
        cfg, _, tensors, _ = self.tensors_and_output()   # control
        self.assertEqual(tuple(tensors['categorical_ids'].shape), (2, 1, 29, 41))
        for cols in column_variants():
            with self.assertRaisesRegex(AttributeError, NOT_ACCEPTED):
                v5_batch_to_torch(cols, appended())
            with self.assertRaisesRegex(AttributeError, NOT_ACCEPTED):
                v5_batch_to_torch(cols, appended(), training=True)

    def test_torch_forward(self):
        from pokezero.v5_model import forward_v5
        _, model, tensors, output = self.tensors_and_output()   # control
        self.assertEqual(tuple(output.opponent_semantic_logits.shape), (2, 4))
        with self.assertRaisesRegex(AttributeError, NOT_ACCEPTED):
            forward_v5(SimpleNamespace(config=appended()), tensors)
        model.config = appended()   # the model's own configuration slot
        with self.assertRaisesRegex(AttributeError, NOT_ACCEPTED):
            forward_v5(model, tensors, include_auxiliary=True)

    def test_v5_loss(self):
        from pokezero.v5_loss import V5LossConfig, v5_loss
        cfg, _, tensors, output = self.tensors_and_output()
        with self.assertRaisesRegex(ValueError, 'missing or wrong-shape v5 target: training_weights'):
            v5_loss(output, tensors, cfg, V5LossConfig())   # control: past the configuration and namespace checks
        with self.assertRaisesRegex(ValueError, 'typed v5 model output/config/loss config required'):
            v5_loss(output, tensors, appended(), V5LossConfig())

    def test_static_v2_loss(self):
        import torch
        from pokezero.v2_trainer import static_v5_loss
        from pokezero.v5_loss import V5LossConfig
        cfg, _, _, output = self.tensors_and_output()
        tensors = dict(training_weights=torch.ones(2))
        counts = torch.tensor([3, 2])
        with self.assertRaisesRegex(KeyError, 'legal_action_mask'):   # control: past the configuration reads
            static_v5_loss(output, tensors, cfg, V5LossConfig(), variant_counts=counts)
        with self.assertRaisesRegex(AttributeError, NOT_ACCEPTED):
            static_v5_loss(output, tensors, appended(), V5LossConfig(), variant_counts=counts)

    def test_checkpoint_writers_write_nothing(self):
        from pokezero import v2_trainer, v5_training as training
        model, loss, train = self.configurations()
        runtime = training.create(model, loss, train, enable_v5=True)
        v2_runtime = v2_trainer.create(model, loss, train, enable_v5=True)
        with tempfile.TemporaryDirectory() as directory:
            receipt = training.save_checkpoint(Path(directory) / 'plain.pt', runtime)   # control
            self.assertEqual(listing(directory), ['plain.pt', 'plain.pt.encoding.json'])
            self.assertEqual(receipt['path'], str(Path(directory) / 'plain.pt'))
        with tempfile.TemporaryDirectory() as directory:
            v2_trainer.save_checkpoint(Path(directory) / 'plain.pt', v2_runtime)   # control
            self.assertIn('plain.pt', listing(directory))
        for save, genuine in ((training.save_checkpoint, runtime), (v2_trainer.save_checkpoint, v2_runtime)):
            bad = dataclasses.replace(genuine, model_config=appended())
            self.assertIs(type(bad), type(genuine))
            with self.subTest(writer=save.__module__), tempfile.TemporaryDirectory() as directory:
                with self.assertRaisesRegex(AttributeError, NOT_ACCEPTED):
                    save(Path(directory) / 'labels.pt', bad)
                self.assertEqual(listing(directory), [])


if __name__ == '__main__':
    unittest.main()
