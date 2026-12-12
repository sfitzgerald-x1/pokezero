"""Serving identity and the pinned loader for exported reply models.

A reply export names the serving implementation it was qualified for: the
digest of every source file on the served forward path, the JAX runtime, the
precision, and the calculator executable identity (None when the calculator is
off). The loader requires an independently selected expectation for every pin
and refuses any difference between the export, the expectation and the
installed implementation before loading weights.
"""
from __future__ import annotations

import copy
import hashlib
import importlib
from pathlib import Path

import numpy as np

from . import v5_reply_contract as c
from . import v5_reply_model as model_io

SERVING_SCHEMA = 'pokezero.reply.serving.v1'
EXPORT_SCHEMA = 'pokezero.reply.export.v1'
PURPOSES = ('registered', 'diagnostic')
SERVING_MODULES = ('gpu_engine.v5_model', 'gpu_engine.champion_evaluator', 'gpu_engine.v5_reply_serving',
                   'pokezero.v5_model', 'pokezero.v5_contract', 'pokezero.v5_calc_model', 'pokezero.v5_calc',
                   'pokezero.v5_calc_classes', 'pokezero.damage_calc')
PRECISIONS = ('float32', 'bfloat16')
EXPORT_KEYS = ('schema', 'purpose', 'generation_sha256', 'signature_sha256', 'fit', 'base_checkpoint_sha256',
               'arm', 'mode', 'opponent_type', 'selected', 'calculator', 'serving', 'reply', 'checkpoint_sha256',
               'archive_sha256', 'category_vocabulary_sha256', 'category_vocab_size', 'label_vocabulary_sha256')
require = model_io.require


def implementation_sha256(modules=SERVING_MODULES):
    result = hashlib.sha256()
    for name in modules:
        module = importlib.import_module(name)
        result.update(name.encode() + b'\0' + Path(module.__file__).read_bytes() + b'\0')
    return result.hexdigest()


def declaration(*, precision, calculator_executable_sha256, qualified_serving_sha256):
    """The installed serving implementation, as an export or loader must name it.

    Calculator-on serving also names the qualified executable and the serving
    program digest recorded by the pinned qualification. That qualification
    attests numerical feature equivalence for that executable and serving
    program in its measured contexts only; it is not a general server
    certification, and nothing here claims more.
    """
    import jax
    import jaxlib
    require(precision in PRECISIONS, 'explicit serving precision required')
    require((calculator_executable_sha256 is None) == (qualified_serving_sha256 is None),
            'calculator executable and qualified serving identities travel together')
    if calculator_executable_sha256 is not None:
        c.digest(calculator_executable_sha256); c.digest(qualified_serving_sha256)
        require(precision == 'float32', 'calculator-on serving is qualified only at float32')
    return dict(schema=SERVING_SCHEMA, implementation_sha256=implementation_sha256(), jax=jax.__version__,
                jaxlib=jaxlib.__version__, precision=precision,
                calculator_executable_sha256=calculator_executable_sha256,
                qualified_serving_sha256=qualified_serving_sha256)


CALCULATOR_KEYS = ('declaration', 'preparation', 'qualification_sha256', 'executable_sha256',
                   'executable_identity_sha256', 'qualified_serving_sha256', 'repack')
SERVING_KEYS = ('schema', 'implementation_sha256', 'jax', 'jaxlib', 'precision', 'calculator_executable_sha256',
                'qualified_serving_sha256')


def check_calculator(calculator, serving, purpose):
    """Calculator-on serving requires its qualification and the same executable identity."""
    c.keys(calculator, CALCULATOR_KEYS)
    c.keys(serving, SERVING_KEYS)
    if calculator['declaration'] is None:
        require(all(calculator[k] is None for k in CALCULATOR_KEYS)
                and serving['calculator_executable_sha256'] is None and serving['qualified_serving_sha256'] is None,
                'calculator-off export carries calculator identity')
        require(purpose == 'diagnostic', 'registered serving requires the calculator-on declaration')
    else:
        for key in ('qualification_sha256', 'executable_sha256', 'executable_identity_sha256', 'qualified_serving_sha256'):
            c.digest(calculator[key])
        preparation = calculator['preparation']
        require(type(preparation) is dict and preparation.get('mode') == 'production'
                and preparation.get('qualification_sha256') == calculator['qualification_sha256'],
                'calculator-on serving requires a production preparation target and its qualification')
        require(type(calculator['repack']) is dict and calculator['repack'].get('schema') == c.REPACK_SCHEMA,
                'calculator-on serving requires feature-repack provenance')
        require(serving['calculator_executable_sha256'] == calculator['executable_sha256']
                and serving['qualified_serving_sha256'] == calculator['qualified_serving_sha256'],
                'serving must name the qualified calculator executable and serving identity')
        require(serving['precision'] == preparation['precision'] and serving['jax'] == preparation['jax']
                and serving['jaxlib'] == preparation['jaxlib'], 'serving runtime differs from the qualified target')


def load_served(directory, *, export_sha256, purpose, opponent_type, base_checkpoint_sha256, dataset_sha256,
                store_sha256, manifest_sha256, category_vocabulary_sha256, qualification_sha256, calculator, serving):
    """Load one pinned export through the ordinary V2 archive loader. Every pin is required."""
    from . import champion_evaluator as ev
    for pin in (export_sha256, base_checkpoint_sha256, dataset_sha256, store_sha256, manifest_sha256,
                category_vocabulary_sha256):
        c.digest(pin)
    require(purpose in PURPOSES, 'explicit serving purpose required')
    require(opponent_type in model_io.TYPES, 'explicit served opponent type required')
    directory = Path(directory)
    receipt = c.document(c.pinned_bytes(directory/'export.json', limit=c.MAX_DOCUMENT, expected=export_sha256))
    c.keys(receipt, EXPORT_KEYS)
    require(receipt['schema'] == EXPORT_SCHEMA and receipt['purpose'] == purpose, 'export purpose differs')
    require(receipt['opponent_type'] == opponent_type, 'export opponent type differs')
    require(receipt['base_checkpoint_sha256'] == base_checkpoint_sha256, 'export base checkpoint differs')
    fit = receipt['fit']
    require(fit['dataset_sha256'] == dataset_sha256 and fit['store_sha256'] == store_sha256
            and fit['manifest_sha256'] == manifest_sha256, 'export dataset or store identity differs')
    require(receipt['category_vocabulary_sha256'] == category_vocabulary_sha256,
            'export category namespace differs from the store pin')
    require(receipt['calculator'] == calculator, 'export calculator declaration differs')
    if calculator['declaration'] is None:
        require(qualification_sha256 is None, 'calculator-off export cannot name a qualification')
    else:
        require(c.digest(qualification_sha256) == calculator['qualification_sha256'],
                'calculator qualification differs from the external pin')
    require(receipt['serving'] == serving, 'export serving implementation differs')
    check_calculator(calculator, serving, purpose)
    installed = declaration(precision=serving['precision'],
                            calculator_executable_sha256=serving['calculator_executable_sha256'],
                            qualified_serving_sha256=serving['qualified_serving_sha256'])
    require(installed == serving, 'installed serving implementation differs from the selected one')
    evaluator = ev.load_v2(directory/'reply.npz', expected_archive_sha256=receipt['archive_sha256'],
        expected_checkpoint_sha256=receipt['checkpoint_sha256'],
        expected_category_vocabulary_sha256=receipt['category_vocabulary_sha256'],
        expected_label_vocabulary_sha256=receipt['label_vocabulary_sha256'], precision=serving['precision'])
    meta = evaluator.meta
    require(meta.get('extra') == receipt['reply'], 'archive reply declaration differs from export')
    require(meta.get('v5_calc') == calculator['declaration'], 'archive calculator differs from export')
    require(evaluator.archive_sha256 == receipt['archive_sha256'], 'archive identity differs')
    require(evaluator.config.category_vocabulary_sha256 == category_vocabulary_sha256
            and evaluator.config.category_vocab_size == receipt['category_vocab_size'],
            'archive category namespace differs from the store')
    return ServedReply(evaluator, receipt)


class ServedReply:
    """Gender-blind input boundary shared by root and below-root calls.

    The belief tail reuses numeric columns 34-35 as posterior probabilities, so
    only the 23 prefix tokens' gender cells are zeroed, before the calculator
    and trunk read them.
    """
    kind = 'v5-reply'
    __slots__ = ('_evaluator', '_receipt')

    def __init__(self, evaluator, receipt):
        object.__setattr__(self, '_evaluator', evaluator)
        object.__setattr__(self, '_receipt', c.canonical(receipt))

    def __setattr__(self, *_):
        raise AttributeError('served reply is immutable')

    @property
    def params(self): return self._evaluator.params
    @property
    def config(self): return self._evaluator.config
    @property
    def meta(self): return copy.deepcopy(self._evaluator.meta)
    @property
    def precision(self): return self._evaluator.precision
    @property
    def receipt(self): return c.document(self._receipt)
    @property
    def identity(self): return ('v5-reply',) + tuple(self._evaluator.identity)

    @staticmethod
    def view(inputs):
        numeric = inputs['numeric_features']
        return dict(inputs, numeric_features=numeric.at[..., :model_io.PREFIX_TOKENS, 34:36].set(0))

    def __call__(self, params, inputs):
        return self._evaluator(params, self.view(inputs))

    def policy_logits(self, rows):
        """Detached host logits for store rows, refusing any invalid row."""
        import jax.numpy as j
        n = len(rows['label'])
        inputs = dict(categorical_ids=j.asarray(rows['categorical_ids'][:, None], dtype=j.int32),
                      numeric_features=j.asarray(rows['numeric_features'][:, None], dtype=j.float32),
                      token_type_ids=j.asarray(rows['token_type_ids'][:, None], dtype=j.int32),
                      attention_mask=j.asarray(rows['attention_mask'][:, None], dtype=bool),
                      history_mask=j.ones((n, 1), dtype=bool))
        output = self(self.params, inputs)
        require(bool(np.asarray(output.valid).all()), 'served forward refused a row')
        logits = np.array(output.policy_logits, dtype=np.float32, copy=True)
        logits.setflags(write=False)
        return logits
