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
from types import MappingProxyType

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
                store_sha256, manifest_sha256, category_vocabulary_sha256, qualification_sha256, calculator, serving,
                serving_program, route_qualification, route_qualification_sha256):
    """Load one pinned export. Every pin is required.

    Calculator-off (diagnostic) exports run the in-process served forward.
    Calculator-on exports run ONLY the qualified serving program: its
    serialized executable is read once, its digest is recomputed from exactly
    those bytes and must equal the pinned qualification's ``serving_sha256``,
    and that byte copy is what is loaded and executed (``serving_program``:
    the program's directory and its trusted canonical identity). No calculator
    feature or policy computation is compiled in process on that path.

    The calculator-on route is additionally bound to an independently reviewed
    and externally pinned route qualification (``route_qualification`` bytes,
    ``route_qualification_sha256`` pin). Its route identity covers the program
    bytes and identity, attached target, runtime, device class, precision,
    invocation batch and tail policy, parameter signature, calculator tables
    and the installed loader/dispatch code; load_served recomputes that identity
    from what it actually loads and fails closed on any difference.

    A route qualification of the base schema admits only the calculator
    qualification's own serving program. An extension route qualification
    (another architecture's program, for example the capacity arm) admits the
    program its route names only when it is bound to this calculator
    qualification and names the qualified serving program it extends.
    """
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
        require(serving_program is None and route_qualification is None and route_qualification_sha256 is None,
                'calculator-off serving runs the in-process forward')
    else:
        require(c.digest(qualification_sha256) == calculator['qualification_sha256'],
                'calculator qualification differs from the external pin')
    require(receipt['serving'] == serving, 'export serving implementation differs')
    check_calculator(calculator, serving, purpose)
    installed = declaration(precision=serving['precision'],
                            calculator_executable_sha256=serving['calculator_executable_sha256'],
                            qualified_serving_sha256=serving['qualified_serving_sha256'])
    require(installed == serving, 'installed serving implementation differs from the selected one')
    program = None
    if calculator['declaration'] is not None:
        document, allowed = _route_document(route_qualification, route_qualification_sha256, calculator=calculator)
        _preload_route(document['route'], serving_program, calculator=calculator, serving=serving)
        program = _qualified_program(serving_program, calculator=calculator,
                                     allowed_sha256=allowed)    # route document checked before any program or weights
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
    if program is not None:
        program = _bind_program(program, evaluator.params)
        route = route_identity(program, calculator=calculator, serving=serving)
        require(document['route'] == route, 'installed serving route differs from its qualification')
        program = dict(program, route_sha256=c.sha(route))
    return _qualified_reply(evaluator, receipt, program) if program is not None else _calculator_off_reply(evaluator, receipt)


MAX_EXECUTABLE_BYTES = 1024 * 1024 * 1024
OBSERVATION_KEYS = ('attention_mask', 'categorical_ids', 'history_mask', 'numeric_features', 'token_type_ids')


def _qualified_program(serving_program, *, calculator, allowed_sha256):
    """Read the qualified serving executable once, recompute its digest, load that byte copy."""
    import hashlib
    import tempfile
    import jax
    import jaxlib
    from . import offline_target, v5_reply_data as data
    c.keys(serving_program, ('directory', 'identity'))
    identity = c.document(c.canonical(serving_program['identity']))
    key = hashlib.sha256(c.canonical(identity)).hexdigest()
    preparation = calculator['preparation']
    runtime = identity.get('runtime') if type(identity) is dict else None
    require(type(runtime) is dict and runtime.get('jax') == preparation['jax'] == jax.__version__
            and runtime.get('jaxlib') == preparation['jaxlib'] == jaxlib.__version__,
            'serving program runtime differs from the qualified target')
    artifact = Path(serving_program['directory'])/key
    manifest_raw = c.read_bytes(artifact/'manifest.json', limit=1024 * 1024)
    executable_raw = c.read_bytes(artifact/'executable.jax', limit=MAX_EXECUTABLE_BYTES)
    recomputed = hashlib.sha256(executable_raw).hexdigest()
    require(recomputed == c.digest(allowed_sha256), 'serving program digest differs from the qualified serving program')
    manifest = c.document(manifest_raw)
    require(type(manifest) is dict and manifest.get('key') == key and manifest.get('executable_sha256') == recomputed,
            'serving program manifest differs from its identity or bytes')
    devices = [d for d in jax.devices() if d.platform == 'gpu']
    require(len(devices) == 1 and devices[0].device_kind == preparation['device_class'],
            'qualified accelerator device required for calculator-on serving')
    # Load exactly the bytes hashed above from a private copy; the adapter
    # rechecks identity, runtime, attached target and envelope and never compiles.
    with tempfile.TemporaryDirectory(prefix='reply-serving-') as temporary:
        copied = Path(temporary)/key; copied.mkdir()
        data.atomic_bytes(copied/'manifest.json', manifest_raw)
        data.atomic_bytes(copied/'executable.jax', executable_raw)
        try:
            executable = offline_target.read_executable(temporary, expected_identity=identity, device=devices[0],
                                                        qualification_only=True)
        except offline_target.OfflineTargetError as error:
            raise model_io.ReplyError('qualified serving program refused: ' + str(error)) from error
    return dict(executable=executable, identity=identity, digest=recomputed, device=devices[0])


def _bind_program(program, params):
    """The program's argument signature must equal these weights and served observation layout.

    The parameter NAMES must equal the signature's key structure exactly (not only
    sorted shapes and dtypes). Returns the program with a private, verified
    mapping of exactly those leaves; it is the only mapping ever executed.
    """
    tree, avals = program['identity']['signature']
    names = sorted(params)
    def node(value, keys):
        return (type(value) is list and len(value) == 4 and value[:2] == ['builtins', 'dict']
                and value[2] == list(keys) and value[3] == [None] * len(keys))
    require(type(tree) is list and len(tree) == 4 and tree[:3] == ['builtins', 'tuple', None]
            and type(tree[3]) is list and len(tree[3]) == 2, 'serving program argument structure differs')
    require(node(tree[3][0], names), 'serving program parameter names differ from the export')
    require(node(tree[3][1], OBSERVATION_KEYS), 'serving program observation names differ')
    require(len(avals) == len(names) + len(OBSERVATION_KEYS), 'serving program signature differs from the export')
    for name, aval in zip(names, avals[:len(names)]):
        value = params[name]
        require(list(aval[0]) == list(value.shape) and aval[1] == str(value.dtype),
                'serving program parameter signature differs: ' + name)
    observations = {k: (tuple(a[0]), a[1]) for k, a in zip(OBSERVATION_KEYS, avals[len(names):])}
    batch = observations['categorical_ids'][0][0]
    require(observations == {'attention_mask': ((batch, 1, 29), 'bool'), 'categorical_ids': ((batch, 1, 29, 41), 'int32'),
                             'history_mask': ((batch, 1), 'bool'), 'numeric_features': ((batch, 1, 29, 132), 'float32'),
                             'token_type_ids': ((batch, 1, 29), 'int32')},
            'serving program observation layout differs')
    return dict(program, batch=batch, params=MappingProxyType({name: params[name] for name in names}))


ROUTE_SCHEMA = 'pokezero.reply.serving-route.v1'
ROUTE_QUALIFICATION_SCHEMA = 'pokezero.reply.serving-route-qualification.v1'
ROUTE_QUALIFICATION_KEYS = ('schema', 'route', 'route_sha256', 'scope', 'evidence', 'passed')
ROUTE_EXTENSION_SCHEMA = 'pokezero.reply.serving-route-qualification.v2'
ROUTE_EXTENSION_KEYS = ROUTE_QUALIFICATION_KEYS + ('calculator_qualification_sha256', 'extends_serving_sha256', 'reference')
TAIL_POLICY = 'repeat-first-row'


def _route_static(identity, *, calculator, serving):
    """The route fields knowable before any executable byte is read or deserialised."""
    import hashlib
    from . import offline_target
    return dict(schema=ROUTE_SCHEMA, mode='qualified-serialized-program',
        program_identity_sha256=c.sha(identity), target_sha256=identity['target_sha256'], runtime=identity['runtime'],
        precision=serving['precision'], tail=TAIL_POLICY, signature_sha256=c.sha(identity['signature']),
        calculator_tables_sha256=calculator['declaration']['calc']['tables_sha256'],
        implementation_sha256=serving['implementation_sha256'],
        offline_target_sha256=hashlib.sha256(Path(offline_target.__file__).read_bytes()).hexdigest())


def route_identity(program, *, calculator, serving):
    """The calculator-on serving route as actually loaded (recomputed, never copied)."""
    return dict(_route_static(program['identity'], calculator=calculator, serving=serving),
                serving_program_sha256=program['digest'], device_kind=program['device'].device_kind, batch=program['batch'])


def _preload_route(route, serving_program, *, calculator, serving):
    """Refuse before loading anything when the pinned route names another program identity, adapter,
    target, runtime, signature, precision, tables or installed implementation."""
    require(type(serving_program) is dict and type(route) is dict, 'serving program and pinned route required')
    identity = c.document(c.canonical(serving_program.get('identity')))
    require(type(identity) is dict and all(k in identity for k in ('target_sha256', 'runtime', 'signature')),
            'serving program identity malformed')
    expected = _route_static(identity, calculator=calculator, serving=serving)
    require(all(route.get(k) == v for k, v in expected.items()),
            'pinned serving route names another program, adapter or implementation')


def _route_document(raw, pin, *, calculator):
    """The externally pinned, reviewed route qualification and the one program digest it admits."""
    c.digest(pin)
    require(type(raw) is bytes and len(raw) <= 1024 * 1024 and model_io.sha_bytes(raw) == pin,
            'pinned serving-route qualification required')
    document = c.document(raw)
    schema = document.get('schema') if type(document) is dict else None
    require(schema in (ROUTE_QUALIFICATION_SCHEMA, ROUTE_EXTENSION_SCHEMA), 'serving-route qualification malformed')
    c.keys(document, ROUTE_QUALIFICATION_KEYS if schema == ROUTE_QUALIFICATION_SCHEMA else ROUTE_EXTENSION_KEYS)
    require(document['passed'] is True and type(document['route']) is dict
            and document['route_sha256'] == c.sha(document['route']), 'serving-route qualification malformed')
    if schema == ROUTE_QUALIFICATION_SCHEMA:
        return document, c.digest(calculator['qualified_serving_sha256'])
    require(document['calculator_qualification_sha256'] == calculator['qualification_sha256']
            and document['extends_serving_sha256'] == calculator['qualified_serving_sha256'],
            'serving-route extension is not bound to this calculator qualification')
    return document, c.digest(document['route'].get('serving_program_sha256'))


def _require_route(route, raw, pin, *, calculator):
    """An externally pinned, reviewed route qualification must name exactly this route."""
    document, allowed = _route_document(raw, pin, calculator=calculator)
    require(route['serving_program_sha256'] == allowed and document['route'] == route,
            'installed serving route differs from its qualification')
    return document


def in_process_programs(evaluator):
    """DIAGNOSTIC ONLY: the in-process served computations as plain functions
    (production logits, and the same view feeding explicitly returned calculator
    features) for compiling and comparing programs. They are never a serving
    object: calculator-on serving exists only through load_served."""
    from . import v5_model

    def production(params, observations):
        output = evaluator(params, ServedReply.view(observations))
        return dict(policy_logits=output.policy_logits, valid=output.valid)

    def instrumented(params, observations):
        observations = ServedReply.view(observations)
        features = v5_model.calc_features(params, observations, evaluator.config)
        output = v5_model.forward(params, observations, evaluator.config, compute_dtype=evaluator.precision,
                                  calc_features=features)
        return dict(policy_logits=output.policy_logits, valid=output.valid), features

    return dict(production=production, instrumented=instrumented)


class ServedReply:
    """Gender-blind input boundary shared by root and below-root calls.

    The belief tail reuses numeric columns 34-35 as posterior probabilities, so
    only the 23 prefix tokens' gender cells are zeroed, before the calculator
    and trunk read them.

    A served reply takes NO parameters from its caller, calculator on or off: it
    runs only the weights load_served verified, held privately and never
    exposed. Replies come only from load_served (there is no public
    constructor). A calculator-off reply runs the in-process forward on an
    archive that carries no calculator parameters; a calculator-on reply runs
    the loaded qualified serving program (which contains this same view) in
    fixed-size batches, padding a short tail by repeating its first row. The
    diagnostic compile helper ``in_process_programs`` returns plain functions
    and never a reply.
    """
    kind = 'v5-reply'
    __slots__ = ('_evaluator', '_receipt', '_program', '_params')

    def __init__(self, *_, **__):
        raise model_io.ReplyError('served replies come only from load_served')

    def __setattr__(self, *_):
        raise AttributeError('served reply is immutable')

    @property
    def config(self): return self._evaluator.config
    @property
    def meta(self): return copy.deepcopy(self._evaluator.meta)
    @property
    def precision(self): return self._evaluator.precision
    @property
    def receipt(self): return c.document(self._receipt)
    @property
    def serving_program_sha256(self): return None if self._program is None else self._program['digest']
    @property
    def identity(self):
        base = ('v5-reply',) + tuple(self._evaluator.identity)
        return base if self._program is None else base + ('qualified-program', self._program['digest'])

    @staticmethod
    def view(inputs):
        numeric = inputs['numeric_features']
        return dict(inputs, numeric_features=numeric.at[..., :model_io.PREFIX_TOKENS, 34:36].set(0))

    def __call__(self, inputs):
        """Forward one observation batch on this reply's own verified weights (no caller parameters).
        A calculator-on reply requires exactly its program's batch size."""
        from .v5_model import Output
        if self._program is None:
            return self._evaluator(dict(self._params), self.view(inputs))
        observations = {k: inputs[k] for k in OBSERVATION_KEYS}
        require(observations['categorical_ids'].shape[0] == self._program['batch'],
                'calculator-on forward requires the qualified program batch')
        out = self._program['executable'](dict(self._program['params']), observations)
        return Output(out['policy_logits'], None, None, out['valid'])

    def policy_logits(self, rows):
        """Detached host logits for store rows, refusing any invalid row."""
        import jax.numpy as j
        n = len(rows['label'])
        if n == 0:
            empty = np.zeros((0, 9), np.float32); empty.setflags(write=False)
            return empty
        def observations(index):
            return dict(categorical_ids=np.ascontiguousarray(rows['categorical_ids'][index][:, None], dtype=np.int32),
                        numeric_features=np.ascontiguousarray(rows['numeric_features'][index][:, None], dtype=np.float32),
                        token_type_ids=np.ascontiguousarray(rows['token_type_ids'][index][:, None], dtype=np.int32),
                        attention_mask=np.ascontiguousarray(rows['attention_mask'][index][:, None], dtype=bool),
                        history_mask=np.ones((len(index), 1), dtype=bool))
        if self._program is None:
            output = self({k: j.asarray(v) for k, v in observations(np.arange(n)).items()})
            require(bool(np.asarray(output.valid).all()), 'served forward refused a row')
            logits = np.array(output.policy_logits, dtype=np.float32, copy=True)
        else:
            import jax
            batch = self._program['batch']; device = self._program['device']; parts = []
            for start in range(0, n, batch):
                index = np.arange(start, min(n, start + batch))
                if len(index) < batch:
                    index = np.concatenate((index, np.repeat(index[:1], batch - len(index))))
                count = min(batch, n - start)
                output = self({k: jax.device_put(v, device) for k, v in observations(index).items()})
                require(bool(np.asarray(output.valid)[:count].all()), 'served forward refused a row')
                parts.append(np.asarray(output.policy_logits)[:count])
            logits = np.array(np.concatenate(parts), dtype=np.float32, copy=True)
        logits.setflags(write=False)
        return logits


def _calculator_off_reply(evaluator, receipt):
    """Private factory (load_served only): a calculator-off reply on an archive with no calculator parameters.
    Calculator execution is decided by parameter keys, so the keys themselves are checked, not only metadata."""
    from pokezero import damage_calc_model as calc_model, v5_calc_model as v5_layer
    meta = evaluator.meta
    require(meta.get('v5_calc') is None and 'damage_calc' not in meta, 'calculator-attached archive is not calculator-off')
    params = dict(evaluator.params)
    rest, calc = calc_model.split_params(dict(params))
    _, v5_params, v5_tables = v5_layer.split_archive(rest)
    require(calc is None and v5_params is None and v5_tables is None, 'calculator parameters in a calculator-off archive')
    reply = object.__new__(ServedReply)
    object.__setattr__(reply, '_evaluator', evaluator)
    object.__setattr__(reply, '_receipt', c.canonical(receipt))
    object.__setattr__(reply, '_program', None)
    object.__setattr__(reply, '_params', MappingProxyType(params))
    return reply


def _qualified_reply(evaluator, receipt, program):
    """Private factory: the only way to build a calculator-on reply (called by load_served)."""
    require(type(program) is dict and type(program.get('params')) is MappingProxyType, 'verified serving program required')
    reply = object.__new__(ServedReply)
    object.__setattr__(reply, '_evaluator', evaluator)
    object.__setattr__(reply, '_receipt', c.canonical(receipt))
    object.__setattr__(reply, '_program', MappingProxyType(dict(program)))
    object.__setattr__(reply, '_params', None)
    return reply
