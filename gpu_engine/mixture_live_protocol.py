"""Explicit raw mixture inference over a pinned Showdown owning stream."""
from dataclasses import fields, replace
import hashlib
import json
import os
from pathlib import Path
import shutil
from types import MappingProxyType
import weakref

import jax
import jax.numpy as jnp

from pokezero import declared_binding, live_protocol_actor as live, posterior_law_flag
from pokezero import set_source, set_source_mixture as mixtures, v5_contract
from pokezero.live_protocol_runtime import CompiledEncoderFunctions
from pokezero.local_showdown import require_checkout_simulator_revision
from pokezero.owning_worker_runtime import register_factory
from pokezero.shared_gen3_vocab import FORMAT_COLUMN, FORMAT_TOKEN
from . import cross_contract_evaluation as cross, mixture_actor, public_belief, v4_encoder
from . import mixture_evaluation
from . import v5_live_protocol as protocol, v5_model, v5_observation

__all__ = ['load_mixture_factory']

_ISSUED = weakref.WeakKeyDictionary()


def _token(token, mixture, shared):
    if type(token) is not str or not mixture.condition:
        raise ValueError('a conditioning token and a conditioned mixture are required')
    if token in ('unknown', 'UNKNOWN', 'UNKNOWN_FORMAT'):
        token = mixtures.UNKNOWN_FORMAT
    elif token in ('live', 'LIVE', 'LIVE_FORMAT'):
        token = mixtures.LIVE_FORMAT
    return cross._token(token, mixture, shared)


def _target(showdown_root, world, ruleset=None):
    if world not in (None, 'april', 'december'):
        raise ValueError('expected april or december')
    if ruleset is not None:
        target = mixture_evaluation.wire_ruleset(ruleset)
        if world is not None or showdown_root is None:
            raise ValueError('explicit ruleset requires a mechanics checkout and excludes world')
    variable = 'POKEZERO_ENGINE_SHOWDOWN_ROOT' if world == 'december' else 'POKEZERO_SHOWDOWN_ROOT'
    root = showdown_root or os.getenv(variable)
    if not root:
        raise ValueError(f'provide showdown_root or {variable}')
    root = str(Path(root).resolve(strict=True))
    revision = require_checkout_simulator_revision(root, context='mixture wire')
    actual = 'april' if revision == live.CHAMPION_SHOWDOWN_REVISION else 'december'
    if ruleset is None:
        target = mixture_evaluation.wire_ruleset(cross.APRIL if actual == 'april' else 'gen3rb-2026-12')
    base = live.ActorContract.for_set_source(target.set_source, target.mechanics_revision)
    if revision != base.showdown_revision or world not in (None, actual):
        raise ValueError('target checkout differs from requested April or December world')
    node = Path(shutil.which('node') or 'node').resolve(strict=True)
    show = dict(root=root, commit=revision, compiled_tree_sha256=target.simulator_compiled_tree_sha256,
                node=dict(path=str(node), sha256=hashlib.sha256(node.read_bytes()).hexdigest()))
    checkout = declared_binding.verify_mechanics_checkout(dict(showdown=show), base, context='mixture wire')
    return base, checkout


def _source(base, checkout, dex, shared):
    root = checkout.root
    node = declared_binding.checked_node(checkout, context='mixture wire')
    if base.set_source is not None:
        # The shared load verifies the lineage and admits every dealt name and label.
        tables = set_source.load(base.set_source, set_source_root=root, mechanics_root=root,
                                 dex=dex, node=node, shared_vocabulary=shared)
        return tables.world.source, tables.source_label_vocabulary

    from pokezero import search_tables
    from pokezero.randbat import Gen3RandbatSource
    pin = search_tables.verify_root('pinned', root)
    if search_tables.executed_digest(root, node=node) != pin.executed_sha256:
        raise ValueError('April generator build differs')
    source = Gen3RandbatSource.from_showdown_root(root, rules=pin.rules, use_cache=False, node=node)
    labels = set_source.label_vocabulary(source, expected_source_hash=base.belief_set_source_hash)
    shared.admit_labels(labels)
    variants = [v for u in source.universes.values() for v in u.variants]
    shared.admit_source(species={dex.species_info(v.species).name for v in variants},
                        moves={m for v in variants for m in v.moves},
                        abilities={v.ability for v in variants}, items={v.item for v in variants if v.item})
    return source, labels


def is_mixture_factory(factory):
    return type(factory) is protocol.Factory and factory in _ISSUED


def _provenance(factory, showdown_root):
    protocol.check_factory(factory)
    issued = _ISSUED.get(factory)
    if issued is None or issued[0] != factory.contract.namespace or issued[1] != Path(showdown_root).resolve():
        raise ValueError('original mixture wire factory and target checkout required')
    return json.loads(issued[2])


def load_mixture_factory(archive_path, *, conditioning_token='unknown', showdown_root=None, world=None,
                         expected_archive_sha256=None, expected_checkpoint_sha256=None,
                         ruleset=None, set_source_root=None, vocabulary_root=None, vocabulary=None,
                         deterministic=True, compute_dtype='float32', allow_maybe_trapped_switches=False):
    """Infer the world from the target checkout unless explicitly pinned.

    As in cross-contract evaluation, an unpinned archive establishes internal consistency only.
    Use the engine checkout for the training vocabulary when available on an April wire.
    """
    if (type(deterministic) is not bool or type(allow_maybe_trapped_switches) is not bool
            or compute_dtype not in ('float32', 'bfloat16')):
        raise ValueError('expected boolean policy flags and float32 or bfloat16')
    meta, digest = cross._metadata(archive_path)
    if type(meta) is not dict or meta.get('schema') not in (mixture_actor.ARCHIVE_SCHEMA, mixture_actor.LAW_SCHEMA):
        raise ValueError(f'expected {mixture_actor.ARCHIVE_SCHEMA}')
    checkpoint = meta.get('checkpoint_sha256')
    v5_contract._binding(checkpoint)
    if expected_archive_sha256 is not None:
        v5_contract._binding(expected_archive_sha256)
        if expected_archive_sha256 != digest:
            raise ValueError('mixture archive SHA256 differs')
    if expected_checkpoint_sha256 is not None:
        v5_contract._binding(expected_checkpoint_sha256)
        if expected_checkpoint_sha256 != checkpoint:
            raise ValueError('mixture checkpoint SHA256 differs')
    version = posterior_law_flag.read_declaration(meta)[0]
    if (meta.get('self_moves') is not True or any(key in meta for key in mixture_actor.REFUSED_LAYERS)
            or (version is not None) != (meta['schema'] == mixture_actor.LAW_SCHEMA)):
        raise ValueError('expected self_moves=True and a matching raw mixture schema')
    if version is not None and (version != 3 or not ruleset or not expected_archive_sha256 or not expected_checkpoint_sha256):
        raise ValueError('mixture law requires an explicit ruleset and archive and checkpoint pins')
    if (ruleset is None) != (set_source_root is None):
        raise ValueError('ruleset and set_source_root must be supplied together')
    base, checkout = _target(showdown_root, world, ruleset)
    if vocabulary_root is None:
        vocabulary_root = (os.getenv('POKEZERO_ENGINE_SHOWDOWN_ROOT') if base.set_source is None else None) or checkout.root
    params, model, shared, mixture = cross._load_mixture_archive(
        archive_path, meta, digest, vocabulary_root, vocabulary, None, expected_archive_sha256, expected_checkpoint_sha256)
    token, row = _token(conditioning_token, mixture, shared)
    dex = declared_binding.checked_dex(checkout)
    if ruleset is None:
        source, labels = _source(base, checkout, dex, shared)
    else:
        from types import SimpleNamespace
        from pokezero.mixture_layers import resolve_target, calc_options
        producer = SimpleNamespace(model=model, self_moves=True, set_source_mixture=mixture,
                                   mechanics_revision=meta['mechanics_revision'], set_posterior_law=version, **calc_options(meta))
        target = resolve_target(producer, ruleset, checkout, set_source_root, shared, token)
        if "mixture_calc" in meta:
            params = target.bind(params)
        base, source, labels = target.contract, target.source, target.labels
    if source.metadata.source_hash != base.belief_set_source_hash:
        raise ValueError('target belief source differs')
    provenance = dict(archive_schema=meta['schema'], set_source_mixture_sha256=mixture.sha256,
                      conditioning_token=token, format_row=row, category_vocab_size=shared.size)
    if ruleset is not None:
        provenance.update(target_identity=target.identity, producer_archive_sha256=digest)
    # Issue only from the archive reader's rebuilt shared rows and the admitted target.
    base.require_set_source_fields()
    values = dict(vars(base), checkpoint_sha256=checkpoint, model_config_sha256=v5_contract._sha(model.metadata()),
                  category_vocab_sha256=live._vocab_sha(shared.category), categorical_vocab_size=shared.size,
                  self_moves=True)
    binding = v5_contract._sha(dict(contract=values, **provenance))
    values['mixture_training'] = binding
    live._MIXTURE_BINDINGS[binding] = tuple(values[f.name] for f in fields(base))
    contract = live.ActorContract(**values)
    catalog = v4_encoder.compile_encoder(public_belief.compile_source(source), dex, shared.category,
        simulator_revision=contract.showdown_revision, checkpoint_sha256=checkpoint,
        feature_masks=contract.encoder_masks())
    # The six public belief rows index the target's actual variants. Only
    # MODEL_INPUTS cross into the shared model, never the adapter's label axis.
    adapter = v5_observation.compile_adapter(catalog, model_config=replace(model, label_vocabulary=labels))
    encoder = CompiledEncoderFunctions(catalog)
    if version is None:
        append = jax.jit(lambda encoded, state, side:
                         v5_observation.append_device(encoded, state, adapter, observer_sides=side))
        encode = encoder.encode_step
    else:
        append = jax.jit(lambda encoded, state, side, post:
                         v5_observation.append_law_device(encoded, state, adapter, observer_sides=side, law_inputs=post))
        encode = encoder.law_encode_step
        if encode is None:
            raise ValueError('missing law encoder')
    params = MappingProxyType(params)
    predict = jax.jit(lambda inputs: v5_model.forward(params, inputs, model, compute_dtype=compute_dtype))

    def forward(inputs):
        ids = jnp.asarray(inputs['categorical_ids'])
        slot = (slice(None), 0, FORMAT_TOKEN, FORMAT_COLUMN)
        if bool(jnp.any(ids[slot] != 0)):
            raise ValueError('format column already holds a category')
        return predict(dict(inputs, categorical_ids=ids.at[slot].set(row)))

    metadata = json.dumps(dict(meta, weights_archive_sha256=digest, **provenance), sort_keys=True, allow_nan=False)
    factory = protocol.Factory(contract, catalog, params, model, adapter, metadata, encoder, append, forward,
                               60., deterministic, compute_dtype, allow_maybe_trapped_switches)
    protocol._FACTORIES[factory] = tuple(getattr(factory, f.name) for f in fields(factory))
    register_factory(factory, lambda: dict(fold=encoder.step, encode=encode, append=append, forward=predict))
    _ISSUED[factory] = (contract.namespace, Path(checkout.root), json.dumps(provenance, sort_keys=True, allow_nan=False))
    return protocol.check_factory(factory)
