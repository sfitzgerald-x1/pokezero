"""Source and layer identity shared by mixture producers and readers."""
from dataclasses import asdict, dataclass
import hashlib
import json
from types import MappingProxyType

from . import mechanics_revision, posterior_law_flag as law, set_source, set_source_mixture as mixtures

KEY = 'mixture_law'
FIELDS = (law.KEY, KEY, law.SHA_KEY)
FORBIDDEN = ('set_source', 'set_source_sha256', 'damage_calc', 'v5_calc',
             'mixture_v5_calc', 'set_posterior_narrowing')


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'duplicate JSON key {key!r}')
        result[key] = value
    return result


def loads(blob):
    def invalid(value):
        raise ValueError(f'invalid JSON number {value}')
    return json.loads(blob, object_pairs_hook=_unique, parse_constant=invalid)


def _same(actual, expected):
    if type(actual) is not type(expected):
        return False
    if type(expected) is dict:
        return (all(type(k) is str for k in actual) and actual.keys() == expected.keys()
                and all(_same(actual[k], v) for k, v in expected.items()))
    if type(expected) is list:
        return len(actual) == len(expected) and all(map(_same, actual, expected))
    return actual == expected


@dataclass(frozen=True, slots=True)
class Member:
    format_id: str
    set_source: str
    set_source_sha256: str
    source_hash: str
    source_rows_sha256: str
    k1_prior_sha256: str
    law_sha256: str

    @property
    def key(self):
        return self.format_id, self.set_source


def member(item):
    name = item.set_source
    lineage = set_source.lineage(name)
    return Member(item.format_id, name, lineage.sha256, lineage.source_hash, lineage.source_rows_sha256,
                  lineage.k1_prior_sha256, law.run_declaration(3, name)[1])


def law_document(mixture, revision):
    if mixtures.check(mixture) is None or mechanics_revision.check(revision) is None:
        raise ValueError('mixture law needs declared formats and mechanics')
    return dict(schema='pokezero.mixture_law.v1', version=3, set_source_mixture_sha256=mixture.sha256,
                mechanics_revision=revision, formats=[asdict(member(item)) for item in mixture.formats])


def fields(mixture, revision, version):
    if version is None:
        return {}
    if type(version) is not int or version != 3:
        raise ValueError('mixture set_posterior_law must be 3 or omitted')
    document = law_document(mixture, revision)
    blob = json.dumps(document, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return {law.KEY: version, KEY: document, law.SHA_KEY: hashlib.sha256(blob).hexdigest()}


CALC_RECIPE = 'pokezero.multimeta_plan_recipe.v3'


def check_calc_recipe(recipe):
    """Validate the fixed learner before monthly pool planning or plan construction."""
    options, model, launch = (recipe.get(k) for k in ('options', 'model', 'launch'))
    if recipe.get('schema') != CALC_RECIPE:
        if type(options) is dict and 'v5_calc' in options:
            raise ValueError('mixture calculator requires recipe v3')
        return
    required = dict(self_moves=True, set_posterior_law=3, v5_calc='pokezero.v5_calc.2',
                    learner_token_backward='fixed-role-fp32-v1', native_embedding_backward=True,
                    learner_matmul_precision='highest')
    if (not all(type(v) is dict for v in (options, model, launch))
            or not _same({k: options.get(k) for k in required}, required)
            or launch.get('recipe') not in ('R2', 'R2x1') or not _same(model.get('dropout'), 0.0)
            or recipe.get('runtime', {}).get('precision_policy', {}).get('torch_matmul') != 'highest'):
        raise ValueError('recipe v3 requires the complete Arm-2 calculator profile')


def calc_fields(plan):
    """Keep only canonical, immutable JSON on a plan or runtime."""
    blob = getattr(plan, 'mixture_calc', None)
    digest = getattr(plan, 'v5_calc_sha256', None)
    if blob is None and digest is None:
        return {}
    from . import mixture_v5_calc as mc
    if (type(blob) is not str or type(digest) is not str or getattr(plan, law.KEY, None) != 3
            or getattr(plan, 'self_moves', False) is not True):
        raise ValueError('mixture calculator requires law 3, self_moves and a complete declaration')
    checked = mc.check_calc_document(loads(blob), plan.set_source_mixture, mechanics_revision=plan.mechanics_revision)
    if blob != mc._json(checked) or digest != mc._sha(checked) or checked['shared']['width'] != 512:
        raise ValueError('mixture calculator declaration, width or commitment differs')
    return dict(mixture_calc=checked, v5_calc_sha256=digest)


def calc_options(document):
    if 'mixture_calc' not in document:
        return {}
    from .mixture_v5_calc import _json
    return dict(mixture_calc=_json(document['mixture_calc']), v5_calc_sha256=document.get('v5_calc_sha256'))


def roots(plan):
    version = getattr(plan, law.KEY, None)
    if version is None or getattr(plan, mixtures.KEY, None) is None:
        return {}
    values = fields(plan.set_source_mixture, plan.mechanics_revision, version)
    return {mixtures.SHA_KEY: plan.set_source_mixture.sha256, law.SHA_KEY: values[law.SHA_KEY],
            **({'v5_calc_sha256': plan.v5_calc_sha256} if calc_fields(plan) else {})}


def origin(plan):
    base = tuple(getattr(plan, k, None) for k in ('set_source', 'mechanics_revision', law.KEY, 'v5_calc_sha256'))
    extra = roots(plan)
    return base + ((extra[mixtures.SHA_KEY], extra[law.SHA_KEY]) if extra else ())


def read_layers(document, expected, context):
    """Compare a whole metadata/manifest layer with a trusted plan or trainer runtime."""
    mixture = expected.set_source_mixture
    revision = expected.mechanics_revision
    version = getattr(expected, law.KEY, None)
    if type(document) is not dict or any(k in document for k in FORBIDDEN):
        raise ValueError(f'{context}: unexpected single-source or calculator fields')
    mixtures.require_equal(mixtures.read_declaration(document, context=context), mixture, context=context)
    mechanics_revision.require_equal(mechanics_revision.read_declaration(document, context=context), revision,
                                     context=context)
    if (mixture is None or revision is None or not _same(document[mixtures.KEY], mixture.document())
            or type(document[mixtures.SHA_KEY]) is not str
            or 'self_moves' in document and type(document['self_moves']) is not bool):
        raise ValueError(f'{context}: noncanonical mixture declaration')
    if not _same({k: document[k] for k in ('mixture_calc', 'v5_calc_sha256') if k in document}, calc_fields(expected)):
        raise ValueError(f'{context}: mixture calculator differs from producer')
    wanted = fields(mixture, revision, version)
    if (not _same({k: document[k] for k in FIELDS if k in document}, wanted)
            or (wanted and (document.get('self_moves') is not True or expected.self_moves is not True))):
        raise ValueError(f'{context}: mixture set_posterior_law differs from producer')
    return MappingProxyType({m.key: m for m in (Member(**row) for row in wanted.get(KEY, {}).get('formats', ()))})


def compatible(parent, child):
    """Compare overlapping formats without requiring equal sampling or equal aggregate roots."""
    if (not _same(getattr(parent, law.KEY, None), getattr(child, law.KEY, None))
            or parent.mechanics_revision != child.mechanics_revision):
        raise ValueError('incompatible mixture law or mechanics')
    a, b = (calc_fields(p).get('mixture_calc') for p in (parent, child))
    if bool(a) != bool(b) or a and not _same(a['shared'], b['shared']):
        raise ValueError('incompatible mixture calculators')
    if a:
        known = {m['set_source']: m['commitment'] for m in a['formats']}
        if any(known.get(m['set_source'], m['commitment']) != m['commitment'] for m in b['formats']):
            raise ValueError('incompatible overlapping calculators')
    left, right = parent.set_source_mixture, child.set_source_mixture
    if (left.category_vocabulary_binding, left.category_vocab_size, left.label_vocabulary_sha256) != (
            right.category_vocabulary_binding, right.category_vocab_size, right.label_vocabulary_sha256):
        raise ValueError('incompatible mixture vocabulary')
    known = {item.format_id: item.set_source for item in left.formats}
    if any(known.get(item.format_id, item.set_source) != item.set_source for item in right.formats):
        raise ValueError('incompatible overlapping mixture formats')


def check_source(source, name, labels):
    from gpu_engine.v2_engine_eval_runner import _refuse_law_prior_override
    from . import set_posterior_tables, set_posterior_law, v5_contract
    prior_hash, source_hash = set_source.law_inputs(name)
    _refuse_law_prior_override(source_hash)
    rows = v5_contract.source_variant_census(source)['source_rows_sha256']
    if (source.metadata.source_hash != source_hash or rows != labels.source_binding_sha256
            or name is not None and rows != set_source.lineage(name).source_rows_sha256):
        raise ValueError('mixture source or variant census differs')
    prior = set_posterior_tables.k1_prior(source)
    if name is not None:
        from gpu_engine.declared_device_source import require_prior
        require_prior(prior, name, context='mixture law')
    if (set_posterior_law.prior_sha256(prior) != prior_hash or set(prior) != set(source.universes)
            or any(not 0 < len(row) <= 64 or len(row) != len(source.universes[key].variants)
                   or sum(row) != 1 or min(row) < 0 for key, row in prior.items())):
        raise ValueError('mixture K1 prior differs')
    return prior


@dataclass(frozen=True, eq=False)
class Target:
    source: object
    labels: object
    contract: object
    catalog: object
    identity: dict
    calculator: object = None

    def bind(self, weights):
        if self.calculator is None:
            return weights
        from .mixture_v5_calc import bind_actor
        import jax
        return jax.device_put(bind_actor(weights, self.calculator))


def resolve_target(producer, ruleset, verified_mechanics, source_root, shared, conditioning_id):
    """Resolve one target after archive admission. A blend conditions on its verified trunk."""
    from dataclasses import replace
    from pathlib import Path
    from gpu_engine import device_set_posterior, mixture_evaluation as evaluation, public_belief, v4_encoder
    from . import declared_binding as binding, mixture_runtime
    from .live_protocol_actor import ActorContract
    target = evaluation.wire_ruleset(ruleset)
    mixture = mixture_runtime.check_plan(producer, context='mixture target')
    version = getattr(producer, law.KEY, None)
    conditioning = getattr(producer, 'conditioning_mixture', mixture)
    row = evaluation.conditioning_row(conditioning, shared, target, conditioning_id)
    if (shared.binding, shared.size, shared.labels.sha256) != (
            mixture.category_vocabulary_binding, mixture.category_vocab_size, mixture.label_vocabulary_sha256):
        raise ValueError('target vocabulary differs from producer')
    name = target.set_source
    checkout = verified_mechanics
    dex = binding.checked_dex(checkout)
    node = binding.checked_node(checkout)
    base = ActorContract.for_set_source(name, target.mechanics_revision)
    if (checkout.revision != base.showdown_revision or checkout.compiled_tree_sha256 != target.simulator_compiled_tree_sha256
            or not source_root or name is not None and producer.mechanics_revision != target.mechanics_revision):
        raise ValueError('mixture target checkout or mechanics differs')
    if name is None:
        from . import search_tables, set_posterior_tables
        from .randbat import Gen3RandbatSource
        if target.name != 'gen3rb-2026-04' or Path(source_root).resolve(strict=True) != Path(checkout.root):
            raise ValueError('explicit April champion checkout required')
        pin = search_tables.verify_root('pinned', checkout.root)
        if search_tables.executed_digest(checkout.root, node=node) != pin.executed_sha256:
            raise ValueError('April generator build differs')
        source = Gen3RandbatSource.from_showdown_root(checkout.root, rules=pin.rules, use_cache=False, node=node)
        labels = set_source.label_vocabulary(source, expected_source_hash=base.belief_set_source_hash)
        shared.admit_labels(labels)
        variants = [v for u in source.universes.values() for v in u.variants]
        shared.admit_source(species={dex.species_info(v.species).name for v in variants},
                            moves={m for v in variants for m in v.moves},
                            abilities={v.ability for v in variants}, items={v.item for v in variants if v.item})
        if version is not None:
            k1 = binding._verified_default_k1(set_posterior_tables.build(source, dex, check_source(source, name, labels)))
    else:
        tables = set_source.load(name, set_source_root=source_root, mechanics_root=checkout.root,
                                 dex=dex, node=node, shared_vocabulary=shared, k1_tables=version is not None)
        source, labels = tables.world.source, tables.source_label_vocabulary
        k1 = getattr(tables, "k1_tables", None)
        if version is not None:
            check_source(source, name, labels)
    binding.checked_node(checkout)
    if source.metadata.source_hash != base.belief_set_source_hash:
        raise ValueError('target belief source differs')
    contract = replace(base, self_moves=producer.self_moves, set_posterior_law=version)
    device_set_posterior.register_source(source)
    catalog = v4_encoder.compile_encoder(public_belief.compile_source(source), dex, shared.category,
        simulator_revision=checkout.revision, checkpoint_sha256=contract.checkpoint_sha256,
        feature_masks=contract.encoder_masks())
    identity = dict(ruleset=target.name, ruleset_sha256=target.sha256, mechanics_revision=checkout.revision,
                    source_hash=source.metadata.source_hash, source_rows_sha256=labels.source_binding_sha256,
                    k1_prior_sha256=set_source.law_inputs(name)[0], conditioning_id=conditioning_id, format_row=row,
                    set_source_mixture_sha256=mixture.sha256)
    if version is not None:
        identity.update(roots(producer), law_sha256=law.run_declaration(version, name)[1])
        for item in mixture.formats:
            if item.set_source == name:
                registered = member(item)
                if any(identity[k] != getattr(registered, k)
                       for k in ('source_hash', 'source_rows_sha256', 'k1_prior_sha256', 'law_sha256')):
                    raise ValueError('target differs from trained member')
    calculator = None
    declaration = calc_fields(producer).get('mixture_calc')
    if declaration:
        from . import mixture_v5_calc as mc
        arrays, layer = mc.admit_member(checkout, shared, producer.model, name, target.mechanics_revision, k1)
        commitment = binding.calculator_commitment(layer)
        if not _same(mc.shared_declaration(layer), declaration['shared']) or any(
                entry['commitment'] != commitment for entry in declaration['formats'] if entry['set_source'] == name):
            raise ValueError('target calculator differs from producer')
        calculator = mc.MixtureCalcMember(target.name, name, commitment, mc._json(layer),
                                         MappingProxyType({k: mc._read_only(v) for k, v in arrays.items()}))
        identity.update(target_calc_sha256=commitment, calculator_mechanics=checkout.revision)
    return Target(source, labels, contract, catalog, identity, calculator)
