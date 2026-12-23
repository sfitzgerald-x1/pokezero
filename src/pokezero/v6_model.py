"""The Torch v6 model: the unchanged v5 model plus one zero-start term per declared block.

``v5_model`` is not edited and no v5 module imports this one. ``build_v6_model`` builds the v5 model as v5 does and adds:

- STATE: one matrix per block; TABLE: the property row sums times one matrix; SLOT: the probability-weighted name
  embeddings of the 24 belief buckets through a rank-64 map per channel; BAG: the extra name embeddings, each column
  scaled by its own gate. All enter the token sum where v5 sums its own terms, before the mask;
- ROWS: the extension rows of the name embedding, set to zero;
- LABELS: extra classes appended to the opponent-move head, trained only.

Every added output weight starts at zero, so a fresh v6 model gives its v5 part's exact outputs whatever the block data
holds. (The slot down-map starts non-zero and its up-map zero, and a bag column's embeddings are v5's own while its gate
is zero: a product with both factors zero would never train.)

The terms reach v5's token sum through a pre-hook on its encoder, which receives the masked sum: adding the masked term
there equals adding the term before the mask. The pre-hook takes the term of the one running forward and leaves none
behind; a second forward of the same model that starts before the first has ended, in the same thread or another, is
refused.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import threading

import numpy as np

from . import v6_admission as gate
from .v5_model import V5ModelConfig, build_v5_model
from .v6_labels import class_order
from .v6_property import COLUMNS as PROPERTY_COLUMNS, table_sha256
from .v6_rows import V6Vocabulary
from .v6_slot import BELIEF_COLUMNS

MODEL_SCHEMA = 'pokezero.model.v6'
OBSERVATION_CARRIERS = ('v6_slot_weights', 'v6_state', 'v6_bag')
BLOCK_REFUSAL = 'a v6 forward takes exactly the declared observation blocks'
BUSY_REFUSAL = 'a v6 model runs one forward at a time'
VOCABULARY_REFUSAL = 'the v6 vocabulary is not the one the v5 configuration names'
TABLE_REFUSAL = 'the v6 model holds another property table'


@dataclass(frozen=True)
class V6ModelConfig:
    """The v5 configuration, the admission it is built under, and the bound vocabulary (``v6_rows.bind_vocabulary``),
    which has its extension rows exactly when ``rows.universe.v1`` is declared. The vocabulary must be the one the v5
    configuration names, by size and by category identity, and the opponent classes must form one valid order."""
    base: V5ModelConfig
    admission: gate.Admission
    vocabulary: V6Vocabulary

    def __post_init__(self):
        if type(self.base) is V5ModelConfig and type(self.vocabulary) is V6Vocabulary:
            block_names = gate.require(self.admission, *gate.PURPOSES).v6_keys
            if self.vocabulary.extended != ('rows.universe.v1' in block_names):
                raise ValueError('the vocabulary has its extension rows exactly when rows.universe.v1 is declared')
            if self.base.category_vocab_size != self.vocabulary.size:
                raise ValueError(f'the v6 name embedding has {self.vocabulary.size} rows, not '
                                 f'{self.base.category_vocab_size}')
            if self.base.category_vocabulary_sha256 != self.vocabulary.category_sha256:
                raise ValueError(f'{VOCABULARY_REFUSAL}: named {self.base.category_vocabulary_sha256}, given '
                                 f'{self.vocabulary.category_sha256}')
            if 'labels.appended.v1' in block_names and not self.base.treatment:
                raise ValueError('appended label classes need an arm with auxiliary heads')
            self.opponent_classes   # refused here, not at the first loss, when an appended class repeats a plain one
            return
        raise ValueError('an exact v5 model configuration and a bound v6 vocabulary are required')

    @property
    def declaration(self):
        return self.admission.declaration

    @property
    def base_rows(self):
        return self.vocabulary.base_rows

    def property_table(self):
        """The property table of the bound vocabulary, read-only, or None when ``property.v1`` is not declared."""
        return self.vocabulary.property_table() if 'property.v1' in self.declaration.v6_keys else None

    @property
    def opponent_classes(self):
        block_names = self.declaration.v6_keys
        moves = self.declaration.v6_block('labels.appended.v1').v6_columns if 'labels.appended.v1' in block_names else ()
        return class_order(self.base.label_vocabulary, moves)

    def metadata(self):
        table = self.property_table()
        return dict(schema=MODEL_SCHEMA, base=self.base.metadata(), base_rows=self.base_rows,
                    property_table_sha256=None if table is None else table_sha256(table),
                    declaration=self.declaration.v6_payload(), declaration_sha256=self.admission.declaration_sha256,
                    catalogue_sha256=self.admission.catalogue_sha256)


def observation_blocks(declaration):
    """The declared blocks that carry observation data, in declaration order."""
    return tuple(b for b in declaration.v6_blocks if b.v6_carrier in OBSERVATION_CARRIERS)


def parameter_name(key):
    return key.replace('.', '_')


def parameter_shapes(config):
    """``{name: shape}`` of every parameter v6 adds to the v5 model (the JAX forward takes the same names)."""
    width, shapes = config.base.width, {}
    for block in config.declaration.v6_blocks:
        name = parameter_name(block.v6_key)
        if block.v6_kind == 'STATE':
            shapes[name] = (len(block.v6_columns), width)
        elif block.v6_kind == 'TABLE':
            shapes[name] = (len(PROPERTY_COLUMNS), width)
        elif block.v6_kind == 'BAG':
            shapes[name] = (len(block.v6_columns),)
        elif block.v6_kind == 'SLOT':
            shapes[name + '_down'] = (len(block.v6_columns), width, block.v6_rank)
            shapes[name + '_up'] = (block.v6_rank, width)
        elif block.v6_kind == 'LABELS':
            shapes[name + '_weight'] = (len(block.v6_columns), width)
            shapes[name + '_bias'] = (len(block.v6_columns),)
    return shapes


def check_added_tensors(state, config):
    """Every tensor v6 adds to a model's state (numpy arrays by full name; the ``v5.`` names are v5's to check),
    training-only ones included, refused unless complete, float32, of the declared shape and finite, with the property
    table of the bound vocabulary. For a loader, before it loads or drops any of them."""
    shapes, table = parameter_shapes(config), config.property_table()
    expected = {'v6.' + name for name in shapes} | (set() if table is None else {'property_table'})
    if {name for name in state if not name.startswith('v5.')} != expected:
        raise ValueError('v6 tensor keys differ from the declared architecture')
    for name in sorted(expected):
        value = state[name]
        shape = table.shape if name == 'property_table' else shapes[name[3:]]
        if type(value) is not np.ndarray or value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError('finite float32 v6 tensor shape required: ' + name)
    if table is not None and not np.array_equal(state['property_table'], table):
        raise ValueError(TABLE_REFUSAL)


def build_v6_model(config, *, enable_v6=False):
    """A v6 model with fresh v5 weights and zero-start v6 terms. The gate runs again here, and at every forward."""
    if enable_v6 is not True or type(config) is not V6ModelConfig:
        raise ValueError('explicit v6 model configuration/enablement required')
    declaration = gate.require(config.admission, *gate.PURPOSES)
    property_table = config.property_table()
    from .neural_policy import require_torch
    torch = require_torch()
    nn = torch.nn
    blocks = observation_blocks(declaration)

    class V6Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = config
            self.v5 = build_v5_model(config.base, enable_v5=True)
            self.v6 = nn.ParameterDict({name: nn.Parameter(torch.zeros(shape))
                                        for name, shape in parameter_shapes(config).items()})
            for name, value in self.v6.items():
                if name.endswith('_down'):
                    nn.init.normal_(value, std=config.base.width ** -0.5)
            if 'rows.universe.v1' in declaration.v6_keys:
                with torch.no_grad():
                    self.v5.category_embedding.weight[config.base_rows:] = 0
            self.register_buffer('property_table', None if property_table is None else torch.from_numpy(property_table.copy()))
            self._term = None   # (thread, term) between the start of a forward and its encoder
            self._running = threading.Lock()
            self.v5.encoder.register_forward_pre_hook(self._add_term)
            if 'labels.appended.v1' in declaration.v6_keys:
                self.v5.opponent_semantic_head.register_forward_hook(self._append_classes)

        def _add_term(self, module, arguments):
            x, mask = arguments
            held = self._term
            if held is None or held[0] != threading.get_ident():
                raise ValueError('the v5 part of a v6 model runs only inside the v6 forward')
            self._term = None   # taken once: no other encoder call can add it
            return x + held[1].to(x.dtype).masked_fill(~mask[..., None], 0), mask

        def _append_classes(self, module, arguments, output):
            name = parameter_name('labels.appended.v1')
            extra = nn.functional.linear(arguments[0], self.v6[name + '_weight'], self.v6[name + '_bias'])
            return torch.cat((output, extra.to(output.dtype)), dim=-1)

        def _checked(self, data, batch):
            if type(data) is not dict or set(data) != {b.v6_key for b in blocks}:
                raise ValueError(f'{BLOCK_REFUSAL}: {[b.v6_key for b in blocks]}')
            for block in blocks:
                value = data[block.v6_key]
                dtype = torch.int64 if block.v6_dtype == 'int64' else torch.float32
                if tuple(value.shape) != (batch, *block.v6_shape) or value.dtype != dtype:
                    raise ValueError(f'{BLOCK_REFUSAL}: {block.v6_key} is {dtype} {(batch, *block.v6_shape)}')
                if dtype == torch.int64:
                    if (value < 0).any() or (value >= config.base.category_vocab_size).any():
                        raise ValueError('a bag name id is a row of the vocabulary: ' + block.v6_key)
                elif not torch.isfinite(value).all():
                    raise ValueError('block values are finite: ' + block.v6_key)
                if block.v6_kind != 'SLOT':
                    outside = [t for t in range(value.shape[1]) if t not in block.v6_tokens]
                    if value[:, outside].any():
                        raise ValueError('block data outside its declared tokens: ' + block.v6_key)

        def _terms(self, ids, data):
            embedding = self.v5.category_embedding
            total = torch.zeros(ids.shape[0], ids.shape[1], config.base.width, device=ids.device)
            for block in blocks:
                name, value = parameter_name(block.v6_key), data[block.v6_key]
                if block.v6_kind == 'STATE':
                    total = total + value @ self.v6[name]
                elif block.v6_kind == 'BAG':
                    present = (value != 0).to(torch.float32)[..., None]
                    total = total + (embedding(value) * present * self.v6[name][:, None]).sum(-2)
                else:
                    tokens = list(block.v6_tokens)
                    names = embedding(ids[:, tokens][:, :, list(BELIEF_COLUMNS)])
                    pooled = torch.einsum('bskc,bskw->bscw', value, names)
                    term = torch.einsum('bscw,cwr->bsr', pooled, self.v6[name + '_down']) @ self.v6[name + '_up']
                    total = total.index_add(1, torch.tensor(tokens, device=ids.device), term.to(total.dtype))
            if self.property_table is not None:
                total = total + self.property_table[ids].sum(-2) @ self.v6[parameter_name('property.v1')]
            return total

        def forward(self, *, blocks, categorical_ids, include_auxiliary=False, **inputs):
            gate.require(config.admission, *gate.PURPOSES)
            if not self._running.acquire(blocking=False):
                raise RuntimeError(BUSY_REFUSAL)   # before anything of the running forward is touched
            try:
                batch = categorical_ids.shape[0]
                self._checked(blocks, batch)
                if (categorical_ids < 0).any() or (categorical_ids >= config.base.category_vocab_size).any():
                    raise ValueError('a name id is a row of the vocabulary')
                self._term = threading.get_ident(), self._terms(categorical_ids[:, 0], blocks)
                return self.v5(categorical_ids=categorical_ids, include_auxiliary=include_auxiliary, **inputs)
            finally:
                self._term = None
                self._running.release()

    return V6Model()


def plain_output(output, config):
    """The v5 output of a v6 output: the opponent-move logits cut to the plain classes."""
    if output.opponent_semantic_logits is None:
        return output
    count = len(config.base.label_vocabulary.opponent_classes)
    return replace(output, opponent_semantic_logits=output.opponent_semantic_logits[:, :count])
