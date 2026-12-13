"""First-order FP32 backward for the learner's validated V5 token-role layout."""
from itertools import groupby

import torch

from .v5_model import TOKEN_ROLES


def _role_spans():
    begin = 0
    for role, group in groupby(TOKEN_ROLES):
        end = begin + len(tuple(group))
        yield role, begin, end
        begin = end


_SPANS = tuple(_role_spans())


def validate(module):
    if (type(module) is not torch.nn.Embedding or module.padding_idx is not None
            or module.max_norm is not None or module.scale_grad_by_freq or module.sparse
            or 'forward' in vars(module) or module.weight.shape != (16, module.embedding_dim)
            or module.weight.dtype != torch.float32 or not module.weight.requires_grad or not module.weight.is_leaf
            or module.num_embeddings != 16 or len(_SPANS) != len(set(TOKEN_ROLES))
            or min(TOKEN_ROLES) < 0 or max(TOKEN_ROLES) >= module.num_embeddings):
        raise ValueError('fixed token backward requires the dense FP32 V5 role embedding without a padding index')


class FixedTokenLookup(torch.autograd.Function):
    """Trainer._bind checks the values of every index before the compiled updates."""
    @staticmethod
    def forward(ctx, weight, indices):
        if indices.dtype != torch.long or indices.ndim != 2 or indices.shape[1] != len(TOKEN_ROLES):
            raise ValueError('expected batch by token role indices')
        ctx.rows = weight.shape[0]
        return torch.nn.functional.embedding(indices, weight)

    @staticmethod
    def backward(ctx, grad):
        if grad.dtype != torch.float32 or grad.ndim != 3 or grad.shape[1] != len(TOKEN_ROLES):
            raise ValueError('expected FP32 batch by token by width gradient')
        positions = grad.sum(dim=0)
        rows = [positions.new_zeros((grad.shape[-1],))] * ctx.rows
        for role, begin, end in _SPANS:
            rows[role] = positions[begin] if end == begin + 1 else positions[begin:end].sum(dim=0)
        return torch.stack(rows), None
