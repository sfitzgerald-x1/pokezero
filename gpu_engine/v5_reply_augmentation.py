"""Training-only own-bench permutations, including prepared calculator outputs.

Calculator cells remain in their canonical source order. Their learned token
outputs move with the same own/switch tokens before the transformer; no cell is
removed, approximated, or recomputed on the training accelerator.
"""

POLICY = 'own-bench-and-switch-per-update-v1'
CALC_TOKEN_ORDER = 'reply_calc_token_order'


def permute_bench(tensors, legal, labels, permutation):
    """New bench slot j contains old slot permutation[j]; do not mutate inputs."""
    import torch
    cat = tensors['categorical_ids']
    n = cat.shape[0]
    if cat.ndim != 4 or cat.shape[1:3] != (1, 29) or cat.shape[-1] <= 3:
        raise ValueError('one complete v5 observation per example required')
    if CALC_TOKEN_ORDER in tensors:
        raise ValueError('bench permutation already applied')
    if (permutation.shape != (n, 5) or permutation.dtype != torch.long
            or not torch.equal(permutation.sort(dim=1).values,
                               torch.arange(5, device=cat.device).expand(n, -1))):
        raise ValueError('one five-slot permutation per example required')
    if legal.shape != (n, 9) or labels.shape != (n,):
        raise ValueError('labels and legal masks must match observations')
    slot_ids = cat[:, 0, 17:22, 3]
    if (n and (not torch.equal(slot_ids, slot_ids[:1].expand_as(slot_ids))
               or len(torch.unique(slot_ids[0])) != 5)):
        raise ValueError('switch action ids must be fixed distinct positional ids')
    order = torch.arange(29, device=cat.device).expand(n, -1).clone()
    order[:, 2:7] = 2 + permutation
    order[:, 17:22] = 17 + permutation
    result = dict(tensors)
    for key in ('categorical_ids', 'numeric_features', 'token_type_ids', 'attention_mask'):
        value = tensors[key]
        indices = order[:, None]
        while indices.ndim < value.ndim:
            indices = indices.unsqueeze(-1)
        result[key] = value.gather(2, indices.expand_as(value))
    result['categorical_ids'][:, 0, 17:22, 3] = slot_ids
    # Prepared cells/index arrays intentionally remain canonical. The model
    # gathers their learned outputs, preserving gradients and every cell.
    result[CALC_TOKEN_ORDER] = order
    legal_out = legal.clone()
    legal_out[:, 4:] = legal[:, 4:].gather(1, permutation)
    label_out = labels.clone()
    switches = labels >= 4
    inverse = permutation.argsort(dim=1)
    label_out[switches] = 4 + inverse[switches].gather(1, (labels[switches] - 4)[:, None]).squeeze(1)
    return result, legal_out, label_out


def shuffle_bench(tensors, legal, labels):
    """Use the checkpointed Torch RNG on the same device as the minibatch."""
    import torch
    cat = tensors['categorical_ids']
    permutation = torch.rand((len(cat), 5), device=cat.device).argsort(dim=1)
    return permute_bench(tensors, legal, labels, permutation)
