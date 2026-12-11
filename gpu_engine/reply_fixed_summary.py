"""Causal fixed summaries and a zero-initialized reply-only input adapter."""
import numpy as np

FEATURES = ('switch_rate', 'switch_evidence', 'threat_stay_rate',
            'threat_evidence', 'repeat_rate', 'repeat_evidence')


def adverse_matchup(own_types, opposing_types, effectiveness):
    """Public-type threat proxy; zero is padding/unknown, not a real type.

    `effectiveness[attack, defend]` is supplied from the generation's type chart.
    Padding defenders are neutral. An unknown primary type is not evidence.
    """
    own = np.asarray(own_types, np.int64)
    other = np.asarray(opposing_types, np.int64)
    chart = np.asarray(effectiveness)
    if own.shape != other.shape or own.ndim != 2 or own.shape[1] != 2:
        raise ValueError('two public types per active required')
    if min(own.min(initial=0), other.min(initial=0)) < 0:
        raise ValueError('negative type id')
    multiplier = chart[other[:, :, None], own[:, None, :]].prod(axis=2)
    return (own[:, 0] > 0) & (other[:, 0] > 0) & ((multiplier > 1) & (other > 0)).any(axis=1)


def counters(source, replay, seat, turn, kind, label, legal, move, species, threatened):
    """Six scalars using only previous turns in a source/replay/seat group.

    The caller supplies public move/species identities, not action slots. A turn's
    updates are applied only after every feature row on that turn is written.
    Exact duplicate observations within a turn update evidence only once.
    """
    arrays = [np.asarray(a) for a in (source, replay, seat, turn, kind, label, move, species, threatened)]
    source, replay, seat, turn, kind, label, move, species, threatened = arrays
    legal = np.asarray(legal, bool)
    n = len(label)
    if any(len(a) != n for a in arrays) or legal.shape != (n, 9):
        raise ValueError('unaligned summary inputs')
    if not np.isin(seat, [0, 1]).all() or (turn < 0).any():
        raise ValueError('invalid player or turn')
    output = np.zeros((n, len(FEATURES)), np.float32)
    order = np.lexsort((np.arange(n), turn, seat, replay, source))
    duplicates = 0
    at = 0
    while at < n:
        end = at + 1
        first = order[at]
        key = (source[first], replay[first], seat[first])
        while end < n:
            j = order[end]
            if (source[j], replay[j], seat[j]) != key:
                break
            end += 1
        counts = np.zeros(3, np.int64)
        successes = np.zeros(3, np.int64)
        last_move = last_species = None
        cursor = at
        while cursor < end:
            stop = cursor + 1
            while stop < end and turn[order[stop]] == turn[order[cursor]]:
                stop += 1
            indices = order[cursor:stop]
            values = np.stack((successes / np.maximum(counts, 1), np.minimum(counts, 64) / 64), axis=1).ravel()
            output[indices] = values
            seen = set()
            previous_move, previous_species = last_move, last_species
            for i in indices:
                observation = (int(kind[i]), int(label[i]), int(move[i]), int(species[i]))
                if observation in seen:
                    duplicates += 1
                    continue
                seen.add(observation)
                full = label[i] >= 0
                switched = label[i] >= 4
                opportunity = full and legal[i, :4].any() and legal[i, 4:].any()
                if opportunity:
                    counts[0] += 1
                    successes[0] += switched
                    if threatened[i]:
                        counts[1] += 1
                        successes[1] += not switched
                if full and not switched and move[i] > 0:
                    if previous_move is not None and previous_species == species[i]:
                        counts[2] += 1
                        successes[2] += move[i] == previous_move
                    last_move, last_species = int(move[i]), int(species[i])
                else:
                    last_move = last_species = None
            cursor = stop
        at = end
    return output, {'duplicate_observations': duplicates, 'rows': n}


def build(torch):
    """Use the existing reply wrapper's hook; do not modify its trainer or views."""
    from gpu_engine.human_reply_train import build as build_reply
    HumanReply, embed_tokens = build_reply(torch)

    class Summary(torch.nn.Module):
        def __init__(self, width):
            super().__init__()
            self.to_all = torch.nn.Linear(len(FEATURES), width)
            self.to_action = torch.nn.Linear(len(FEATURES), width)
            for layer in (self.to_all, self.to_action):
                torch.nn.init.zeros_(layer.weight)
                torch.nn.init.zeros_(layer.bias)

        def forward(self, values):
            return self.to_all(values), self.to_action(values)

    def make(base, enabled):
        model = HumanReply(base, bands=True, history=False, ignore_gender=True)
        if enabled:
            model.history = Summary(base.config.embedding_dim)
        return model

    return make, embed_tokens
