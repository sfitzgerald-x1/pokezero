"""Print the sha256 of a law-off (April) Python observation for the authored production-history fixture, with the
pokezero and test fixtures found on PYTHONPATH (so the same script measures this tree and another one)."""
import hashlib
import sys
from dataclasses import replace
from pathlib import Path

# measure the tree on PYTHONPATH, never this script's own directory
if sys.path and Path(sys.path[0] or '.').resolve() == Path(__file__).resolve().parent:
    sys.path.pop(0)   # the interpreter's own entry for this script's directory; PYTHONPATH entries stay

import numpy as np

from test_saved_player_projection import ProductionHistoryTests, leads, request
from pokezero.local_showdown import LocalShowdownEnv
from pokezero.showdown import observation_from_player_state
import pokezero

history = ProductionHistoryTests(); history.setUp()
try:
    config = history.config
    env = LocalShowdownEnv(replace(config, set_belief_source=True))
    for line in tuple(leads()) + (request('p1'),):
        env._apply_event(dict(type='stream', stream='p1' if line.startswith('|request|') else 'omniscient', lines=[line]))
        env._sync_incremental_state()
    observation = observation_from_player_state(env._state_for_player('p1'), category_vocab=config.category_vocab,
                                                spec=config.observation_spec, feature_masks=config.feature_masks)
    h = hashlib.sha256()
    for name in ('numeric_features', 'categorical_ids', 'token_type_ids', 'attention_mask', 'legal_action_mask'):
        value = np.asarray(getattr(observation, name))
        h.update(name.encode() + str(value.dtype).encode() + str(value.shape).encode() + value.tobytes())
    print(h.hexdigest(), 'set_posterior_law=%r' % (getattr(config.feature_masks, 'set_posterior_law', None),),
          file=sys.stdout)
    print('# pokezero from', pokezero.__file__, file=sys.stderr)
finally:
    history.doCleanups()
