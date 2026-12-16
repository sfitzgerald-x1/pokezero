"""Print the sha256 of a law-off (April) Python observation for the authored production-history fixture, with the
pokezero and test fixtures found on PYTHONPATH (so the same script measures this tree and another one)."""
from dataclasses import replace
import hashlib
from pathlib import Path
import sys

# measure the tree on PYTHONPATH, never this script's own directory
if sys.path and Path(sys.path[0] or '.').resolve() == Path(__file__).resolve().parent:
    sys.path.pop(0)   # the interpreter's own entry for this script's directory; PYTHONPATH entries stay

import numpy as np

import pokezero
from pokezero.live_protocol_actor import ActorContract
from pokezero.local_showdown import LocalShowdownEnv
from pokezero.showdown import observation_from_player_state
import test_saved_player_projection
from test_saved_player_projection import ProductionHistoryTests, leads, request

APRIL_SHOWDOWN_REVISION = 'f76228a1354b5d0f307ca2d16101294ad3a2308b'
DECEMBER_SHOWDOWN_REVISION = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'

if len(sys.argv) != 3 or sys.argv[2] not in ('current', 'legacy', 'wrong-revision'):
    raise SystemExit('usage: _april_encode_digest.py <tree> <current|legacy|wrong-revision>')

expected_tree = Path(sys.argv[1]).resolve()
mode = sys.argv[2]
for label, module in (('pokezero', pokezero), ('fixture', test_saved_player_projection)):
    origin = Path(module.__file__).resolve()
    if not origin.is_relative_to(expected_tree):
        raise AssertionError(f'{label} imported from {origin}, expected under {expected_tree}')

contract = ActorContract.champion()
if contract.showdown_revision != APRIL_SHOWDOWN_REVISION:
    raise AssertionError(
        f'ActorContract.champion().showdown_revision={contract.showdown_revision!r}, '
        f'expected April pin {APRIL_SHOWDOWN_REVISION!r}'
    )
if getattr(contract, 'set_source', None) is not None:
    raise AssertionError(f'expected undeclared April champion contract, got set_source={contract.set_source!r}')
if hasattr(contract, 'switch_legality') and contract.switch_legality != 'execution':
    raise AssertionError(f'expected execution switch_legality on April contract, got {contract.switch_legality!r}')

history = ProductionHistoryTests()
history.setUp()
try:
    config = history.config
    law = getattr(config.feature_masks, 'set_posterior_law', None)
    if law is not None:
        raise AssertionError(f'expected law-off April feature masks, got set_posterior_law={law!r}')

    if mode in ('current', 'wrong-revision'):
        from _showdown_root import revision_showdown_root
        from pokezero.live_protocol_actor import require_contract_simulator_revision

        target_revision = contract.showdown_revision if mode == 'current' else DECEMBER_SHOWDOWN_REVISION
        root = history.stack.enter_context(revision_showdown_root(target_revision))
        config = replace(config, showdown_root=root, set_belief_source=True)
        env = LocalShowdownEnv(config)
        require_contract_simulator_revision(contract, env=env, context='April encode digest')
        for attr, actual in (
            ('env._simulator_revision', env._simulator_revision),
            ('env._parser.simulator_revision', env._parser.simulator_revision),
            ('env._belief_engine.simulator_revision', env._belief_engine.simulator_revision),
        ):
            if actual != APRIL_SHOWDOWN_REVISION:
                raise AssertionError(f'{attr}={actual!r}, expected April pin {APRIL_SHOWDOWN_REVISION!r}')
        provenance = f'april:{APRIL_SHOWDOWN_REVISION}'
    else:
        from pokezero import live_protocol_actor
        if hasattr(live_protocol_actor, 'require_contract_simulator_revision'):
            raise AssertionError(f'legacy mode refused for multi-revision tree {expected_tree}')
        config = replace(config, set_belief_source=True)
        env = LocalShowdownEnv(config)
        provenance = f'legacy:{APRIL_SHOWDOWN_REVISION}'

    for line in tuple(leads()) + (request('p1'),):
        env._apply_event(dict(type='stream', stream='p1' if line.startswith('|request|') else 'omniscient', lines=[line]))
        env._sync_incremental_state()
    observation = observation_from_player_state(
        env._state_for_player('p1'),
        category_vocab=config.category_vocab,
        spec=config.observation_spec,
        feature_masks=config.feature_masks,
    )
    h = hashlib.sha256()
    for name in ('numeric_features', 'categorical_ids', 'token_type_ids', 'attention_mask', 'legal_action_mask'):
        value = np.asarray(getattr(observation, name))
        h.update(name.encode() + str(value.dtype).encode() + str(value.shape).encode() + value.tobytes())
    print(f'{h.hexdigest()} set_posterior_law={law!r} provenance={provenance}', file=sys.stdout)
    print('# pokezero from', pokezero.__file__, file=sys.stderr)
    print('# fixture from', test_saved_player_projection.__file__, file=sys.stderr)
finally:
    history.doCleanups()
