"""State-proof pack for locked, stored-damage, chained, and Stockpile Gen 3 moves.

Groups:
- G4 (locked moves): Thrash, Outrage, Petal Dance, Uproar.
- G5 (stored damage / rage): Bide, Rage.
- G6 (chain flag and chain moves): Defense Curl, Rollout, Ice Ball, Fury Cutter.
- G7 (Stockpile and readers): Stockpile, Spit Up, Swallow.
"""
from gpu_engine.state_proofs.l4.contracts import (
    GROUPS,
    MOVE_GROUP,
    MOVES,
    SNAPSHOT_FIELDS_NEEDED,
    STATE_CONTRACTS,
    derive_contract,
    snapshot_fields_needed,
)
from gpu_engine.state_proofs.l4.coverage import (
    REQUIRED_RULES,
    StateCoverage,
    evaluate_move,
    required_rules,
)
from gpu_engine.state_proofs.l4.fail_closed import (
    EXEMPTIONS,
    PRECONDITION_SPECS,
    PreconditionTracker,
    build_fail_closed_contract_scenario,
    is_excluded_lane,
)
from gpu_engine.state_proofs.l4.scenarios import (
    build_all_scenarios,
    build_scenarios,
    build_state_scenarios,
    policy_choice,
    random_tape,
)

__all__ = [
    'EXEMPTIONS',
    'GROUPS',
    'MOVE_GROUP',
    'MOVES',
    'PRECONDITION_SPECS',
    'PreconditionTracker',
    'SNAPSHOT_FIELDS_NEEDED',
    'STATE_CONTRACTS',
    'REQUIRED_RULES',
    'StateCoverage',
    'build_all_scenarios',
    'build_fail_closed_contract_scenario',
    'build_scenarios',
    'build_state_scenarios',
    'derive_contract',
    'evaluate_move',
    'is_excluded_lane',
    'policy_choice',
    'random_tape',
    'required_rules',
    'snapshot_fields_needed',
]
