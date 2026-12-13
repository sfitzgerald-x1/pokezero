"""Lane L2 proof pack: side-condition, field, flag, intercept, singles-fail, and delayed-attack moves.

Covers 17 Gen 3 moves across 5 programme groups (G2, G8, G10, G11, X1):
  - G2:  safeguard, mist
  - G8:  focusenergy, minimize, charge, mudsport, watersport, foresight, odorsleuth, lockon, mindreader
  - G10: magiccoat, snatch
  - G11: helpinghand, followme
  - X1:  futuresight, doomdesire
"""
from gpu_engine.state_proofs.l2.loader import (
    GROUPS,
    MOVES,
    load_contracts,
    load_scenarios,
    policy_choice,
)
from gpu_engine.state_proofs.l2.coverage import (
    REQUIRED_COUNTERS,
    CoverageTracker,
    evaluate_coverage,
)

__all__ = [
    'GROUPS',
    'MOVES',
    'REQUIRED_COUNTERS',
    'CoverageTracker',
    'evaluate_coverage',
    'load_contracts',
    'load_scenarios',
    'policy_choice',
]
