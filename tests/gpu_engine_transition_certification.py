"""The commit whose gpu_engine/transition.py the light component covers certify as current.

Main (#1819) certified b8092a85. Integration's reviewed Fidelity A1, A2, R and B batches changed
transition.py after it. 0a3711dc is the integration commit main merged into, and the merge left
transition.py unchanged. A reviewed transition.py change moves this constant in the same pull request.
Fidelity M1 (#1926: Hyper Beam's recharge and Trick) moved it to 3a05573e, its transition.py commit.
Fidelity M2 (Perish Song, Yawn, Wrap and the residual scheduler) moved it to 7cc1d9f6, its transition.py commit.
M2's R1 (the Wrap and Yawn residual handlers traced only at their reachable positions) moved it to 703abcb8.
Fidelity WH (White Herb, Sacred Fire's thaw and Facade) merged with R1 moved it to a19958b5, the merge's transition.py;
its review fixes (Trick's received herb, fewer traced triggers) moved it to 91346285, and the B2 Trick-credit rule
to 13f76e5e. M2's R2 (the older residual handlers traced only at their reachable positions) moved it to a8c48fa7, and its
Encore stale-move clear to 7c984fe6. Transform (the copy, its reverts, the Update cure and the choice unlock) moved it to
e4fc7e8e, its last transition.py commit (whole-leaf masked selects and one faint revert at the step's end).
The damage modifiers (Silk Scarf, Twisted Spoon, Marvel Scale and Gen 3 Plus/Minus) moved it to 61b00f72.
The combined Transform + transition batch + Tier D train moves it to 87e75985: interception reveals, damage credit and ability effects.
Train B composes the damage modifiers with tape v4 and the Transform/tier-D train at 3029a7e6.
Train B's combined Stick tree moves it to b3b3b6cd: both critical call sites retain current item/species and both planners retain the Stick cut.
Train B composes retained genders, infatuation and the v6 chance tape at 766833fc.
Train B adds Forecast while preserving all prior state at 77a780c2.
The explicit wide-draw Perish side-index correction moves it to 500dcc84.
The Shed Skin composition retains that correction and adds the saved cure bank at f62255ca.
Gen 3 Toxic SwitchIn composes with the saved Shed Skin cure bank at 85abfe4f.
The device Focus Punch preparation order is bound at 1123d927.
Narrowing A adds opt-in strike callbacks while preserving the default transition at f5e0eda1.
#2046 adds the opt-in set-posterior law hooks and settlement at 447dc073.
#2087 adds Swagger's primary confusion (and Own Tempo's reveal on the device public path) at f9ab54bc.
The mechanics pin move to Showdown 24c80eef (Encore's duration, Pressure on Sleep Talk's caller, Knock Off then Trick) at d3ffbec6.
The pin move's switch-in rework (White Herb, weather and Forecast on entry, the Spikes-KO replacement queue, tied-sort timing, the sleep refund on departure) at 4b4f2b94.
The pin move's PR 3 (the Truant departure defect fix, the target's two-state Truant check, Pursuit with Destiny Bond before the win check,
the terminal infatuation and infatuation's recorded source with the simulator's Update rule) at 12d20550.
The pin move's PR 2 request law (the step's forced, replacement and requested seats from gpu_engine.request_law, and a
refused boundary invalid) at 8c48fb82; the reviewed delta from 12d20550 is declared in
tests/test_gpu_engine_request_law_transition_delta.py.
"""
CURRENT_TRANSITION = 'c940efd59d3d53793a90ad4620c03d1ff192b617'

# #2046's reveal-only Focus Punch preparation row changes the FULL writer separately.
CURRENT_FULL_EVENT_DEVICE = '447dc07351c02613005b53f4d56fea85274cc2b9'
