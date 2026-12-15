"""The single immutable A2 registration manifest and campaign freeze binding (design v2 §4; ER §4, §5; RR §5).

Loaded by both the runner's counted entry (a2_counted) and the evaluator (a2_evaluate). It is the ONLY copy of the
frozen A2 registration constants.

Acyclic two-stage binding (ER §4):
  Stage 1 — RegistrationManifest (pokezero.a2.registration_manifest.v1):
    Enumerates every registration member with its cardinality, permitted values and full 64-hex content digest.
    Loaded strictly against an externally pinned full sha256 digest (`expected_sha256`). Any missing member, unknown
    member, None member (including any unset pending registration slot), wrong cardinality, disallowed value, or
    digest mismatch FAILS LOADING with an exact RegistrationError.code.
  Stage 2 — CampaignFreeze (pokezero.a2.campaign_freeze.v1):
    An independently rooted pre-execution document pinned externally by `freeze_id` (its full sha256). It binds
    Stage 1's `registration_sha256` and the exact permitted route matrix:
        route -> {stack_base, runner_overlay, archive_sha256, instrumentation, toolchain, runtime, bridge_exception}
    Each route's `exec_id` is the deterministic sha256 of its canonical route entry and is checked on every record.
    Tooling source NEVER embeds the final spec digest or freeze_id, so there is no hash cycle.

Bridge exception (Addendum item 8):
  When a route carries `bridge_exception`, BOTH trees (the locked launch tree and the launch-plus-one-patch tree) and
  the exact patch digest are bound in `exec_id`, labelled literally 'evidence-only instrumentation', with a named
  independent request key that is never 'boundaryRequests'.

Imports standard library and `a2_schema` only (no JAX, Torch, engine, reader or simulator module).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any

from . import a2_schema as S

# ---------------------------------------------------------------------------------------------------------------
# Schemas, patterns and closed labels.

REGISTRATION_SCHEMA = 'pokezero.a2.registration_manifest.v1'
CAMPAIGN_FREEZE_SCHEMA = 'pokezero.a2.campaign_freeze.v1'
RUN_SPEC_SCHEMA = 'pokezero.a2.run_spec.v1'
ROSTER_SCHEMA = 'pokezero.acceptance_registered_roster.v1'
A2_BRIDGE_ROSTER_SCHEMA = 'pokezero.a2.bridge_roster.v1'
P_LAWDEP_SCHEMA = 'pokezero.a2.p_lawdependent_cells.v1'
P_SETSOURCE_SCHEMA = 'pokezero.a2.p_setsource_cells.v1'
P_CUSTOM_UNION_SCHEMA = 'pokezero.a2.p_exclusion_union.v1'
DUP_SPECIES_SCHEMA = 'pokezero.a2.expected_dup_species.v2'
READOUT_MANIFEST_SCHEMA = 'pokezero.a2.manifest.v1'

BRIDGE_EXCEPTION_LABEL = 'evidence-only instrumentation'
BRIDGE_EXCEPTION_FORBIDDEN_KEY = 'boundaryRequests'
L3_RECEIPT_WORDING = 'executed at L3, with numerical identity shown at L4'

SHA256_RE = re.compile(r'^[0-9a-f]{64}$')
COMMIT_RE = re.compile(r'^[0-9a-f]{40}$')
HEX16_RE = re.compile(r'^[0-9a-f]{16}$')
PAIR_UNIT_RE = re.compile(r'^pair:([0-9]+)$')

CELL_ROLES = ('field', 'own', 'opponent', 'move_lanes', 'switch_lanes', 'actions', 'stats', 'tail')
CELL_KINDS = ('numeric', 'categorical')
ARCHES = ('x86-64', 'arm64')

# ---------------------------------------------------------------------------------------------------------------
# Address law and roster constants (the one canonical copy).

BAND_LO = 3_508_020_000
BAND_HI = 3_508_220_000
ROSTER_GAMES = 40_000
ROSTER_FIRST_GAME = 0
ROSTER_SHARDS = 10
ROSTER_PER_SHARD = 4_000
ROSTER_CHUNK = 125
ROSTER_CHUNKS_PER_SHARD = 32
SIM_SEED_BASE = 670_000_000
ENGINE_KEY_SEED = 719
ACTION_RNG_TEMPLATE = 'gpu-fidelity-actions-v1:{}'

ROSTER_SETTINGS = MappingProxyType({
    'format_id': 'gen3customgame@@@sleepclausemod',
    'full_state': True,
    'turn_cap': 200,
    'request_cap': 1000,
})

# Closed set of registered development subset IDs that may return NON_QUALIFYING when all local checks pass.
REGISTERED_DEVELOPMENT_SUBSETS = ('slice-dev', 'witness-dev', 'smoke-dev')

# Closed unit kinds and permitted routes (design v2 §1a, §1b).
UNIT_KINDS = (
    'a2_bridge', 'a2_slice', 'legal_witness', 'custom_witness', 'guard_d_only',
    'fault', 'overlay', 'nseat', 'companion', 'before_fix', 'after_fix', 'counterpart',
)
CONTROL_KINDS = ('fault', 'overlay', 'nseat', 'before_fix', 'after_fix')

UNIT_ALLOWED_ROUTES = MappingProxyType({
    'a2_bridge': ('declared',),
    'a2_slice': ('declared',),
    'legal_witness': ('declared',),
    'custom_witness': ('literal_L3', 'custom_P'),
    'guard_d_only': ('guard_d_only',),
    'fault': ('declared', 'literal_L3'),
    'overlay': ('declared', 'literal_L3'),
    'nseat': ('declared', 'literal_L3'),
    'companion': ('declared', 'literal_L3'),
    'before_fix': ('declared', 'literal_L3'),
    'after_fix': ('declared', 'literal_L3'),
    'counterpart': ('declared', 'literal_L3'),
})

# Closed route obligation matrix (design v2 §1a; ER §1.3, §6; RR §5).
ROUTE_OBLIGATIONS = MappingProxyType({
    'declared': MappingProxyType({
        'readers': ('D', 'W', 'P'),
        'comparisons': ('DW', 'PW'),
        'dw_exclusions': None,
        'pw_exclusions': 'pw_law3',
        'credit_wp': True,
    }),
    'literal_L3': MappingProxyType({
        'readers': ('D', 'W'),
        'comparisons': ('DW',),
        'dw_exclusions': None,
        'pw_exclusions': None,
        'credit_wp': False,
        'receipt_wording': L3_RECEIPT_WORDING,
    }),
    'custom_P': MappingProxyType({
        'readers': ('P',),
        'comparisons': ('PW',),
        'dw_exclusions': None,
        'pw_exclusions': 'pw_custom_union',
        'credit_wp': True,
    }),
    'guard_d_only': MappingProxyType({
        'readers': ('D',),
        'comparisons': (),
        'dw_exclusions': None,
        'pw_exclusions': None,
        'credit_wp': False,
    }),
})

# Closed expected control signatures (design v2 §1b; ER §9).
CONTROL_SIGNATURES = MappingProxyType({
    'pp_shared': MappingProxyType({
        'kind': 'fault', 'route': 'declared', 'family': 'pp', 'readers': ('D', 'W', 'P'),
        'cell': 'S-PP', 'phase': 'PR', 'outcome': 'shared_anchor_fail', 'counterpart_required': True,
    }),
    'item_shared': MappingProxyType({
        'kind': 'fault', 'route': 'declared', 'family': 'item', 'readers': ('D', 'W', 'P'),
        'cell': 'S-ITEM', 'phase': 'PR', 'outcome': 'shared_anchor_fail', 'counterpart_required': True,
    }),
    'sleep_shared': MappingProxyType({
        'kind': 'fault', 'route': 'declared', 'family': 'sleep', 'readers': ('D', 'W', 'P'),
        'cell': 'S-SLEEP', 'phase': 'PR', 'outcome': 'shared_anchor_fail', 'counterpart_required': True,
    }),
    'prior_shared': MappingProxyType({
        'kind': 'fault', 'route': 'literal_L3', 'family': 'posterior', 'readers': ('D', 'W'),
        'cell': 'law_posterior', 'phase': 'PR', 'outcome': 'shared_posterior_fail', 'counterpart_required': True,
    }),
    'pin_disjoint': MappingProxyType({
        'kind': 'fault', 'route': 'declared', 'family': 'belief_pin', 'readers': ('D', 'W', 'P'),
        'cell': 'belief_pin', 'phase': 'PR', 'outcome': 'pin_preserved_conflict_incremented',
        'counterpart_required': True,
    }),
    'overlay': MappingProxyType({
        'kind': 'overlay', 'route': 'declared', 'family': 'pp', 'readers': ('D', 'W', 'P'),
        'cell': 'S-PP', 'phase': 'PR', 'outcome': 'independent_reader_fail_with_passing_companion',
        'counterpart_required': True,
    }),
    'nseat': MappingProxyType({
        'kind': 'nseat', 'route': 'declared', 'family': 'seat', 'readers': ('D',),
        'cell': 'stage1.ownership', 'phase': 'PR', 'outcome': 'ownership_diff_on_suspended_seat',
        'counterpart_required': True,
    }),
    'before_fix': MappingProxyType({
        'kind': 'before_fix', 'route': 'declared', 'family': 'transform', 'readers': ('D', 'W', 'P'),
        'cell': 'S-PP', 'phase': 'PR', 'outcome': 'historical_regression_detected', 'counterpart_required': True,
    }),
    'after_fix': MappingProxyType({
        'kind': 'after_fix', 'route': 'declared', 'family': 'transform', 'readers': ('D', 'W', 'P'),
        'cell': 'S-PP', 'phase': 'PR', 'outcome': 'historical_regression_cleared', 'counterpart_required': True,
    }),
})

# Superseded / withdrawn bridge rules that must always fail as OLD_ROSTER_REFUSED when offered as the A2 bridge roster.
SUPERSEDED_A2_BRIDGE_RULES = frozenset({'p % 10 == 3', 'p % 25 == 3'})
SUPERSEDED_A2_BRIDGE_DIGESTS = frozenset({
    'dddf936596c285d19c2c59204126c4f297e5dc0efdfb7cfaaf7aacb5f3cac142',  # 4,000-pair parent bridge subset
})

# Exact custom-only exclusion coordinates (union minus 51-cell law-3 file).
CUSTOM_ONLY_EXCLUSION_CELLS = (
    ('field', 'numeric', 118),
    ('opponent', 'numeric', 26),
    ('opponent', 'numeric', 28),
    ('opponent', 'numeric', 53),
    ('opponent', 'numeric', 56),
)

# Required capability keys in A2-READER-CAPABILITIES.v2.json.
REQUIRED_CAPABILITY_KEYS = (
    'knocked_mark', 'item_removed', 'sleep_pending', 'sleep_rest', 'sleep_private_timer',
    'pp_real_set', 'pp_copied_slots', 'transform', 'law_held_source', 'law_prior', 'status_carry',
)

# Exact 40 registered calibration slice pairs: first 40 bridge addresses (p % 10 == 3).
SLICE_PAIRS = tuple(10 * i + 3 for i in range(40))


# ---------------------------------------------------------------------------------------------------------------
# Error type and helpers.

class RegistrationError(ValueError):
    """A manifest, roster, exclusion, seed or campaign-freeze failure with a fixed machine-readable code."""

    def __init__(self, code: str, path: str, detail: str = ''):
        super().__init__(f'{code} at {path}: {detail}' if detail else f'{code} at {path}')
        self.code = code
        self.path = path
        self.detail = str(detail)


def canonical_bytes(obj: Any) -> bytes:
    """Canonical JSON bytes (sorted keys, compact, ASCII, no NaN/Infinity)."""
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode('utf-8')


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def freeze_value(value: Any) -> Any:
    """Deeply freeze dicts -> MappingProxyType and lists/sets -> tuples."""
    if isinstance(value, MappingProxyType):
        return value
    if isinstance(value, dict):
        return MappingProxyType({k: freeze_value(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(freeze_value(v) for v in value)
    if isinstance(value, tuple):
        return tuple(freeze_value(v) for v in value)
    return value


def unfreeze_value(value: Any) -> Any:
    """Convert deeply frozen MappingProxyType/tuple back to plain JSON-serializable dicts/lists."""
    if isinstance(value, (dict, MappingProxyType)):
        return {k: unfreeze_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [unfreeze_value(v) for v in value]
    return value


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(SHA256_RE.fullmatch(value))


def _is_commit(value: Any) -> bool:
    return isinstance(value, str) and bool(COMMIT_RE.fullmatch(value))


# ---------------------------------------------------------------------------------------------------------------
# Address law and pair subsets (the one canonical implementation).

def pair_address(p: int) -> dict[str, Any]:
    """Deterministic registered address of global pair p in [0, 40_000)."""
    if not _is_int(p) or not (0 <= p < ROSTER_GAMES):
        raise RegistrationError('ADDRESS_MISMATCH', f'pair:{p}', f'pair {p!r} outside [0, {ROSTER_GAMES})')
    return {
        'team_ids': [2 * p, 2 * p + 1],
        'constructor_seeds': [BAND_LO + 2 * p, BAND_LO + 2 * p + 1],
        'simulator_seed': SIM_SEED_BASE + p,
        'action_rng': ACTION_RNG_TEMPLATE.format(p),
        'engine_key': [ENGINE_KEY_SEED, p],
    }


def addresses_sha256(pairs) -> str:
    """Canonical sha256 over [{pair, **pair_address(p)}] in sorted pair order."""
    ordered = sorted(pairs)
    return sha256_bytes(canonical_bytes([dict(pair=p, **pair_address(p)) for p in ordered]))


def a2_bridge_pairs() -> tuple[int, ...]:
    """Exact registered Branch B A2 bridge pair set: 1,600 pairs with p % 50 in {3, 23}."""
    return tuple(p for p in range(ROSTER_GAMES) if p % 50 in (3, 23))


def shard_of_pair(p: int) -> int:
    if not _is_int(p) or not (0 <= p < ROSTER_GAMES):
        raise RegistrationError('ADDRESS_MISMATCH', f'pair:{p}', f'pair {p!r} outside [0, {ROSTER_GAMES})')
    return p // ROSTER_PER_SHARD


def a2_bridge_shard_pairs(shard_id: int) -> tuple[int, ...]:
    """Exact 160 A2 bridge pairs belonging to shard `shard_id` in 0..9."""
    if not _is_int(shard_id) or not (0 <= shard_id < ROSTER_SHARDS):
        raise RegistrationError('REGISTRATION_VALUE', 'shard_id', f'shard_id {shard_id!r} outside 0..9')
    lo = shard_id * ROSTER_PER_SHARD
    hi = lo + ROSTER_PER_SHARD
    return tuple(p for p in range(lo, hi) if p % 50 in (3, 23))


def slice_pairs() -> tuple[int, ...]:
    """Exact 40 registered calibration slice pairs."""
    return SLICE_PAIRS


# ---------------------------------------------------------------------------------------------------------------
# Frozen registration constants (single source of truth).

FROZEN_CONSTANTS = freeze_value({
    'roster': {
        'path': 'registration/ACCEPTANCE-ROSTER.484d29c6.json',
        'schema': ROSTER_SCHEMA,
        'sha256': '484d29c69a35a8b9e1d8d360d49a532171f82dffd803ed3bda0c907541facf14',
        'first_game': ROSTER_FIRST_GAME,
        'games': ROSTER_GAMES,
        'constructor_range': [BAND_LO, BAND_HI],
        'addresses_sha256': 'ac5f05a720cdc0e30b6a7b5e7e92b54b40f360ca66e0381e82e878f060e70bc2',
        'parent_bridge_rule': 'p % 10 == 3',
        'parent_bridge_pairs': 4000,
        'parent_bridge_addresses_sha256': 'dddf936596c285d19c2c59204126c4f297e5dc0efdfb7cfaaf7aacb5f3cac142',
        'layout': {
            'shards': ROSTER_SHARDS,
            'per_shard': ROSTER_PER_SHARD,
            'chunk': ROSTER_CHUNK,
            'chunks_per_shard': ROSTER_CHUNKS_PER_SHARD,
        },
        'settings': dict(ROSTER_SETTINGS),
    },
    'a2_choice': {
        'record_path': 'runs/n69/A2-SLICE-CHOICE-RECORD.DRAFT-v1.md',
        'sha256': 'b6ee845acade9c2b2c7cbaf01da5249639285a91a53ac8ea370f4f435f410702',
        'amendment_sha256': '69517dee3fe9e7558d3b845aa4967cc1f8a707b5105299845cea8a6bd176c1aa',
        'branch': 'B',
        'pairs': 1600,
        'shards': 10,
        'per_shard': 160,
        'rule': 'p % 50 in {3, 23}',
        'addresses_sha256': '78f23f401b89bd044d8f5b241ef023879c2ab97f000571c4b7c5a0a63fd1bfcb',
        'floors': {
            'compared_views': 250000,
            'turn10_views': 20000,
            'seat_share': 0.45,
        },
        'disclosure': '1600_less_than_4000',
    },
    'slice': {
        'count': 40,
        'rule': 'first 40 pairs with p % 10 == 3',
        'pairs': list(SLICE_PAIRS),
        'addresses_sha256': '5ea0d65883de1de251d60d938263ee5c7a7b007571b35a8ac48e80149c603eb2',
        'excluded_from_floors': True,
    },
    'readout_manifest': {
        'schema': READOUT_MANIFEST_SCHEMA,
        'json_sha256': 'e6dab60f2a730a567630a094e971572462f9b1b5ee16369f9325a65403845aaa',
        'impl_path': 'gpu_engine/a2_manifest.py',
        'impl_sha256': 'c2f6b3c3b46f7cc5db0050e800a6289836d0594651daf8901ef481bcebdc8815',
    },
    'capabilities': {
        'path': 'gpu_engine/a2_registration/A2-READER-CAPABILITIES.v2.json',
        'sha256': 'a1781fed1ac8134bc6b564431ed5b7eb6973ba7e86ac7a9761dfe2b961b8046c',
        'required_keys': list(REQUIRED_CAPABILITY_KEYS),
    },
    'applicability': {
        'base_v1_path': 'gpu_engine/a2_applicability.py',
        'base_v1_sha256': '0364a3f83cf44b15525a247708a38b00f1ea10806fe52b8c45a6af4e220b9036',
        # Pending Captain/lead registration: fails closed while any field is None.
        'amendment_v2': {
            'rule_sha256': None,
            'impl_path': 'gpu_engine/a2_applicability_v2.py',
            'impl_sha256': None,
            'tests_path': 'tests/test_a2_applicability_v2.py',
            'tests_sha256': None,
        },
    },
    'exclusions': {
        'pw_law3': {
            'path': 'gpu_engine/a2_registration/A2-P-LAWDEP-CELLS.7a830c8f.json',
            'schema': P_LAWDEP_SCHEMA,
            'sha256': '7a830c8f5c9e2433ca5a5d3c681829f49baccbe381041774554cc655feb4afd2',
            'count': 51,
            'dw_excluded_count': 0,
            'scope': 'PW_only_law3',
        },
        'pw_custom_union': {
            'path': 'registration/A2-P-CUSTOM-EXCLUSION-UNION.15526e6c.json',
            'schema': P_CUSTOM_UNION_SCHEMA,
            'sha256': '15526e6c6e8809378217cba10b432d7ad8ca8389dd2e6800246684479899b851',
            'count': 56,
            'intersection': 51,
            'recompute_set_equality': True,
            'scope': 'PW_only_custom_witness',
            'inputs': {
                'setsource': {
                    'path': 'a2_p_setsource_cells.json',
                    'sha256': 'eb1bb05d0c512dd991b53a121f24fd89e95ec6cfe51dcd7846c5b68119a8409c',
                    'count': 56,
                },
                'lawdep': {
                    'path': 'registration/A2-P-LAWDEP-CELLS.7a830c8f.json',
                    'sha256': '7a830c8f5c9e2433ca5a5d3c681829f49baccbe381041774554cc655feb4afd2',
                    'count': 51,
                },
            },
            'custom_only': [list(c) for c in CUSTOM_ONLY_EXCLUSION_CELLS],
        },
        'duplicate_species': {
            'schema': DUP_SPECIES_SCHEMA,
            'sha256': '45da60d76d955aeb0532e446e1cff1a0630ea8a0bca062d04be27dc6c9dc6ba6',
        },
        'anchor_exclusion_reasons': {
            'S-PP': ['copied_slot'],
            'S-ITEM': ['undetermined_possession'],
            'S-SLEEP': [],
            'S-STATUS': [],
        },
    },
    'expectations_and_witnesses': {
        # Pending re-registration of A2-LEGAL-CORRECTIONS-DIGESTS-v1.txt: fail-closed slot while unset.
        'legal_corrections': {
            'digests_path': 'runs/n69/A2-LEGAL-CORRECTIONS-DIGESTS-v1.txt',
            'digests_sha256': None,
            'commit': None,
            'legality_checker_sha256': 'f8076ba173019d4d01755f06855467851b017b8ce23206ea54d6fb682ad46fee',
            'expect_files': None,
            'scenario_files': None,
        },
        'custom_witnesses': {
            'inventory_sha256': None,
            'guard_census_sha256': None,
            'expect_files': None,
            'scenario_files': None,
        },
        'guard_d_only_witnesses': {
            'inventory_sha256': None,
            'cases': None,
        },
    },
    'controls': {
        'fault_module_path': 'gpu_engine/a2_faults.py',
        'fault_module_sha256': '42bcf6f8bb7d330a491ac0b8b17984adc9b1e2ad4520ac01ba4a6090ae316601',
        'historical_patch_allowlist_sha256': None,
        'signatures': unfreeze_value(CONTROL_SIGNATURES),
    },
    'lineage_and_tables': {
        'consumed_registration_sha256': '371eb125d5f44cdb2839d31f348b527e9a3865e0f1e0bb434bc6894249034210',
        'lineage': 'randbat-24c80eef-1',
        'pin': 'sets-24c80eef',
        'pin_sha256': '67c4578deb682c708afa5e95975a766d2e57594c6c8bb203d7c122be3af10321',
        'source_hash': 'c77b19b6990ed2e5',
        'source_rows_sha256': 'b0149a82118d14cefd5f0d6635b7bf994302efd82773a7f7f10347793c68781c',
        'source_payload_sha256': '1e84efa24e93c7c1635eaf73805ad194ecb21dd419be197df6942987c3719633',
        'k1_prior_sha256': '50831535aea4028b7323da4fe8c2de1e3d4b795f30b9a434e70ac3763a05183a',
        'k1_tables_sha256': 'ab16846c8328d76aedaa1f13e34b2932ec4234e9fbc9ef9d0772fb88a96fc8ea',
        'category_vocabulary_sha256': '0c91474a53d5e5dfa8c2fcd9591ec920ca9b4390cf9c7729a457fa23b604c1f3',
        'category_vocabulary_aliases_sha256': 'f60a8e74e91ea56c29433164b6e400bc9db5ffc18f765b4883eac8206b6c24a0',
        'category_vocabulary_binding_sha256': 'd3eac3f21516f4ad6b860a0bff341e0eab3009c60a292bb40bfd65ab1cebcf91',
        'category_vocab_size': 917,
        'oov_buckets': 16,
        'label_vocabulary_sha256': 'b655b3972b2c35b4f6c9d56e2c408f9f425a46f7f89396dfe04392f441043730',
        'dex_head': '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7',
        'dex_compiled_tree_sha256': '291c46c77cf9b43193ee5888861bdc7193f2b58e91fb4b65cf07a14ef9e1c059',
        'dex_content_sha256': 'e271c3c5a730161b61a256f7746a765c06bcda247c6c517dac56c3eed17c5b54',
        'node_version': 'v22.22.2',
        'eager_xcheck_cases_sha256': '5b0cb6b9a04a15ebeecd50b35669532a9c09a6624f70728b41760d02e4d39f1f',
        'eager_xcheck_witness_entries': 13,
        'eager_xcheck_axis_cases': 21,
        'eager_xcheck_steps': 86,
        'bridge_exception_ruling_sha256': '365b4ccb68b33b0bc30b6149ba3e93a984258aa3834d56ac7c887d4dc426aaf2',
    },
    'equivalence_receipts': {
        'real_wire': {'required_games': 20, 'receipt_sha256': None},
        'eager_xcheck': {
            'cases_manifest_sha256': '5b0cb6b9a04a15ebeecd50b35669532a9c09a6624f70728b41760d02e4d39f1f',
            'required_axis_cases': 21,
            'required_steps': 86,
            'receipt_sha256': None,
        },
        'w_construction_equivalence': {
            'scope': ['a2_slice', 'legal_witness'],
            'receipt_sha256': None,
        },
        'trainer_equivalence': {
            'legs': ['leg_i', 'leg_ii'],
            'receipt_sha256': None,
        },
        'l3_to_l4_identity': {
            'spec_sha256': None,
            'specializations': None,
            'l4_literal_refusal_verified': True,
            'wording': L3_RECEIPT_WORDING,
        },
    },
    'development_subsets': list(REGISTERED_DEVELOPMENT_SUBSETS),
})

MANIFEST_TOP_FIELDS = (
    'schema', 'roster', 'a2_choice', 'slice', 'readout_manifest', 'capabilities', 'applicability',
    'exclusions', 'expectations_and_witnesses', 'controls', 'lineage_and_tables', 'equivalence_receipts',
    'development_subsets',
)


def default_template() -> dict[str, Any]:
    """Fresh mutable copy of the manifest template (pending registration slots remain None and fail closed)."""
    doc = {'schema': REGISTRATION_SCHEMA}
    doc.update(unfreeze_value(FROZEN_CONSTANTS))
    return copy.deepcopy(doc)


def manifest_field_list() -> dict[str, Any]:
    """Structured inventory of every field in the registration manifest and which slots fail closed while unset."""
    def walk(obj, prefix=''):
        out = []
        if isinstance(obj, (dict, MappingProxyType)):
            for k, v in obj.items():
                p = f'{prefix}.{k}' if prefix else k
                if isinstance(v, (dict, MappingProxyType)):
                    out.extend(walk(v, p))
                else:
                    out.append((p, 'fail_closed_slot' if v is None else 'frozen_constant'))
        return out
    tmpl = default_template()
    fields = walk(tmpl)
    return {
        'schema': REGISTRATION_SCHEMA,
        'top_level': list(MANIFEST_TOP_FIELDS),
        'fields': [{'field': p, 'kind': k} for p, k in fields],
        'fail_closed_slots': [p for p, k in fields if k == 'fail_closed_slot'],
    }


# ---------------------------------------------------------------------------------------------------------------
# Immutable manifest and freeze dataclasses.

@dataclass(frozen=True)
class RegistrationManifest:
    """Deeply immutable validated registration manifest (Stage 1 of the acyclic binding)."""
    sha256: str
    raw: MappingProxyType

    @property
    def roster(self) -> MappingProxyType:
        return self.raw['roster']

    @property
    def a2_choice(self) -> MappingProxyType:
        return self.raw['a2_choice']

    @property
    def slice(self) -> MappingProxyType:
        return self.raw['slice']

    @property
    def readout_manifest(self) -> MappingProxyType:
        return self.raw['readout_manifest']

    @property
    def capabilities(self) -> MappingProxyType:
        return self.raw['capabilities']

    @property
    def applicability(self) -> MappingProxyType:
        return self.raw['applicability']

    @property
    def exclusions(self) -> MappingProxyType:
        return self.raw['exclusions']

    @property
    def expectations_and_witnesses(self) -> MappingProxyType:
        return self.raw['expectations_and_witnesses']

    @property
    def controls(self) -> MappingProxyType:
        return self.raw['controls']

    @property
    def lineage_and_tables(self) -> MappingProxyType:
        return self.raw['lineage_and_tables']

    @property
    def equivalence_receipts(self) -> MappingProxyType:
        return self.raw['equivalence_receipts']

    @property
    def development_subsets(self) -> tuple[str, ...]:
        return self.raw['development_subsets']


@dataclass(frozen=True)
class CampaignFreeze:
    """Deeply immutable campaign manifest (Stage 2 of the acyclic binding): freeze_id -> route matrix -> exec_ids."""
    freeze_id: str
    registration_sha256: str
    routes: MappingProxyType
    exec_ids: MappingProxyType
    raw: MappingProxyType

    def exec_id_for(self, route: str) -> str:
        if route not in self.exec_ids:
            raise RegistrationError('FREEZE_ROUTE_INVALID', f'routes.{route}', f'route {route!r} not in campaign freeze')
        return self.exec_ids[route]

    def route_for_exec_id(self, exec_id: str) -> str | None:
        for route, eid in self.exec_ids.items():
            if eid == exec_id:
                return route
        return None


# ---------------------------------------------------------------------------------------------------------------
# Recursive member / cardinality / digest validation for Stage 1 (RegistrationManifest).

def _require_mapping(obj: Any, path: str, required_keys: tuple[str, ...], *, allow_extra: bool = False) -> dict:
    if obj is None:
        raise RegistrationError('REGISTRATION_NONE_MEMBER', path, 'None member refused')
    if not isinstance(obj, dict):
        raise RegistrationError('REGISTRATION_TYPE', path, f'mapping required, got {type(obj).__name__}')
    missing = [k for k in required_keys if k not in obj]
    if missing:
        raise RegistrationError('REGISTRATION_MISSING_MEMBER', f'{path}.{missing[0]}',
                                f'missing required member(s): {missing}')
    if not allow_extra:
        extra = sorted(set(obj) - set(required_keys))
        if extra:
            raise RegistrationError('REGISTRATION_UNKNOWN_MEMBER', f'{path}.{extra[0]}',
                                    f'unexpected member(s): {extra}')
    for k in required_keys:
        if obj[k] is None:
            raise RegistrationError('REGISTRATION_NONE_MEMBER', f'{path}.{k}', 'None member refused')
    return obj


def _require_sha256(value: Any, path: str, *, code: str = 'REGISTRATION_DIGEST') -> str:
    if value is None:
        raise RegistrationError('REGISTRATION_NONE_MEMBER', path, 'None digest refused')
    if not _is_sha256(value):
        raise RegistrationError(code, path, f'expected 64-hex sha256, got {value!r}')
    return value


def _require_commit(value: Any, path: str) -> str:
    if value is None:
        raise RegistrationError('REGISTRATION_NONE_MEMBER', path, 'None commit refused')
    if not _is_commit(value):
        raise RegistrationError('REGISTRATION_DIGEST', path, f'expected 40-hex commit, got {value!r}')
    return value


def _require_digest_map(value: Any, path: str, *, min_len: int = 1) -> dict[str, str]:
    if value is None:
        raise RegistrationError('REGISTRATION_NONE_MEMBER', path, 'None digest map refused')
    if not isinstance(value, dict):
        raise RegistrationError('REGISTRATION_TYPE', path, 'mapping {path: sha256} required')
    if len(value) < min_len:
        raise RegistrationError('REGISTRATION_CARDINALITY', path, f'expected at least {min_len} entries, got {len(value)}')
    for k, v in value.items():
        if not isinstance(k, str) or not k:
            raise RegistrationError('REGISTRATION_TYPE', f'{path}.{k!r}', 'non-empty string key required')
        _require_sha256(v, f'{path}.{k}')
    return value


def _assert_no_none_anywhere(obj: Any, path: str = '$') -> None:
    if obj is None:
        raise RegistrationError('REGISTRATION_NONE_MEMBER', path, 'None member refused')
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_none_anywhere(v, f'{path}.{k}')
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_no_none_anywhere(v, f'{path}[{i}]')


def _validate_roster_member(roster: dict) -> None:
    want = FROZEN_CONSTANTS['roster']
    _require_mapping(roster, 'roster', tuple(want.keys()))
    _require_sha256(roster['sha256'], 'roster.sha256', code='REGISTRATION_ROSTER_DIGEST_MISMATCH')
    if roster['sha256'] != want['sha256']:
        raise RegistrationError('REGISTRATION_ROSTER_DIGEST_MISMATCH', 'roster.sha256',
                                f"got {roster['sha256']}, expected {want['sha256']}")
    if roster['schema'] != ROSTER_SCHEMA:
        raise RegistrationError('REGISTRATION_VALUE', 'roster.schema', f"expected {ROSTER_SCHEMA!r}")
    if roster['first_game'] != ROSTER_FIRST_GAME or roster['games'] != ROSTER_GAMES:
        raise RegistrationError('REGISTRATION_CARDINALITY', 'roster.games',
                                f"expected first_game={ROSTER_FIRST_GAME}, games={ROSTER_GAMES}")
    if list(roster['constructor_range']) != [BAND_LO, BAND_HI]:
        raise RegistrationError('REGISTRATION_VALUE', 'roster.constructor_range',
                                f'expected [{BAND_LO}, {BAND_HI}]')
    if roster['addresses_sha256'] != want['addresses_sha256']:
        raise RegistrationError('REGISTRATION_ROSTER_DIGEST_MISMATCH', 'roster.addresses_sha256',
                                'full 40k addresses digest mismatch')
    if (roster['parent_bridge_rule'] != want['parent_bridge_rule']
            or roster['parent_bridge_pairs'] != want['parent_bridge_pairs']
            or roster['parent_bridge_addresses_sha256'] != want['parent_bridge_addresses_sha256']):
        raise RegistrationError('REGISTRATION_ROSTER_DIGEST_MISMATCH', 'roster.parent_bridge',
                                'parent 4,000-pair bridge metadata mismatch')
    if roster['layout'] != unfreeze_value(want['layout']) or roster['settings'] != unfreeze_value(want['settings']):
        raise RegistrationError('REGISTRATION_VALUE', 'roster.layout_or_settings',
                                'roster layout or settings differ from frozen constants')


def _validate_choice_member(choice: dict) -> None:
    want = FROZEN_CONSTANTS['a2_choice']
    _require_mapping(choice, 'a2_choice', tuple(want.keys()))
    _require_sha256(choice['sha256'], 'a2_choice.sha256', code='REGISTRATION_CHOICE_MISMATCH')
    if choice['sha256'] != want['sha256']:
        raise RegistrationError('REGISTRATION_CHOICE_MISMATCH', 'a2_choice.sha256',
                                f"got {choice['sha256']}, expected {want['sha256']}")
    if choice['amendment_sha256'] != want['amendment_sha256']:
        raise RegistrationError('REGISTRATION_CHOICE_MISMATCH', 'a2_choice.amendment_sha256',
                                'amendment digest mismatch')
    if (choice['branch'] != 'B' or choice['pairs'] != 1600 or choice['shards'] != 10
            or choice['per_shard'] != 160 or choice['rule'] != 'p % 50 in {3, 23}'
            or choice['addresses_sha256'] != want['addresses_sha256']):
        raise RegistrationError('REGISTRATION_CHOICE_MISMATCH', 'a2_choice',
                                'A2 choice must be Branch B: 1,600 pairs, p % 50 in {3, 23}, 78f23f40...')
    if choice['floors'] != unfreeze_value(want['floors']):
        raise RegistrationError('REGISTRATION_CHOICE_MISMATCH', 'a2_choice.floors',
                                'A2 bridge floors differ from registered 250000 / 20000 / 0.45')
    if choice['disclosure'] != want['disclosure']:
        raise RegistrationError('REGISTRATION_CHOICE_MISMATCH', 'a2_choice.disclosure',
                                'rare-event disclosure mismatch')


def _validate_slice_member(sl: dict) -> None:
    want = FROZEN_CONSTANTS['slice']
    _require_mapping(sl, 'slice', tuple(want.keys()))
    pairs = sl['pairs']
    if not isinstance(pairs, list) or len(pairs) != 40 or not all(_is_int(p) for p in pairs):
        raise RegistrationError('REGISTRATION_CARDINALITY', 'slice.pairs', 'expected exactly 40 integer pairs')
    if tuple(pairs) != SLICE_PAIRS or sl['count'] != 40:
        raise RegistrationError('REGISTRATION_SLICE_MISMATCH', 'slice.pairs',
                                'slice pairs differ from the registered first 40 p % 10 == 3 pairs')
    if sl['addresses_sha256'] != want['addresses_sha256'] or sl['excluded_from_floors'] is not True:
        raise RegistrationError('REGISTRATION_SLICE_MISMATCH', 'slice', 'slice digest or floor-exclusion mismatch')


def _validate_readout_and_caps(rm: dict, caps: dict, app: dict) -> None:
    want_rm = FROZEN_CONSTANTS['readout_manifest']
    _require_mapping(rm, 'readout_manifest', tuple(want_rm.keys()))
    _require_sha256(rm['json_sha256'], 'readout_manifest.json_sha256')
    _require_sha256(rm['impl_sha256'], 'readout_manifest.impl_sha256')
    if rm['schema'] != READOUT_MANIFEST_SCHEMA or rm['impl_path'] != want_rm['impl_path']:
        raise RegistrationError('REGISTRATION_VALUE', 'readout_manifest', 'readout manifest schema or path mismatch')
    if rm['json_sha256'] != want_rm['json_sha256'] or rm['impl_sha256'] != want_rm['impl_sha256']:
        raise RegistrationError('REGISTRATION_DIGEST', 'readout_manifest',
                                'readout manifest JSON or implementation digest mismatch')

    want_caps = FROZEN_CONSTANTS['capabilities']
    _require_mapping(caps, 'capabilities', tuple(want_caps.keys()))
    _require_sha256(caps['sha256'], 'capabilities.sha256')
    if caps['sha256'] != want_caps['sha256']:
        raise RegistrationError('REGISTRATION_DIGEST', 'capabilities.sha256', 'capabilities digest mismatch')
    if not isinstance(caps['required_keys'], list) or not set(REQUIRED_CAPABILITY_KEYS).issubset(set(caps['required_keys'])):
        raise RegistrationError('REGISTRATION_CARDINALITY', 'capabilities.required_keys',
                                'missing required capability keys (including status_carry)')

    want_app = FROZEN_CONSTANTS['applicability']
    _require_mapping(app, 'applicability', tuple(want_app.keys()))
    _require_sha256(app['base_v1_sha256'], 'applicability.base_v1_sha256')
    if app['base_v1_sha256'] != want_app['base_v1_sha256']:
        raise RegistrationError('REGISTRATION_DIGEST', 'applicability.base_v1_sha256', 'v1 applicability digest mismatch')
    v2 = _require_mapping(app['amendment_v2'], 'applicability.amendment_v2',
                          ('rule_sha256', 'impl_path', 'impl_sha256', 'tests_path', 'tests_sha256'))
    _require_sha256(v2['rule_sha256'], 'applicability.amendment_v2.rule_sha256')
    _require_sha256(v2['impl_sha256'], 'applicability.amendment_v2.impl_sha256')
    _require_sha256(v2['tests_sha256'], 'applicability.amendment_v2.tests_sha256')
    if v2['impl_sha256'] == want_app['base_v1_sha256']:
        raise RegistrationError('REGISTRATION_VALUE', 'applicability.amendment_v2.impl_sha256',
                                'amendment v2 cannot reuse unchanged v1 digest 0364a3f8...')


def _validate_exclusions(excl: dict) -> None:
    want = FROZEN_CONSTANTS['exclusions']
    _require_mapping(excl, 'exclusions', tuple(want.keys()))

    law3 = _require_mapping(excl['pw_law3'], 'exclusions.pw_law3', tuple(want['pw_law3'].keys()))
    if (law3['sha256'] != want['pw_law3']['sha256'] or law3['count'] != 51
            or law3['dw_excluded_count'] != 0 or law3['scope'] != 'PW_only_law3'):
        raise RegistrationError('REGISTRATION_EXCLUSION_MISMATCH', 'exclusions.pw_law3',
                                'PW law-3 exclusion must be 51 cells 7a830c8f..., PW only, 0 DW exclusions')

    cu = _require_mapping(excl['pw_custom_union'], 'exclusions.pw_custom_union', tuple(want['pw_custom_union'].keys()))
    if (cu['sha256'] != want['pw_custom_union']['sha256'] or cu['count'] != 56
            or cu['intersection'] != 51 or cu['recompute_set_equality'] is not True
            or cu['scope'] != 'PW_only_custom_witness'):
        raise RegistrationError('REGISTRATION_EXCLUSION_MISMATCH', 'exclusions.pw_custom_union',
                                'custom union exclusion must be 56 cells 15526e6c..., intersection 51, set-equality checked')
    inp = _require_mapping(cu['inputs'], 'exclusions.pw_custom_union.inputs', ('setsource', 'lawdep'))
    ss = _require_mapping(inp['setsource'], 'exclusions.pw_custom_union.inputs.setsource', ('path', 'sha256', 'count'))
    ld = _require_mapping(inp['lawdep'], 'exclusions.pw_custom_union.inputs.lawdep', ('path', 'sha256', 'count'))
    if ss['sha256'] != want['pw_custom_union']['inputs']['setsource']['sha256'] or ss['count'] != 56:
        raise RegistrationError('REGISTRATION_EXCLUSION_MISMATCH', 'exclusions.pw_custom_union.inputs.setsource',
                                'setsource input digest/count mismatch')
    if ld['sha256'] != want['pw_custom_union']['inputs']['lawdep']['sha256'] or ld['count'] != 51:
        raise RegistrationError('REGISTRATION_EXCLUSION_MISMATCH', 'exclusions.pw_custom_union.inputs.lawdep',
                                'lawdep input digest/count mismatch')
    got_custom_only = {tuple(c) for c in cu['custom_only']} if isinstance(cu['custom_only'], list) else set()
    if got_custom_only != set(CUSTOM_ONLY_EXCLUSION_CELLS):
        raise RegistrationError('REGISTRATION_EXCLUSION_MISMATCH', 'exclusions.pw_custom_union.custom_only',
                                'custom_only cell set mismatch')

    dup = _require_mapping(excl['duplicate_species'], 'exclusions.duplicate_species', ('schema', 'sha256'))
    if dup['schema'] != DUP_SPECIES_SCHEMA or dup['sha256'] != want['duplicate_species']['sha256']:
        raise RegistrationError('REGISTRATION_EXCLUSION_MISMATCH', 'exclusions.duplicate_species',
                                'duplicate-species expectation digest mismatch')

    if excl['anchor_exclusion_reasons'] != unfreeze_value(want['anchor_exclusion_reasons']):
        raise RegistrationError('REGISTRATION_EXCLUSION_MISMATCH', 'exclusions.anchor_exclusion_reasons',
                                'anchor exclusion reasons mismatch')


def _validate_expectations(exp: dict) -> None:
    _require_mapping(exp, 'expectations_and_witnesses',
                     ('legal_corrections', 'custom_witnesses', 'guard_d_only_witnesses'))
    lc = _require_mapping(exp['legal_corrections'], 'expectations_and_witnesses.legal_corrections',
                          ('digests_path', 'digests_sha256', 'commit', 'legality_checker_sha256',
                           'expect_files', 'scenario_files'))
    _require_sha256(lc['digests_sha256'], 'expectations_and_witnesses.legal_corrections.digests_sha256')
    _require_commit(lc['commit'], 'expectations_and_witnesses.legal_corrections.commit')
    if lc['legality_checker_sha256'] != FROZEN_CONSTANTS['expectations_and_witnesses']['legal_corrections']['legality_checker_sha256']:
        raise RegistrationError('REGISTRATION_DIGEST', 'expectations_and_witnesses.legal_corrections.legality_checker_sha256',
                                'legality checker digest mismatch')
    _require_digest_map(lc['expect_files'], 'expectations_and_witnesses.legal_corrections.expect_files', min_len=1)
    _require_digest_map(lc['scenario_files'], 'expectations_and_witnesses.legal_corrections.scenario_files', min_len=1)

    cw = _require_mapping(exp['custom_witnesses'], 'expectations_and_witnesses.custom_witnesses',
                          ('inventory_sha256', 'guard_census_sha256', 'expect_files', 'scenario_files'))
    _require_sha256(cw['inventory_sha256'], 'expectations_and_witnesses.custom_witnesses.inventory_sha256')
    _require_sha256(cw['guard_census_sha256'], 'expectations_and_witnesses.custom_witnesses.guard_census_sha256')
    _require_digest_map(cw['expect_files'], 'expectations_and_witnesses.custom_witnesses.expect_files', min_len=1)
    _require_digest_map(cw['scenario_files'], 'expectations_and_witnesses.custom_witnesses.scenario_files', min_len=1)

    gd = _require_mapping(exp['guard_d_only_witnesses'], 'expectations_and_witnesses.guard_d_only_witnesses',
                          ('inventory_sha256', 'cases'))
    _require_sha256(gd['inventory_sha256'], 'expectations_and_witnesses.guard_d_only_witnesses.inventory_sha256')
    if not isinstance(gd['cases'], list) or not gd['cases'] or not all(isinstance(c, str) and c for c in gd['cases']):
        raise RegistrationError('REGISTRATION_CARDINALITY', 'expectations_and_witnesses.guard_d_only_witnesses.cases',
                                'non-empty list of guard D-only witness case ids required')


def _validate_controls(ctrl: dict) -> None:
    want = FROZEN_CONSTANTS['controls']
    _require_mapping(ctrl, 'controls', tuple(want.keys()))
    _require_sha256(ctrl['fault_module_sha256'], 'controls.fault_module_sha256')
    if ctrl['fault_module_sha256'] != want['fault_module_sha256']:
        raise RegistrationError('REGISTRATION_DIGEST', 'controls.fault_module_sha256', 'a2_faults.py digest mismatch')
    _require_sha256(ctrl['historical_patch_allowlist_sha256'], 'controls.historical_patch_allowlist_sha256')
    sigs = _require_mapping(ctrl['signatures'], 'controls.signatures', tuple(CONTROL_SIGNATURES.keys()))
    for name, expected in CONTROL_SIGNATURES.items():
        if sigs[name] != unfreeze_value(expected):
            raise RegistrationError('REGISTRATION_VALUE', f'controls.signatures.{name}',
                                    'control signature differs from registered closed table')


def _validate_lineage(lin: dict) -> None:
    want = FROZEN_CONSTANTS['lineage_and_tables']
    _require_mapping(lin, 'lineage_and_tables', tuple(want.keys()))
    for k, expected in want.items():
        if lin[k] != unfreeze_value(expected):
            raise RegistrationError('REGISTRATION_LINEAGE_MISMATCH', f'lineage_and_tables.{k}',
                                    f'got {lin[k]!r}, expected {expected!r}')


def _validate_receipts(rc: dict) -> None:
    _require_mapping(rc, 'equivalence_receipts',
                     ('real_wire', 'eager_xcheck', 'w_construction_equivalence', 'trainer_equivalence',
                      'l3_to_l4_identity'))
    rw = _require_mapping(rc['real_wire'], 'equivalence_receipts.real_wire', ('required_games', 'receipt_sha256'))
    if rw['required_games'] != 20:
        raise RegistrationError('REGISTRATION_CARDINALITY', 'equivalence_receipts.real_wire.required_games', '20 games required')
    _require_sha256(rw['receipt_sha256'], 'equivalence_receipts.real_wire.receipt_sha256')

    ex = _require_mapping(rc['eager_xcheck'], 'equivalence_receipts.eager_xcheck',
                          ('cases_manifest_sha256', 'required_axis_cases', 'required_steps', 'receipt_sha256'))
    want_ex = FROZEN_CONSTANTS['equivalence_receipts']['eager_xcheck']
    if (ex['cases_manifest_sha256'] != want_ex['cases_manifest_sha256']
            or ex['required_axis_cases'] != 21 or ex['required_steps'] != 86):
        raise RegistrationError('REGISTRATION_CARDINALITY', 'equivalence_receipts.eager_xcheck',
                                'eager cross-check must bind 21 cases, 86 steps, manifest 5b0cb6b9...')
    _require_sha256(ex['receipt_sha256'], 'equivalence_receipts.eager_xcheck.receipt_sha256')

    weq = _require_mapping(rc['w_construction_equivalence'], 'equivalence_receipts.w_construction_equivalence',
                           ('scope', 'receipt_sha256'))
    if set(weq['scope']) != {'a2_slice', 'legal_witness'}:
        raise RegistrationError('REGISTRATION_VALUE', 'equivalence_receipts.w_construction_equivalence.scope',
                                'scope must be a2_slice and legal_witness')
    _require_sha256(weq['receipt_sha256'], 'equivalence_receipts.w_construction_equivalence.receipt_sha256')

    teq = _require_mapping(rc['trainer_equivalence'], 'equivalence_receipts.trainer_equivalence',
                           ('legs', 'receipt_sha256'))
    if set(teq['legs']) != {'leg_i', 'leg_ii'}:
        raise RegistrationError('REGISTRATION_VALUE', 'equivalence_receipts.trainer_equivalence.legs',
                                'trainer equivalence must bind leg_i and leg_ii')
    _require_sha256(teq['receipt_sha256'], 'equivalence_receipts.trainer_equivalence.receipt_sha256')

    l3 = _require_mapping(rc['l3_to_l4_identity'], 'equivalence_receipts.l3_to_l4_identity',
                          ('spec_sha256', 'specializations', 'l4_literal_refusal_verified', 'wording'))
    _require_sha256(l3['spec_sha256'], 'equivalence_receipts.l3_to_l4_identity.spec_sha256')
    _require_digest_map(l3['specializations'], 'equivalence_receipts.l3_to_l4_identity.specializations', min_len=1)
    if l3['l4_literal_refusal_verified'] is not True:
        raise RegistrationError('REGISTRATION_VALUE', 'equivalence_receipts.l3_to_l4_identity.l4_literal_refusal_verified',
                                'L4 literal refusal verification must be true')
    if l3['wording'] != L3_RECEIPT_WORDING:
        raise RegistrationError('REGISTRATION_VALUE', 'equivalence_receipts.l3_to_l4_identity.wording',
                                f'expected exact wording {L3_RECEIPT_WORDING!r}')


def validate_registration(doc: Any, *, sha256: str | None = None) -> RegistrationManifest:
    """Validate a complete registration manifest dict (fail-closed on any missing/None/mismatched member)."""
    _require_mapping(doc, '$', MANIFEST_TOP_FIELDS)
    if doc['schema'] != REGISTRATION_SCHEMA:
        raise RegistrationError('REGISTRATION_SCHEMA', '$.schema', f"expected {REGISTRATION_SCHEMA!r}, got {doc['schema']!r}")
    _assert_no_none_anywhere(doc, '$')
    _validate_roster_member(doc['roster'])
    _validate_choice_member(doc['a2_choice'])
    _validate_slice_member(doc['slice'])
    _validate_readout_and_caps(doc['readout_manifest'], doc['capabilities'], doc['applicability'])
    _validate_exclusions(doc['exclusions'])
    _validate_expectations(doc['expectations_and_witnesses'])
    _validate_controls(doc['controls'])
    _validate_lineage(doc['lineage_and_tables'])
    _validate_receipts(doc['equivalence_receipts'])
    subs = doc['development_subsets']
    if not isinstance(subs, list) or not subs or not all(isinstance(s, str) and s for s in subs):
        raise RegistrationError('REGISTRATION_CARDINALITY', 'development_subsets', 'non-empty list of subset ids required')
    if len(set(subs)) != len(subs):
        raise RegistrationError('REGISTRATION_CARDINALITY', 'development_subsets', 'duplicate subset id')
    digest = sha256 if sha256 is not None else sha256_bytes(canonical_bytes(doc))
    _require_sha256(digest, '$.sha256')
    return RegistrationManifest(sha256=digest, raw=freeze_value(copy.deepcopy(doc)))


def load_registration(path: str | Path, expected_sha256: str | None) -> RegistrationManifest:
    """Load and verify the immutable registration manifest rooted in `expected_sha256` (fail-closed)."""
    if expected_sha256 is None or not _is_sha256(expected_sha256):
        raise RegistrationError('REGISTRATION_ROOT_DIGEST_MISSING', 'expected_sha256',
                                'a full 64-hex external root digest is required to load the registration manifest')
    p = Path(path)
    try:
        blob = p.read_bytes()
    except OSError as exc:
        raise RegistrationError('REGISTRATION_UNREADABLE', str(p), str(exc)) from exc
    got_sha = sha256_bytes(blob)
    if got_sha != expected_sha256:
        raise RegistrationError('REGISTRATION_ROOT_DIGEST_MISMATCH', str(p),
                                f'file sha256 {got_sha} != expected {expected_sha256}')
    try:
        doc = S.loads(blob.decode('utf-8'))
    except (UnicodeDecodeError, ValueError, S.SchemaError) as exc:
        raise RegistrationError('REGISTRATION_UNREADABLE', str(p), str(exc)) from exc
    return validate_registration(doc, sha256=got_sha)


# ---------------------------------------------------------------------------------------------------------------
# Roster, seed and exclusion-union verifiers.

def verify_roster_file(path: str | Path, manifest: RegistrationManifest | None = None) -> dict[str, Any]:
    """Verify the registered 40,000-pair ACCEPTANCE-ROSTER.484d29c6.json on disk.

    Distinguishes an old/superseded roster (OLD_ROSTER_REFUSED) from an arbitrary wrong digest (ROSTER_DIGEST_MISMATCH).
    """
    want = manifest.roster if manifest is not None else FROZEN_CONSTANTS['roster']
    p = Path(path)
    try:
        blob = p.read_bytes()
        doc = S.loads(blob.decode('utf-8'))
    except (OSError, UnicodeDecodeError, ValueError, S.SchemaError) as exc:
        raise RegistrationError('ROSTER_DIGEST_MISMATCH', str(p), str(exc)) from exc
    got_sha = sha256_bytes(blob)
    if not isinstance(doc, dict):
        raise RegistrationError('ROSTER_DIGEST_MISMATCH', str(p), 'roster must be a JSON object')
    # Detect old/superseded rosters explicitly before generic digest mismatch:
    # different band, wrong game count, or superseded bridge rule/schema.
    if (doc.get('schema') != ROSTER_SCHEMA
            or doc.get('first_game') != ROSTER_FIRST_GAME
            or doc.get('games') != ROSTER_GAMES
            or doc.get('constructor_range') != [BAND_LO, BAND_HI]
            or (isinstance(doc.get('bridge'), dict) and doc['bridge'].get('rule') == 'p % 25 == 3')):
        raise RegistrationError('OLD_ROSTER_REFUSED', str(p),
                                f"superseded/old roster (games={doc.get('games')!r}, range={doc.get('constructor_range')!r})")
    if got_sha != want['sha256']:
        raise RegistrationError('ROSTER_DIGEST_MISMATCH', str(p),
                                f"roster sha256 {got_sha} != registered {want['sha256']}")
    if doc.get('addresses_sha256') != want['addresses_sha256']:
        raise RegistrationError('ROSTER_DIGEST_MISMATCH', str(p), 'roster addresses_sha256 mismatch')
    bridge = doc.get('bridge') or {}
    if (bridge.get('pairs') != want['parent_bridge_pairs']
            or bridge.get('rule') != want['parent_bridge_rule']
            or bridge.get('addresses_sha256') != want['parent_bridge_addresses_sha256']):
        raise RegistrationError('ROSTER_DIGEST_MISMATCH', str(p), 'roster bridge subset metadata mismatch')
    return doc


def verify_a2_bridge_roster(roster_doc: dict[str, Any], manifest: RegistrationManifest | None = None) -> None:
    """Verify an A2 bridge roster document against the registered Branch B choice (1,600 pairs, p % 50 in {3, 23})."""
    want_choice = manifest.a2_choice if manifest is not None else FROZEN_CONSTANTS['a2_choice']
    want_parent = manifest.roster if manifest is not None else FROZEN_CONSTANTS['roster']
    if not isinstance(roster_doc, dict):
        raise RegistrationError('ROSTER_DIGEST_MISMATCH', 'a2_bridge_roster', 'JSON object required')
    rule = roster_doc.get('rule')
    pairs = roster_doc.get('pairs')
    addr_sha = roster_doc.get('addresses_sha256')
    parent_sha = roster_doc.get('parent_roster_sha256')
    if (rule in SUPERSEDED_A2_BRIDGE_RULES
            or addr_sha in SUPERSEDED_A2_BRIDGE_DIGESTS
            or (pairs == 4000 and want_choice['pairs'] == 1600)):
        raise RegistrationError('OLD_ROSTER_REFUSED', 'a2_bridge_roster',
                                f'old/superseded A2 bridge roster refused (pairs={pairs!r}, rule={rule!r})')
    if parent_sha is not None and parent_sha != want_parent['sha256']:
        raise RegistrationError('OLD_ROSTER_REFUSED', 'a2_bridge_roster.parent_roster_sha256',
                                f"parent roster {parent_sha!r} != registered {want_parent['sha256']}")
    if roster_doc.get('schema') != A2_BRIDGE_ROSTER_SCHEMA:
        raise RegistrationError('ROSTER_DIGEST_MISMATCH', 'a2_bridge_roster.schema',
                                f'expected {A2_BRIDGE_ROSTER_SCHEMA!r}')
    if pairs != want_choice['pairs'] or rule != want_choice['rule']:
        raise RegistrationError('OLD_ROSTER_REFUSED', 'a2_bridge_roster',
                                f"got pairs={pairs!r} rule={rule!r}, expected {want_choice['pairs']} / {want_choice['rule']!r}")
    if addr_sha != want_choice['addresses_sha256']:
        raise RegistrationError('ROSTER_DIGEST_MISMATCH', 'a2_bridge_roster.addresses_sha256',
                                f"got {addr_sha!r}, expected {want_choice['addresses_sha256']}")


def verify_unit_seeds(unit_record: dict[str, Any], expected_pair: int | None = None) -> int:
    """Verify a bridge/slice unit's registered address AND actual constructor seeds from the pool.

    Refuses:
      - ADDRESS_MISMATCH: unit name is not 'pair:<p>' or unit['address'] != pair_address(p)
      - CONSTRUCTOR_SEEDS_MISSING: unit['constructor_seeds'] is missing/None
      - POOL_SEED_MISMATCH: actual unit['constructor_seeds'] != pair_address(p)['constructor_seeds'] (e.g. shifted by 1)
    """
    unit_name = unit_record.get('unit')
    m = PAIR_UNIT_RE.fullmatch(unit_name) if isinstance(unit_name, str) else None
    if not m:
        raise RegistrationError('ADDRESS_MISMATCH', str(unit_name), 'expected unit name pair:<int>')
    pair = int(m.group(1))
    if expected_pair is not None and pair != expected_pair:
        raise RegistrationError('ADDRESS_MISMATCH', unit_name, f'pair {pair} != expected {expected_pair}')
    expected_addr = pair_address(pair)
    if unit_record.get('address') != expected_addr:
        raise RegistrationError('ADDRESS_MISMATCH', unit_name,
                                f"recorded address {unit_record.get('address')!r} != registered {expected_addr!r}")
    actual_seeds = unit_record.get('constructor_seeds')
    if actual_seeds is None:
        raise RegistrationError('CONSTRUCTOR_SEEDS_MISSING', unit_name,
                                'actual pool constructor_seeds are required in counted runs')
    if (not isinstance(actual_seeds, list) or len(actual_seeds) != 2
            or not all(_is_int(s) for s in actual_seeds)):
        raise RegistrationError('POOL_SEED_MISMATCH', unit_name, f'malformed constructor_seeds {actual_seeds!r}')
    want_seeds = expected_addr['constructor_seeds']
    if actual_seeds != want_seeds:
        raise RegistrationError('POOL_SEED_MISMATCH', unit_name,
                                f'actual constructor_seeds {actual_seeds} != registered {want_seeds}')
    return pair


def parse_exclusion_cells(doc: dict[str, Any]) -> frozenset[tuple[str, str, int]]:
    """Expand an exclusion file's cells into {(role, kind, column)}; supports both `column` and `columns: [lo, hi]`."""
    if not isinstance(doc, dict) or not isinstance(doc.get('cells'), list):
        raise RegistrationError('EXCLUSION_UNION_MISMATCH', 'cells', 'exclusion JSON must have a cells list')
    out: set[tuple[str, str, int]] = set()
    for i, entry in enumerate(doc['cells']):
        if not isinstance(entry, dict):
            raise RegistrationError('EXCLUSION_UNION_MISMATCH', f'cells[{i}]', 'cell entry must be a dict')
        role, kind = entry.get('role'), entry.get('kind')
        if role not in CELL_ROLES or kind not in CELL_KINDS:
            raise RegistrationError('EXCLUSION_UNION_MISMATCH', f'cells[{i}]', f'invalid role/kind {role!r}/{kind!r}')
        if 'columns' in entry:
            cols = entry['columns']
            if not isinstance(cols, list) or len(cols) != 2 or not all(_is_int(c) for c in cols) or cols[0] > cols[1]:
                raise RegistrationError('EXCLUSION_UNION_MISMATCH', f'cells[{i}].columns', f'bad range {cols!r}')
            for c in range(cols[0], cols[1] + 1):
                out.add((role, kind, c))
        elif 'column' in entry:
            col = entry['column']
            if not _is_int(col) or col < 0:
                raise RegistrationError('EXCLUSION_UNION_MISMATCH', f'cells[{i}].column', f'bad column {col!r}')
            out.add((role, kind, col))
        else:
            raise RegistrationError('EXCLUSION_UNION_MISMATCH', f'cells[{i}]', 'missing column or columns')
    return frozenset(out)


def load_lawdep_cells(path: str | Path, manifest: RegistrationManifest | None = None) -> frozenset[tuple[str, str, int]]:
    """Load and digest-verify the registered 51-cell PW law-3 exclusion file (7a830c8f...)."""
    want = (manifest.exclusions['pw_law3'] if manifest is not None else FROZEN_CONSTANTS['exclusions']['pw_law3'])
    p = Path(path)
    try:
        blob = p.read_bytes()
        doc = S.loads(blob.decode('utf-8'))
    except (OSError, UnicodeDecodeError, ValueError, S.SchemaError) as exc:
        raise RegistrationError('EXCLUSION_DIGEST_MISMATCH', str(p), str(exc)) from exc
    got_sha = sha256_bytes(blob)
    if got_sha != want['sha256']:
        raise RegistrationError('EXCLUSION_DIGEST_MISMATCH', str(p),
                                f"lawdep sha256 {got_sha} != registered {want['sha256']}")
    cells = parse_exclusion_cells(doc)
    if len(cells) != want['count'] or doc.get('count') != want['count']:
        raise RegistrationError('EXCLUSION_UNION_MISMATCH', str(p),
                                f"expected {want['count']} law-3 cells, got {len(cells)}")
    return cells


def verify_custom_exclusion_union(
    union_path: str | Path,
    setsource_path: str | Path,
    lawdep_path: str | Path,
    manifest: RegistrationManifest | None = None,
    *,
    verify_digests: bool = True,
) -> frozenset[tuple[str, str, int]]:
    """Verify the custom-witness PW exclusion union (15526e6c...) by recomputing set equality from BOTH inputs.

    Checks:
      1. Content digests of union (15526e6c...), setsource (eb1bb05d...) and lawdep (7a830c8f...) when verify_digests=True.
      2. Recomputes exact coordinate-set union = cells(setsource) | cells(lawdep) and intersection = cells(setsource) & cells(lawdep).
      3. Requires exact coordinate-set EQUALITY between union_file['cells'] and recomputed union (never just a count!),
         intersection size == 51, union size == 56, and custom_only == union - lawdep == CUSTOM_ONLY_EXCLUSION_CELLS.
    """
    want = (manifest.exclusions['pw_custom_union'] if manifest is not None
            else FROZEN_CONSTANTS['exclusions']['pw_custom_union'])
    union_p, ss_p, ld_p = Path(union_path), Path(setsource_path), Path(lawdep_path)
    try:
        union_blob, ss_blob, ld_blob = union_p.read_bytes(), ss_p.read_bytes(), ld_p.read_bytes()
        union_doc = S.loads(union_blob.decode('utf-8'))
        ss_doc = S.loads(ss_blob.decode('utf-8'))
        ld_doc = S.loads(ld_blob.decode('utf-8'))
    except (OSError, UnicodeDecodeError, ValueError, S.SchemaError) as exc:
        raise RegistrationError('EXCLUSION_DIGEST_MISMATCH', str(union_p), str(exc)) from exc

    if verify_digests:
        for label, blob, expected_sha in (
            ('pw_custom_union', union_blob, want['sha256']),
            ('setsource', ss_blob, want['inputs']['setsource']['sha256']),
            ('lawdep', ld_blob, want['inputs']['lawdep']['sha256']),
        ):
            got = sha256_bytes(blob)
            if got != expected_sha:
                raise RegistrationError('EXCLUSION_DIGEST_MISMATCH', label,
                                        f'{label} sha256 {got} != registered {expected_sha}')

    union_cells = parse_exclusion_cells(union_doc)
    ss_cells = parse_exclusion_cells(ss_doc)
    ld_cells = parse_exclusion_cells(ld_doc)
    recomputed_union = ss_cells | ld_cells
    recomputed_inter = ss_cells & ld_cells
    recomputed_custom_only = recomputed_union - ld_cells

    if union_cells != recomputed_union:
        extra = sorted(union_cells - recomputed_union)[:5]
        missing = sorted(recomputed_union - union_cells)[:5]
        raise RegistrationError('EXCLUSION_UNION_MISMATCH', str(union_p),
                                f'union file cells != setsource | lawdep (extra={extra}, missing={missing})')
    if len(union_cells) != want['count'] or union_doc.get('count') != want['count']:
        raise RegistrationError('EXCLUSION_UNION_MISMATCH', str(union_p),
                                f"expected {want['count']} union cells, got {len(union_cells)}")
    if len(recomputed_inter) != want['intersection'] or union_doc.get('intersection') != want['intersection']:
        raise RegistrationError('EXCLUSION_UNION_MISMATCH', str(union_p),
                                f"expected intersection {want['intersection']}, got {len(recomputed_inter)}")
    declared_custom_only = parse_exclusion_cells({'cells': union_doc.get('custom_only', [])})
    if declared_custom_only != recomputed_custom_only or recomputed_custom_only != frozenset(CUSTOM_ONLY_EXCLUSION_CELLS):
        raise RegistrationError('EXCLUSION_UNION_MISMATCH', str(union_p),
                                'custom_only cells differ from union - lawdep or registered 5-cell set')
    return union_cells


# ---------------------------------------------------------------------------------------------------------------
# Stage 2: CampaignFreeze (freeze_id) and route-specific exec_id + bridge exception (ER §5, RR §5, Addendum 8).

def _validate_bridge_exception(be: Any, path: str, manifest: RegistrationManifest | None = None) -> dict[str, Any]:
    if not isinstance(be, dict):
        raise RegistrationError('BRIDGE_EXCEPTION_INVALID', path, 'bridge_exception must be a mapping')
    required = (
        'launch_tree_commit', 'launch_tree_sha256',
        'patched_tree_commit', 'patched_tree_sha256',
        'patch_sha256', 'ruling_sha256', 'label',
        'independent_request_key', 'byte_identical_receipt_sha256',
    )
    missing = [k for k in required if k not in be]
    if missing:
        raise RegistrationError('BRIDGE_EXCEPTION_INVALID', f'{path}.{missing[0]}',
                                f'missing bridge_exception field(s): {missing}')
    extra = sorted(set(be) - set(required))
    if extra:
        raise RegistrationError('BRIDGE_EXCEPTION_INVALID', f'{path}.{extra[0]}',
                                f'unexpected bridge_exception field(s): {extra}')
    for k in required:
        if be[k] is None:
            raise RegistrationError('BRIDGE_EXCEPTION_INVALID', f'{path}.{k}', 'None field refused')
    for k in ('launch_tree_commit', 'patched_tree_commit'):
        if not _is_commit(be[k]):
            raise RegistrationError('BRIDGE_EXCEPTION_INVALID', f'{path}.{k}', f'40-hex commit required, got {be[k]!r}')
    for k in ('launch_tree_sha256', 'patched_tree_sha256', 'patch_sha256', 'ruling_sha256',
              'byte_identical_receipt_sha256'):
        if not _is_sha256(be[k]):
            raise RegistrationError('BRIDGE_EXCEPTION_INVALID', f'{path}.{k}', f'64-hex sha256 required, got {be[k]!r}')
    if be['label'] != BRIDGE_EXCEPTION_LABEL:
        raise RegistrationError('BRIDGE_EXCEPTION_LABEL_INVALID', f'{path}.label',
                                f"bridge exception must be labelled {BRIDGE_EXCEPTION_LABEL!r}, got {be['label']!r}")
    key = be['independent_request_key']
    if not isinstance(key, str) or not key or key == BRIDGE_EXCEPTION_FORBIDDEN_KEY:
        raise RegistrationError('BRIDGE_EXCEPTION_FORBIDDEN_KEY', f'{path}.independent_request_key',
                                f'independent request key must be non-empty and never {BRIDGE_EXCEPTION_FORBIDDEN_KEY!r}')
    if be['launch_tree_commit'] == be['patched_tree_commit'] or be['launch_tree_sha256'] == be['patched_tree_sha256']:
        raise RegistrationError('BRIDGE_EXCEPTION_IDENTICAL_TREES', path,
                                'bridge_exception must bind two distinct trees (launch tree and launch+patch tree)')
    want_ruling = (manifest.lineage_and_tables['bridge_exception_ruling_sha256'] if manifest is not None
                   else FROZEN_CONSTANTS['lineage_and_tables']['bridge_exception_ruling_sha256'])
    if be['ruling_sha256'] != want_ruling:
        raise RegistrationError('BRIDGE_EXCEPTION_INVALID', f'{path}.ruling_sha256',
                                f"ruling sha256 {be['ruling_sha256']} != registered {want_ruling}")
    return be


def _validate_route_entry(route: str, entry: Any, manifest: RegistrationManifest | None = None) -> dict[str, Any]:
    path = f'routes.{route}'
    if route not in S.ROUTES:
        raise RegistrationError('FREEZE_ROUTE_INVALID', path, f'unknown route {route!r}')
    if entry is None:
        raise RegistrationError('FREEZE_NONE_FIELD', path, 'route entry cannot be None')
    if not isinstance(entry, dict):
        raise RegistrationError('FREEZE_ROUTE_INVALID', path, 'route entry must be a mapping')
    required = ('route', 'stack_base', 'runner_overlay', 'archive_sha256', 'instrumentation', 'toolchain', 'runtime')
    optional = ('bridge_exception', 'runtime_identity_sha256')
    missing = [k for k in required if k not in entry]
    if missing:
        raise RegistrationError('FREEZE_MISSING_FIELD', f'{path}.{missing[0]}', f'missing field(s): {missing}')
    extra = sorted(set(entry) - set(required) - set(optional))
    if extra:
        raise RegistrationError('FREEZE_ROUTE_INVALID', f'{path}.{extra[0]}', f'unexpected field(s): {extra}')
    for k in required:
        if entry[k] is None:
            raise RegistrationError('FREEZE_NONE_FIELD', f'{path}.{k}', 'None field refused')
    if entry['route'] != route:
        raise RegistrationError('FREEZE_ROUTE_INVALID', f'{path}.route', f"expected {route!r}, got {entry['route']!r}")
    if not _is_commit(entry['stack_base']):
        raise RegistrationError('FREEZE_ROUTE_INVALID', f'{path}.stack_base', '40-hex commit required')
    if not _is_commit(entry['runner_overlay']):
        raise RegistrationError('FREEZE_ROUTE_INVALID', f'{path}.runner_overlay', '40-hex commit required')
    if not _is_sha256(entry['archive_sha256']):
        raise RegistrationError('FREEZE_ROUTE_INVALID', f'{path}.archive_sha256', '64-hex archive sha256 required')
    instr = entry['instrumentation']
    if not isinstance(instr, dict) or not instr:
        raise RegistrationError('FREEZE_ROUTE_INVALID', f'{path}.instrumentation', 'non-empty {file: sha256} map required')
    for k, v in instr.items():
        if not isinstance(k, str) or not k or not _is_sha256(v):
            raise RegistrationError('FREEZE_ROUTE_INVALID', f'{path}.instrumentation.{k}', 'valid file->sha256 required')
    tc = entry['toolchain']
    tc_req = ('python', 'jax', 'node_version', 'node_sha256', 'backend')
    if not isinstance(tc, dict) or set(tc) != set(tc_req) or any(tc[k] is None for k in tc_req):
        raise RegistrationError('FREEZE_ROUTE_INVALID', f'{path}.toolchain', f'exact fields {tc_req} required')
    if not _is_sha256(tc['node_sha256']):
        raise RegistrationError('FREEZE_ROUTE_INVALID', f'{path}.toolchain.node_sha256', '64-hex sha256 required')
    want_lin = manifest.lineage_and_tables if manifest is not None else FROZEN_CONSTANTS['lineage_and_tables']
    if tc['node_version'] != want_lin['node_version']:
        raise RegistrationError('FREEZE_ROUTE_INVALID', f'{path}.toolchain.node_version',
                                f"expected {want_lin['node_version']!r}")
    rt = entry['runtime']
    rt_req = ('arch', 'dex_head', 'dex_compiled_tree_sha256', 'dex_content_sha256', 'consumed_registration_sha256')
    if not isinstance(rt, dict) or set(rt) != set(rt_req) or any(rt[k] is None for k in rt_req):
        raise RegistrationError('FREEZE_ROUTE_INVALID', f'{path}.runtime', f'exact fields {rt_req} required')
    if rt['arch'] not in ARCHES:
        raise RegistrationError('FREEZE_ROUTE_INVALID', f'{path}.runtime.arch', f'arch must be in {ARCHES}')
    if (rt['dex_head'] != want_lin['dex_head']
            or rt['dex_compiled_tree_sha256'] != want_lin['dex_compiled_tree_sha256']
            or rt['dex_content_sha256'] != want_lin['dex_content_sha256']
            or rt['consumed_registration_sha256'] != want_lin['consumed_registration_sha256']):
        raise RegistrationError('FREEZE_ROUTE_INVALID', f'{path}.runtime',
                                'runtime dex or consumed_registration digests do not match frozen lineage')
    if entry.get('bridge_exception') is not None:
        _validate_bridge_exception(entry['bridge_exception'], f'{path}.bridge_exception', manifest=manifest)
    if entry.get('runtime_identity_sha256') is not None and not _is_sha256(entry['runtime_identity_sha256']):
        raise RegistrationError('FREEZE_ROUTE_INVALID', f'{path}.runtime_identity_sha256', '64-hex sha256 required')
    return entry


def compute_exec_id(route_entry: dict[str, Any]) -> str:
    """Deterministic route-specific execution identity: sha256 of canonical route entry (including bridge_exception
    and runtime_identity_sha256 when bound)."""
    optional_keys = ('bridge_exception', 'runtime_identity_sha256')
    canonical = {k: route_entry[k] for k in sorted(route_entry) if k not in optional_keys or route_entry[k] is not None}
    return sha256_bytes(canonical_bytes(canonical))


def validate_campaign_freeze(
    doc: Any,
    *,
    manifest: RegistrationManifest | None = None,
    freeze_id: str | None = None,
) -> CampaignFreeze:
    """Validate Stage 2 CampaignFreeze and derive per-route exec_ids."""
    if doc is None:
        raise RegistrationError('FREEZE_NONE_FIELD', '$', 'campaign freeze cannot be None')
    if not isinstance(doc, dict):
        raise RegistrationError('FREEZE_SCHEMA', '$', 'campaign freeze must be a JSON object')
    required = ('schema', 'registration_sha256', 'routes')
    missing = [k for k in required if k not in doc]
    if missing:
        raise RegistrationError('FREEZE_MISSING_FIELD', f'$.{missing[0]}', f'missing {missing}')
    extra = sorted(set(doc) - set(required))
    if extra:
        raise RegistrationError('FREEZE_SCHEMA', f'$.{extra[0]}', f'unexpected field(s): {extra}')
    if doc['schema'] != CAMPAIGN_FREEZE_SCHEMA:
        raise RegistrationError('FREEZE_SCHEMA', '$.schema', f"expected {CAMPAIGN_FREEZE_SCHEMA!r}")
    reg_sha = doc['registration_sha256']
    if not _is_sha256(reg_sha):
        raise RegistrationError('FREEZE_SPEC_MISMATCH', '$.registration_sha256', '64-hex registration_sha256 required')
    if manifest is not None and reg_sha != manifest.sha256:
        raise RegistrationError('FREEZE_SPEC_MISMATCH', '$.registration_sha256',
                                f'freeze binds {reg_sha}, loaded registration manifest is {manifest.sha256}')
    routes = doc['routes']
    if not isinstance(routes, dict) or not routes:
        raise RegistrationError('FREEZE_ROUTE_INVALID', '$.routes', 'non-empty route matrix required')
    exec_ids: dict[str, str] = {}
    for route, entry in sorted(routes.items()):
        _validate_route_entry(route, entry, manifest=manifest)
        exec_ids[route] = compute_exec_id(entry)
    fid = freeze_id if freeze_id is not None else sha256_bytes(canonical_bytes(doc))
    if not _is_sha256(fid):
        raise RegistrationError('FREEZE_ID_MISSING', 'freeze_id', '64-hex freeze_id required')
    return CampaignFreeze(
        freeze_id=fid,
        registration_sha256=reg_sha,
        routes=freeze_value(copy.deepcopy(routes)),
        exec_ids=freeze_value(exec_ids),
        raw=freeze_value(copy.deepcopy(doc)),
    )


def load_campaign_freeze(
    path: str | Path,
    expected_freeze_id: str | None,
    *,
    manifest: RegistrationManifest | None = None,
) -> CampaignFreeze:
    """Load Stage 2 CampaignFreeze externally rooted in `expected_freeze_id` (acyclic, never self-referential)."""
    if expected_freeze_id is None or not _is_sha256(expected_freeze_id):
        raise RegistrationError('FREEZE_ID_MISSING', 'expected_freeze_id',
                                'a full 64-hex external freeze_id is required')
    p = Path(path)
    try:
        blob = p.read_bytes()
    except OSError as exc:
        raise RegistrationError('FREEZE_UNREADABLE', str(p), str(exc)) from exc
    got_fid = sha256_bytes(blob)
    if got_fid != expected_freeze_id:
        raise RegistrationError('FREEZE_ID_MISMATCH', str(p),
                                f'campaign freeze sha256 {got_fid} != expected {expected_freeze_id}')
    try:
        doc = S.loads(blob.decode('utf-8'))
    except (UnicodeDecodeError, ValueError, S.SchemaError) as exc:
        raise RegistrationError('FREEZE_UNREADABLE', str(p), str(exc)) from exc
    return validate_campaign_freeze(doc, manifest=manifest, freeze_id=got_fid)
