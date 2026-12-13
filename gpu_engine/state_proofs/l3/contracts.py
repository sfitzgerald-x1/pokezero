"""Gen 3 interaction contracts, last_move analysis, and snapshot gaps for Lane L3 state proofs.

Covers the 12 moves aligned to the state-moves programme groups:
- G3 (move restriction): taunt, torment, disable, imprison
- G9 (residual and faint curses): nightmare, curse (Ghost-type form only), grudge
- Spite: spite
- X2 (memory moves): recycle, mirrormove, mimic, conversion2

Derived from Showdown Gen 3 data and handlers at commit 24c80eefdadc02bbcac1d3a3e69c9f89dad244f7
(data/moves.ts, data/mods/gen{8,7,6,5,4,3}/moves.ts, data/conditions.ts, data/mods/gen{4,3}/conditions.ts,
data/mods/gen3/scripts.ts, sim/pokemon.ts, sim/battle-actions.ts, sim/battle.ts, sim/side.ts).
Pure Python: no JAX, no Node.
"""
from __future__ import annotations

from gpu_engine import move_proof_contract as mc

TARGET_SIMULATOR = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
APRIL_SIMULATOR = 'f76228a1354b5d0f307ca2d16101294ad3a2308b'

GROUPS: dict[str, tuple[str, ...]] = {
    'G3': ('taunt', 'torment', 'disable', 'imprison'),
    'G9': ('nightmare', 'curse', 'grudge'),
    'Spite': ('spite',),
    'X2': ('recycle', 'mirrormove', 'mimic', 'conversion2'),
}

MOVES: tuple[str, ...] = tuple(m for group in GROUPS.values() for m in group)
MOVE_GROUP: dict[str, str] = {m: g for g, ms in GROUPS.items() for m in ms}


# ---------------------------------------------------------------------------------------------------- A3 last_move analysis

LAST_MOVE_ANALYSIS: dict[str, dict] = {
    'torment': {
        'group': 'G3',
        'simulator_field': 'pokemon.lastMove',
        'source_read': 'data/moves.ts:19732 (onDisableMove: pokemon.lastMove && pokemon.lastMove.id !== "struggle")',
        'source_write': 'sim/battle-actions.ts:348 -> sim/pokemon.ts:931 (moveUsed, outermost caller after BeforeMove & PP)',
        'cleared_by': 'sim/pokemon.ts:1564 clearVolatile (switch-out, Baton Pass, faint)',
        'engine_last_move_sufficient': True,
        'matching_leaf': 'BattleState.last_move [B,2,6]',
        'notes': (
            'Engine last_move records caller_move at transition.py:1122 (after BeforeMove/PP, including Struggle and '
            'Sleep Talk caller) and pursuit.py:106, and clears on depart (entry.py:108), Baton Pass (baton.py:43) and '
            'faint (transition.py:2989). Matches pokemon.lastMove; Torment compares by move ID and ignores Struggle.'
        ),
    },
    'disable': {
        'group': 'G3',
        'simulator_field': 'pokemon.lastMove',
        'source_read': 'data/moves.ts:3663 (onTryHit) & data/mods/gen4/moves.ts:311-325 (onStart)',
        'source_write': 'sim/battle-actions.ts:348 -> sim/pokemon.ts:931 (moveUsed)',
        'cleared_by': 'sim/pokemon.ts:1564 clearVolatile (switch-out, Baton Pass, faint)',
        'engine_last_move_sufficient': True,
        'matching_leaf': 'BattleState.last_move [B,2,6]',
        'notes': (
            'Disable checks target.lastMove !== null, lastMove.id !== "struggle", and a moveSlot with '
            'moveSlot.id === lastMove.id and pp > 0. Under Sleep Talk, lastMove is sleeptalk (the caller), matching '
            'engine last_move. Disable itself still needs new leaves for its disabled move ID and duration counter.'
        ),
    },
    'spite': {
        'group': 'Spite',
        'simulator_field': 'pokemon.lastMove',
        'source_read': 'data/mods/gen3/moves.ts:584 (onHit: target.lastMove && target.deductPP(target.lastMove.id, roll))',
        'source_write': 'sim/battle-actions.ts:348 -> sim/pokemon.ts:931 (moveUsed)',
        'cleared_by': 'sim/pokemon.ts:1564 clearVolatile (switch-out, Baton Pass, faint)',
        'engine_last_move_sufficient': True,
        'matching_leaf': 'BattleState.last_move [B,2,6]',
        'notes': (
            'Spite deducts random(2,6) PP from the slot matching target.lastMove.id (caller move under Sleep Talk; '
            'fails on null, Struggle, 0 PP, or move not in moveSlots). Note: gen3/moves.ts:583 rolls random(2,6) '
            'before checking target.lastMove.'
        ),
    },
    'mimic': {
        'group': 'X2',
        'simulator_field': 'pokemon.lastMove',
        'source_read': 'data/mods/gen4/moves.ts:885-893 (onHit: target.lastMove; rejects failmimic or already known)',
        'source_write': 'sim/battle-actions.ts:348 -> sim/pokemon.ts:931 (moveUsed)',
        'cleared_by': 'sim/pokemon.ts:1564 clearVolatile (switch-out, Baton Pass, faint)',
        'engine_last_move_sufficient': True,
        'matching_leaf': 'BattleState.last_move [B,2,6]',
        'notes': (
            'Mimic reads target.lastMove (confirmed live: Gen 3 Sleep Talk lacks failmimic per gen6/moves.ts:115, so '
            'Mimic targeting a Sleep Talk user copies Sleep Talk, NOT the called move Surf). Engine last_move suffices '
            'for the read; Mimic still needs saved-slot state (analogous to transform_moves/transform_pp) to restore '
            'baseMoveSlots on clearVolatile.'
        ),
    },
    'grudge': {
        'group': 'G9',
        'simulator_field': 'source.lastMove',
        'source_read': 'data/moves.ts:7906-7915 (onFaint: source.lastMove, zeroes matching moveSlot.pp)',
        'source_write': 'sim/battle-actions.ts:348 -> sim/pokemon.ts:931 (moveUsed)',
        'cleared_by': 'sim/pokemon.ts:1564 clearVolatile (switch-out, Baton Pass, faint)',
        'engine_last_move_sufficient': True,
        'matching_leaf': 'BattleState.last_move [B,2,6]',
        'notes': (
            'Grudge onFaint reads source.lastMove (so a Sleep Talk KO zeroes sleeptalk PP, not the called move PP). '
            'Engine last_move is written at transition.py:1122 before damage/faint, matching Showdown.'
        ),
    },
    'conversion2': {
        'group': 'X2',
        'simulator_field': 'pokemon.lastMoveUsed (and its ModifyMove-resolved .type)',
        'source_read': 'data/mods/gen3/moves.ts:142-147 (onHit: target.lastMoveUsed, attackType = id==="struggle"?"Normal":type)',
        'source_write': 'data/mods/gen3/scripts.ts:145 (useMoveInner: pokemon.lastMoveUsed = move; mutated in place by ModifyMove at :163-170)',
        'cleared_by': 'sim/pokemon.ts:1566 clearVolatile (switch-out, Baton Pass, faint)',
        'engine_last_move_sufficient': False,
        'needed_leaf': 'last_move_used_type [B,2,6] int32 (0 = none/"???", else Gen 3 type ID with Struggle mapped to Normal)',
        'notes': (
            'Engine last_move is NOT sufficient for Conversion 2 for two independent reasons: '
            '(1) Called moves: Sleep Talk / Mirror Move leave last_move (= lastMove) as the caller (Normal/Flying), '
            'whereas lastMoveUsed is overwritten inside useMoveInner with the called move (e.g. Surf -> Water); '
            '(2) Dynamic types: ModifyMove mutates move.type in place on the ActiveMove referenced by lastMoveUsed '
            '(Hidden Power -> hpType, Weather Ball -> weather-at-use type even if weather later changes, Curse -> "???" '
            'which makes Conversion 2 fail, Struggle -> "???" remapped to Normal). Storing last_move_used_type [B,2,6] '
            'at useMoveInner post-ModifyMove (cleared in depart/baton/faint) covers every Gen 3 read of lastMoveUsed.'
        ),
    },
    'mirrormove': {
        'group': 'X2',
        'simulator_field': 'pokemon.attackedBy (getLastAttackedBy) + lastAttackedBy.source.lastMove',
        'source_read': 'data/mods/gen3/moves.ts:436-440 (onHit: lastAttackedBy.source.lastMove, lastAttackedBy.move, source.hasMove)',
        'source_write': 'data/mods/gen3/scripts.ts:486 (tryMoveHit -> target.gotAttacked(move, damage, pokemon))',
        'cleared_by': 'sim/pokemon.ts:1572 clearVolatile; sim/battle.ts:1737-1744 endTurn prunes non-active sources',
        'engine_last_move_sufficient': False,
        'needed_leaf': 'last_attacked_by_move [B,2,6] int32 + last_attacked_by_source [B,2,6] int32 (foe party slot, -1 none)',
        'notes': (
            'Engine last_move supplies the lastAttackedBy.source.lastMove non-null guard, but does not record '
            'which move actually hit the target (excluding misses, Protect, immunities, and self-targeting moves, '
            'while capturing moves called via Sleep Talk that hit the target).'
        ),
    },
    'recycle': {
        'group': 'X2',
        'simulator_field': 'pokemon.lastItem',
        'source_read': 'data/moves.ts:14836-14840 (onHit: !pokemon.item && pokemon.lastItem)',
        'source_write': 'sim/pokemon.ts:1823 (eatItem), sim/pokemon.ts:1864 (useItem); NOT takeItem/Knock Off/Trick',
        'cleared_by': 'data/moves.ts:14838 (cleared on Recycle); sim/battle-actions.ts:147-150 transfers oldActive.lastItem -> incoming pokemon.lastItem on switch-in (Gen <= 4)',
        'engine_last_move_sufficient': False,
        'needed_leaf': 'last_item [B,2] int32 (side-slot active memory in Gen 3 singles due to battle-actions.ts:147-150 switch transfer, or [B,2,6] with explicit transfer)',
        'notes': (
            'In Gen 3-4, switchIn transfers oldActive.lastItem to the incoming pokemon and clears oldActive.lastItem '
            '(sim/battle-actions.ts:147-150) on voluntary switch, Baton Pass, drag, and faint replacement. '
            'Knock Off and Trick do not set lastItem.'
        ),
    },
}


# ---------------------------------------------------------------------------------------------------- Per-move contracts at 24c80eef

MOVE_CONTRACTS: dict[str, dict] = {
    'taunt': {
        'id': 'taunt',
        'group': 'G3',
        'target_commit': TARGET_SIMULATOR,
        'type': 'Dark',
        'category': 'Status',
        'accuracy': 100,
        'pp': 20,
        'target': 'normal',
        'flags': {'protect': 1, 'bypasssub': 1, 'metronome': 1},
        'state_created': {
            'kind': 'volatile',
            'name': 'taunt',
            'holder': 'target',
            'fields': ['duration'],
            'duration': 'fixed 2 (gen3/moves.ts:627; no durationCallback; no +1 when target already moved)',
            'random_roll': None,
            'residual_order': 'order 10, subOrder 15 (gen4/moves.ts:1413-1414)',
            'no_copy': False,
        },
        'restriction': {
            'moves_restricted': 'all moves with category === "Status"',
            'request_mask': 'onDisableMove marks every Status move slot disabled: true; all-Status moveset becomes Struggle ([T,F,F,F])',
            'before_move_block': 'onBeforeMove (priority 0 in Gen 3, gen3/moves.ts:632) prints cant|target|move: Taunt|<move> and returns false',
        },
        'ends_on': [
            'duration 2 expiry at residual (prints -end|target|move: Taunt|[silent], gen3/moves.ts:630)',
            'target switches out (clearVolatile)',
            'target faints (clearVolatile)',
        ],
        'fails_when': ['target already has volatile taunt', 'Protect blocks it', 'accuracy miss (Sand Veil)'],
        'interactions': {
            'encore': 'Encored into Status move + Taunt -> all slots disabled -> Struggle; same-turn faster Taunt blocks queued encored Status move via onBeforeMove',
            'choice_band': 'Choice-locked into Status move + Taunt -> Struggle; Choice-locked into damaging move -> damaging move remains legal',
            'sleep_talk': 'Sleep Talk is Status: faster Taunt blocks queued Sleep Talk after slp tick (slp priority 10 > taunt priority 0); disabled in subsequent request masks',
            'baton_pass': 'Baton Pass is Status (blocked while Taunted); faster Baton Pass switches recipient in before slower Taunt, which then Taunts recipient; noCopy is false on condition',
            'substitute': 'flags.bypasssub: 1 -> Taunt hits through Substitute',
            'struggle': 'All-Status moveset under Taunt forces Struggle on next request',
            'protect': 'flags.protect: 1 -> blocked by Protect',
            'abilities_items': 'Pressure (defender, onDeductPP -> 2 PP), Sand Veil (defender, onModifyAccuracy in sandstorm -> 80%)',
        },
        'april_vs_target_code_diff': 'None in Taunt handler; Encore interaction differs on target because Encore onStart dropped +1 duration when !willMove.',
    },
    'torment': {
        'id': 'torment',
        'group': 'G3',
        'target_commit': TARGET_SIMULATOR,
        'type': 'Dark',
        'category': 'Status',
        'accuracy': 100,
        'pp': 15,
        'target': 'normal',
        'flags': {'protect': 1, 'mirror': 1, 'bypasssub': 1, 'metronome': 1},
        'state_created': {
            'kind': 'volatile',
            'name': 'torment',
            'holder': 'target',
            'fields': [],
            'duration': 'indefinite until switch-out, Baton Pass, or faint',
            'random_roll': None,
            'residual_order': None,
            'no_copy': True,
        },
        'restriction': {
            'moves_restricted': 'pokemon.lastMove.id (if non-null and !== "struggle")',
            'request_mask': 'onDisableMove marks the slot matching pokemon.lastMove.id disabled: true; updates each turn as lastMove changes',
            'before_move_block': 'None (no onBeforeMove handler; acts exclusively via onDisableMove)',
        },
        'ends_on': [
            'target switches out (clearVolatile)',
            'target Baton Passes (noCopy: true, not copied)',
            'target faints (clearVolatile)',
        ],
        'fails_when': ['target already has volatile torment', 'Protect blocks it', 'accuracy miss (Sand Veil)'],
        'interactions': {
            'encore': 'Encore + Torment disables all 4 slots -> Struggle; after Struggle, lastMove === "struggle" so Torment disables nothing -> alternates Encored move and Struggle',
            'choice_band': 'Choice Band + Torment disables all 4 slots after first move -> Struggle -> next turn lastMove === "struggle" re-enables locked move -> alternates move and Struggle',
            'sleep_talk': 'Reads pokemon.lastMove (= sleeptalk, not the called move) -> disables Sleep Talk next turn, leaving the called move enabled',
            'baton_pass': 'noCopy: true -> Baton Pass clears Torment; recipient is not Tormented',
            'substitute': 'flags.bypasssub: 1 -> hits through Substitute',
            'struggle': 'lastMove.id === "struggle" is explicitly excluded from disabling (data/moves.ts:19732)',
            'protect': 'flags.protect: 1 -> blocked by Protect',
            'abilities_items': 'Pressure (defender, 2 PP), Sand Veil (defender, 80% in sandstorm)',
        },
        'april_vs_target_code_diff': 'None in Torment handler; Encore interaction differs on target via Encore onStart.',
    },
    'disable': {
        'id': 'disable',
        'group': 'G3',
        'target_commit': TARGET_SIMULATOR,
        'type': 'Normal',
        'category': 'Status',
        'accuracy': 55,
        'pp': 20,
        'target': 'normal',
        'flags': {'protect': 1, 'mirror': 1, 'bypasssub': 1, 'metronome': 1},
        'state_created': {
            'kind': 'volatile',
            'name': 'disable',
            'holder': 'target',
            'fields': ['move', 'duration'],
            'duration': 'random(2, 6) = 2..5 (gen3/moves.ts:208), plus +1 if !queue.willMove(pokemon) (gen4/moves.ts:308-310) -> 3..6 when target already moved',
            'random_roll': {
                'role': 'disable_duration',
                'call': 'this.random(2, 6)',
                'n_d': 'uniform 1/4 over {2, 3, 4, 5}',
                'source': 'data/mods/gen3/moves.ts:208 (compiled data/mods/gen3/moves.js)',
                'coupled': False,
            },
            'residual_order': 'gen3/moves.ts:210-211 clears Gen 4 onResidualOrder/SubOrder to undefined',
            'no_copy': True,
        },
        'restriction': {
            'moves_restricted': 'moveSlot.id === effectState.move (snapshot of target.lastMove.id at Disable start)',
            'request_mask': 'onDisableMove marks the disabled move slot disabled: true; if no other move is usable, forces Struggle',
            'before_move_block': 'onBeforeMovePriority: 7 prints cant|target|Disable|<move> and returns false if target already queued that move this turn',
        },
        'ends_on': [
            'duration expiry at residual (prints -end|target|Disable)',
            'target switches out (clearVolatile)',
            'target Baton Passes (noCopy: true)',
            'target faints (clearVolatile)',
        ],
        'fails_when': [
            'target.lastMove === null (has not moved since entry)',
            'target.lastMove.id === "struggle"',
            'target moveSlot for lastMove has pp === 0 or is absent from moveSlots (e.g. after Mimic/Transform)',
            'target already has volatile disable',
            'accuracy miss (base 55%, Compound Eyes 71%, Sand Veil 44%)',
            'Protect blocks it',
        ],
        'interactions': {
            'encore': 'Disable on the Encored move disables all slots -> Struggle (and same-turn faster Disable blocks via onBeforeMovePriority 7)',
            'choice_band': 'Disable on the Choice-locked move disables all slots -> Struggle',
            'sleep_talk': 'Targeting a Sleep Talk user disables sleeptalk (caller, not called move); conversely, Sleep Talk can still call and execute a Disabled move (useMove bypasses onBeforeMove)',
            'baton_pass': 'noCopy: true -> Baton Pass clears Disable; recipient is not Disabled',
            'substitute': 'flags.bypasssub: 1 -> hits through Substitute',
            'struggle': 'Disabling the sole usable move forces Struggle; Disable fails when target.lastMove is Struggle',
            'protect': 'flags.protect: 1 -> blocked by Protect',
            'abilities_items': 'Compound Eyes (attacker, 55->71%), Hustle (attacker, Gen 3 checks physicalTypes so Normal-type Disable drops 55->44%, gen3/abilities.ts:91-96), Pressure (defender, 2 PP), Sand Veil (defender, 55->44% in sandstorm)',
        },
        'april_vs_target_code_diff': 'data/moves.ts:3663 style-only (!target.lastMove -> target.lastMove === null); no Gen 3 behavioral diff expected in Disable itself.',
    },
    'imprison': {
        'id': 'imprison',
        'group': 'G3',
        'target_commit': TARGET_SIMULATOR,
        'type': 'Psychic',
        'category': 'Status',
        'accuracy': True,
        'pp': 10,
        'target': 'self',
        'flags': {'bypasssub': 1, 'metronome': 1},
        'state_created': {
            'kind': 'volatile',
            'name': 'imprison',
            'holder': 'self',
            'fields': ['source'],
            'duration': 'indefinite while Imprison user remains active',
            'random_roll': None,
            'residual_order': None,
            'no_copy': True,
        },
        'restriction': {
            'moves_restricted': 'every foe move whose id appears in source.moveSlots (excluding struggle)',
            'request_mask': (
                'HIDDEN-DISABLED QUIRK (data/moves.ts:9512-9514, sim/pokemon.ts:1046-1048, sim/side.ts:709-773): '
                'onFoeDisableMove calls pokemon.disableMove(id, true) (isHidden="hidden") and sets pokemon.maybeDisabled=true. '
                'In singles (isLastActive=true), activeRequest.active[0].moves keeps disabled: false with maybeDisabled: true '
                'and maybeLocked: true, so effect_probe.cjs requestMask() sees mask[i]=true! '
                'On submit: choosing a hidden-disabled move when another move is enabled throws an Invalid Choice error; '
                'when ALL moves are imprisoned (unrestricted getMoves() is empty), choosing any move silently overrides to Struggle.'
            ),
            'before_move_block': 'onFoeBeforeMovePriority: 4 prints cant|foe|move: Imprison|<move> and returns false (e.g. faster Imprison on same turn or Encore)',
        },
        'ends_on': [
            'Imprison user switches out (clearVolatile)',
            'Imprison user Baton Passes (noCopy: true)',
            'Imprison user faints (clearVolatile)',
            'NOTE: foe switching out does NOT end Imprison; it persists on the user and restricts newly switched-in foes',
        ],
        'fails_when': [
            'no active foe shares at least one move with user (gen4/moves.ts:690-697 onTryHit)',
            'user already has volatile imprison',
        ],
        'interactions': {
            'encore': 'Foe Encored into a shared move is blocked by onFoeBeforeMove on same turn, then forced to Struggle when unrestricted getMoves() is empty',
            'choice_band': 'Foe Choice-locked into a shared move has unrestricted getMoves() empty -> submitting the locked move overrides to Struggle',
            'sleep_talk': 'Sleeping foe using unshared Sleep Talk calling a shared move bypasses onFoeBeforeMove (useMove) and executes the shared move',
            'baton_pass': 'noCopy: true -> user Baton Passing clears Imprison',
            'substitute': 'Targets self + bypasssub: 1 -> succeeds and restricts a foe behind Substitute',
            'struggle': 'Struggle is excluded from Imprison (data/moves.ts:9511,9518); all-4-shared foe overrides to Struggle',
            'protect': 'Targets self -> unaffected by foe Protect',
            'abilities_items': 'None in format contract (self-targeting, accuracy: true, no snatch flag in Gen 3-4)',
        },
        'april_vs_target_code_diff': 'None in Imprison handler.',
    },
    'nightmare': {
        'id': 'nightmare',
        'group': 'G9',
        'target_commit': TARGET_SIMULATOR,
        'type': 'Ghost',
        'category': 'Status',
        'accuracy': True,
        'pp': 15,
        'target': 'normal',
        'flags': {'protect': 1, 'mirror': 1, 'metronome': 1},
        'state_created': {
            'kind': 'volatile',
            'name': 'nightmare',
            'holder': 'target',
            'fields': [],
            'duration': 'indefinite while target remains asleep and active',
            'random_roll': None,
            'residual_order': 'order 10, subOrder 7 (gen4/moves.ts:991-992): 1/4 baseMaxhp damage per residual',
            'no_copy': True,
        },
        'restriction': {
            'moves_restricted': 'None (no onDisableMove / onBeforeMove)',
            'request_mask': 'Unchanged',
            'before_move_block': 'None',
        },
        'ends_on': [
            'target wakes up / cures sleep (sim/pokemon.ts:1700,1780; gen3/conditions.ts:16 -> -end|target|Nightmare|[silent])',
            'target switches out (clearVolatile)',
            'target Baton Passes (noCopy: true)',
            'target faints (clearVolatile)',
        ],
        'fails_when': [
            'target.status !== "slp" (data/moves.ts:12720)',
            'target already has volatile nightmare',
            'target is behind Substitute (NO bypasssub flag)',
            'target uses Protect (flags.protect: 1)',
        ],
        'interactions': {
            'encore': 'No direct mask interaction; sleeping Encored target takes Nightmare residual until wake',
            'choice_band': 'No direct mask interaction; sleeping Choice target takes Nightmare residual until wake',
            'sleep_talk': 'Sleeping target using Sleep Talk stays asleep and continues taking 1/4 Nightmare residual',
            'baton_pass': 'noCopy: true -> asleep target Baton Passing via Sleep Talk does NOT pass Nightmare',
            'substitute': 'NO bypasssub flag -> blocked by Substitute (e.g. Substitute + Rest target)',
            'struggle': 'No special interaction',
            'protect': 'flags.protect: 1 -> blocked by Protect',
            'abilities_items': 'Pressure (defender, 2 PP); Ghost Status move ignores Normal type immunity (gen3/scripts.ts:220)',
        },
        'april_vs_target_code_diff': 'None in Nightmare handler.',
    },
    'curse': {
        'id': 'curse',
        'group': 'G9',
        'target_commit': TARGET_SIMULATOR,
        'scope_note': 'Ghost-type form only (engine already implements non-Ghost Curse)',
        'type': '???',
        'category': 'Status',
        'accuracy': True,
        'pp': 10,
        'target': 'normal',
        'flags': {'metronome': 1},
        'state_created': {
            'kind': 'volatile',
            'name': 'curse',
            'holder': 'target',
            'fields': ['source'],
            'duration': 'indefinite on target until target switches out or faints (survives Ghost user switching/fainting)',
            'random_roll': None,
            'residual_order': 'order 10, subOrder 8 (gen4/moves.ts:284-285): 1/4 baseMaxhp damage per residual',
            'no_copy': False,
        },
        'restriction': {
            'moves_restricted': 'None',
            'request_mask': 'Unchanged',
            'before_move_block': 'None',
        },
        'ends_on': [
            'cursed target switches out voluntarily / dragged (clearVolatile)',
            'cursed target faints (clearVolatile)',
            'NOTE: NOT ended by Baton Pass (noCopy is false -> copied to recipient!)',
            'NOTE: NOT ended when Ghost user switches out or faints (including self-KO from 50% directDamage)',
        ],
        'fails_when': [
            'target already has volatile curse (data/moves.ts:3291-3293; no 50% self-damage on fail)',
            'target has Substitute in Gen 3-4 (gen4/moves.ts:277-280 deletes volatileStatus and onHit -> no curse and no 50% self-damage)',
        ],
        'interactions': {
            'encore': 'Encored Ghost repeating Curse on already-cursed target fails without losing HP',
            'choice_band': 'Choice-locked Ghost repeating Curse on already-cursed target fails without losing HP',
            'sleep_talk': 'Sleeping Ghost calling Curse via Sleep Talk pays 50% maxHP and curses target',
            'baton_pass': 'noCopy is false -> Cursed target Baton Passing COPIES volatile curse to recipient, which takes 1/4 residual',
            'substitute': 'Gen 3-4 gen4/moves.ts:277-280 deletes volatileStatus and onHit when target has Substitute -> prints |-fail| with no curse and no 50% self-damage',
            'struggle': 'No special interaction',
            'protect': 'NO protect flag in Gen 3-4 (gen4/moves.ts:270) -> bypasses Protect!',
            'abilities_items': 'Pressure (defender, 2 PP); type "???" Status move hits Normal types',
        },
        'april_vs_target_code_diff': 'data/mods/gen4/moves.ts:276 replaced move.nonGhostTarget! with literal "self" (equivalent for non-Ghost; Ghost form unchanged).',
    },
    'grudge': {
        'id': 'grudge',
        'group': 'G9',
        'target_commit': TARGET_SIMULATOR,
        'type': 'Ghost',
        'category': 'Status',
        'accuracy': True,
        'pp': 5,
        'target': 'self',
        'flags': {'bypasssub': 1, 'metronome': 1},
        'state_created': {
            'kind': 'volatile',
            'name': 'grudge',
            'holder': 'self',
            'fields': [],
            'duration': 'until holder attempts its next move (onBeforeMovePriority: 100), switches out, or faints',
            'random_roll': None,
            'residual_order': None,
            'no_copy': False,
        },
        'restriction': {
            'moves_restricted': 'None directly; onFaint sets source moveSlot.pp = 0 for source.lastMove.id, which disables that slot in subsequent masks',
            'request_mask': 'Attacker slot with pp == 0 becomes disabled: true (or forces Struggle if Choice-locked / sole move)',
            'before_move_block': 'onBeforeMovePriority: 100 removes volatile grudge on holder before any other BeforeMove check',
        },
        'ends_on': [
            'holder attempts its next move (onBeforeMovePriority: 100 removes grudge before sleep/par/flinch/confusion)',
            'holder switches out (clearVolatile)',
            'holder faints (onFaint fires if KO was by living attacker direct non-futuremove Move; then clearVolatile)',
        ],
        'fails_when': [
            'Does NOT fail on consecutive turns: onBeforeMovePriority: 100 removes existing grudge before the second Grudge runs',
            'onFaint does NOT wipe PP if: KO is from residual/status (effectType !== "Move"), attacker also fainted (!source.hp, e.g. Explosion/recoil), source.lastMove is Struggle, or effect.flags.futuremove',
        ],
        'interactions': {
            'encore': 'Encored attacker KOing Grudge holder loses all PP of encored move -> Encore ends at residual (pp <= 0)',
            'choice_band': 'Choice-locked attacker KOing Grudge holder loses all PP of locked move -> forced to Struggle next turn',
            'sleep_talk': 'Sleeping attacker KOing Grudge holder via Sleep Talk has source.lastMove === "sleeptalk" -> Grudge zeroes Sleep Talk PP, NOT the called move PP',
            'baton_pass': 'Holder choosing Baton Pass next turn triggers onBeforeMovePriority: 100, removing grudge before Baton Pass executes (so never passed)',
            'substitute': 'Attacker behind Substitute KOing Grudge holder still gets its move PP wiped to 0',
            'struggle': 'Struggle KO has source.lastMove === "struggle" (not in moveSlots) -> no PP wiped',
            'protect': 'Targets self -> unaffected by foe Protect',
            'abilities_items': 'None in format contract (self-targeting, accuracy: true)',
        },
        'april_vs_target_code_diff': 'PROTOCOL ORDER DIFF (sim/battle-actions.ts:404-411): April prints |faint| before |-activate|...|move: Grudge|...; Target 24c80eef prints |-activate|...|move: Grudge|... BEFORE |faint|.',
    },
    'spite': {
        'id': 'spite',
        'group': 'Spite',
        'target_commit': TARGET_SIMULATOR,
        'type': 'Ghost',
        'category': 'Status',
        'accuracy': 100,
        'pp': 10,
        'target': 'normal',
        'flags': {'protect': 1, 'mirror': 1, 'bypasssub': 1, 'metronome': 1},
        'state_created': {
            'kind': 'pp_mutation',
            'name': 'none (reads target.lastMove, mutates target moveSlot.pp)',
            'holder': 'target',
            'fields': ['target.lastMove', 'target.moveSlots[k].pp'],
            'duration': 'instantaneous',
            'random_roll': {
                'role': 'spite_pp_loss',
                'call': 'this.random(2, 6)',
                'n_d': 'uniform 1/4 over {2, 3, 4, 5}',
                'source': 'data/mods/gen3/moves.ts:583 (compiled data/mods/gen3/moves.js); called BEFORE checking target.lastMove',
                'coupled': False,
            },
            'residual_order': None,
            'no_copy': None,
        },
        'restriction': {
            'moves_restricted': 'Indirectly via PP depletion: draining a slot to 0 PP disables it in subsequent request masks',
            'request_mask': 'moveSlot.pp <= 0 disables that slot (can force Struggle when Choice-locked or sole move)',
            'before_move_block': 'None',
        },
        'ends_on': ['Instantaneous PP deduction; permanent for battle (not restored by switch)'],
        'fails_when': [
            'target.lastMove === null (note: still consumes random(2,6) before returning false!)',
            'target.lastMove.id === "struggle" (deductPP returns 0)',
            'target moveSlot for lastMove already at 0 PP or absent from moveSlots',
            'Protect blocks it',
            'accuracy miss (Sand Veil)',
        ],
        'interactions': {
            'encore': 'Draining Encored move to 0 PP ends Encore early at residual (data/moves.ts:4766)',
            'choice_band': 'Draining Choice-locked move to 0 PP forces Struggle on next turn',
            'sleep_talk': 'Reads target.lastMove (= sleeptalk) -> deducts PP from sleeptalk, NOT the called move',
            'baton_pass': 'Baton Pass clears lastMove on recipient (Gen 3) -> Spite on recipient fails until it moves',
            'substitute': 'flags.bypasssub: 1 -> hits through Substitute',
            'struggle': 'Fails when target.lastMove is Struggle',
            'protect': 'flags.protect: 1 -> blocked by Protect',
            'abilities_items': 'Pressure (defender, 2 PP), Sand Veil (defender, 80% in sandstorm), Hustle (attacker, Gen 3 checks physicalTypes so Ghost-type Spite drops 100->80%, gen3/abilities.ts:91-96); Ghost Status hits Normal types',
        },
        'april_vs_target_code_diff': 'None in Spite handler.',
    },
    'recycle': {
        'id': 'recycle',
        'group': 'X2',
        'target_commit': TARGET_SIMULATOR,
        'type': 'Normal',
        'category': 'Status',
        'accuracy': True,
        'pp': 10,
        'target': 'self',
        'flags': {'metronome': 1},
        'state_created': {
            'kind': 'memory_field',
            'name': 'pokemon.lastItem',
            'holder': 'self (transferred to replacement on switch-in in Gen 3-4, sim/battle-actions.ts:147-150)',
            'fields': ['lastItem', 'item'],
            'duration': 'persists across switches (transferred to active replacement) until consumed by Recycle or overwritten by another eatItem/useItem',
            'random_roll': None,
            'residual_order': None,
            'no_copy': None,
        },
        'restriction': {
            'moves_restricted': 'None',
            'request_mask': 'Unchanged',
            'before_move_block': 'None',
        },
        'ends_on': [
            'Recycle restores the item and clears pokemon.lastItem = ""',
            'Another eatItem/useItem overwrites pokemon.lastItem',
            'NOTE (Gen 3-4 quirk, sim/battle-actions.ts:147-150): switching out or fainting transfers oldActive.lastItem to incoming pokemon.lastItem and clears oldActive.lastItem',
        ],
        'fails_when': [
            'user currently holds an item (pokemon.item truthy)',
            'user has no consumed item (!pokemon.lastItem)',
            'item was removed by Knock Off or Trick (neither sets lastItem)',
            'repeating Recycle after already restoring item',
        ],
        'interactions': {
            'encore': 'Encored into Recycle: first restores item, subsequent uses fail because pokemon.item is now non-empty',
            'choice_band': 'Holding Choice Band keeps pokemon.item non-empty -> Recycle fails',
            'sleep_talk': 'Sleeping itemless user with lastItem (e.g. consumed White Herb) calling Recycle via Sleep Talk restores item',
            'baton_pass': 'Baton Pass triggers switchIn -> Gen 3-4 transfers oldActive.lastItem to recipient, allowing recipient to Recycle it',
            'substitute': 'Targets self -> works behind Substitute',
            'struggle': 'No special interaction',
            'protect': 'Targets self -> unaffected by foe Protect',
            'abilities_items': 'Lum Berry / berries (eatItem -> sets lastItem), White Herb (useItem -> sets lastItem); Knock Off / Trick do NOT set lastItem',
        },
        'april_vs_target_code_diff': 'None in Recycle handler or battle-actions.ts:147-150 lastItem transfer; note Knock Off/Trick interaction itself changed on target (DRIFT.md #2).',
    },
    'mirrormove': {
        'id': 'mirrormove',
        'group': 'X2',
        'target_commit': TARGET_SIMULATOR,
        'type': 'Flying',
        'category': 'Status',
        'accuracy': True,
        'pp': 20,
        'target': 'self',
        'flags': {'metronome': 1, 'failencore': 1, 'nosleeptalk': 1, 'noassist': 1},
        'state_created': {
            'kind': 'memory_field',
            'name': 'pokemon.attackedBy (getLastAttackedBy)',
            'holder': 'target of foe move (the Mirror Move user)',
            'fields': ['attackedBy[].move', 'attackedBy[].source', 'source.lastMove'],
            'duration': 'until Mirror Move user switches out/faints (clearVolatile) or attacker leaves active (pruned at endTurn / source.lastMove cleared)',
            'random_roll': None,
            'residual_order': None,
            'no_copy': None,
        },
        'restriction': {
            'moves_restricted': 'None',
            'request_mask': 'Unchanged',
            'before_move_block': 'None',
        },
        'ends_on': [
            'Mirror Move user switches out / Baton Passes / faints (clearVolatile clears attackedBy)',
            'attacker switches out / faints (source.lastMove cleared immediately; attackedBy entry pruned at endTurn)',
        ],
        'fails_when': [
            'never attacked (attackedBy empty)',
            'lastAttackedBy.source.lastMove is null',
            'lastAttackedBy.move is in Gen 3 noMirror list (assist, curse, doomdesire, focuspunch, futuresight, magiccoat, metronome, mimic, mirrormove, naturepower, psychup, roleplay, sketch, sleeptalk, spikes, spitup, taunt, teeterdance, transform)',
            '!lastAttackedBy.source.hasMove(lastAttackedBy.move) (e.g. Struggle)',
            'foe move missed, was Protected, was type-immune, or was self-targeting (never reached gotAttacked)',
        ],
        'interactions': {
            'encore': 'flags.failencore: 1 -> Encore fails on a target whose lastMove is Mirror Move',
            'choice_band': 'Choice Band locks user into mirrormove (caller), NOT the mirrored move',
            'sleep_talk': 'flags.nosleeptalk: 1 -> Sleep Talk cannot pick Mirror Move; conversely, a foe attack called via Sleep Talk DOES record in attackedBy and CAN be mirrored',
            'baton_pass': 'attackedBy is NOT copied by Baton Pass (clearVolatile clears it)',
            'substitute': 'Targets self -> works behind Substitute; foe hits on user Substitute still call gotAttacked and can be mirrored',
            'struggle': 'Fails when foe used Struggle (!source.hasMove("struggle"))',
            'protect': 'User Protect blocks foe move -> gotAttacked not called -> Mirror Move fails; mirrored move itself obeys Protect',
            'abilities_items': 'Pressure (DEC vs APRIL DIFF: gen3/scripts.ts:198-209 deducts +1 extra PP from mirrormove on December when mirrored move targets Pressure foe, vs 0 extra PP on April)',
        },
        'april_vs_target_code_diff': (
            'OUTCOME + PROTOCOL DIFF (data/mods/gen3/scripts.ts:183-209): '
            '(1) Pressure deducts 2 PP total from Mirror Move on target 24c80eef vs 1 PP on April f76228a1 when calling a foe-targeting move against Pressure; '
            '(2) Protocol tag changed from |[from] Mirror Move (April) to |[from] move: Mirror Move (target).'
        ),
    },
    'mimic': {
        'id': 'mimic',
        'group': 'X2',
        'target_commit': TARGET_SIMULATOR,
        'type': 'Normal',
        'category': 'Status',
        'accuracy': True,
        'pp': 10,
        'target': 'normal',
        'flags': {'protect': 1, 'bypasssub': 1, 'allyanim': 1, 'failencore': 1, 'noassist': 1, 'failmimic': 1},
        'state_created': {
            'kind': 'move_slot_override',
            'name': 'pokemon.moveSlots[mimicIndex] (virtual) vs baseMoveSlots',
            'holder': 'self',
            'fields': ['moveSlots[k].id', 'moveSlots[k].pp (min(5, move.pp))', 'baseMoveSlots'],
            'duration': 'until user switches out, Baton Passes, or faints (clearVolatile restores baseMoveSlots)',
            'random_roll': None,
            'residual_order': None,
            'no_copy': None,
        },
        'restriction': {
            'moves_restricted': 'Overwrites the Mimic slot with target.lastMove (5 PP); disables nothing directly',
            'request_mask': 'Mimic slot now executes the copied move until switch-out/faint',
            'before_move_block': 'None',
        },
        'ends_on': [
            'user switches out (clearVolatile: moveSlots = baseMoveSlots.slice())',
            'user Baton Passes (clearVolatile restores baseMoveSlots on passer; recipient does not receive copied slot)',
            'user faints (clearVolatile)',
        ],
        'fails_when': [
            'source.transformed is true',
            '!target.lastMove',
            'target.volatiles["substitute"] is active (gen4/moves.ts:885 explicit check despite flags.bypasssub: 1)',
            'target.lastMove.flags.failmimic (Struggle, Mimic, Sketch, Transform, etc.; NOTE: Gen 3 Sleep Talk does NOT have failmimic)',
            'source already knows target.lastMove.id (source.moves.includes(...))',
            'target uses Protect (flags.protect: 1)',
        ],
        'interactions': {
            'encore': 'flags.failencore: 1 -> Encore fails on a target whose lastMove is Mimic',
            'choice_band': 'Choice Band locks onto mimic in onAfterMove, then choicelock.onDisableMove drops the lock at endTurn because !pokemon.hasMove("mimic") -> user is UNLOCKED next turn!',
            'sleep_talk': 'Gen 3 Mimic has NO nosleeptalk flag -> Sleep Talk CAN call Mimic; Gen 3 Sleep Talk has NO failmimic flag (gen6/moves.ts:115) -> targeting a Sleep Talk user SUCCEEDS and copies Sleep Talk (target.lastMove), NOT the called move (target.lastMoveUsed)',
            'baton_pass': 'clearVolatile reverts passer moveSlots to baseMoveSlots; recipient does not inherit copied move',
            'substitute': 'Explicitly fails on target Substitute (gen4/moves.ts:885) despite flags.bypasssub: 1',
            'struggle': 'Struggle has failmimic: 1 -> Mimic fails',
            'protect': 'flags.protect: 1 -> blocked by Protect',
            'abilities_items': 'Pressure (defender, 2 PP)',
        },
        'april_vs_target_code_diff': 'None in Mimic handler (note Sleep Talk calling Mimic prints |[from] move: Sleep Talk on target vs |[from] Sleep Talk on April).',
    },
    'conversion2': {
        'id': 'conversion2',
        'group': 'X2',
        'target_commit': TARGET_SIMULATOR,
        'type': 'Normal',
        'category': 'Status',
        'accuracy': True,
        'pp': 30,
        'target': 'normal',
        'flags': {'bypasssub': 1, 'metronome': 1},
        'state_created': {
            'kind': 'type_change_and_memory_read',
            'name': 'reads target.lastMoveUsed (.type); mutates source.types',
            'holder': 'source (types) reading target (lastMoveUsed)',
            'fields': ['source.types (already in snapshot transform.types)', 'target.lastMoveUsed.type'],
            'duration': 'type change persists until user switches out, Baton Passes, or faints (setSpecies(baseSpecies))',
            'random_roll': {
                'role': 'conversion2_type_sample',
                'call': 'this.sample(possibleTypes)',
                'n_d': 'uniform 1/len(possibleTypes) over all Gen 3 types resisting or immune to attackType (does NOT exclude current type in Gen 3, gen3/moves.ts:148-153)',
                'source': 'data/mods/gen3/moves.ts:157 (compiled data/mods/gen3/moves.js)',
                'coupled': False,
            },
            'residual_order': None,
            'no_copy': None,
        },
        'restriction': {
            'moves_restricted': 'None',
            'request_mask': 'Unchanged',
            'before_move_block': 'None',
        },
        'ends_on': [
            'user switches out (clearVolatile -> setSpecies(baseSpecies) restores original types)',
            'user Baton Passes (clearVolatile reverts passer; types NOT passed)',
            'user faints (clearVolatile)',
        ],
        'fails_when': [
            '!target.lastMoveUsed (target has not used a move since entry)',
            'target.lastMoveUsed.type === "???" (e.g. Curse in Gen 3 -> possibleTypes empty)',
        ],
        'interactions': {
            'encore': 'Encored Conversion 2 repeats type change each turn (can roll the same or another resisting type in Gen 3)',
            'choice_band': 'Choice-locked Conversion 2 repeats type change each turn',
            'sleep_talk': 'A3 CRITICAL: targeting a foe that used Sleep Talk calling Surf reads target.lastMoveUsed (Surf -> Water), NOT target.lastMove (Sleep Talk -> Normal); sleeping user can also call Conversion 2 via Sleep Talk',
            'baton_pass': 'Type change is NOT copied by Baton Pass; passer reverts to base types',
            'substitute': 'flags.bypasssub: 1 -> works through Substitute',
            'struggle': 'gen3/moves.ts:147 maps Struggle (type "???") to "Normal" -> picks from {Rock, Steel, Ghost}',
            'protect': 'NO protect flag -> bypasses Protect!',
            'abilities_items': 'Pressure (defender, 2 PP); reads ModifyMove-resolved type for Hidden Power and Weather Ball',
        },
        'april_vs_target_code_diff': 'None in Conversion 2 handler (Sleep Talk calling Conversion 2 prints |[from] move: Sleep Talk on target vs |[from] Sleep Talk on April).',
    },
}


# ---------------------------------------------------------------------------------------------------- Snapshot comparison gaps

SNAPSHOT_GAPS: list[dict] = [
    {
        'move_or_group': 'G3: taunt',
        'showdown_field': 'pokemon.volatiles.taunt.duration',
        'present_in_effect_probe_snapshot': 'name only in volatiles.names ("taunt"); duration OMITTED',
        'needed_for_comparison': 'volatiles.taunt: v.taunt ? (v.taunt.duration ?? null) : null + MAPPED_VOLATILES["taunt"]',
    },
    {
        'move_or_group': 'G3: torment',
        'showdown_field': 'pokemon.volatiles.torment (presence bool)',
        'present_in_effect_probe_snapshot': 'name only in volatiles.names ("torment"); unmapped volatile -> HARNESS_GAP',
        'needed_for_comparison': 'volatiles.torment: !!v.torment + MAPPED_VOLATILES["torment"]',
    },
    {
        'move_or_group': 'G3: disable',
        'showdown_field': 'pokemon.volatiles.disable.{move, duration}',
        'present_in_effect_probe_snapshot': 'name only in volatiles.names ("disable"); move and duration OMITTED',
        'needed_for_comparison': 'volatiles.disable: v.disable ? {move: v.disable.move, duration: v.disable.duration ?? null} : null + MAPPED_VOLATILES["disable"]',
    },
    {
        'move_or_group': 'G3: imprison',
        'showdown_field': 'pokemon.volatiles.imprison (presence bool) + side.activeRequest.active[0].maybeDisabled + unrestricted pokemon.getMoves()',
        'present_in_effect_probe_snapshot': (
            'name only in volatiles.names ("imprison"); requestMask() reads req.active[0].moves[i].disabled which stays '
            'false for hidden-disabled moves in singles (sim/pokemon.ts:1046-1048), omitting maybeDisabled and the true '
            'hidden-disabled move mask'
        ),
        'needed_for_comparison': (
            'volatiles.imprison: !!v.imprison + MAPPED_VOLATILES["imprison"] + side.maybe_disabled + '
            'explicit hidden-disabled mask / Imprison policy handling in requestMask()'
        ),
    },
    {
        'move_or_group': 'G9: nightmare',
        'showdown_field': 'pokemon.volatiles.nightmare (presence bool)',
        'present_in_effect_probe_snapshot': 'name only in volatiles.names ("nightmare"); unmapped volatile -> HARNESS_GAP',
        'needed_for_comparison': 'volatiles.nightmare: !!v.nightmare + MAPPED_VOLATILES["nightmare"]',
    },
    {
        'move_or_group': 'G9: curse (Ghost)',
        'showdown_field': 'pokemon.volatiles.curse (presence bool)',
        'present_in_effect_probe_snapshot': 'name only in volatiles.names ("curse"); unmapped volatile -> HARNESS_GAP',
        'needed_for_comparison': 'volatiles.curse: !!v.curse + MAPPED_VOLATILES["curse"]',
    },
    {
        'move_or_group': 'G9: grudge',
        'showdown_field': 'pokemon.volatiles.grudge (presence bool)',
        'present_in_effect_probe_snapshot': 'name only in volatiles.names ("grudge"); unmapped volatile -> HARNESS_GAP',
        'needed_for_comparison': 'volatiles.grudge: !!v.grudge + MAPPED_VOLATILES["grudge"]',
    },
    {
        'move_or_group': 'G3/G9/Spite/X2: lastMove',
        'showdown_field': 'pokemon.lastMove?.id',
        'present_in_effect_probe_snapshot': 'OMITTED from snapshot()',
        'needed_for_comparison': 'mon.last_move: p.lastMove ? p.lastMove.id : "" (compared against BattleState.last_move)',
    },
    {
        'move_or_group': 'X2: conversion2',
        'showdown_field': 'pokemon.lastMoveUsed.{id, type} (source.types is already in transform.types)',
        'present_in_effect_probe_snapshot': 'source types ARE in transform.types; target lastMoveUsed OMITTED',
        'needed_for_comparison': 'mon.last_move_used_type: p.lastMoveUsed ? (p.lastMoveUsed.id === "struggle" ? "normal" : p.lastMoveUsed.type.toLowerCase()) : ""',
    },
    {
        'move_or_group': 'X2: recycle',
        'showdown_field': 'pokemon.lastItem',
        'present_in_effect_probe_snapshot': 'item and item_knocked ARE in snapshot(); lastItem OMITTED',
        'needed_for_comparison': 'mon.last_item: p.lastItem || "" (note Gen 3-4 transfer on switch-in)',
    },
    {
        'move_or_group': 'X2: mirrormove',
        'showdown_field': 'pokemon.getLastAttackedBy() -> {move, source: originalIndex(source)}',
        'present_in_effect_probe_snapshot': 'OMITTED from snapshot()',
        'needed_for_comparison': 'mon.last_attacked_by: last ? {move: last.move, source: originalIndex(last.source)} : null',
    },
    {
        'move_or_group': 'X2: mimic',
        'showdown_field': 'pokemon.moveSlots (moves/pp) + pokemon.baseMoveSlots (base_moves/base_pp)',
        'present_in_effect_probe_snapshot': (
            'moves, pp, transform.base_moves, and transform.base_pp ARE ALREADY in snapshot()! '
            'However compare_lane only checks base_moves/base_pp when transform=True and compares them against '
            'transform_moves/transform_pp (which only populate when transformed=True); base_pp vs Mimic slot PP '
            'needs a Mimic-aware comparison path.'
        ),
        'needed_for_comparison': 'Compare moves/pp/base_moves/base_pp on non-transformed Mimic holders against engine Mimic save leaves',
    },
]


def interaction_contract(move_id: str, facts: dict | None = None, *, abilities=None, items=None, holders=None) -> dict:
    """Return the full L3 interaction contract for `move_id`, optionally enriched with live `move_proof_contract` entries."""
    if move_id not in MOVE_CONTRACTS:
        raise KeyError(f'move not in L3 pack: {move_id}')
    base = dict(MOVE_CONTRACTS[move_id])
    if facts is not None and move_id in facts.get('moves', {}):
        ab = set(abilities) if abilities is not None else set(facts.get('formatAbilities', ()))
        it = set(items) if items is not None else set(facts.get('formatItems', ()))
        hfn = holders if holders is not None else (lambda a: True)
        base['auto_contract'] = mc.interaction_contract(facts['moves'][move_id], facts, abilities=ab, items=it, holders=hfn)
        base['auto_out_of_format'] = mc.out_of_format(facts['moves'][move_id], facts, abilities=ab, items=it)
    return base


def all_contracts(facts: dict | None = None, *, abilities=None, items=None, holders=None) -> dict[str, dict]:
    return {m: interaction_contract(m, facts, abilities=abilities, items=items, holders=holders) for m in MOVES}
