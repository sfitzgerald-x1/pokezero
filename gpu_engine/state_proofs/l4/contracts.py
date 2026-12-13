"""Gen 3 interaction contracts and snapshot requirements for groups G4, G5, G6, and G7.

Derived from Pokemon Showdown Gen 3 data and condition handlers at target commit
``24c80eefdadc02bbcac1d3a3e69c9f89dad244f7`` (inheriting gen3 -> gen4 -> gen5 -> gen6 -> gen7 -> gen8 -> base).
Pure Python: no JAX, no Node.
"""
from __future__ import annotations

from gpu_engine import move_proof as mp
from gpu_engine import move_proof_contract as mc

TARGET_SIMULATOR_COMMIT = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'

GROUPS: dict[str, tuple[str, ...]] = {
    'G4': ('thrash', 'outrage', 'petaldance', 'uproar'),
    'G5': ('bide', 'rage'),
    'G6': ('defensecurl', 'rollout', 'iceball', 'furycutter'),
    'G7': ('stockpile', 'spitup', 'swallow'),
}

MOVE_GROUP: dict[str, str] = {
    mid: gid for gid, mids in GROUPS.items() for mid in mids
}

MOVES: tuple[str, ...] = tuple(mid for mids in GROUPS.values() for mid in mids)


def _lockedmove_contract(move_id: str, *, move_type: str, category: str, base_power: int, pp: int,
                         type_immunities: tuple[str, ...] = ()) -> dict:
    return dict(
        move=move_id,
        group='G4',
        type=move_type,
        category=category,
        base_power=base_power,
        accuracy=100,
        pp=pp,
        priority=0,
        target='randomNormal',
        flags=('contact', 'protect', 'mirror', 'metronome', 'failinstruct'),
        source_refs=[
            f'data/moves.ts ({move_id})',
            'data/mods/gen4/moves.ts (pp/basePower, protect.condition.onTryHit)',
            'data/mods/gen3/moves.ts (outrage/petaldance basePower)',
            'data/conditions.ts (lockedmove)',
            'data/mods/gen4/conditions.ts (lockedmove.onAfterMove = undefined)',
        ],
        state_created=[
            dict(
                volatile='lockedmove',
                holder='self',
                fields=dict(
                    move='id of the locking move (thrash / outrage / petaldance)',
                    duration='int, starts 2, decremented at residual; refreshed to 2 onRestart if trueDuration >= 2',
                    trueDuration='int, hidden random(2, 4) -> 2 or 3; decremented at residual',
                ),
                carry_across_turns=(
                    'Added by self.volatileStatus on move hit (including hitting a Substitute). '
                    'Because Gen 3/4 clears lockedmove.onAfterMove, expiry and fatigue confusion run at Residual '
                    'once duration reaches 0. When trueDuration <= 1 onEnd, adds confusion volatile '
                    '(-start ... confusion [fatigue]) with duration random(2, 6). '
                    'If lock ends early while trueDuration > 1 (miss, immunity, BeforeMove abort), '
                    'onEnd returns without confusing. Sleep deletes lockedmove in onResidual without confusion.'
                ),
                random_roles=[
                    dict(
                        role='lockedmove_duration',
                        call='this.random(2, 4)',
                        distribution='uniform {2, 3} (1/2 each)',
                        source='data/conditions.ts:265 (lockedmove.onStart)',
                        in_chance_tape=False,
                    ),
                    dict(
                        role='fatigue_confusion_duration',
                        call='this.random(2, 6)',
                        distribution='uniform {2, 3, 4, 5}',
                        source='data/conditions.ts:174 (confusion.onStart)',
                        in_chance_tape=True,
                        note='draws[s][7]; REPEATED_ROLE if another duration roll already fired on side s in the same step.',
                    ),
                ],
            ),
        ],
        interactions=dict(
            sleep_talk=(
                'Usable via Sleep Talk (not flagged nosleeptalk). Sleep Talk calls useMove directly; '
                'self.volatileStatus adds lockedmove, then lockedmove.onResidual sees status === "slp" '
                'and deletes lockedmove without locking the next turn or causing fatigue confusion.'
            ),
            encore=(
                'Hard LockMove (onLockMove) takes priority over Encore in getMoveRequestData while locked '
                '(trapped: true, single move). Once lockedmove ends, Encore continues disabling other moves '
                'if its duration remains.'
            ),
            protect=(
                'Gen 3/4 Protect (data/mods/gen4/moves.ts protect.condition.onTryHit) does NOT cancel lockedmove: '
                'if trueDuration >= 2 it refreshes duration = 2, keeping the lock alive; on the final turn '
                '(trueDuration === 1) Protect blocks damage and lockedmove expires into fatigue confusion at Residual.'
            ),
            miss=(
                'Miss skips moveHit/selfDrops so onRestart does not run; duration ticks down to 0 at Residual. '
                'If trueDuration > 1 when it ends, lock breaks with NO confusion; if trueDuration <= 1, '
                'fatigue confusion still triggers.'
            ),
            substitute=(
                'Hitting a Substitute returns HIT_SUBSTITUTE -> targets[i] = null, but selfDrops checks '
                'target !== false, so self.volatileStatus still adds/restarts lockedmove and keeps the lock.'
            ),
            switching=(
                'Hard-locked user cannot switch (request mask switch bits all False; trapped: true). '
                'Forced switch (e.g. Roar/Whirlwind) clears volatiles without triggering fatigue confusion on the bench. '
                'Opponent switching out does not break the lock.'
            ),
            faint=(
                'If the opponent faints mid-lock, the user remains locked into the move against the replacement '
                'on the next turn. If the user faints mid-lock, volatiles clear and replacement is unlocked.'
            ),
            request_mask=(
                'While lockedmove is active, getMoveRequestData sets trapped = true and returns only the locked move; '
                'requestMask has exactly the locked move slot True and all other move slots and all 5 switch slots False. '
                'No PP is deducted on locked continuation turns (deductPP skipped when lockedMove is truthy).'
            ),
            type_immunities=list(type_immunities),
        ),
    )


STATE_CONTRACTS: dict[str, dict] = {
    # ------------------------------------------------------------------ G4: Locked moves
    'thrash': _lockedmove_contract(
        'thrash', move_type='Normal', category='Physical', base_power=90, pp=20,
        type_immunities=('Ghost',),
    ),
    'outrage': _lockedmove_contract(
        'outrage', move_type='Dragon', category='Special', base_power=90, pp=15,
    ),
    'petaldance': _lockedmove_contract(
        'petaldance', move_type='Grass', category='Special', base_power=70, pp=20,
    ),
    'uproar': dict(
        move='uproar',
        group='G4',
        type='Normal',
        category='Special',
        base_power=50,
        accuracy=100,
        pp=10,
        priority=0,
        target='randomNormal',
        flags=('protect', 'mirror', 'sound', 'metronome', 'nosleeptalk'),
        source_refs=[
            'data/moves.ts (uproar)',
            'data/mods/gen5/moves.ts (uproar flags without bypasssub)',
            'data/mods/gen4/moves.ts (uproar basePower 50, onResidualOrder 10, subOrder 11)',
            'data/mods/gen3/moves.ts (uproar condition.durationCallback random(2, 6))',
        ],
        state_created=[
            dict(
                volatile='uproar',
                holder='self',
                fields=dict(
                    duration='int, hidden random(2, 6) -> 2..5 turns; decremented at Residual order 10 subOrder 11',
                ),
                carry_across_turns=(
                    'Added by self.volatileStatus on move hit (including hitting a Substitute). '
                    'onStart emits |-start|...|Uproar; onResidual emits |-start|...|Uproar|[upkeep] '
                    '(and deletes uproar if lastMove was struggle); onEnd emits |-end|...|Uproar|. '
                    'While active, onAnySetStatus blocks slp on any active mon (|-fail|...|slp|[from] Uproar'
                    ' with |[msg] on the user itself). Does NOT cause confusion at expiry. '
                    'On each use, move.onTryHit immediately wakes any sleeping active mon on either side.'
                ),
                random_roles=[
                    dict(
                        role='uproar_duration',
                        call='this.random(2, 6)',
                        distribution='uniform {2, 3, 4, 5} (1/4 each)',
                        source='data/mods/gen3/moves.ts:648 (uproar.condition.durationCallback)',
                        in_chance_tape=False,
                    ),
                ],
            ),
        ],
        interactions=dict(
            sleep_block=(
                'move.onTryHit wakes all sleeping actives on both sides (allyActive.cureStatus / foeActive.cureStatus). '
                'condition.onAnySetStatus intercepts setStatus("slp") for both the user (with [msg]) and foe '
                '(blocking Spore, Rest, Yawn residual sleep, etc.) and returns null.'
            ),
            sleep_talk='Flagged nosleeptalk: 1; Sleep Talk cannot select Uproar.',
            encore=(
                'Hard LockMove (onLockMove: "uproar") overrides Encore in getMoveRequestData while active; '
                'after Uproar expires, remaining Encore turns disable other moves.'
            ),
            protect=(
                'Blocked by Protect (TryHit fails before move.onTryHit and self.volatileStatus): '
                'on turn 1, Uproar volatile is NOT started and sleepers are NOT woken; '
                'if already in Uproar, Protect blocks the hit while the volatile keeps ticking down at Residual.'
            ),
            miss=(
                'Miss skips move.onTryHit and selfDrops: on turn 1, volatile does not start and sleepers stay asleep; '
                'if already in Uproar, the volatile continues ticking down to natural expiry (no early removal).'
            ),
            substitute=(
                'In Gen 3 (inherited from Gen 5 flags), Uproar does NOT have bypasssub: '
                'damage hits the Substitute, move.onTryHit still wakes sleepers, and self.volatileStatus still starts/keeps Uproar.'
            ),
            switching=(
                'Hard-locked user cannot switch (trapped: true). Forced switch clears uproar volatile and ends sleep block.'
            ),
            faint=(
                'If the foe faints mid-Uproar, user stays locked onto the replacement. '
                'If the user faints mid-Uproar, uproar volatile clears and sleep is immediately allowed again.'
            ),
            request_mask=(
                'While uproar volatile is active, trapped = true and only the Uproar slot is True in requestMask '
                '(all other moves and all 5 switch slots False); no PP deducted on locked turns.'
            ),
            soundproof_and_ghost=(
                'Soundproof and Ghost type immunity both stop Uproar in TryHit/immunity checks before onTryHit/selfDrops: '
                'on turn 1, volatile does not start and sleepers are not woken.'
            ),
        ),
    ),

    # ------------------------------------------------------------------ G5: Stored damage & Rage
    'bide': dict(
        move='bide',
        group='G5',
        type='Normal',
        category='Physical',
        base_power=0,
        accuracy=100,
        pp=10,
        priority=0,
        target='self',
        flags=('contact', 'protect', 'metronome', 'nosleeptalk', 'failinstruct'),
        source_refs=[
            'data/moves.ts (bide)',
            'data/mods/gen4/moves.ts (bide)',
            'data/mods/gen3/moves.ts (bide accuracy 100, priority 0, onAfterSetStatus undefined, release moveData)',
        ],
        state_created=[
            dict(
                volatile='bide',
                holder='self',
                fields=dict(
                    duration='int, starts 3; turn 1 adds volatile, turn 2 (duration 2) stores, turn 3 (duration 1) releases',
                    totalDamage='int, accumulated Move damage received during Bide (onDamagePriority -101)',
                    lastDamageSource='Pokemon slot/side reference of the most recent damaging move attacker',
                ),
                carry_across_turns=(
                    'Turn 1: target "self" adds volatile bide (duration 3, totalDamage = 0, |-start|...|move: Bide). '
                    'onDamage (priority -101) sums damage where move.effectType === "Move" and source is truthy '
                    '(ignores residual/status/weather/Substitute damage). '
                    'Turn 2 (duration === 2): onBeforeMove prints |-activate|...|move: Bide, beforeMoveCallback returns true '
                    '(no PP deducted because hard-locked). '
                    'Turn 3 (duration === 1): onBeforeMove prints |-end|...|move: Bide. If totalDamage == 0 or !lastDamageSource, '
                    'prints |-fail| and returns false (volatile expires at Residual). Otherwise targets lastDamageSource '
                    '(or getRandomTarget("pound") if lastDamageSource is no longer active) and calls actions.tryMoveHit '
                    'with synthetic Gen 3 moveData (id "bide", type "Normal", category "Physical", accuracy 100, '
                    'damage = 2 * totalDamage, priority 0, flags {contact: 1, protect: 1}, NO ignoreImmunity), '
                    'then removes volatile bide and returns false.'
                ),
                random_roles=[],
            ),
        ],
        interactions=dict(
            sleep_talk='Flagged nosleeptalk: 1; Sleep Talk cannot select Bide.',
            encore=(
                'Hard LockMove (onLockMove: "bide") overrides Encore while storing; after release removes bide, '
                'Encore forces Bide again on subsequent turns if duration remains.'
            ),
            protect=(
                'Turn 1 Bide targets self so foe Protect does not block starting Bide. '
                'Turn 3 release has flags.protect = 1, so foe Protect blocks the release damage and bide volatile is removed.'
            ),
            miss=(
                'Turn 1 Bide targets self (never misses). '
                'Gen 3 release moveData has accuracy: 100 (NOT accuracy: true as in Gen 4+), so accuracy/evasion '
                'modifiers (e.g. Smokescreen, Sand Veil) CAN make Bide release miss, still removing the volatile.'
            ),
            substitute=(
                'If the Bide user is behind a Substitute and the foe hits the Substitute, onDamage does NOT fire '
                'on the user -> 0 damage stored. '
                'If the foe is behind a Substitute on the release turn, Bide release hits the Substitute for 2 * totalDamage.'
            ),
            switching=(
                'Hard-locked user cannot switch during Bide (trapped: true). Forced switch clears bide volatile. '
                'If the original attacker (lastDamageSource) switches out before release, release redirects via '
                'getRandomTarget to the current active foe in singles.'
            ),
            faint=(
                'If the user faints while storing, bide clears. If the original attacker faints before release, '
                'release redirects via getRandomTarget to the replacement.'
            ),
            status_abort=(
                'Gen 3 clears onAfterSetStatus (unlike Gen 4 where sleep/freeze immediately deletes bide on infliction); '
                'instead, if a BeforeMove check aborts the turn (sleep, freeze, full paralysis, flinch, confusion self-hit), '
                'onMoveAborted removes bide and unlocks the user.'
            ),
            ghost_immunity=(
                'Gen 3 release moveData is Normal-type WITHOUT ignoreImmunity: true, so Ghost-type targets are IMMUNE '
                'to Bide release (unlike Gen 4+).'
            ),
            request_mask=(
                'While bide volatile is active, trapped = true and only the Bide slot is True in requestMask '
                '(all other moves and switches False).'
            ),
        ),
    ),
    'rage': dict(
        move='rage',
        group='G5',
        type='Normal',
        category='Physical',
        base_power=20,
        accuracy=100,
        pp=20,
        priority=0,
        target='normal',
        flags=('contact', 'protect', 'mirror', 'metronome'),
        source_refs=[
            'data/moves.ts (rage)',
            'data/mods/gen7/moves.ts (isNonstandard null)',
        ],
        state_created=[
            dict(
                volatile='rage',
                holder='self',
                fields=dict(
                    active='bool volatile presence (no duration counter)',
                ),
                carry_across_turns=(
                    'Added by self.volatileStatus on move hit (including hitting a foe Substitute); '
                    'onStart emits |-singlemove|...|Rage. '
                    'Whenever hit by a non-Status move from another Pokemon (target !== source), '
                    'condition.onHit boosts the user Attack +1 (per hit for multi-hit moves, capped at +6). '
                    'condition.onBeforeMove (priority 100, running BEFORE sleep/flinch/confusion/paralysis checks) '
                    'removes the rage volatile as soon as the user attempts any move on a later turn; '
                    'choosing Rage again removes and re-adds it on hit.'
                ),
                random_roles=[],
            ),
        ],
        interactions=dict(
            sleep_talk='Usable via Sleep Talk (not flagged nosleeptalk); sets rage volatile on hit.',
            encore=(
                'Encore disables other moves, forcing Rage each turn; Rage clears at onBeforeMovePriority 100 '
                'and re-applies on hit while encored.'
            ),
            protect='Blocked by foe Protect -> self.volatileStatus does not run -> rage volatile is NOT started.',
            miss='Miss skips moveHit/selfDrops -> rage volatile is NOT started.',
            substitute=(
                'Hitting a foe Substitute still runs selfDrops -> rage volatile IS started. '
                'When a Raging user is behind its own Substitute and gets hit, substitute.onTryPrimaryHit returns '
                'HIT_SUBSTITUTE so rage.onHit does NOT fire (no Attack boost).'
            ),
            switching='User is NOT locked; switching out clears rage volatile and Attack boosts.',
            faint='Fainting clears rage volatile.',
            status_before_move=(
                'Because onBeforeMovePriority is 100 (higher than slp 10, flinch 8, confusion 3, par 1), '
                'attempting a move while asleep/paralyzed/flinched/confused clears rage BEFORE the cant check.'
            ),
            request_mask='Rage NEVER hard-locks the request mask; all legal moves and switches remain available.',
            type_immunities=['Ghost'],
        ),
    ),

    # ------------------------------------------------------------------ G6: Chain flag & chain moves
    'defensecurl': dict(
        move='defensecurl',
        group='G6',
        type='Normal',
        category='Status',
        base_power=0,
        accuracy=True,
        pp=40,
        priority=0,
        target='self',
        flags=('snatch', 'metronome'),
        source_refs=[
            'data/moves.ts (defensecurl, rollout.basePowerCallback, iceball.basePowerCallback)',
        ],
        state_created=[
            dict(
                volatile='defensecurl',
                holder='self',
                fields=dict(
                    active='bool volatile presence (no duration, noCopy: true, onRestart returns null)',
                ),
                carry_across_turns=(
                    'Boosts Defense +1 and sets volatile defensecurl on self with no expiry timer. '
                    'Persists until switch-out or faint; noCopy: true prevents Baton Pass from copying it '
                    '(the +1 Def boost IS Baton Passed, the volatile is NOT). '
                    'Read by rollout.basePowerCallback and iceball.basePowerCallback to double base power (x2).'
                ),
                random_roles=[],
            ),
        ],
        interactions=dict(
            rollout_iceball_link=(
                'Doubles base power of Rollout and Ice Ball on every hit in the chain: '
                '60 -> 120 -> 240 -> 480 -> 960 instead of 30 -> 60 -> 120 -> 240 -> 480.'
            ),
            sleep_talk='Usable via Sleep Talk; boosts Def +1 and sets defensecurl volatile.',
            encore='Encore locks into Defense Curl via disabled moves; repeated uses boost Def up to +6 and keep volatile (onRestart: () => null).',
            protect='Self-targeting; unaffected by foe Protect.',
            miss='accuracy: true; cannot miss.',
            substitute='Self-targeting; unaffected by Substitute.',
            switching='Cleared on switch-out; NOT copied by Baton Pass (noCopy: true).',
            faint='Cleared on faint.',
            request_mask='Never locks the request mask.',
        ),
    ),
    'rollout': dict(
        move='rollout',
        group='G6',
        type='Rock',
        category='Physical',
        base_power=30,
        accuracy=90,
        pp=20,
        priority=0,
        target='normal',
        flags=('contact', 'protect', 'mirror', 'metronome', 'failinstruct', 'noparentalbond'),
        source_refs=[
            'data/moves.ts (rollout)',
        ],
        state_created=[
            dict(
                volatile='rollout',
                holder='self',
                fields=dict(
                    duration='int, starts 1 onModifyMove, set to 2 in basePowerCallback while hitCount < 5',
                    hitCount='int, 0..5, incremented in basePowerCallback when status !== "slp"',
                    contactHitCount='int, 0..5, equals hitCount in Gen 3 (Disguise/Ice Face absent)',
                ),
                carry_across_turns=(
                    'Added in onModifyMove (when not already present, status !== "slp", and target exists) '
                    'with duration 1, hitCount 0, contactHitCount 0. '
                    'Inside getDamage, basePowerCallback computes 30 * 2**contactHitCount * (defensecurl ? 2 : 1) '
                    '(30, 60, 120, 240, 480; or 60..960 with Defense Curl), increments hitCount and contactHitCount, '
                    'and sets duration = 2 if hitCount < 5. '
                    'On hit 5 (hitCount === 5), duration is not refreshed so the volatile expires at Residual. '
                    'If the move misses, hits Protect, or is aborted in BeforeMove, basePowerCallback never runs, '
                    'so duration stays 1 and expires at Residual, breaking the chain and lock.'
                ),
                random_roles=[],
            ),
        ],
        interactions=dict(
            defense_curl_link='If holder has volatile defensecurl, basePowerCallback doubles BP on every hit (60..960).',
            sleep_talk=(
                'Usable via Sleep Talk, but both onModifyMove and basePowerCallback check pokemon.status !== "slp": '
                'when called while asleep, Rollout deals 30 BP (60 with Defense Curl), does NOT add rollout volatile, '
                'and does NOT lock the user.'
            ),
            encore='Hard LockMove (onLockMove: "rollout") overrides Encore while rolling; Encore takes effect after chain ends.',
            protect='Foe Protect blocks before getDamage/basePowerCallback -> duration stays 1 -> chain and lock break at Residual.',
            miss='Miss skips getDamage/basePowerCallback -> duration stays 1 -> chain and lock break at Residual; next use starts at 30 BP.',
            substitute='Hitting a Substitute calls getDamage -> basePowerCallback DOES run -> hitCount increments and lock continues.',
            switching='Hard-locked user cannot switch while rollout volatile is active. Forced switch clears volatile.',
            faint='If foe faints mid-chain, user stays locked onto replacement with incremented hitCount. User faint clears chain.',
            status_abort='Full paralysis / sleep / flinch / confusion self-hit aborts BeforeMove -> duration expires at Residual -> chain breaks.',
            request_mask='While rollout volatile is active, trapped = true and only the Rollout slot is True; no PP deducted on locked turns.',
            type_immunities='None in Gen 3 (no type is immune to Rock; Wonder Guard Shedinja is weak to Rock).',
        ),
    ),
    'iceball': dict(
        move='iceball',
        group='G6',
        type='Ice',
        category='Special',
        base_power=30,
        accuracy=90,
        pp=20,
        priority=0,
        target='normal',
        flags=('contact', 'protect', 'mirror', 'metronome', 'failinstruct', 'bullet', 'noparentalbond'),
        source_refs=[
            'data/moves.ts (iceball)',
            'data/mods/gen7/moves.ts (isNonstandard null)',
            'data/mods/gen3/scripts.ts (init sets Ice category to Special)',
        ],
        state_created=[
            dict(
                volatile='iceball',
                holder='self',
                fields=dict(
                    duration='int, starts 1 onModifyMove, set to 2 in basePowerCallback while hitCount < 5',
                    hitCount='int, 0..5, incremented in basePowerCallback when status !== "slp"',
                    contactHitCount='int, 0..5, equals hitCount in Gen 3',
                ),
                carry_across_turns=(
                    'Identical state machine to Rollout (volatile "iceball", 30/60/120/240/480 BP or 60..960 with Defense Curl), '
                    'except Ice-type and Special category in Gen 3 (still flags.contact = 1, triggers Thick Fat and Wonder Guard).'
                ),
                random_roles=[],
            ),
        ],
        interactions=dict(
            defense_curl_link='If holder has volatile defensecurl, basePowerCallback doubles BP on every hit (60..960).',
            sleep_talk='Usable via Sleep Talk while asleep without creating iceball volatile or locking (status !== "slp" guard).',
            encore='Hard LockMove (onLockMove: "iceball") overrides Encore while chaining; Encore holds after chain ends.',
            protect='Foe Protect blocks before basePowerCallback -> duration stays 1 -> chain and lock break at Residual.',
            miss='Miss skips basePowerCallback -> duration stays 1 -> chain and lock break at Residual.',
            wonder_guard_immunity='Wonder Guard (Shedinja) blocks Ice Ball in TryHit before basePowerCallback -> chain and lock break.',
            substitute='Hitting a Substitute calls getDamage -> basePowerCallback runs -> hitCount increments and lock continues.',
            switching='Hard-locked user cannot switch while iceball volatile is active. Forced switch clears volatile.',
            faint='If foe faints mid-chain, user stays locked onto replacement. User faint clears chain.',
            status_abort='BeforeMove abort (sleep/par/flinch/confusion) lets duration expire at Residual -> chain breaks.',
            request_mask='While iceball volatile is active, trapped = true and only the Ice Ball slot is True; no PP deducted on locked turns.',
            type_immunities='No type immunity; Wonder Guard (Shedinja) is immune.',
        ),
    ),
    'furycutter': dict(
        move='furycutter',
        group='G6',
        type='Bug',
        category='Physical',
        base_power=10,
        accuracy=95,
        pp=20,
        priority=0,
        target='normal',
        flags=('contact', 'protect', 'mirror', 'metronome', 'slicing'),
        source_refs=[
            'data/moves.ts (furycutter basePowerCallback, condition)',
            'data/mods/gen4/moves.ts (furycutter basePower 10, onRestart multiplier cap < 16)',
            'data/mods/gen3/moves.ts (furycutter onHit adds volatile furycutter)',
        ],
        state_created=[
            dict(
                volatile='furycutter',
                holder='self',
                fields=dict(
                    duration='int, 2; ticks to 1 at end of turn used, expires at end of next turn if not restarted',
                    multiplier='int, starts 1 onStart, doubled (<<= 1) onRestart while < 16 (max 16 -> 160 BP)',
                ),
                carry_across_turns=(
                    'In Gen 3, furycutter inherits base basePowerCallback AND adds Gen 3 onHit: '
                    'basePowerCallback calls addVolatile("furycutter") when !volatiles.furycutter (starting multiplier=1 -> 10 BP), '
                    'then onHit ALSO calls addVolatile("furycutter") (triggering onRestart: multiplier doubles 1->2 after hit 1, '
                    '2->4 after hit 2, 4->8 after hit 3, 8->16 after hit 4, capped at 16 -> 160 BP on hit 5+). '
                    'Because duration is 2, using any other move, missing, hitting Protect, or being blocked by Wonder Guard '
                    'fails to call onRestart, so the volatile expires at Residual and resets the chain.'
                ),
                random_roles=[],
            ),
        ],
        interactions=dict(
            sleep_talk='Usable via Sleep Talk; advances/refreshes furycutter volatile on hit.',
            encore='Encore disables other moves, forcing Fury Cutter each turn and building the full chain to 160 BP.',
            protect='Foe Protect blocks before basePowerCallback and onHit -> volatile is not refreshed -> expires at Residual (chain resets).',
            miss='Miss skips basePowerCallback and onHit -> volatile expires at Residual (chain resets).',
            wonder_guard_immunity='Wonder Guard (Shedinja) blocks before basePowerCallback/onHit -> chain resets.',
            substitute=(
                'Hitting a Substitute calls getDamage -> basePowerCallback runs (creates volatile at multiplier 1 if absent), '
                'but Substitute returns HIT_SUBSTITUTE so onHit does NOT run (duration is NOT refreshed on an existing chain, '
                'and multiplier does NOT double).'
            ),
            switching='User is NOT locked; switching out immediately clears furycutter volatile.',
            faint='User faint clears volatile; foe faint mid-chain does not reset the user volatile.',
            other_move='Using any move other than Fury Cutter lets duration tick from 1 to 0 at Residual, resetting the chain.',
            request_mask='Fury Cutter NEVER locks the request mask.',
        ),
    ),

    # ------------------------------------------------------------------ G7: Stockpile, Spit Up, Swallow
    'stockpile': dict(
        move='stockpile',
        group='G7',
        type='Normal',
        category='Status',
        base_power=0,
        accuracy=True,
        pp=10,
        priority=0,
        target='self',
        flags=('snatch', 'metronome'),
        source_refs=[
            'data/moves.ts (stockpile onTry)',
            'data/mods/gen3/moves.ts (stockpile pp 10, condition without Def/SpD boosts)',
        ],
        state_created=[
            dict(
                volatile='stockpile',
                holder='self',
                fields=dict(
                    layers='int in {1, 2, 3}; no duration timer, noCopy: true',
                ),
                carry_across_turns=(
                    'onStart sets layers = 1 (|-start|...|stockpile1); onRestart increments up to 3 '
                    '(|-start|...|stockpile2, stockpile3). Gen 3 Stockpile grants NO Defense or Sp. Def boosts. '
                    'At 3 layers, onTry returns false (|-fail|). '
                    'Persists until switch-out, faint, Spit Up, or Swallow (onEnd sets layers = 0, |-end|...|Stockpile). '
                    'noCopy: true prevents Baton Pass from copying stockpile.'
                ),
                random_roles=[],
            ),
        ],
        interactions=dict(
            spitup_swallow_link='Spit Up deals layers * 100 BP and removes stockpile; Swallow heals 25%/50%/100% max HP and removes stockpile.',
            sleep_talk='Usable via Sleep Talk; increments layers up to 3 and fails at 3.',
            encore='Encore forces Stockpile; increments to 3 layers then fails on subsequent turns.',
            protect='Self-targeting; unaffected by foe Protect.',
            miss='accuracy: true; cannot miss.',
            substitute='Self-targeting; unaffected by Substitute.',
            switching='Cleared on switch-out; NOT copied by Baton Pass (noCopy: true).',
            faint='Cleared on faint.',
            request_mask='Never locks the request mask.',
        ),
    ),
    'spitup': dict(
        move='spitup',
        group='G7',
        type='Normal',
        category='Physical',
        base_power=0,
        accuracy=100,
        pp=10,
        priority=0,
        target='normal',
        flags=('protect', 'metronome'),
        source_refs=[
            'data/moves.ts (spitup)',
            'data/mods/gen3/scripts.ts (init sets Normal category to Physical)',
        ],
        state_created=[
            dict(
                volatile='stockpile (reader / consumer)',
                holder='self',
                fields=dict(layers='reads stockpile.layers (1..3) -> BP 100/200/300; clears volatile in onAfterMove'),
                carry_across_turns=(
                    'onTry checks !!source.volatiles.stockpile (fails if 0 layers). '
                    'basePowerCallback returns layers * 100 (100, 200, or 300). '
                    'onAfterMove ALWAYS removes stockpile volatile after useMove (even on miss, Protect, Ghost immunity, or Substitute). '
                    'In Gen 3, Spit Up is Physical (Normal type) and non-contact.'
                ),
                random_roles=[],
            ),
        ],
        interactions=dict(
            stockpile_link='Requires stockpile volatile (layers 1..3 -> 100/200/300 BP) and always removes it in onAfterMove.',
            sleep_talk='Usable via Sleep Talk; succeeds if stockpile volatile is active (and clears it), fails if 0 layers.',
            encore='Encore forces Spit Up; first encored turn with Stockpile hits and clears layers, subsequent turns fail in onTry.',
            protect='Blocked by Protect (0 damage), but onAfterMove STILL removes the stockpile volatile.',
            miss='Miss deals 0 damage, and onAfterMove STILL removes the stockpile volatile.',
            substitute='Hits Substitute with layers * 100 BP and onAfterMove removes the stockpile volatile.',
            switching='Does not lock; switching out before Spit Up clears Stockpile so Spit Up fails after re-entry.',
            faint='If user faints, stockpile clears.',
            ghost_immunity='Ghost types are immune to Normal-type Spit Up, and onAfterMove STILL removes the stockpile volatile.',
            request_mask='Never locks the request mask.',
            type_immunities=['Ghost'],
        ),
    ),
    'swallow': dict(
        move='swallow',
        group='G7',
        type='Normal',
        category='Status',
        base_power=0,
        accuracy=True,
        pp=10,
        priority=0,
        target='self',
        flags=('snatch', 'heal', 'metronome'),
        source_refs=[
            'data/moves.ts (swallow)',
            'data/mods/gen7/moves.ts (swallow onHit)',
            'data/mods/gen4/moves.ts (swallow onTry)',
        ],
        state_created=[
            dict(
                volatile='stockpile (reader / consumer)',
                holder='self',
                fields=dict(layers='reads stockpile.layers (1..3) -> heals 25%/50%/100% maxhp; clears volatile in onHit'),
                carry_across_turns=(
                    'onTry returns !!source.volatiles.stockpile (fails at 0 layers). '
                    'onHit heals this.modify(maxhp, [0.25, 0.5, 1][layers - 1]) and removes stockpile volatile. '
                    'At full HP, emits |-fail|...|heal and STILL removes the stockpile volatile.'
                ),
                random_roles=[],
            ),
        ],
        interactions=dict(
            stockpile_link='Requires stockpile volatile (layers 1/2/3 -> 25%/50%/100% max HP heal) and always clears it in onHit.',
            sleep_talk='Usable via Sleep Talk; heals and clears Stockpile if layers > 0, fails if 0.',
            encore='Encore forces Swallow; first turn with Stockpile heals and clears layers, subsequent turns fail in onTry.',
            protect='Self-targeting; unaffected by foe Protect.',
            miss='accuracy: true; cannot miss.',
            substitute='Self-targeting; unaffected by Substitute.',
            switching='Does not lock; switching out before Swallow clears Stockpile.',
            faint='If user faints, stockpile clears.',
            request_mask='Never locks the request mask.',
        ),
    ),
}

assert set(STATE_CONTRACTS) == set(MOVES)


# Snapshot fields that effect_probe.cjs / move_proof.py do NOT currently compare
# and must expose for two-engine state verification of G4..G7.
SNAPSHOT_FIELDS_NEEDED: dict[str, list[dict]] = {
    'G4': [
        dict(
            volatile='lockedmove',
            showdown_path='p.volatiles.lockedmove',
            fields=['move (string id)', 'duration (int 1..2)', 'trueDuration (int 1..3)'],
            moves=['thrash', 'outrage', 'petaldance'],
            mapped_today=False,
            note='Add to effect_probe.cjs snapshot volatiles and move_proof_contract.MAPPED_VOLATILES.',
        ),
        dict(
            volatile='uproar',
            showdown_path='p.volatiles.uproar',
            fields=['duration (int 1..5)'],
            moves=['uproar'],
            mapped_today=False,
            note='Add to effect_probe.cjs snapshot volatiles and move_proof_contract.MAPPED_VOLATILES.',
        ),
    ],
    'G5': [
        dict(
            volatile='bide',
            showdown_path='p.volatiles.bide',
            fields=['duration (int 1..3)', 'totalDamage (int >= 0)', 'lastDamageSource (originalIndex/side or null)'],
            moves=['bide'],
            mapped_today=False,
            note='Add to effect_probe.cjs snapshot volatiles and move_proof_contract.MAPPED_VOLATILES.',
        ),
        dict(
            volatile='rage',
            showdown_path='p.volatiles.rage',
            fields=['present (bool)'],
            moves=['rage'],
            mapped_today=False,
            note='Add to effect_probe.cjs snapshot volatiles and move_proof_contract.MAPPED_VOLATILES.',
        ),
    ],
    'G6': [
        dict(
            volatile='defensecurl',
            showdown_path='p.volatiles.defensecurl',
            fields=['present (bool)'],
            moves=['defensecurl', 'rollout', 'iceball'],
            mapped_today=False,
            note='Add to effect_probe.cjs snapshot volatiles and move_proof_contract.MAPPED_VOLATILES.',
        ),
        dict(
            volatile='rollout',
            showdown_path='p.volatiles.rollout',
            fields=['duration (int 1..2)', 'hitCount (int 0..5)', 'contactHitCount (int 0..5)'],
            moves=['rollout'],
            mapped_today=False,
            note='Add to effect_probe.cjs snapshot volatiles and move_proof_contract.MAPPED_VOLATILES.',
        ),
        dict(
            volatile='iceball',
            showdown_path='p.volatiles.iceball',
            fields=['duration (int 1..2)', 'hitCount (int 0..5)', 'contactHitCount (int 0..5)'],
            moves=['iceball'],
            mapped_today=False,
            note='Add to effect_probe.cjs snapshot volatiles and move_proof_contract.MAPPED_VOLATILES.',
        ),
        dict(
            volatile='furycutter',
            showdown_path='p.volatiles.furycutter',
            fields=['duration (int 1..2)', 'multiplier (int in {1, 2, 4, 8, 16})'],
            moves=['furycutter'],
            mapped_today=False,
            note='Add to effect_probe.cjs snapshot volatiles and move_proof_contract.MAPPED_VOLATILES.',
        ),
    ],
    'G7': [
        dict(
            volatile='stockpile',
            showdown_path='p.volatiles.stockpile',
            fields=['layers (int 1..3)'],
            moves=['stockpile', 'spitup', 'swallow'],
            mapped_today=False,
            note='Add to effect_probe.cjs snapshot volatiles and move_proof_contract.MAPPED_VOLATILES.',
        ),
    ],
}


def snapshot_fields_needed(move_id: str) -> list[dict]:
    """Snapshot fields required to compare `move_id` in two-engine proofs."""
    gid = MOVE_GROUP[move_id]
    return [row for row in SNAPSHOT_FIELDS_NEEDED[gid] if move_id in row['moves']]


def derive_contract(move_id: str, facts: dict, *, abilities: set[str], items: set[str]) -> dict:
    """Combine target simulator's mechanical interaction contract with the L4 state contract."""
    move = facts['moves'][move_id]
    mechanical = mc.interaction_contract(
        move,
        facts,
        abilities=abilities,
        items=items,
        holders=lambda aid: mp.holders_of(facts, aid, move_id),
    )
    return dict(
        move=move_id,
        group=MOVE_GROUP[move_id],
        simulator_move_facts=move,
        mechanical_entries=mechanical,
        out_of_format=mc.out_of_format(move, facts, abilities=abilities, items=items),
        state_contract=STATE_CONTRACTS[move_id],
        snapshot_fields_needed=snapshot_fields_needed(move_id),
    )
