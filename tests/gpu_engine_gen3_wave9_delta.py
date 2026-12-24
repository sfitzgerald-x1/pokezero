"""Gen 3 wave 9 (W18 F-CRIT, then W22 Metal Powder) declared source deltas on gpu_engine/transition.py and state.py.

Every edit below is an exact (before, after) pair on W21's (6ae25d0d7f) source; undo() checks each pair occurs once and
only once and restores BEFORE_W18_*_SHA256 byte for byte. Those two digests are the exact SHA-256 identities measured for
the W21 sources W18 and W22 were integrated on, restated and not recomputed. `tests/gen3_w21_delta.py` starts from
before_wave9_transition() / before_wave9_state(), so every older delta test keeps running, unchanged, on its exact bytes.

PIN STEP (wave 9): CURRENT_TRANSITION_SHA256 and CURRENT_STATE_SHA256 are the live identities measured on this head.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Measured W21 (6ae25d0d7f) identities — the predecessor source bytes before Wave 9 (W18 + W22).
BEFORE_W18_TRANSITION_SHA256 = '1f79368a585fdfa8b0121ad0a7a7aa1c6509472e6112bf6c2e6389fe29478092'
BEFORE_W18_STATE_SHA256 = 'f5557c643961f48e234cac4d6f250bf9aeef04f9c806371928590932910c75ac'

# Measured live Wave 9 identities (W21 + W18 + W22).
CURRENT_TRANSITION_SHA256 = 'd013a90f6c9bf20ac2f4c53e4115be936d655746d833f82ec0ca9b24fe32b454'
CURRENT_STATE_SHA256 = 'f7ed4ac1eac491d953868ab033eef044284cd7f65b0f605053af8cc7d86953e6'

# Gen 3 batch W18 (F-CRIT) on gpu_engine/state.py: volatile bit 9 (FOCUS_ENERGY), BattleState.crit_third_draws (113),
# and its zero leaf in empty_state.
W18_STATE_DELTA = (
    ("TRUANT = 256  # volatile bit 8\n",
     "TRUANT = 256  # volatile bit 8\n"
     "# Gen 3 batch W18 (g07_volatile_bits.md:31; WIRE-RULINGS W18 \"State\", X8 F-CRIT row): volatiles.focusenergy, bit 9. Set by\n"
     "# Focus Energy (data/moves.ts:5977-6006; a second use fails, no onRestart); Baton-copied (no noCopy); not cleared by Gen 3\n"
     "# Haze; not copied by Transform; cleared on departure (entry.depart zeroes the mask) and at a faint (clearVolatile).\n"
     "FOCUS_ENERGY = 512  # volatile bit 9\n"),
    ("    held_extra_draws: jax.Array        # [B,2,15] int32, saved ChanceInputs.held_extra while suspended; 0 otherwise\n",
     "    held_extra_draws: jax.Array        # [B,2,15] int32, saved ChanceInputs.held_extra while suspended; 0 otherwise\n"
     "    # Gen 3 batch W18 (G8 binding text; WIRE-RULINGS W18 \"Draws\"): the one saved suspended-turn copy of the crit_third\n"
     "    # stream ([B,2,6], bound 3, salt 3605551; column hit-1 of the actor's row). Saved on suspension, preserved through\n"
     "    # replacement / hazard chains, restored before resumed execution, the original kept through repeated suspension,\n"
     "    # zeroed on completion; never resampled by Baton Pass or a new request. Appended after held_extra_draws (wave-9\n"
     "    # integration on the complete W21 layout); never read by position.\n"
     "    crit_third_draws: jax.Array        # [B,2,6] int32, saved ChanceInputs.crit_third while suspended; 0 otherwise\n"),
    ("        held_extra_draws=jnp.zeros((b,2,15),jnp.int32))\n",
     "        held_extra_draws=jnp.zeros((b,2,15),jnp.int32),\n"
     "        crit_third_draws=jnp.zeros((b,2,6),jnp.int32))\n"),
)

# Gen 3 wave 9 on gpu_engine/transition.py: W18 (FOCUS_ENERGY, _crit_holder, ChanceInputs.crit_third and its sample /
# shape check / resume replay / deferred save, single Pursuit intercept_critical, full-ratio hit 1 / hit 2 / W05 hit loop
# crits, Focus Energy self-target handler, faint clear) and W22 (Metal Powder transformed= at confusion self-hit, ordinary
# hit, W08 Future Sight / Doom Desire, and the W05 hit loop).
W18_W22_TRANSITION_DELTA = (
    ("from .state import get_locked_move, active_lock, LOCK_SLOT_LEAVES, LOCK_MON_LEAVES\n",
     "from .state import get_locked_move, active_lock, LOCK_SLOT_LEAVES, LOCK_MON_LEAVES\n"
     "from .state import FOCUS_ENERGY   # Gen 3 batch W18: volatiles.focusenergy, bit 9\n"),
    ("def _set_active(value, state, side, update):\n",
     "def _crit_holder(state, side):\n"
     "    \"\"\"Gen 3 batch W18 (condition 2, one crit function): the attacker's crit operands for critical.is_critical, read from\n"
     "    ONE state: dict(item=current item, species=current species (transform_species while transformed), focus_energy=its\n"
     "    FOCUS_ENERGY bit). Every crit site in this module (hit 1, hit 2, the W05 hit loop, the Pursuit interception) passes\n"
     "    exactly these (critical.attacker, shared with pursuit.intercept_critical).\"\"\"\n"
     "    return crits.attacker(state,side)\n"
     "\n"
     "\n"
     "def _set_active(value, state, side, update):\n"),
    ("    held_extra: jax.Array | None = None  # [B,2,15]; None means the value sample_chance_inputs draws\n",
     "    held_extra: jax.Array | None = None  # [B,2,15]; None means the value sample_chance_inputs draws\n"
     "    # Gen 3 batch W18 (G8 binding text; WIRE-RULINGS W18 \"Draws\"): the crit_third stream, [B,2,6] bound 3, salt\n"
     "    # critical.CRIT_THIRD_SALT (3605551). Read only at crit ratio 4, actor row, column hit-1: crit_third[s][h-1] == 0.\n"
     "    # Appended after held_extra (wave-9 integration); never read by position.\n"
     "    crit_third: jax.Array | None = None  # [B,2,6]; None means the value sample_chance_inputs draws\n"),
    ("OPTIONAL_CHANCE_FIELDS = (\n"
     "    'effect','shed_skin','random_power','residual_ties','multihit','delayed_accuracy','lock_fatigue','item_pick',\n"
     "    'quick_claw','held_extra')\n",
     "OPTIONAL_CHANCE_FIELDS = (\n"
     "    'effect','shed_skin','random_power','residual_ties','multihit','delayed_accuracy','lock_fatigue','item_pick',\n"
     "    'quick_claw','held_extra','crit_third')\n"),
    ("        quick_claw=held_rules.quick_claw_chance(keys),held_extra=held_rules.held_extra_chance(keys))\n",
     "        quick_claw=held_rules.quick_claw_chance(keys),held_extra=held_rules.held_extra_chance(keys),\n"
     "        crit_third=crits.crit_third_chance(keys))\n"),
    ("    # W06's lock_fatigue [B,2] (bound LOCK_FATIGUE_BOUND), W19's item_pick [B,2] (bound ITEM_PICK_BOUND), and W21's\n"
     "    # quick_claw [B] and held_extra [B,2,15], optional like effect / shed_skin / random_power / residual_ties; no bounds\n"
     "    # table exists here for any stream, so only the shape is checked.\n"
     "    shapes = dict(draws=(batch,2,12),phazing=(batch,2),secondary=(batch,2),sleep_talk=(batch,2),entry_ties=(batch,2),\n"
     "        initial_tie=(batch,),effect=(batch,2,5),shed_skin=(batch,2),random_power=(batch,2),residual_ties=(batch,8),\n"
     "        multihit=(batch,2,multihit_rules.MULTIHIT_WIDTH),delayed_accuracy=(batch,2),lock_fatigue=(batch,2),item_pick=(batch,2),\n"
     "        quick_claw=(batch,),held_extra=(batch,2,held_rules.HELD_EXTRA_WIDTH))\n",
     "    # W06's lock_fatigue [B,2] (bound LOCK_FATIGUE_BOUND), W19's item_pick [B,2] (bound ITEM_PICK_BOUND), W21's\n"
     "    # quick_claw [B] and held_extra [B,2,15], and W18's crit_third [B,2,6], optional like effect / shed_skin / random_power /\n"
     "    # residual_ties; no bounds table exists here for any stream, so only the shape is checked.\n"
     "    shapes = dict(draws=(batch,2,12),phazing=(batch,2),secondary=(batch,2),sleep_talk=(batch,2),entry_ties=(batch,2),\n"
     "        initial_tie=(batch,),effect=(batch,2,5),shed_skin=(batch,2),random_power=(batch,2),residual_ties=(batch,8),\n"
     "        multihit=(batch,2,multihit_rules.MULTIHIT_WIDTH),delayed_accuracy=(batch,2),lock_fatigue=(batch,2),item_pick=(batch,2),\n"
     "        quick_claw=(batch,),held_extra=(batch,2,held_rules.HELD_EXTRA_WIDTH),crit_third=(batch,2,crits.CRIT_THIRD_HITS))\n"),
    ("    quick_claw_draw=held_rules.turn_quick_claw_draw(state.quick_claw_draw,quick_claw_draw,ordinary_turn=live & ~replacement)\n",
     "    quick_claw_draw=held_rules.turn_quick_claw_draw(state.quick_claw_draw,quick_claw_draw,ordinary_turn=live & ~replacement)\n"
     "    # Gen 3 batch W18 (G8 binding text): the crit_third stream, the same way: sampled from these keys when absent, and a\n"
     "    # resumed suspended turn replays its saved copy (state.crit_third_draws) verbatim, never a fresh or supplied value, so\n"
     "    # a queued ratio-4 actor (the faster-Baton / slower-Focus-Energy counterexample) reads the draw it would have read\n"
     "    # unsuspended, through any number of repeated replacement / hazard pauses.\n"
     "    crit_third_draws=chance_inputs.crit_third\n"
     "    if crit_third_draws is None:crit_third_draws=crits.crit_third_chance(splits[:,1])\n"
     "    crit_third_draws=jnp.where(resuming[:,None,None],state.crit_third_draws,crit_third_draws)\n"),
    ("            _nightmare_before=work   # Gen 3 batch W13: the intercept's Effect Spore sleep on the pursuer\n"
     "            work,used,fainted,_contact_reveals = intercepts.intercept(work,side,slot[:,side],moves[:,side],\n"
     "                draws[:,side],table,eligible=eligible,contact_roll=phazing_draws[:,side],\n"
     "                sleep_roll=effect_draws[:,side,2],_reveal_masks=True,   # tier D: an Effect Spore sleep's 2+effect[s][2]\n"
     "                held_row=held_extra_draws[:,side])   # Gen 3 batch W21 (I4.R4): Focus Band hit 1, then Shell Bell\n",
     "            _nightmare_before=work   # Gen 3 batch W13: the intercept's Effect Spore sleep on the pursuer\n"
     "            # Gen 3 batch W18 (WIRE-RULINGS W18 \"Order\"): the interception's crit, computed ONCE on this pre-interception\n"
     "            # state with the full ratio and handed to the intercept and to both device consumers below.\n"
     "            _pursuit_crit=intercepts.intercept_critical(work,side,moves[:,side],draws[:,side],table,\n"
     "                crit_third=crit_third_draws[:,side,0])\n"
     "            work,used,fainted,_contact_reveals = intercepts.intercept(work,side,slot[:,side],moves[:,side],\n"
     "                draws[:,side],table,eligible=eligible,contact_roll=phazing_draws[:,side],\n"
     "                sleep_roll=effect_draws[:,side,2],_reveal_masks=True,   # tier D: an Effect Spore sleep's 2+effect[s][2]\n"
     "                held_row=held_extra_draws[:,side],   # Gen 3 batch W21 (I4.R4): Focus Band hit 1, then Shell Bell\n"
     "                critical=_pursuit_crit)\n"),
    ("                _sp_crit=draws[:,side][:,4]==0\n"
     "                if table.critical is not None:\n"
     "                    _sp_crit=crits.is_critical(table.critical,_sp_move,_active(_sp_before.ability,_sp_before,1-side),draws[:,side][:,4])\n",
     "                _sp_crit=_pursuit_crit   # Gen 3 batch W18: the intercept's own resolved crit, not a recomputation\n"),
    ("                _lw_crit=draws[:,side][:,4]==0\n"
     "                if table.critical is not None:\n"
     "                    _lw_crit=crits.is_critical(table.critical,_lw_move,_active(_lw_before.ability,_lw_before,1-side),draws[:,side][:,4])\n",
     "                _lw_crit=_pursuit_crit   # Gen 3 batch W18: the intercept's own resolved crit, not a recomputation\n"),
    ("        confusion_defense_num,confusion_defense_den = (1,1)\n"
     "        if table.combat is not None:\n"
     "            ability = _active(work.ability,work,side)\n"
     "            guts = table.combat.guts[ability]\n"
     "            hustle = table.combat.hustle[ability]\n"
     "            confusion_num,confusion_den = traits.attack_modifier(table.combat,ability,\n"
     "                _active(work.status,work,side),True,item_num=confusion_num,item_den=confusion_den)\n"
     "            # Damage modifiers: the self-hit is getDamage(pokemon, pokemon, 40), so a statused Marvel Scale holder's own\n"
     "            # ModifyDef applies (combat.defense_modifier); the typeless move takes no type item.\n"
     "            confusion_defense_num,confusion_defense_den = traits.defense_modifier(table.combat,ability,\n"
     "                _active(work.status,work,side),True)\n",
     "        confusion_defense_num,confusion_defense_den = (1,1)\n"
     "        if table.items is not None:\n"
     "            # Gen 3 batch W22 (I6): the self-hit is getDamage(pokemon, pokemon, 40), a Physical hit on the user itself\n"
     "            # (data/mods/gen4/conditions.ts:77; sim/battle-actions.ts:1649-1655), so the holder's own Def item applies\n"
     "            # (Metal Powder on an untransformed Ditto), chained with its ability below through the same Q12 ModifyDef\n"
     "            # chain as an ordinary hit. The flag is the acting side's own pokemon.transformed.\n"
     "            confusion_defense_num,confusion_defense_den = held.defense_modifier(table.items,\n"
     "                _active(work.item,work,side),_active(work.species,work,side),jnp.ones_like(eligible),\n"
     "                transformed=work.transformed[rows,side])\n"
     "        if table.combat is not None:\n"
     "            ability = _active(work.ability,work,side)\n"
     "            guts = table.combat.guts[ability]\n"
     "            hustle = table.combat.hustle[ability]\n"
     "            confusion_num,confusion_den = traits.attack_modifier(table.combat,ability,\n"
     "                _active(work.status,work,side),True,item_num=confusion_num,item_den=confusion_den)\n"
     "            # Damage modifiers: the self-hit is getDamage(pokemon, pokemon, 40), so a statused Marvel Scale holder's own\n"
     "            # ModifyDef applies (combat.defense_modifier); the typeless move takes no type item.\n"
     "            confusion_defense_num,confusion_defense_den = traits.defense_modifier(table.combat,ability,\n"
     "                _active(work.status,work,side),True,item_num=confusion_defense_num,item_den=confusion_defense_den)\n"),
    ("        if table.items is not None:\n"
     "            defense_num,defense_den = held.defense_modifier(table.items,\n"
     "                _active(work.item,work,foe),_active(work.species,work,foe),physical)\n",
     "        if table.items is not None:\n"
     "            # Gen 3 batch W22 (I6): the target's CURRENT item (X18) with the target side's own pokemon.transformed\n"
     "            # (items.defense_modifier: Metal Powder needs an untransformed Ditto).\n"
     "            defense_num,defense_den = held.defense_modifier(table.items,\n"
     "                _active(work.item,work,foe),_active(work.species,work,foe),physical,\n"
     "                transformed=work.transformed[rows,foe])\n"),
    ("        if table.critical is not None:\n"
     "            # Stick: the attacker's ModifyCritRatio +2 when a Farfetch'd holds it (critical.ratio; 1/4 is roll < 4).\n"
     "            critical = crits.is_critical(table.critical,move,_active(work.ability,work,foe),chance[:,4],\n"
     "                item=_active(work.item,work,side),species=_active(work.species,work,side))\n",
     "        if table.critical is not None:\n"
     "            # Gen 3 batch W18 (conditions 2, 3): the full ModifyCritRatio of the attacker's current item, current\n"
     "            # (transformed) species and Focus Energy; hit 1 reads draws[s][4] at ratios 1, 2, 3, 5 and crit_third[s][0]\n"
     "            # at ratio 4. The roll is consumed even when armor then vetoes it.\n"
     "            critical = crits.is_critical(table.critical,move,_active(work.ability,work,foe),chance[:,4],\n"
     "                third=crit_third_draws[rows,side,0],**_crit_holder(work,side))\n"),
    ("                _w08_defense_num,_w08_defense_den=held.defense_modifier(table.items,\n"
     "                    _active(work.item,work,foe),_active(work.species,work,foe),_w08_physical)\n",
     "                _w08_defense_num,_w08_defense_den=held.defense_modifier(table.items,\n"
     "                    _active(work.item,work,foe),_active(work.species,work,foe),_w08_physical,\n"
     "                    transformed=work.transformed[rows,foe])\n"),
    ("        if table.critical is not None:\n"
     "            critical2=crits.is_critical(table.critical,move,_active(work.ability,work,foe),_effect[:,0],\n"
     "                item=_active(work.item,work,side),species=_active(work.species,work,side))\n",
     "        if table.critical is not None:\n"
     "            # Gen 3 batch W18: hit 2 reads effect[s][0] at ratios 1, 2, 3, 5 and crit_third[s][1] at ratio 4.\n"
     "            critical2=crits.is_critical(table.critical,move,_active(work.ability,work,foe),_effect[:,0],\n"
     "                third=crit_third_draws[rows,side,1],**_crit_holder(work,side))\n"),
    ("                    _w05_dn,_w05_dd=held.defense_modifier(table.items,_active(work.item,work,foe),\n"
     "                        _active(work.species,work,foe),physical)\n",
     "                    # Gen 3 batch W22 x W05: every hit runs its own getDamage, so Metal Powder is read per hit from the\n"
     "                    # target's CURRENT item and transformed flag.\n"
     "                    _w05_dn,_w05_dd=held.defense_modifier(table.items,_active(work.item,work,foe),\n"
     "                        _active(work.species,work,foe),physical,transformed=work.transformed[rows,foe])\n"),
    ("                if table.critical is not None:\n"
     "                    _w05_crit=crits.is_critical(table.critical,move,_active(work.ability,work,foe),_w05_crit_roll,\n"
     "                        item=_active(work.item,work,side),species=_active(work.species,work,side))\n",
     "                if table.critical is not None:\n"
     "                    # Gen 3 batch W18 x W05: hit h at the full ratio of the attacker as it stands at this hit; its own\n"
     "                    # 16-way roll (multihit.hit_rolls) at ratios 1, 2, 3, 5 and crit_third[s][h-1] at ratio 4.\n"
     "                    _w05_crit=crits.is_critical(table.critical,move,_active(work.ability,work,foe),_w05_crit_roll,\n"
     "                        third=crit_third_draws[rows,side,_w05_h-1],**_crit_holder(work,side))\n"),
    ("            if _device_public is not None:device_public.destiny_bond(_device_public,work,side,_bond)\n",
     "            if _device_public is not None:device_public.destiny_bond(_device_public,work,side,_bond)\n"
     "            if table.critical is not None and table.critical.focus_energy is not None:\n"
     "                # Gen 3 batch W18 (WIRE-RULINGS W18; data/moves.ts:5977-6006): Focus Energy, target self, accuracy true\n"
     "                # (no accuracy draw is read), volatileStatus focusenergy: -start|X|move: Focus Energy. No onRestart, so a\n"
     "                # holder that already has the volatile fails (sim/pokemon.ts:2006-2007; -fail). Protect and a Substitute\n"
     "                # do not apply to a self-target move; `acts` is the executing-move gate, as for Destiny Bond above. It\n"
     "                # creates no same-turn later draw (X20): its user has no second action this turn.\n"
     "                _fe_use=acts & table.critical.focus_energy[move]\n"
     "                _fe_had=(_active(work.volatile,work,side)&jnp.uint32(FOCUS_ENERGY))!=0\n"
     "                _fe_start=_fe_use & ~_fe_had\n"
     "                work=work._replace(volatile=_set_active(work.volatile,work,side,jnp.where(_fe_start,\n"
     "                    _active(work.volatile,work,side)|jnp.uint32(FOCUS_ENERGY),_active(work.volatile,work,side))))\n"
     "                # No owning lifecycle receipt exists for the -start / -fail lines yet: fail closed (UNKNOWN), as Destiny Bond.\n"
     "                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_fe_use)\n"
     "                if _device_public is not None:\n"
     "                    device_public.volatile(_device_public,work,side,'focusenergy',\n"
     "                        (_active(work.volatile,work,side)&jnp.uint32(FOCUS_ENERGY))!=0,_fe_use)\n"),
    ("    # clearVolatile at the faint also ends Destiny Bond (design 2.4) and volatiles['truant'] (24c80eef), and (Gen 3 batch\n"
     "    # W13, g07_volatile_bits.md bits 3, 18, 19) ingrain, nightmare and curse: residual_volatiles.FAINT_CLEAR.\n"
     "    work=work._replace(volatile=jnp.where(work.hp>0,work.volatile,\n"
     "        work.volatile & jnp.uint32(~(DESTINY_BOND|TRUANT|residual_volatiles.FAINT_CLEAR)&0xffffffff)))\n",
     "    # clearVolatile at the faint also ends Destiny Bond (design 2.4) and volatiles['truant'] (24c80eef), and (Gen 3 batch\n"
     "    # W13, g07_volatile_bits.md bits 3, 18, 19) ingrain, nightmare and curse: residual_volatiles.FAINT_CLEAR; and (Gen 3\n"
     "    # batch W18, X8 F-CRIT row) focusenergy, bit 9.\n"
     "    work=work._replace(volatile=jnp.where(work.hp>0,work.volatile,\n"
     "        work.volatile & jnp.uint32(~(DESTINY_BOND|TRUANT|residual_volatiles.FAINT_CLEAR|FOCUS_ENERGY)&0xffffffff)))\n"),
    ("    work = work._replace(held_extra_draws=jnp.where(defer_residual[:,None,None],held_extra_draws,0))\n",
     "    work = work._replace(held_extra_draws=jnp.where(defer_residual[:,None,None],held_extra_draws,0))\n"
     "    # Gen 3 batch W18 (G8): and of the crit_third stream (both rows, all six hit columns, verbatim), zero otherwise. On a\n"
     "    # resumed pause crit_third_draws IS state.crit_third_draws (restored above), so the original block survives.\n"
     "    work = work._replace(crit_third_draws=jnp.where(defer_residual[:,None,None],crit_third_draws,0))\n"),
)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def undo(text: str, delta) -> str:
    for before, after in reversed(delta):
        if text.count(after) != 1:
            raise AssertionError(f'wave-9 edit not found exactly once: {after.splitlines()[0]!r}')
        text = text.replace(after, before, 1)
    return text


def live(name: str) -> str:
    from tests.gpu_engine_gen3_wave10_delta import before_wave10_state, before_wave10_transition
    if name == 'transition.py':
        return before_wave10_transition()
    if name == 'state.py':
        return before_wave10_state()
    return (ROOT / 'gpu_engine' / name).read_text(encoding='utf-8')


def _restored(text: str, delta, expected: str, label: str) -> str:
    out = undo(text, delta)
    got = sha256(out)
    if got != expected:
        raise AssertionError(f'{label}: undoing wave 9 gave {got}, expected W21 {expected}')
    return out


def before_wave9_transition():
    """W21's exact transition.py: the live source with the wave-9 edits undone, its measured identity asserted."""
    return _restored(live('transition.py'), W18_W22_TRANSITION_DELTA, BEFORE_W18_TRANSITION_SHA256, 'transition.py')


def before_wave9_state():
    """W21's exact state.py, likewise."""
    return _restored(live('state.py'), W18_STATE_DELTA, BEFORE_W18_STATE_SHA256, 'state.py')


# Historical aliases kept for existing callers/tests.
wave2_transition = before_wave9_transition
wave2_state = before_wave9_state
