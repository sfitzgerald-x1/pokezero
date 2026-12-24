"""Every use of transition's effect stream is a consumer the exact-chance plans observe; pure Python, no JAX import.

finite_law's effect.{s}.{c} axes are enumerated only where chance_consumers, phase_d_chance and ordinary_law gate them, and
an inactive axis carries a fixed 0. So the proof is lossless only while every place transition.py reads an effect value is
one of the consumers those plans observe, reading the column and with the arithmetic the plans assume. A new, moved or
rewritten reader would misprice an exact root without any error. transition.py's SOURCE_PINS refuse any edit until the pins
are refreshed, but a refresh is mechanical (scripts/refresh_source_pins.py). This test makes it insufficient: every use of
the stream, and of the whole ChanceInputs, is keyed by its enclosing function, the expression around it and a digest of its
whole enclosing statement, and so is every assignment to the gates that switch a consumer on (GATES). So a new reader, a column swap, or a changed threshold or offset changes the snapshot, and its
author has to re-review the plans' effect gating (chance_consumers.plan_for_state, phase_d_chance.plan_for_state,
ordinary_law.plan_for_state) before updating REVIEWED. `python3 tests/test_gpu_engine_effect_stream_readers.py --print`
prints the current snapshot with each statement.
"""
import ast
import collections
import hashlib
from pathlib import Path
import re
import sys
import unittest

from gen3_w21_delta import before_w21_transition
from tests.gpu_engine_gen3_wave9_delta import before_wave9_transition
from tests.gpu_engine_gen3_wave11_delta import before_wave11_transition
from tests.gpu_engine_gen3_wave12_delta import before_wave12_transition
from tests.gpu_engine_gen3_wave13_delta import before_wave13_transition

TRANSITION =Path(__file__).resolve().parents[1] / 'gpu_engine' / 'transition.py'
# Gen 3 W05: `_w05_effect` is the hit loop's copy of the actor's effect row (effect_draws[rows, side]); it is passed to
# multihit.contact_event (hit 1's Effect Spore sleep, effect[s][2]) and multihit.hit_rolls (hit 2's crit and damage
# rolls, effect[s][0] / effect[s][1]). It is followed exactly as `_effect` is.
W05_ALIASES = frozenset({'_w05_effect'})
STREAM_NAMES = frozenset({'effect_draws', '_effect', 'shed_skin_draws'}) | W05_ALIASES   # loads and stores (an AugAssign target is a store)
STREAM_ATTRS = frozenset({'effect_draws', 'effect', 'shed_skin_draws', 'shed_skin'})    # attribute loads, e.g. chance_inputs.effect, state.effect_draws
WHOLE = frozenset({'chance_inputs'})                    # any use of the whole object: indexing, unpacking, _asdict(), zip
FIELD_STRINGS = frozenset({'effect', 'effect_draws', 'shed_skin', 'shed_skin_draws'})   # a string naming the field, e.g. getattr(x, 'effect')
# The conditions that switch an effect consumer on, which the plans' gating copies: every assignment to these names is
# keyed too, so a changed gate (say hits>1 becoming hits>0) needs the same re-review as a changed read.
# Gen 3 W05: `_w05_move` is the dispatch gate that sends a lane to the W05 hit loop (and so to the `_w05_effect`
# readers) instead of the second-hit and post-move contact readers; it is gated exactly as `_second` is.
W05_GATES = frozenset({'_w05_move'})
GATES = frozenset({'_second', '_yawn_counter', '_yawn_holder', '_yawn_sleep', '_wrap_holder', '_wrap_held', '_wrap_tick',
                   '_perish_continues', '_perish_holder', '_perish_first', 'tie', 'event_keys', '_shed_skin_cure'}) | W05_GATES

# Fingerprints of the W05 alias uses and gate assignments: measured values, each for the one statement named beside it.
# test_the_w05_alias_and_gate_fingerprints_are_measured fails with the computed value and the rendered statement if
# one of them changes.
W05_CONTACT_EVENT_DIGEST = 'a4188ac7890a08d8'             # _ce = multihit_rules.contact_event(..., _w05_effect, _w05_rows)
W05_HIT_ROLLS_DIGEST = '1d93243a68dfa070'                 # _w05_crit_roll, _w05_damage_roll = multihit_rules.hit_rolls(...)
W05_DISPATCH_DEFAULT_DIGEST = '5cd28c685e2456b5'              # _w05_move = jnp.zeros_like(acts)
W05_DISPATCH_GATE_DIGEST = 'fbba6a97989e36d4'             # W17 adds Beat Up to the W05 loop, including hit 2's effect rolls.
# (constant name, its value, enclosing function, expression around the use or 'gate <name>', a text that picks the
# one enclosing statement among keys sharing the first two fields)
W05_E1_SITES = (
    ('W05_CONTACT_EVENT_DIGEST', W05_CONTACT_EVENT_DIGEST, '_w05_after_hit',
     'multihit_rules.contact_event(table.multihit, move, h, ran, dealt_h, sub_h, phazing_draws[rows, side], _w05_effect, _w05_rows)',
     'contact_event'),
    ('W05_HIT_ROLLS_DIGEST', W05_HIT_ROLLS_DIGEST, 'step_with_chance',
     'multihit_rules.hit_rolls(_w05_h, chance, _w05_effect, _w05_rows)', 'hit_rolls'),
    ('W05_DISPATCH_DEFAULT_DIGEST', W05_DISPATCH_DEFAULT_DIGEST, 'step_with_chance', 'gate _w05_move', 'jnp.zeros_like(acts)'),
    ('W05_DISPATCH_GATE_DIGEST', W05_DISPATCH_GATE_DIGEST, 'step_with_chance', 'gate _w05_move',
     'table.multihit.contact_per_hit[move]'),
)
# The alias's own definition is the accepted W05 actor-row statement (`_w05_effect = effect_draws[rows, side]`), so its
# store is keyed by that statement's accepted digest; the measuring test checks the two keys render the same statement.
W05_ACTOR_ROW = ('step_with_chance', 'effect_draws[rows, side]', '98170396438285bd')
W05_ALIAS_DEFINITION = ('step_with_chance', '_w05_effect = effect_draws[rows, side]', W05_ACTOR_ROW[2])

# Gen 3 W26: the fingerprint of `conversion_type_draws = chance_inputs.conversion_type`, measured with --print at 5d8340adb2.
W26_CONVERSION_TYPE_DIGEST = '44835d20e6c9c7a0'

# Snapshot rendering uses the CI Python 3.13 ast.unparse formatter.
# (enclosing function, the expression around the use, digest of the enclosing statement) -> count
# Infatuation review: old columns/saved replay are unchanged, the independent
# fifth column is observed for an existing relation or same-turn opposing Attract.
REVIEWED = {
    ('step_with_chance', '(effect_draws, effect_chance(splits[:, 1])[..., 4:])', 'a2d13e46f33d9f41'): 1,
    ('step_with_chance', '_effect = effect_draws[rows, side]', '7f5df1dc7c8e6bf2'): 1,
    ('step_with_chance', '_effect[:, 0]', '5a8ffe9b41bf21f8'): 1,
    ('step_with_chance', '_effect[:, 0]', 'd3837b047324fe45'): 1,
    # The second hit's two damage rolls (damage2, damage2_cc). Gen 3 W04 appended the screen argument; Gen 3 W07 (wave 6)
    # passes its final multiplier (final_num / final_den = _w07_final_num / _w07_final_den). The column (1) and the
    # 85 + roll offset are unchanged by both.
    ('step_with_chance', '_effect[:, 1]', '39bcf5dd243212ab'): 1,
    ('step_with_chance', '_effect[:, 1]', 'bb2af13e947ce128'): 1,
    ('step_with_chance', 'chance_inputs.draws', '653cd7a43c8cba1a'): 1,
    ('step_with_chance', 'chance_inputs.effect', '89911b9f6b3ff76e'): 1,
    ('step_with_chance', 'chance_inputs.entry_ties', '57f87950e8336da9'): 1,
    ('step_with_chance', 'chance_inputs.initial_tie', '9b7a3d3766e1c57c'): 1,
    ('step_with_chance', 'chance_inputs.phazing', '01581d9737c0f395'): 1,
    ('step_with_chance', 'chance_inputs.secondary', 'f5b5a9ab28d576ff'): 1,
    ('step_with_chance', 'chance_inputs.sleep_talk', '6be5687bad2958b1'): 1,
    ('step_with_chance', 'effect_draws = chance_inputs.effect', '89911b9f6b3ff76e'): 2,
    ('step_with_chance', 'effect_draws = effect_chance(splits[:, 1])', '0f130d6ceb9f662e'): 1,
    ('step_with_chance', 'effect_draws = jnp.concatenate((effect_draws, effect_chance(splits[:, 1])[..., 4:]), axis=-1)', 'a2d13e46f33d9f41'): 1,
    ('step_with_chance', 'effect_draws = jnp.where(resuming[:, None, None], state.effect_draws, effect_draws)', 'b46e3faddf766b3e'): 1,
    ('step_with_chance', 'effect_draws is None', 'fedd903f55b03880'): 1,
    ('step_with_chance', 'effect_draws.shape', 'e62018b93d213ded'): 1,
    ('step_with_chance', 'effect_draws[:, 1, 3]', 'a58fb5741ca7831d'): 1,
    ('step_with_chance', 'effect_draws[:, side, 2]', '817f323b84511227'): 1,
    ('step_with_chance', 'effect_draws[rows, side, 2]', 'ea96e049c275d980'): 1,
    # Gen 3 W12 (wave 3): before_move's sleep_usable is _sleep_eligible (Snore acts while asleep). The Attract roll still
    # reads column 4 under the same infatuation relation.
    ('step_with_chance', 'effect_draws[rows, side, 4]', '658e9e652eeac7a6'): 1,
    ('step_with_chance', 'effect_draws[rows, side]', '7f5df1dc7c8e6bf2'): 1,
    # Gen 3 W08 (wave 3): a mon whose delayed-attack KO is still queued (_w08_pending) runs its Perish handler and keeps
    # the battle open for it. The pair's order (_perish_first, effect[1][3]) is read and used as before.
    ('step_with_chance', 'gate _perish_continues', 'b2a8989e9ebf35f8'): 1,
    ('step_with_chance', 'gate _perish_first', 'a58fb5741ca7831d'): 1,
    ('step_with_chance', 'gate _perish_holder', '902fa5d9235e35b6'): 1,
    ('step_with_chance', 'gate _wrap_held', '22569d4bbf65f598'): 1,
    ('step_with_chance', 'gate _wrap_holder', '7a99fb53264f7804'): 1,
    ('step_with_chance', 'gate _wrap_tick', 'd01dc288c92376e7'): 1,
    ('step_with_chance', 'gate _yawn_counter', 'e8e7928c1fd8ab6e'): 1,
    ('step_with_chance', 'gate _yawn_holder', 'f39efe625b1ee9be'): 1,
    ('step_with_chance', 'gate _yawn_sleep', '0088b5859e70205d'): 1,
    ('step_with_chance', 'gate _yawn_sleep', 'c57fe97b2ab6eeec'): 1,
    # Gen 3 W06 (wave 5): `&= ~_w06_yawn_blocked`, an Uproar on the field stops Yawn's sleep. It only narrows the gate; the
    # duration column (effect[s][2]) is unchanged.
    ('step_with_chance', 'gate _yawn_sleep', 'ec9cfea43b4478fa'): 1,
    ('step_with_chance', 'gate event_keys', '06962d48c87c7b2f'): 1,
    ('step_with_chance', 'jnp.where(resuming[:, None, None], state.effect_draws, effect_draws)', 'b46e3faddf766b3e'): 2,
    ('step_with_public', 'chance_inputs is None', '1455bf5b131674e9'): 1,
    ('step_with_public', 'sample_chance_inputs(state) if chance_inputs is None else chance_inputs', '1455bf5b131674e9'): 1,
    # Shed Skin cure, saved continuation, and shared chance-capsule declarations.
    ('step_with_chance', 'chance_inputs.initial_tie', '80e55ffb01720a47'): 1,
    ('step_with_chance', 'chance_inputs.shed_skin', '44372a908d7c17df'): 1,
    ('step_with_chance', 'gate _shed_skin_cure', '7c7bcac707fc9518'): 1,
    ('step_with_chance', 'jnp.where(defer_residual[:, None, None], effect_draws, 0)', '10dca801ea751ce1'): 1,
    ('step_with_chance', 'jnp.where(defer_residual[:, None], shed_skin_draws, 0)', '10dca801ea751ce1'): 1,
    ('step_with_chance', 'jnp.where(resuming[:, None], state.shed_skin_draws, shed_skin_draws)', '5a5cb644276082f7'): 2,
    ('step_with_chance', 'shed_skin_draws = chance_inputs.shed_skin', '44372a908d7c17df'): 2,
    ('step_with_chance', 'shed_skin_draws = jnp.where(resuming[:, None], state.shed_skin_draws, shed_skin_draws)', '5a5cb644276082f7'): 1,
    ('step_with_chance', 'shed_skin_draws = shed_skin_chance(splits[:, 1])', '71029f5924b33fae'): 1,
    ('step_with_chance', 'shed_skin_draws is None', '717ac1585966e566'): 1,
    ('step_with_chance', 'shed_skin_draws[rows, side]', '7c7bcac707fc9518'): 1,
    ('step_with_chance', 'table.entry.shed_skin is not None', '5260e6d97205bbbc'): 1,
    ('step_with_chance', 'table.entry.shed_skin[_active(work.ability, work, side)]', '7c7bcac707fc9518'): 1,
    # Gen 3 W19 (wave 6): the shape check is keyed by field name instead of zipping positions. The first use compares the
    # field names with the declared ones; the second is the shape loop, which only reads shape and dtype
    # (SHAPE_LOOP_STATEMENT pins its whole text).
    ('step_with_chance', "getattr(chance_inputs, '_fields', None)", '80f532dc6244080f'): 1,
    ('step_with_chance', 'getattr(chance_inputs, name)', 'e2248cadb1dd47e1'): 1,
    # Whole-ChanceInputs accesses to three later streams, none an effect coordinate: W08's delayed_accuracy (wave 3),
    # W06's lock_fatigue (wave 5) and W19's item_pick (wave 6).
    ('step_with_chance', 'chance_inputs.delayed_accuracy', '8c60b5f812724afb'): 1,
    ('step_with_chance', 'chance_inputs.lock_fatigue', 'fe37e9c4909a2a7b'): 1,
    ('step_with_chance', 'chance_inputs.item_pick', 'd48a09080193a279'): 1,
    # Gen 3 W03b random_power stream: a whole-ChanceInputs access (the stream is not an effect coordinate).
    ('step_with_chance', 'chance_inputs.random_power', '7519c2134e78d2af'): 1,
    # W13 retains effect.0.3 exclusively for the partial-trap pair; both-seat reachability and identity observation remain unchanged. Ingrain, Nightmare and Curse append independent residual_ties columns 0–2, with no effect-column reuse. The separate planners declare or refuse those consumers; ordinary_law refuses an active unsupported residual operand. Gen 3 W06 (wave 5) appends the Uproar pair on residual_ties column 3 (UPROAR_RESIDUAL_TIE_COLUMN) at the end of the same concatenation, so effect.0.3 keeps its position and its one consumer. Gen 3 W10 (wave 7) appends the Taunt pair on residual_ties column 4 the same way. Columns 5–7 have no reader in this statement.
    ('step_with_chance', 'gate tie', '8ae921d9049e712c'): 1,
    ('step_with_chance', 'effect_draws[:, 0, 3, None]', '8ae921d9049e712c'): 1,
    ('step_with_chance', 'chance_inputs.residual_ties', 'a9d539dea1992cd9'): 1,
    # Gen 3 W05 multi-hit loop. The Bonemerang second-hit gate and the two post-move apply_contact calls gain
    # `& ~_w05_move` and nothing else (test_the_w05_exclusions_restore_the_k_statements): a W05 lane (multihit.hits != 0
    # or multihit.contact_per_hit) skips them, every other lane keeps the K statement's columns, thresholds and offsets.
    ('step_with_chance', 'gate _second', 'c563e7f8d9a453a3'): 1,
    ('step_with_chance', 'effect_draws[rows, side, 2]', 'bd988be67bdf21c8'): 1,
    ('step_with_chance', 'effect_draws[rows, side, 2]', 'b32436ab4e0db95d'): 1,
    # The W05 hit loop's actor row: multihit.hit_rolls reads effect[s][0] / effect[s][1] for hit 2 (the columns and
    # 85 + roll offset of the second-hit reads above) and multihit.contact_rolls reads effect[s][2] for hit 1's Effect
    # Spore sleep (the column of the post-move apply_contact reads above). Same columns, same meaning; a lane reads them
    # either here or there (the `_w05_move` exclusions), never both. Hits 3+ read the multihit stream, not effect.
    ('step_with_chance', 'effect_draws[rows, side]', '98170396438285bd'): 1,
    # Gen 3 W05 multihit stream: a whole-ChanceInputs access (the stream is not an effect coordinate).
    ('step_with_chance', 'chance_inputs.multihit', '8269944e0f49eae0'): 1,
    # Gen 3 W05 alias and dispatch gate. The actor row is followed through `_w05_effect` to its two readers, and both
    # assignments to `_w05_move` are keyed, so a change downstream of the actor-row assignment (an operand, a column,
    # an offset, the dispatch predicate) changes the snapshot like a change to `_effect` or `_second` does.
    W05_ALIAS_DEFINITION: 1,
    W05_E1_SITES[0][2:4] + (W05_CONTACT_EVENT_DIGEST,): 1,
    W05_E1_SITES[1][2:4] + (W05_HIT_ROLLS_DIGEST,): 1,
    ('step_with_chance', 'gate _w05_move', W05_DISPATCH_DEFAULT_DIGEST): 1,
    ('step_with_chance', 'gate _w05_move', W05_DISPATCH_GATE_DIGEST): 1,
}

# K's entries for the three statements the W05 batch changed only by `& ~_w05_move` (the K snapshot, kept literal).
K_REVIEWED_BEFORE_W05 = {
    ('step_with_chance', 'effect_draws[rows, side, 2]', 'e16344807b2214e1'): 1,
    ('step_with_chance', 'effect_draws[rows, side, 2]', 'e3536277377b7b2a'): 1,
    ('step_with_chance', 'gate _second', 'c9e42262b234db09'): 1,
}
# The current entries for those three statements, and the source edits that take each back to its K text.
W05_EXCLUDED = (
    ('step_with_chance', 'gate _second', 'c563e7f8d9a453a3'),
    ('step_with_chance', 'effect_draws[rows, side, 2]', 'bd988be67bdf21c8'),
    ('step_with_chance', 'effect_draws[rows, side, 2]', 'b32436ab4e0db95d'),
)
W05_EXCLUSIONS = (
    ('(table.damage_moves.hits[move]>1) & ~_w05_move', '(table.damage_moves.hits[move]>1)', 1),
    ('& ~hits_sub & ~_w05_move,item_table=table.items,', '& ~hits_sub,item_table=table.items,', 2),
)


# Fidelity tier D: the effect[s][2] value transition passes on as `sleep_roll` is consumed in secondary.apply_contact
# (2 + sleep_roll for an Effect Spore sleep) and passed through by pursuit.intercept. Every use of that name in those
# modules, and every assignment to the gates that decide an Effect Spore sleep, is keyed the same way.
SLEEP_ROLL_MODULES = ('secondary.py', 'pursuit.py')
SLEEP_ROLL_NAMES = frozenset({'sleep_roll'})
SLEEP_ROLL_GATES = frozenset({'spore', 'status', 'rolled', 'proc', 'slept'})
SLEEP_ROLL_FUNCTIONS = frozenset({'apply_contact', 'intercept'})   # the gate names recur elsewhere in secondary.py


def sleep_roll_readers():
    found, statements = collections.Counter(), {}
    for name in SLEEP_ROLL_MODULES:
        counts, texts, _ = readers((TRANSITION.with_name(name)).read_text(), names=SLEEP_ROLL_NAMES, attrs=frozenset(),
                                   whole_names=frozenset(), gates=SLEEP_ROLL_GATES)
        for key, count in counts.items():
            if key[0] in SLEEP_ROLL_FUNCTIONS:
                found[(name, *key)] += count;statements[(name, *key)] = texts[key]
    return found, statements
SLEEP_ROLL_REVIEWED = {
    ('pursuit.py', 'intercept', 'jnp.zeros_like(contact_roll) if sleep_roll is None else sleep_roll', 'ba6d07bd01c4aa50'): 1,
    ('pursuit.py', 'intercept', 'sleep_roll is None', 'ba6d07bd01c4aa50'): 1,
    # Gen 3 W04b Safeguard narrows application after rolling (& ~_safeguarded); no additional duration consumer.
    # Gen 3 W06 (wave 5) narrows it once more: `& ~_uproar`, where _uproar = (status == SLP) & locks.sleep_blocked(...), so
    # an Uproar stops the sleep after the roll. The proc threshold (`rolled`), the status sample and the 2 + sleep_roll
    # duration are unchanged, and a blocked sleep reads no duration.
    ('secondary.py', 'apply_contact', 'gate proc', 'f9f973fd468558d2'): 1,
    ('secondary.py', 'apply_contact', 'gate rolled', '3becf7407f15669f'): 1,
    ('secondary.py', 'apply_contact', 'gate slept', '4ea0471ca753fbc2'): 1,
    ('secondary.py', 'apply_contact', 'gate spore', '78091197fa96a1e4'): 1,
    ('secondary.py', 'apply_contact', 'gate status', 'dfc5804fe1a7d584'): 1,
    ('secondary.py', 'apply_contact', 'gate status', 'e486262ac6f66245'): 1,
    ('secondary.py', 'apply_contact', 'jnp.asarray(sleep_roll, jnp.int32)', '18069047a31d8b59'): 1,
    ('secondary.py', 'apply_contact', 'sleep_roll is None', 'c61efa852f8640ca'): 1,
}


def _statement(node, parents):
    while not isinstance(node, ast.stmt):
        node = parents[node]
    return node


def _render(stmt):
    """A compound statement contributes only its header; its body's statements are keyed on their own."""
    if isinstance(stmt, (ast.If, ast.While)):
        return f'{type(stmt).__name__.lower()} {ast.unparse(stmt.test)}'
    if isinstance(stmt, (ast.For, ast.AsyncFor)):
        return f'for {ast.unparse(stmt.target)} in {ast.unparse(stmt.iter)}'
    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        return 'with ' + ', '.join(ast.unparse(item) for item in stmt.items)
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return f'def {stmt.name}({ast.unparse(stmt.args)})'
    return _unparse(stmt)


def _unparse(node):
    """ast.unparse as CI's Python 3.13 writes it: a tuple assignment target has no parentheses (`a, b = f()`). Older
    versions write `(a, b) = f()`, which would give an unchanged statement another digest."""
    def target(t):
        if not isinstance(t, ast.Tuple) or not t.elts:
            return ast.unparse(t)
        return ', '.join(ast.unparse(e) for e in t.elts) + (',' if len(t.elts) == 1 else '')
    if isinstance(node, ast.Assign):
        return ''.join(target(t) + ' = ' for t in node.targets) + ast.unparse(node.value)
    return ast.unparse(node)


# The only two statements of transition.py that may name the effect field in a string (Gen 3 W19's name-keyed shape check).
# Neither passes a value on: the tuple says which streams may be None, and the loop reads each stream's shape and dtype and
# raises. Each is recognised only as this exact statement, at this exact place, exactly once; the strings of any other
# statement, and any other use of OPTIONAL_CHANCE_FIELDS, are still reported.
OPTIONAL_FIELDS_NAME = 'OPTIONAL_CHANCE_FIELDS'
PRE_W21_OPTIONAL_FIELDS = ('effect', 'shed_skin', 'random_power', 'residual_ties', 'multihit', 'delayed_accuracy',
                           'lock_fatigue', 'item_pick')
W21_OPTIONAL_FIELDS = PRE_W21_OPTIONAL_FIELDS + ('quick_claw', 'held_extra')
W18_OPTIONAL_FIELDS = W21_OPTIONAL_FIELDS + ('crit_third',)
W26_OPTIONAL_FIELDS = W18_OPTIONAL_FIELDS + ('conversion_type',)
W27_OPTIONAL_FIELDS = W26_OPTIONAL_FIELDS + ('bounce_accuracy',)
OPTIONAL_FIELDS = W27_OPTIONAL_FIELDS + ('caller_pick', 'metronome')
OPTIONAL_FIELDS_STATEMENT = f'OPTIONAL_CHANCE_FIELDS = {OPTIONAL_FIELDS!r}\n'
SHAPE_LOOP_STATEMENT = '''
for name, shape in shapes.items():
    value = getattr(chance_inputs, name)
    if value is None and name in OPTIONAL_CHANCE_FIELDS: continue
    compatible = (name == 'effect' and value is not None and value.shape == (batch, 2, 4))
    if value is None or (value.shape != shape and not compatible) or not jnp.issubdtype(value.dtype, jnp.integer):
        raise ValueError('chance inputs must have declared integer batch shapes')
'''


def _reviewed_string_nodes(tree, optional_fields):
    """The nodes inside the two reviewed statements: module-level OPTIONAL_CHANCE_FIELDS and the shape loop directly in
    step_with_chance's body. A statement that is altered, moved or duplicated contributes none."""
    steps = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'step_with_chance']
    allowed = set()
    for body, text in ((tree.body, f'OPTIONAL_CHANCE_FIELDS = {optional_fields!r}'),
                       (steps[0].body if len(steps) == 1 else [], SHAPE_LOOP_STATEMENT)):
        want = ast.dump(ast.parse(text).body[0])
        matches = [stmt for stmt in body if ast.dump(stmt) == want]
        if len(matches) == 1:
            allowed.update(ast.walk(matches[0]))
    return allowed


def readers(source, names=STREAM_NAMES, attrs=STREAM_ATTRS, whole_names=WHOLE, gates=GATES, *, optional_fields=OPTIONAL_FIELDS):
    """(snapshot Counter, {key: rendered statement}, [line of each unreviewed field-name string constant or
    OPTIONAL_CHANCE_FIELDS use]) for `source`."""
    tree = ast.parse(source)
    reviewed_strings = _reviewed_string_nodes(tree, optional_fields)
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def enclosing(node):
        while node in parents:
            node = parents[node]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return node.name
        return '<module>'

    def around(node):
        parent = parents.get(node)
        if isinstance(parent, (ast.keyword, ast.Starred)):
            parent = parents[parent]
        return _unparse(parent)

    found, statements, strings = collections.Counter(), {}, []
    for node in ast.walk(tree):
        stream = isinstance(node, ast.Name) and node.id in names
        whole = isinstance(node, ast.Name) and node.id in whole_names and isinstance(node.ctx, ast.Load)
        attr = isinstance(node, ast.Attribute) and node.attr in attrs and isinstance(node.ctx, ast.Load)
        if ((isinstance(node, ast.Constant) and node.value in FIELD_STRINGS
             or isinstance(node, ast.Name) and node.id == OPTIONAL_FIELDS_NAME) and node not in reviewed_strings):
            strings.append(node.lineno)
        if stream or whole or attr:
            text = _render(_statement(node, parents))
            key = (enclosing(node), around(node), hashlib.sha256(text.encode()).hexdigest()[:16])
            found[key] += 1
            statements[key] = text
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            found_gates = sorted({n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name) and n.id in gates})
            for gate in found_gates:
                text = _unparse(node)
                key = (enclosing(node), 'gate ' + gate, hashlib.sha256(text.encode()).hexdigest()[:16])
                found[key] += 1
                statements[key] = text
    return found, statements, strings


class EffectStreamReaderTests(unittest.TestCase):
    def test_w21_changes_only_its_declared_uses(self):
        """REVIEWED's digests are measured on the W05 text, which gen3_w21_delta restores byte for byte. W21's own uses are
        compared as statement text, so no digest is written here without having been measured: two whole-ChanceInputs reads
        (quick_claw and held_extra are not effect coordinates), and Pursuit's interception call, which gains only the
        Focus Band / Shell Bell row (its Effect Spore sleep operand, effect[s][2], is unchanged)."""
        old, old_text, old_strings = readers(before_w21_transition(), optional_fields=PRE_W21_OPTIONAL_FIELDS)
        new, new_text, new_strings = readers(before_wave9_transition(), optional_fields=W21_OPTIONAL_FIELDS)
        self.assertEqual((old_strings, new_strings), ([], []))
        gone = sorted((k[0], k[1], old_text[k], n) for k, n in (old - new).items())
        added = sorted((k[0], k[1], new_text[k], n) for k, n in (new - old).items())
        self.assertEqual(len(gone), 1, gone)
        function, around, statement, count = gone[0]
        self.assertEqual((function, around, count), ('step_with_chance', 'effect_draws[:, side, 2]', 1))
        self.assertTrue(statement.endswith('_reveal_masks=True)'), statement)
        self.assertEqual(added, sorted([
            (function, around, statement[:-1] + ', held_row=held_extra_draws[:, side])', 1),
            (function, 'chance_inputs.held_extra', 'held_extra_draws = chance_inputs.held_extra', 1),
            (function, 'chance_inputs.quick_claw', 'quick_claw_draw = chance_inputs.quick_claw', 1)]))

    def test_wave9_changes_only_its_declared_uses(self):
        """Gen 3 wave 9 (W18 F-CRIT): compares W21's exact transition.py (before_wave9_transition) against Wave 10.
        Only three exact changes: reading chance_inputs.crit_third, Bonemerang hit-2 crit passing third + _crit_holder,
        and Pursuit's intercept call passing critical=_pursuit_crit."""
        old, old_text, old_strings = readers(before_wave9_transition(), optional_fields=W21_OPTIONAL_FIELDS)
        new, new_text, new_strings = readers(before_wave11_transition(), optional_fields=W18_OPTIONAL_FIELDS)
        self.assertEqual((old_strings, new_strings), ([], []))
        gone = sorted((k[0], k[1], old_text[k], n) for k, n in (old - new).items())
        added = sorted((k[0], k[1], new_text[k], n) for k, n in (new - old).items())
        self.assertEqual(len(gone), 2, gone)
        self.assertEqual([(f, a, c) for f, a, _, c in gone], [
            ('step_with_chance', '_effect[:, 0]', 1),
            ('step_with_chance', 'effect_draws[:, side, 2]', 1),
        ])
        hit2_old, pursuit_old = gone[0][2], gone[1][2]
        self.assertTrue(hit2_old.endswith(', item=_active(work.item, work, side), species=_active(work.species, work, side))'), hit2_old)
        self.assertTrue(pursuit_old.endswith(', held_row=held_extra_draws[:, side])'), pursuit_old)
        self.assertEqual(added, sorted([
            ('step_with_chance', '_effect[:, 0]',
             hit2_old[:-len(', item=_active(work.item, work, side), species=_active(work.species, work, side))')]
             + ', third=crit_third_draws[rows, side, 1], **_crit_holder(work, side))', 1),
            ('step_with_chance', 'chance_inputs.crit_third', 'crit_third_draws = chance_inputs.crit_third', 1),
            ('step_with_chance', 'effect_draws[:, side, 2]', pursuit_old[:-1] + ', critical=_pursuit_crit)', 1),
        ]))

    def test_w26_adds_only_the_conversion_type_reader(self):
        old, _, old_strings = readers(before_wave11_transition(), optional_fields=W18_OPTIONAL_FIELDS)
        live, _, live_strings = readers(before_wave12_transition(), optional_fields=W26_OPTIONAL_FIELDS)
        self.assertEqual((old_strings, live_strings), ([], []))
        old['step_with_chance', 'chance_inputs.conversion_type', W26_CONVERSION_TYPE_DIGEST] += 1
        self.assertEqual(live, old)

    def test_w27_adds_only_the_bounce_accuracy_reader(self):
        old, _, old_strings = readers(before_wave12_transition(), optional_fields=W26_OPTIONAL_FIELDS)
        live, statements, live_strings = readers(before_wave13_transition(), optional_fields=W27_OPTIONAL_FIELDS)
        self.assertEqual((old_strings, live_strings), ([], []))
        self.assertFalse(old - live)
        self.assertEqual([(f, a, statements[f, a, d], n) for (f, a, d), n in (live - old).items()],
                         [('step_with_chance', 'chance_inputs.bounce_accuracy',
                           'bounce_accuracy_draws = chance_inputs.bounce_accuracy', 1)])

    def test_w25_adds_only_the_two_caller_readers(self):
        old, _, old_strings = readers(before_wave13_transition(), optional_fields=W27_OPTIONAL_FIELDS)
        live, statements, live_strings = readers(TRANSITION.read_text())
        self.assertEqual((old_strings, live_strings), ([], []))
        self.assertFalse(old - live)
        self.assertEqual(sorted((f, a, statements[f, a, d], n) for (f, a, d), n in (live - old).items()),
                         [('step_with_chance', 'chance_inputs.' + name, name + '_draws = chance_inputs.' + name, 1)
                          for name in ('caller_pick', 'metronome')])

    def test_every_effect_use_in_transition_is_reviewed(self):
        # Gen 3 batch W21: REVIEWED describes the W05 text; test_w21_changes_only_its_declared_uses compares the live one.
        self.assertEqual(readers(TRANSITION.read_text())[2], [])
        found, statements, strings = readers(before_w21_transition(), optional_fields=PRE_W21_OPTIONAL_FIELDS)
        self.assertEqual(strings, [], 'transition.py names the effect field in a string (getattr or similar); the plans '
                         'cannot see such a reader. Read the field by attribute instead.')
        new = {k: v for k, v in found.items() if REVIEWED.get(k) != v}
        gone = {k: v for k, v in REVIEWED.items() if found.get(k) != v}
        detail = '\n'.join(f'  {k} x{v}\n    {statements[k]}' for k, v in new.items())
        self.assertEqual((new, gone), ({}, {}),
                         'transition.py uses the effect stream somewhere, or in a way, the exact-chance plans have not '
                         "reviewed. Re-check the effect gating in chance_consumers, phase_d_chance and ordinary_law's "
                         'plan_for_state, then update REVIEWED (--print shows the current snapshot).\nNew or changed:\n'
                         + detail)

    def test_the_w05_exclusions_restore_the_k_statements(self):
        # Removing exactly the `& ~_w05_move` exclusions gives back K's reviewed statements (K's literal fingerprints),
        # so the W05 change to the second-hit gate and the Effect Spore sleep reads is the lane exclusion alone.
        base = TRANSITION.read_text()
        self.assertEqual(tuple(base.count(old) for old, _, _ in W05_EXCLUSIONS),
                         tuple(count for _, _, count in W05_EXCLUSIONS))
        restored = base
        for old, new, _ in W05_EXCLUSIONS:
            restored = restored.replace(old, new)
        self.assertNotEqual(restored, base)
        found, _, _ = readers(restored)
        self.assertEqual({k: found.get(k) for k in K_REVIEWED_BEFORE_W05}, K_REVIEWED_BEFORE_W05)
        self.assertEqual({k: found.get(k) for k in W05_EXCLUDED}, dict.fromkeys(W05_EXCLUDED))
        current, _, _ = readers(base)
        self.assertEqual({k: current.get(k) for k in K_REVIEWED_BEFORE_W05}, dict.fromkeys(K_REVIEWED_BEFORE_W05))

    def test_every_sleep_roll_use_is_reviewed(self):
        found, statements = sleep_roll_readers()
        new = {k: v for k, v in found.items() if SLEEP_ROLL_REVIEWED.get(k) != v}
        gone = {k: v for k, v in SLEEP_ROLL_REVIEWED.items() if found.get(k) != v}
        detail = '\n'.join(f'  {k} x{v}\n    {statements[k]}' for k, v in new.items())
        self.assertEqual((new, gone), ({}, {}), 'The Effect Spore sleep duration (effect[s][2], sleep_roll) is used or '
                         'gated somewhere, or in a way, the exact-chance plans have not reviewed. Re-check the plans\' '
                         'effect.s.2 gating, then update SLEEP_ROLL_REVIEWED (--print-sleep shows the snapshot).\n' + detail)

    def test_the_scan_sees_each_kind_of_change(self):
        base = TRANSITION.read_text()
        snapshot = readers(base)

        def changed(text):
            return readers(text) != snapshot

        appended = {
            'new reader': '\ndef _new(effect_draws):\n    return effect_draws[:, 0, 2]\n',
            'alias': '\ndef _alias(effect_draws):\n    e = effect_draws\n    return e\n',
            'pass-through': '\ndef _through(effect_draws):\n    return helper(x=effect_draws)\n',
            'augmented assignment': '\ndef _aug(effect_draws):\n    effect_draws += 1\n',
            'getattr by name': '\ndef _named(c):\n    return getattr(c, "effect")\n',
            'positional field': '\ndef _positional(chance_inputs):\n    return chance_inputs[6]\n',
            'unpacking': '\ndef _unpack(chance_inputs):\n    *_, last = chance_inputs\n    return last\n',
        }
        for label, extra in appended.items():
            with self.subTest(label):
                self.assertTrue(changed(base + extra))
        # In-place rewrites of the reviewed consumers keep every read count the same but change the statement.
        crit, roll = 'critical2=_effect[:,0]==0', 'roll=85 + _effect[:, 1], screen=_w04_screen)'
        self.assertEqual((base.count(crit), base.count(roll)), (1, 2))
        rewrites = {
            'column swap': base.replace(crit, 'critical2=_effect[:,1]==0').replace(roll, 'roll=85 + _effect[:, 0], screen=_w04_screen)'),
            'threshold': base.replace(crit, 'critical2=_effect[:,0]<2'),
            'offset': base.replace(roll, 'roll=84 + _effect[:, 1], screen=_w04_screen)', 1),
            'second-hit gate': base.replace('(table.damage_moves.hits[move]>1)', '(table.damage_moves.hits[move]>0)'),
            'yawn gate': base.replace('(_yawn_counter==1)', '(_yawn_counter==2)'),
        }
        for label, text in rewrites.items():
            with self.subTest(label):
                self.assertNotEqual(text, base)
                self.assertTrue(changed(text))

    def test_only_the_two_reviewed_statements_may_name_the_field(self):
        # Mutation negatives for the W19 shape check: the two exact statements are accepted, and nothing near them is.
        base = TRANSITION.read_text()
        found, _, strings = readers(base)
        self.assertEqual(strings, [])
        after_loop = '    if actions.shape != state.active.shape'
        loop_start, read = '    for name,shape in shapes.items():\n', 'value=getattr(chance_inputs,name)'
        compare, skip = "compatible=(name=='effect' and", 'name in OPTIONAL_CHANCE_FIELDS:continue'
        optional = 'OPTIONAL_CHANCE_FIELDS = ('
        for anchor in (after_loop, loop_start, read, compare, skip, optional):
            self.assertEqual(base.count(anchor), 1, anchor)
        start = base.index(loop_start)
        loop = base[start:base.index(after_loop)]

        def inside(line):
            return base.replace(after_loop, f'    {line}\n{after_loop}')

        named = {
            'string in a new function': base + '\ndef _new(c):\n    return getattr(c, "effect")\n',
            'string at module level': base + '\n_FIELD = "effect"\n',
            'shed_skin string at module level': base + '\n_FIELD = "shed_skin"\n',
            'string beside the loop': inside("leak = getattr(chance_inputs,'effect')"),
            'the same comparison beside the loop': inside("compatible=(name=='effect' and value is not None and value.shape==(batch,2,4))"),
            'duplicated loop': base.replace(loop, loop + loop),
            'loop in another function': base + '\ndef _other(chance_inputs, shapes, batch):\n' + loop,
            'loop nested in a branch': base.replace(loop, '    if True:\n' + ''.join('    ' + l for l in loop.splitlines(True))),
            'loop passes the value on': base.replace(read, read + ';leak=value'),
            'loop comparison widened': base.replace(compare, "compatible=(name in ('effect',) and"),
            'loop reads the value': base.replace(compare, "compatible=(name=='effect' and value[0,0,0]==0 and"),
            'loop skip widened': base.replace(skip, 'name in OPTIONAL_CHANCE_FIELDS or True:continue'),
            'optional tuple reverted': base.replace(",'item_pick',\n    'quick_claw','held_extra','crit_third','conversion_type','bounce_accuracy','caller_pick','metronome')", ",'item_pick')"),
            'optional tuple extended': base.replace(optional, optional + "'draws',"),
            'optional tuple renamed': base.replace(optional, 'OPTIONAL_FIELDS = ('),
            'optional tuple duplicated': base + OPTIONAL_FIELDS_STATEMENT,
            'optional tuple indexed': inside('leak = getattr(chance_inputs,OPTIONAL_CHANCE_FIELDS[0])'),
            'optional tuple aliased': base + '\n_ALIAS = OPTIONAL_CHANCE_FIELDS\n',
        }
        for label, text in named.items():
            with self.subTest(label):
                self.assertNotEqual(text, base)
                self.assertNotEqual(readers(text)[2], [])
        # A read through a variable names no field; it is caught as a use of the whole ChanceInputs.
        indirect = {
            'the loop\'s read repeated': inside(read),
            'a read by variable elsewhere': base + '\ndef _by(chance_inputs, name):\n    return getattr(chance_inputs, name)\n',
            'positional zip restored': inside('leak = list(zip(chance_inputs,shapes))'),
        }
        for label, text in indirect.items():
            with self.subTest(label):
                self.assertNotEqual(text, base)
                self.assertNotEqual(readers(text)[0], found)

    def test_rendering_does_not_depend_on_the_python_version(self):
        for source in ('a, b = f(x)', 'state, *reveals = f(x)', 'a, = f(x)', '(a, b), c = f(x)', 'x = y = (1, 2)', 'x[a, b] = c'):
            with self.subTest(source):
                stmt = ast.parse(source).body[0]
                self.assertEqual(_unparse(stmt), source)
                if sys.version_info >= (3, 13):
                    self.assertEqual(ast.unparse(stmt), source)
        self.assertEqual(_unparse(ast.parse('(a, b) = f(x)').body[0]), 'a, b = f(x)')

    def test_the_w05_alias_and_gate_fingerprints_are_measured(self):
        # Every W05 alias use and dispatch-gate assignment is present exactly once and its fingerprint is a measured
        # value, not a placeholder. On failure the message gives the computed value and the statement it digests.
        found, statements, _ = readers(TRANSITION.read_text())
        self.assertEqual(found.get(W05_ACTOR_ROW), 1)
        self.assertEqual(found.get(W05_ALIAS_DEFINITION), 1)
        self.assertEqual(statements[W05_ALIAS_DEFINITION], statements[W05_ACTOR_ROW])
        problems = []
        for name, value, function, around, marker in W05_E1_SITES:
            matches = [k for k in found if k[:2] == (function, around) and marker in statements[k]]
            if len(matches) != 1:
                nearby = sorted(f'{k} x{c}: {statements[k]}' for k, c in found.items()
                                if any(n in k[1] or n in statements[k] for n in W05_ALIASES | W05_GATES))
                problems.append(f'{name}: expected one key ({function!r}, {around!r}) with {marker!r} in its statement, '
                                f'found {len(matches)}. Keys naming the W05 alias or gate:\n    ' + '\n    '.join(nearby))
                continue
            key = matches[0]
            if found[key] != 1 or key[2] != value:
                problems.append(f'{name} = {key[2]!r}  (x{found[key]}; placeholder or recorded {value!r})\n'
                                f'    {function}: {statements[key]}')
        self.assertEqual(problems, [], 'W05 alias or gate fingerprints are not measured or have changed. Review each '
                         'statement against the plans\' effect gating, then set the named value:\n' + '\n'.join(problems))

    def test_the_scan_sees_each_w05_alias_and_gate_change(self):
        # Mutation negatives for the W05 enrolment: each change is downstream of the accepted actor-row assignment, so
        # the inventory without `_w05_effect` and `_w05_move` does not see it; the enrolled inventory does.
        base = TRANSITION.read_text()
        snapshot = readers(base)
        unenrolled = dict(names=STREAM_NAMES - W05_ALIASES, gates=GATES - W05_GATES)
        before = readers(base, **unenrolled)
        hit2 = 'multihit_rules.hit_rolls(_w05_h,chance,_w05_effect,_w05_rows)'
        dispatch = '_w05_move=(table.multihit.hits[move]!=0) | table.multihit.contact_per_hit[move]'
        self.assertEqual((base.count(hit2), base.count(dispatch)), (1, 1))
        # The contact event spans two source lines; the substitution is anchored on its call and must apply once.
        contact, contact_count = re.subn(r'(multihit_rules\.contact_event\([^)]*?)\b_w05_effect,',
                                         r'\g<1>_w05_effect.at[:, 2].add(1),', base)
        self.assertEqual(contact_count, 1)
        mutations = {
            # (a) hit 2's damage roll offset by one (effect[s][1] read through the alias).
            'hit-2 effect operand': base.replace(hit2, 'multihit_rules.hit_rolls(_w05_h,chance,_w05_effect.at[:, 1].add(1),_w05_rows)'),
            # (b) hit 1's Effect Spore sleep length offset by one (effect[s][2] read through the alias).
            'contact sleep operand': contact,
            # (c) the dispatch predicate's multihit test changed from `!= 0` to `> 2`.
            'W05 dispatch predicate': base.replace(dispatch, '_w05_move=(table.multihit.hits[move]>2) | table.multihit.contact_per_hit[move]'),
            'Beat Up dispatch': base.replace(dispatch + ' | _beat_up', dispatch),
        }
        for label, text in mutations.items():
            with self.subTest(label):
                self.assertNotEqual(text, base)
                self.assertNotEqual(readers(text), snapshot)
                self.assertEqual(readers(text, **unenrolled), before)


if __name__ == '__main__':
    if sys.argv[1:] == ['--print-sleep']:
        found, statements = sleep_roll_readers()
        for key, count in sorted(found.items()):
            print(f'    {key!r}: {count},\n        # {statements[key][:160]}')
    elif sys.argv[1:] == ['--print']:
        found, statements, strings = readers(TRANSITION.read_text())
        for key, count in sorted(found.items()):
            print(f'    {key!r}: {count},\n        # {statements[key][:160]}')
        print('field-name strings:', strings)
    else:
        unittest.main()
