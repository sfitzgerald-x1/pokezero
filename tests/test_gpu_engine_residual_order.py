"""R1 and R2 (Fidelity M2's compile-size restructures): the residual event positions that gate every residual handler.

transition.step_with_chance emits each order-10 residual handler only where its events can sort, residual_order.POSITIONS.
Gen 3 batch W13 appended Ingrain (subOrder 1), Nightmare (7) and Curse (8) as events 14-19 (20 events, ten kinds),
batch W06 appended Uproar (subOrder 11) as events 20-21 (22 events, eleven kinds), and batch W10 appends Taunt
(subOrder 15) as events 22-23 (24 events, twelve kinds), regenerating every position: a kind of subOrder rank r among
the twelve takes r, 12+r, 2r and 2r+1, so Ingrain 0, 1, 12; Speed Boost 1, 2, 3, 13; Leftovers and the pinch berries
2, 4, 5, 14; Leech Seed 3, 6, 7, 15; brn/psn/tox 4, 8, 9, 16; Nightmare 5, 10, 11, 17; Curse 6, 12, 13, 18;
Wrap 7, 14, 15, 19 (R1); Uproar 8, 16, 17, 20; Encore 9, 18, 19, 21; Taunt 10, 20, 21, 22; Yawn 11, 22, 23 (R1).
That is exact only under two invariants, checked here on transition.py's own source:
(a) a position is a rank among all 22 keys whether or not its event is active: no sentinel key for an inactive event, and
    the loop visits every position (no compaction);
(b) Speed and the tie are fixed before the loop, and nothing inside the loop reorders.
The reachable position x kind table is recomputed by brute force from the step's own constants and key function (imported,
never copied) over faster, slower and equal Speeds and every tie bit, and the gating sets must equal it. A changed key
formula, multiplier, subOrder or event list fails here instead of silently dropping events. R2's shared Leftovers/status
HP write, its lifecycle-mode rules (Encore at every position; every handler without the entry table) and the untouched
per-position common code are checked on the AST too. Pure Python: no JAX import.

The position-zero accounting anchor (integration amendment): R2 skips false-mask accounting calls because Speed Boost's
call re-ORs the ledger's sticky refusal into the tape first. Since W13 position 0 is an Ingrain position, not an ability
one, so in lifecycle mode the ability gate is also emitted at position 0 (`_lifecycle_trace and order == 0`) while the
derived ability set stays 1, 2, 3, 13 (12 before W10; 11 before W06). anchor_violations() checks that on the source; its negative controls mutate a copy.
"""
import ast
import itertools
import os
from pathlib import Path
import subprocess
import sys
import types
import unittest

from gpu_engine import residual_order as ro

ROOT = Path(__file__).resolve().parents[1]
WRAP, YAWN = {7, 14, 15, 19}, {11, 22, 23}   # before W10: {7, 14, 15, 18} and {10, 20, 21}
# Every kind's positions (R2 gates the five older handlers on these too; W13 its three kinds; W06 Uproar; W10 Taunt). A
# kind of subOrder rank r among the twelve takes r and 12+r (unequal Speed) and 2r, 2r+1 (equal Speed, either tie bit).
EXPECTED = {'ingrain': {0, 1, 12}, 'ability': {1, 2, 3, 13}, 'heal': {2, 4, 5, 14}, 'seed': {3, 6, 7, 15},
            'status': {4, 8, 9, 16}, 'nightmare': {5, 10, 11, 17}, 'curse': {6, 12, 13, 18}, 'wrap': WRAP,
            'uproar': {8, 16, 17, 20}, 'encore': {9, 18, 19, 21}, 'taunt': {10, 20, 21, 22}, 'yawn': YAWN}
OLD = ('ability', 'heal', 'seed', 'status', 'encore')
W13 = ('ingrain', 'nightmare', 'curse')
W06 = ('uproar',)
W10 = ('taunt',)
# Faster, slower and equal: every ordered pair of these end_speed values, small and large gaps included.
SPEEDS = (0, 1, 2, 31, 63, 64, 65, 200, 201, 2000)


def brute_force():
    """({kind: positions}, number of orders, all keys distinct): each event's position is its rank among ALL the keys."""
    table = {kind: set() for kind in ro.KINDS};distinct = True;cases = 0
    pairs = sorted(set(ro.TIE_PAIR))
    for speed, bits in itertools.product(itertools.product(SPEEDS, repeat=2), itertools.product((0, 1), repeat=len(pairs))):
        draw = dict(zip(pairs, bits))
        keys = [ro.event_key(speed[ro.EVENT_SIDES[e]], ro.EVENT_SUBORDER[e], draw[ro.TIE_PAIR[e]] ^ ro.EVENT_SIDES[e])
                for e in range(ro.EVENTS)]
        distinct &= len(set(keys)) == ro.EVENTS
        # Rank = number of smaller keys; with distinct keys that is the position in sorted order (W13: 20 events, so the
        # quadratic count is replaced by one sort per case).
        for position, e in enumerate(sorted(range(ro.EVENTS), key=keys.__getitem__)):
            table[ro.EVENT_KIND[e]].add(sum(k < keys[e] for k in keys) if not distinct else position)
        cases += 1
    return table, cases, distinct


def step_source():
    tree = ast.parse((ROOT / 'gpu_engine' / 'transition.py').read_text())
    return next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'step_with_chance')


def module_body():
    return ast.parse((ROOT / 'gpu_engine' / 'transition.py').read_text()).body


def same(node, source):
    return ast.dump(node) == ast.dump(ast.parse(source).body[0])


def stored(nodes):
    """Names written anywhere in these statements (assignment, augmented assignment, loop or with target, walrus)."""
    return [n.id for node in nodes for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]


def loaded(nodes):
    return {n.id for node in nodes for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


# The ability gate with the integration's position-zero lifecycle clause, and the R2 gate it replaced (negative control).
ANCHOR_GATE = "order in residual_order.POSITIONS['ability'] or _all_positions or (_lifecycle_trace and order == 0)"
R2_GATE = "order in residual_order.POSITIONS['ability'] or _all_positions"
ALL_POSITIONS = '_all_positions = _lifecycle_trace and table.entry is None'


def norm(expression):
    """ast.unparse's canonical text of a Python expression (so source parentheses and spacing do not matter)."""
    return ast.unparse(ast.parse(expression, mode='eval').body)


def _evaluate(test, namespace):
    return bool(eval(compile(ast.Expression(test), '<gate>', 'eval'), {}, dict(namespace)))


def anchor_violations(text):
    """Every way transition.py's source `text` breaks the position-zero accounting anchor; [] when it holds.

    1. Exactly one SPEED_BOOST unhandled_attempt in the order-10 loop, assigned straight to _public_trace with the
       all-false-capable `active=speed_boost`, nested under exactly `if _lifecycle_trace:` inside `if table.entry is not
       None:` inside the ability gate ANCHOR_GATE, which is a statement of the loop body itself (no other enclosing
       statement: not conditioned on an active ability, eligibility, risk or anything else).
    2. Evaluating those three tests (the source's own expressions) over every position, lifecycle on/off, entry table
       present/absent: with lifecycle and the entry table the call runs at POSITIONS['ability'] and position 0 and nowhere
       else; without the entry table the gate is emitted at every position (_all_positions, the unchanged fallback) and
       the call never runs; outside lifecycle mode the gate is emitted exactly at POSITIONS['ability'] (unchanged).
    3. Source order: the call precedes every refusal reader in the loop body (any `.refusal` load and any kernel_risks
       call), in particular the first Encore kernel-risk observation, so at position 0 the OR happens before it."""
    found = []
    tree = ast.parse(text)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'step_with_chance')
    loops = [n for n in ast.walk(fn) if isinstance(n, ast.For) and same(ast.Expr(n.iter), 'range(residual_order.EVENTS)')]
    if len(loops) != 1:
        return [f'order-10 loops: {len(loops)}']
    loop = loops[0]
    module = ast.Module(body=loop.body, type_ignores=[])
    parents = {}
    for node in ast.walk(module):
        for child in ast.iter_child_nodes(node):parents[child] = node
    calls = [n for n in ast.walk(module) if isinstance(n, ast.Call)
             and ast.unparse(n.func) == 'execution_accounting.unhandled_attempt'
             and any(ast.unparse(a) == 'execution_accounting.Site.SPEED_BOOST' for a in n.args)]
    if len(calls) != 1:
        return [f'Speed Boost accounting sites: {len(calls)}']
    call = calls[0]
    statement = parents.get(call)
    if not (isinstance(statement, ast.Assign) and same(statement, '_public_trace=execution_accounting.unhandled_attempt('
                                                        '_public_trace,execution_accounting.Site.SPEED_BOOST,side,active=speed_boost)')):
        found.append('the anchor is not the plain `_public_trace=unhandled_attempt(..., active=speed_boost)` statement')
    chain, node = [], statement
    while node in parents and parents[node] is not module:
        child, node = node, parents[node]
        if not isinstance(node, ast.If) or child not in node.body:
            chain.append(None);continue
        chain.append(node)
    tests = [None if n is None else ast.unparse(n.test) for n in chain]
    if tests != ['_lifecycle_trace', 'table.entry is not None', norm(ANCHOR_GATE)]:
        found.append(f'anchor nesting {tests}')
    if not (chain and chain[-1] is not None and chain[-1] in loop.body):
        found.append('the ability gate is not a statement of the loop body')
    before = fn.body[:fn.body.index(loop)] if loop in fn.body else []
    assigns = [n for n in ast.walk(fn) if isinstance(n, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == '_all_positions' for t in n.targets)]
    if len(assigns) != 1 or not same(assigns[0], ALL_POSITIONS) or assigns[0] not in before:
        found.append('_all_positions is not the single pre-loop `_lifecycle_trace and table.entry is None`')
    elif None not in chain and len(chain) == 3:
        ability = ro.POSITIONS['ability']
        for lifecycle, entry, order in itertools.product((True, False), (object(), None), range(ro.EVENTS)):
            namespace = {'order': order, '_lifecycle_trace': lifecycle, 'table': types.SimpleNamespace(entry=entry),
                         'residual_order': ro}
            try:
                namespace['_all_positions'] = _evaluate(assigns[0].value, namespace)
                emitted = _evaluate(chain[-1].test, namespace)
                runs = all(_evaluate(n.test, namespace) for n in chain)
            except NameError as error:   # a test reading anything but the position, the mode and the entry table
                found.append(f'emission not decided by position, mode and entry table alone: {error}')
                break
            if lifecycle and entry is not None:
                want = (order in ability or order == 0, order in ability or order == 0)
            elif lifecycle:
                want = (True, False)                       # _all_positions: every older handler, no entry-table call
            else:
                want = (order in ability, False)           # outside lifecycle mode: exactly the derived positions
            if (emitted, runs) != want:
                found.append(f'emission at order {order} (lifecycle {lifecycle}, entry {entry is not None}): '
                             f'{(emitted, runs)} != {want}')
    where = lambda n: (n.lineno, n.col_offset)
    readers = [n for n in ast.walk(module) if (isinstance(n, ast.Attribute) and n.attr == 'refusal'
               and isinstance(n.ctx, ast.Load)) or (isinstance(n, ast.Call) and ast.unparse(n.func).startswith('kernel_risks.'))]
    encore = [n for n in readers if isinstance(n, ast.Call) and ast.unparse(n.func) == 'kernel_risks.branch_on_tape'
              and len(n.args) > 1 and ast.unparse(n.args[1]) == 'kernel_risks.Branch.ENCORE']
    if len(encore) != 1:
        found.append(f'Encore kernel-risk observations: {len(encore)}')
    if readers and where(call) >= min(map(where, readers)):
        found.append('the anchor does not precede the first refusal reader in the loop body')
    return found


class ConstantsTests(unittest.TestCase):
    def test_event_tables_are_one_event_per_side_per_kind(self):
        """Each kind owns two adjacent events, side 0's then side 1's (the step's `side = event % 2`), at one subOrder and one
        shared tie draw; the pairs' subOrders differ; is_kind (the step's masks) names exactly EVENT_KIND."""
        self.assertEqual(ro.EVENTS, 24)   # 22 before W10; 20 before W06
        self.assertEqual(ro.EVENT_SIDES, tuple(e % 2 for e in range(ro.EVENTS)))
        for kind in ro.KINDS:
            first, stop = ro.kind_events(kind)
            self.assertEqual(stop - first, 2, kind)
            self.assertEqual(len({ro.EVENT_SUBORDER[e] for e in range(first, stop)}), 1, kind)
            self.assertEqual(len({ro.TIE_PAIR[e] for e in range(first, stop)}), 1, kind)
        self.assertEqual(len(set(ro.EVENT_SUBORDER)), len(ro.KINDS));self.assertEqual(len(set(ro.TIE_PAIR)), len(ro.KINDS))
        for e in range(ro.EVENTS):
            self.assertEqual([kind for kind in ro.KINDS if ro.is_kind(e, kind)], [ro.EVENT_KIND[e]], e)
        self.assertEqual(ro.EVENT_SUBORDER, (3, 3, 4, 4, 5, 5, 6, 6, 9, 9, 14, 14, 19, 19, 1, 1, 7, 7, 8, 8, 11, 11, 15, 15))
        # R1 review: pin which handler each event runs and which draw its pair shares, not only the subOrders. A swapped
        # label (e.g. 'status' <-> 'encore') would run brn/psn/tox at subOrder 14 and Encore at 6, and still pass the rest.
        # Gen 3 batch W13: the three new kinds are appended (events 14-19), so every older event index is unchanged.
        # Gen 3 batch W10: Taunt is appended as events 20-21 on its own pair 10; every older index is unchanged.
        self.assertEqual(ro.EVENT_KIND, ('ability', 'ability', 'heal', 'heal', 'seed', 'seed', 'status', 'status',
                                         'wrap', 'wrap', 'encore', 'encore', 'yawn', 'yawn',
                                         'ingrain', 'ingrain', 'nightmare', 'nightmare', 'curse', 'curse',
                                         'uproar', 'uproar',    # Gen 3 batch W06: appended (events 20-21)
                                         'taunt', 'taunt'))     # Gen 3 batch W10: appended (events 22-23)
        self.assertEqual(ro.TIE_PAIR, (0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11))
        self.assertEqual({ro.EVENT_KIND[e]: ro.EVENT_SUBORDER[e] for e in range(ro.EVENTS)},
                         {'ability': 3, 'heal': 4, 'seed': 5, 'status': 6, 'wrap': 9, 'encore': 14, 'yawn': 19,
                          'ingrain': 1, 'nightmare': 7, 'curse': 8, 'uproar': 11, 'taunt': 15})
        # W13 mutation negatives: Ingrain at subOrder 7 (Nightmare's) or Nightmare/Curse sharing one tie pair fails the
        # literals above and the distinct-subOrder / distinct-pair counts.
        self.assertEqual(ro.kind_events('ingrain'), (14, 16));self.assertEqual(ro.kind_events('curse'), (18, 20))
        self.assertNotEqual(ro.TIE_PAIR[16], ro.TIE_PAIR[18])
        # W06 mutation negatives: Uproar sharing Curse's tie pair or subOrder fails the literals and the distinct counts.
        self.assertEqual(ro.kind_events('uproar'), (20, 22));self.assertNotEqual(ro.TIE_PAIR[18], ro.TIE_PAIR[20])
        # W10: Taunt is the list's new last kind; its pair is distinct from every older one.
        self.assertEqual(ro.kind_events('taunt'), (22, 24))
        self.assertNotIn(ro.TIE_PAIR[22], ro.TIE_PAIR[:22])

    def test_key_separation_premise(self):
        """The multiplier exceeds the span of subOrder*2+tie (so Speed decides every cross-side comparison) and every key is
        distinct, for every Speed relation and tie draw: the order is a strict total order."""
        parts = [ro.event_key(0, suborder, tie) for suborder in ro.EVENT_SUBORDER for tie in (0, 1)]
        self.assertEqual(parts, [suborder * 2 + tie for suborder in ro.EVENT_SUBORDER for tie in (0, 1)])
        self.assertEqual((ro.SPEED_MULTIPLIER, max(parts) - min(parts), max(parts)), (64, 37, 39))   # W13: min is Ingrain's 2
        self.assertGreater(ro.SPEED_MULTIPLIER, max(parts) - min(parts))
        self.assertEqual(ro.event_key(1, 0, 0) - ro.event_key(0, 0, 0), -ro.SPEED_MULTIPLIER)   # faster sorts first
        table, cases, distinct = brute_force()
        self.assertEqual(cases, len(SPEEDS) ** 2 * 2 ** len(set(ro.TIE_PAIR)));self.assertTrue(distinct)
        self.assertEqual(list(ro.speed_gaps()), [-1, 0, 1])
        for *_, keys, order in ro.orders():
            self.assertEqual(len(set(keys)), ro.EVENTS);self.assertEqual(sorted(order), list(range(ro.EVENTS)))

    def test_gating_sets_equal_the_brute_force_table(self):
        table, _, _ = brute_force()
        self.assertEqual(table['wrap'], WRAP);self.assertEqual(table['yawn'], YAWN)
        self.assertEqual(table, EXPECTED)   # all twelve kinds (R2, W13, W06, W10)
        self.assertEqual({kind: set(positions) for kind, positions in ro.POSITIONS.items()}, table)
        self.assertEqual(sum(len(positions) for positions in table.values()), 46)   # of 12 x 24 (42 of 11 x 22 before W10)
        self.assertEqual(sum(len(table[kind]) for kind in W06), 4)                  # W06: Uproar 4
        self.assertEqual(sum(len(table[kind]) for kind in OLD), 20)                 # R2: of the older handlers' 5 x 24
        self.assertEqual(sum(len(table[kind]) for kind in W13), 11)                 # W13: Ingrain 3, Nightmare 4, Curse 4
        self.assertEqual(sum(len(table[kind]) for kind in W10), 4)                  # W10: Taunt 4
        for position in range(ro.EVENTS):                                            # each position holds at most 2 kinds
            self.assertIn(len([kind for kind in ro.KINDS if position in table[kind]]), (1, 2), position)
        self.assertEqual(set(ro.POSITIONS['wrap']), WRAP);self.assertEqual(set(ro.POSITIONS['yawn']), YAWN)
        with self.assertRaises(TypeError):ro.POSITIONS['wrap'] = frozenset()     # read-only (R1 review)
        self.assertTrue(all(isinstance(positions, frozenset) for positions in ro.POSITIONS.values()))

    def test_a_wider_tie_draw_still_sorts_inside_the_gating_sets(self):
        """The step reads each tie as draw ^ side straight from its ChanceInputs. Columns 0, 9, 10, 11 (and effect column
        3) are bound 2 when sampled, but an explicit caller can pass more: the v5 public-world and hypothetical-profile
        fixtures step with every draw 99. A raw 99/98 tie outweighs subOrder*2 (and Speed*64), which put both Leftovers
        events at 6 and 7 at equal Speed, where R2 traces no heal handler: the heal ran nowhere and nothing refused. The
        key reads only the tie's low bit, so any integer draw gives one of the bit orders POSITIONS was derived from."""
        # Unchanged for every in-bound draw: R1/R2's literal key for draw 0/1 on either side, at every Speed and subOrder.
        for speed, suborder, draw, side in itertools.product(SPEEDS, ro.EVENT_SUBORDER, (0, 1), (0, 1)):
            self.assertEqual(ro.event_key(speed, suborder, draw ^ side), -speed * 64 + suborder * 2 + (draw ^ side))
        for tie in range(-4, 260):
            for speed, suborder in ((0, 3), (7, 19), (2000, 14)):
                self.assertEqual(ro.event_key(speed, suborder, tie), ro.event_key(speed, suborder, tie & 1))
        pairs = sorted(set(ro.TIE_PAIR))
        for speed in itertools.product(SPEEDS, repeat=2):
            for value in (-1, 2, 3, 15, 98, 99, 100):
                # Every pair wide, and the v5 fixtures' mix: wide draws, a sampled Wrap bit and the fixed Yawn draw.
                # W06: pair 10 (Uproar, col 3); W10: pair 11 (Taunt, col 4). Both are wide too.
                for bits in ((value,) * len(pairs), (value, value, value, value, 0, value, 0, value, value, value, value, value)):
                    self.assertEqual(len(bits), len(pairs))   # zip would drop an unlisted pair silently
                    draw = dict(zip(pairs, bits))
                    keys = [ro.event_key(speed[ro.EVENT_SIDES[e]], ro.EVENT_SUBORDER[e], draw[ro.TIE_PAIR[e]] ^ ro.EVENT_SIDES[e])
                            for e in range(ro.EVENTS)]
                    self.assertEqual(len(set(keys)), ro.EVENTS)
                    for e in range(ro.EVENTS):
                        self.assertIn(sum(k < keys[e] for k in keys), ro.POSITIONS[ro.EVENT_KIND[e]], (speed, bits, e))

    def test_module_is_jax_free(self):
        code = 'import sys\nimport gpu_engine.residual_order\nsys.exit(int(any(m == "jax" or m.startswith("jax.") for m in sys.modules)))'
        result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(ROOT)),
            capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class StepSourceTests(unittest.TestCase):
    """transition.step_with_chance's residual list: invariants (a) and (b) and the R1 gating."""
    @classmethod
    def setUpClass(cls):
        cls.fn = step_source()
        loops = [n for n in ast.walk(cls.fn) if isinstance(n, ast.For) and same(ast.Expr(n.iter), 'range(residual_order.EVENTS)')]
        assert len(loops) == 1, 'transition.step_with_chance: one `for order in range(residual_order.EVENTS)` loop'
        cls.loop = loops[0];body = cls.fn.body
        cls.before = body[:body.index(cls.loop)]

    def assignment(self, name):
        found = [n for n in ast.walk(self.fn) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)]
        self.assertEqual(len(found), 1, name)
        return found[0]

    def test_keys_are_built_once_from_the_constants_before_the_loop(self):
        """Invariant (a): every event keeps its real key (no sentinel, no mask in the keys), all 14 are argsorted, and the
        loop visits every position in rank order. Invariant (b): Speed, the tie, the keys and the order are each assigned
        once, before the loop."""
        self.assertIsInstance(self.loop.target, ast.Name);self.assertEqual(self.loop.target.id, 'order')
        for name, source in (('event_sides', 'event_sides = jnp.array(residual_order.EVENT_SIDES)'),
                             ('event_suborder', 'event_suborder = jnp.array(residual_order.EVENT_SUBORDER)'),
                             ('event_keys', 'event_keys = residual_order.event_key(end_speed[:,event_sides],event_suborder[None,:],tie)'),
                             ('event_order', 'event_order = jnp.argsort(event_keys,axis=1)')):
            node = self.assignment(name)
            self.assertTrue(same(node, source), f'{name}: {ast.unparse(node)}')
            self.assertIn(node, self.before, name)
        for name in ('end_speed', 'tie'):self.assertIn(self.assignment(name), self.before, name)
        # R1 review: the derivation assumes every tie is one bit, draw ^ side (complementary per pair; the Yawn pair's fixed
        # `sides`). Pin the step's tie expression and the bounds of every column it reads, so a wider column (e.g. a
        # 0..99 roll) cannot widen a kind's positions past the gated sets unnoticed.
        # Gen 3 batch W13: the Ingrain, Nightmare and Curse pairs read residual_ties columns 0, 1, 2 (bound 2), appended
        # after the older seven pairs; no existing draws / effect column is reused (mutation negative: reading a tie from
        # an existing column fails this literal).
        tie_source = ('tie = jnp.concatenate((draws[:,1,0,None] ^ sides, draws[:,0,9,None] ^ sides,draws[:,0,10,None] ^ sides,'
                      'draws[:,1,9,None] ^ sides, effect_draws[:,0,3,None] ^ sides,draws[:,1,11,None] ^ sides,'
                      ' jnp.broadcast_to(sides,(draws.shape[0],2)),'
                      ' residual_tie_draws[:,0,None] ^ sides,residual_tie_draws[:,1,None] ^ sides,'
                      ' residual_tie_draws[:,2,None] ^ sides,'
                      # Gen 3 batch W06: events 20-21 (Uproar) on residual_ties column 3, through its named constant.
                      ' residual_tie_draws[:,UPROAR_RESIDUAL_TIE_COLUMN,None] ^ sides,'
                      # Gen 3 batch W10: events 22-23 (Taunt) on the frozen residual_ties column 4.
                      ' residual_tie_draws[:,4,None] ^ sides),axis=1)')
        self.assertTrue(same(self.assignment('tie'), tie_source), ast.unparse(self.assignment('tie')))
        # The residual_ties stream is bound 2 (transition.RESIDUAL_TIES_BOUND, read from the module's source, not imported).
        ties_bound = next(ast.literal_eval(n.value) for n in module_body() if isinstance(n, ast.Assign)
                          and any(isinstance(t, ast.Name) and t.id == 'RESIDUAL_TIES_BOUND' for t in n.targets))
        self.assertEqual(ties_bound, 2)
        columns = next(ast.literal_eval(n.value) for n in module_body() if isinstance(n, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == 'RESIDUAL_TIE_COLUMN' for t in n.targets))
        self.assertEqual(columns, {'ingrain': 0, 'nightmare': 1, 'curse': 2})
        # W06: Uproar's column, read from the module's source; distinct from W13's three.
        uproar_column = next(ast.literal_eval(n.value) for n in module_body() if isinstance(n, ast.Assign)
                             and any(isinstance(t, ast.Name) and t.id == 'UPROAR_RESIDUAL_TIE_COLUMN' for t in n.targets))
        self.assertEqual(uproar_column, 3);self.assertNotIn(uproar_column, columns.values())
        # Gen 3 batch W10: W13's literal above is kept; one later rebinding adds the Taunt column.
        rebinds = [n for n in module_body() if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == 'RESIDUAL_TIE_COLUMN' for t in n.targets)]
        self.assertEqual(len(rebinds), 2)
        self.assertTrue(same(rebinds[1], 'RESIDUAL_TIE_COLUMN = {**RESIDUAL_TIE_COLUMN, "taunt": 4}'),
                        ast.unparse(rebinds[1]))
        self.assertTrue(same(self.assignment('sides'), 'sides = jnp.arange(2)[None, :]'), ast.unparse(self.assignment('sides')))
        module = ast.parse((ROOT / 'gpu_engine' / 'transition.py').read_text())
        bounds = [ast.literal_eval(n.args[0]) for n in ast.walk(module) if isinstance(n, ast.Call)
                  and ast.unparse(n.func) == 'jnp.array' and n.args and isinstance(n.args[0], ast.List) and len(n.args[0].elts) == 12]
        self.assertEqual(bounds, [[2, 100, 100, 100, 16, 16, 100, 4, 8, 2, 2, 2]])
        self.assertEqual([bounds[0][c] for c in (0, 9, 10, 11)], [2, 2, 2, 2])
        effect = next(ast.literal_eval(n.value) for n in module.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'EFFECT_BOUNDS' for t in n.targets))
        self.assertEqual(effect[3], 2)
        self.assertLess(self.before.index(self.assignment('end_speed')), self.before.index(self.assignment('event_keys')))
        self.assertTrue(same(self.loop.body[1], 'event = event_order[:,order]'))
        self.assertEqual(self.before[-1], self.assignment('event_order'))

    def test_nothing_in_the_loop_reorders(self):
        """Invariant (b): the loop never rewrites the ordering names, its position or the event it took, and calls no sort."""
        writes = stored(self.loop.body)
        for name in ('end_speed', 'tie', 'event_sides', 'event_suborder', 'event_keys', 'event_order', 'order'):
            self.assertNotIn(name, writes, name)
        self.assertEqual(writes.count('event'), 1)
        calls = [n.func.attr for n in ast.walk(ast.Module(body=self.loop.body, type_ignores=[]))
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
        self.assertFalse({'argsort', 'sort', 'lexsort', 'sort_key_val'} & set(calls))

    def test_kind_masks_come_from_the_constants(self):
        masks = {f'{kind}_event' for kind in ro.KINDS}
        found = {n.targets[0].id: n for n in self.loop.body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                 and n.targets[0].id in masks}
        self.assertEqual(set(found), masks)
        for kind in ro.KINDS:self.assertTrue(same(found[f'{kind}_event'], f"{kind}_event = residual_order.is_kind(event,'{kind}')"))
        self.assertTrue(same(self.loop.body[2], 'side = event % 2'))

    def gates(self):
        """Every If in the loop whose test reads the position, in program order, with the kind it gates."""
        found = [n for n in ast.walk(ast.Module(body=self.loop.body, type_ignores=[])) if isinstance(n, ast.If)
                 and 'order' in loaded([n.test])]
        found.sort(key=lambda n: (n.lineno, n.col_offset))
        kinds = [ast.literal_eval(next(c for c in ast.walk(n.test) if isinstance(c, ast.Subscript)).slice) for n in found]
        return found, kinds

    def test_every_handler_is_gated_on_its_derived_positions(self):
        """R1 and R2 gate each handler's blocks on residual_order.POSITIONS, never a hand-written tuple. In lifecycle mode
        Encore runs at every position (its kernel-risk branch counts each visit) and, without the entry table, so does every
        older handler (_all_positions); Wrap and Yawn (R1) have neither clause and no else. The ability gate alone also
        carries the position-zero lifecycle clause (the accounting anchor; see anchor_violations)."""
        found, kinds = self.gates()
        form = lambda kind, extra=None: f"order in residual_order.POSITIONS['{kind}']" + (f' or {extra}' if extra else '')
        every = '_all_positions'
        self.assertEqual(norm(ANCHOR_GATE), norm(form('ability', every) + ' or (_lifecycle_trace and order == 0)'))
        self.assertEqual([ast.unparse(n.test) for n in found], [
            norm(ANCHOR_GATE), form('heal', every), form('status', every),
            form('heal'),                                   # the status gate's elif: the heal-only HP write
            form('heal', every), form('status', every),     # the device observe (heal) and hp_line (status)
            form('heal', every), form('status', every), form('heal', every), form('seed', every),
            form('wrap'), form('yawn'),
            form('ingrain'), form('nightmare'), form('curse'),   # Gen 3 batch W13: like Wrap and Yawn, no clause, no else
            form('uproar'),                                      # Gen 3 batch W06: likewise
            form('taunt'),                                       # Gen 3 batch W10: likewise
            form('encore', '_lifecycle_trace'),
            "order in residual_order.POSITIONS['seed'] | residual_order.POSITIONS['status'] | residual_order.POSITIONS['wrap']"
            " | residual_order.POSITIONS['nightmare'] | residual_order.POSITIONS['curse']"])
        # Forecast observes a suppressor faint at each lethal callback boundary, before a later handler can faint
        # its recipient. It adds no handler or ordering key to the residual list.
        self.assertEqual([ast.unparse(n.func) for n in ast.walk(found[-1]) if isinstance(n, ast.Call)],['_forecast'])
        self.assertTrue(same(self.assignment('_all_positions'), '_all_positions = _lifecycle_trace and table.entry is None'))
        self.assertIn(self.assignment('_all_positions'), self.before)
        for block, kind in zip(found, kinds):
            if kind in ('wrap', 'yawn') + W13 + W06 + W10:self.assertEqual(block.orelse, [], kind)
        # W06: the Uproar block calls locks.uproar_residual once, on its own mask.
        uproar = found[kinds.index('uproar')]
        self.assertEqual(len([n for n in ast.walk(uproar) if isinstance(n, ast.Call)
                              and ast.unparse(n.func) == 'locks.uproar_residual']), 1)
        self.assertIn('uproar_event', loaded(uproar.body))
        # W10: the Taunt block calls restrictions' taunt_tick on its own mask, once.
        taunt = found[kinds.index('taunt')]
        ticks = [ast.unparse(n) for n in ast.walk(taunt) if isinstance(n, ast.Call)
                 and ast.unparse(n.func) == 'restriction_rules.taunt_tick']
        self.assertEqual(len(ticks), 1)
        self.assertIn('eligible & taunt_event', ticks[0])
        # W13: each new kind's block calls its own residual_volatiles function on its own mask, once.
        for kind in W13:
            block = found[kinds.index(kind)]
            calls = [ast.unparse(n) for n in ast.walk(block) if isinstance(n, ast.Call)
                     and ast.unparse(n.func) == f'residual_volatiles.{kind}_residual']
            self.assertEqual(len(calls), 1, kind)
            self.assertIn(f'eligible=eligible & {kind}_event', calls[0], kind)
        # The v2e_regress M2 recorder keys on the Wrap block's locals: its one HP-line call with use=_wrap_tick sits there.
        wrap, yawn = found[kinds.index('wrap')], found[kinds.index('yawn')]
        wrap_lines = [n for n in ast.walk(ast.Module(body=self.loop.body, type_ignores=[])) if isinstance(n, ast.Call)
                      and ast.unparse(n.func) == 'device_public.hp_line' and '_wrap_tick' in loaded(n.args)]
        self.assertEqual(len(wrap_lines), 1)
        self.assertIn(wrap_lines[0], list(ast.walk(wrap)))
        self.assertIn('_wrap_holder', stored(wrap.body));self.assertIn('_yawn_sleep', stored(yawn.body))

    def test_each_mask_is_read_only_under_its_own_gates(self):
        """A kind's mask is read only inside that kind's gates, and the gated code reads no other kind's mask, except the
        shared Leftovers/status HP write's heal_event, under the status gate."""
        found, kinds = self.gates()
        shared = found[kinds.index('status')].body[-1]
        for block, kind in zip(found, kinds):
            body = [n for n in block.body if n is not shared]
            self.assertLessEqual({name for name in loaded(body) if name.endswith('_event')}, {f'{kind}_event'}, kind)
        self.assertEqual({name for name in loaded([shared]) if name.endswith('_event')}, {'heal_event'})
        inner = {id(n) for g in found for n in ast.walk(ast.Module(body=g.body, type_ignores=[]))}
        outside = [n for n in ast.walk(ast.Module(body=self.loop.body, type_ignores=[])) if isinstance(n, ast.Name)
                   and isinstance(n.ctx, ast.Load) and n.id.endswith('_event') and id(n) not in inner]
        self.assertEqual(outside, [])

    def test_the_shared_heal_and_status_write_reduces_exactly(self):
        """The Leftovers/status HP write sits last under the first status gate. Where no status event sorts (the heal-only
        positions) its elif writes where(heal_event, healed, hp): major_status_residual(active all false) deals 0 and returns
        the counter unchanged, so residual.hp is hp and the counter write is the identity. Where no heal event sorts, healed
        stays the common `healed = hp`, assigned before the first heal gate and elsewhere only under heal gates."""
        found, kinds = self.gates()
        status = found[kinds.index('status')]
        self.assertTrue(same(status.body[-1], 'work = work._replace(hp=_set_active(work.hp, work, side,jnp.where(heal_event,'
            'healed,residual.hp)), status_counter=_set_active(work.status_counter, work, side, residual.counter))'))
        self.assertTrue(same(status.body[-2], 'residual = m.major_status_residual(hp, _active(work.max_hp, work, side), '
            '_active(work.status, work, side), _active(work.status_counter, work, side), active=eligible & status_event)'))
        self.assertEqual(len(status.orelse), 1);elif_ = status.orelse[0]
        self.assertIs(elif_, found[3]);self.assertEqual(elif_.orelse, [])
        self.assertEqual(len(elif_.body), 1)
        self.assertTrue(same(elif_.body[0], 'work = work._replace(hp=_set_active(work.hp,work,side,jnp.where(heal_event,healed,hp)))'))
        top = self.loop.body
        healed = [n for n in top if same(n, 'healed = hp')]
        self.assertEqual(len(healed), 1)
        self.assertLess(top.index(healed[0]), top.index(found[kinds.index('heal')]))
        heal_blocks = [g for g, k in zip(found, kinds) if k == 'heal']
        writes = [n for n in ast.walk(ast.Module(body=top, type_ignores=[])) if isinstance(n, ast.Name)
                  and isinstance(n.ctx, ast.Store) and n.id == 'healed']
        in_heal = {id(n) for g in heal_blocks for n in ast.walk(g)}
        self.assertEqual([n for n in writes if id(n) not in in_heal], [healed[0].targets[0]])

    def test_encore_keeps_its_stale_move_clear_elsewhere(self):
        """Encore's residual() with eligible all false keeps the counter but still sets encore_move to where(counter > 0,
        encore_move, 0). So where no Encore event sorts (outside lifecycle mode) the gate's else keeps exactly that clear for
        the position's side, and the state matches base at every position, even for a stale move with counter 0."""
        found, kinds = self.gates()
        encore = found[kinds.index('encore')]
        self.assertEqual(len(encore.orelse), 1);clear = encore.orelse[0]
        self.assertTrue(isinstance(clear, ast.If) and same(ast.Expr(clear.test), 'table.encore is not None'))
        self.assertEqual(clear.orelse, []);self.assertEqual(len(clear.body), 1)
        self.assertTrue(same(clear.body[0], 'work=work._replace(encore_move=_set_active(work.encore_move,work,side,'
            'jnp.where(_active(work.encore_counter,work,side)>0,_active(work.encore_move,work,side),0)))'))
        self.assertTrue(same(ast.Expr(encore.body[0].test), 'table.encore is not None'))
        want = ast.dump(ast.parse('repeating.residual(work,side,eligible=eligible & encore_event)', mode='eval').body)
        self.assertEqual(len([n for n in ast.walk(encore.body[0]) if isinstance(n, ast.Call) and ast.dump(n) == want]), 1)

    def test_gated_names_are_not_read_stale(self):
        """A name stored only under a kind's gates is read only under that kind's gates (else a skipped position would read
        the previous position's value), or is a carry assigned before the loop (the lifecycle tape)."""
        found, kinds = self.gates()
        def kind_of(node):   # the innermost gate wins (the elif and the device gates nest)
            best = None
            for block, kind in zip(found, kinds):
                if any(x is node for x in ast.walk(ast.Module(body=block.body, type_ignores=[]))):
                    if best is None or block.lineno > best[0]:best = (block.lineno, kind)
            return 'common' if best is None else best[1]
        names = [n for n in ast.walk(ast.Module(body=self.loop.body, type_ignores=[])) if isinstance(n, ast.Name)]
        where = {}
        for n in names:
            if isinstance(n.ctx, ast.Store):where.setdefault(n.id, set()).add(kind_of(n))
        # The one deliberate carry: the lifecycle tape, assigned before the loop and threaded through every gate. Any other
        # name assigned before the loop (e.g. `foe`, `boosts` from the move loop) is NOT exempt: reading it in a gate that
        # did not store it would read a value left by an earlier position's gate or by the move loop (review F1).
        carried = {'_public_trace'}
        self.assertTrue(carried <= set(stored(self.before)))
        stale = sorted({(n.id, kind_of(n)) for n in names if isinstance(n.ctx, ast.Load) and n.id in where
                        and 'common' not in where[n.id] and kind_of(n) not in where[n.id] and n.id not in carried})
        self.assertEqual(stale, [])

    def test_the_sticky_refusal_or_is_anchored_at_position_zero(self):
        """R2 skips accounting calls whose only effect under an all-false mask is _put_context's sticky refusal OR, because
        Speed Boost's call runs that OR first at position 0 (review F2). Since W13 position 0 is Ingrain's, not an ability
        position, so the anchor is the ability gate's lifecycle clause `_lifecycle_trace and order == 0`: exactly one
        SPEED_BOOST unhandled_attempt in the loop, nested under exactly `if _lifecycle_trace:` inside `if table.entry is not
        None:` inside that gate, emitted at position 0 whenever lifecycle accounting and the entry table are present,
        before the first refusal reader of the loop body; the derived ability set does NOT contain 0; _all_positions stays
        the complement of the entry condition (so whenever the anchor does not exist, nothing is skipped)."""
        text = (ROOT / 'gpu_engine' / 'transition.py').read_text()
        self.assertEqual(anchor_violations(text), [])
        # The derived sets the anchor relies on: position 0 is Ingrain's, never an ability event's.
        self.assertEqual(set(ro.POSITIONS['ingrain']), {0, 1, 12})        # W06+W10: was 0, 1, 11 (W06) / 0, 1, 10 (W13)
        self.assertEqual(set(ro.POSITIONS['ability']), {1, 2, 3, 13})     # W06+W10: was 1, 2, 3, 12 (W06) / 1, 2, 3, 11 (W13)
        self.assertNotIn(0, ro.POSITIONS['ability'])
        self.assertEqual(min(min(v) for v in ro.POSITIONS.values()), 0)
        self.assertEqual([kind for kind in ro.KINDS if 0 in ro.POSITIONS[kind]], ['ingrain'])
        self.assertTrue(same(self.assignment('_all_positions'), ALL_POSITIONS))
        self.assertIn(self.assignment('_all_positions'), self.before)
        # The first gate of the loop is the ability gate, so at position 0 nothing precedes its OR but the common code.
        found, kinds = self.gates()
        self.assertEqual(kinds[0], 'ability')
        self.assertEqual(ast.unparse(found[0].test), norm(ANCHOR_GATE))

    def test_the_anchor_guard_rejects_each_negative_control(self):
        """Mutations of a copy of transition.py's text: each must make anchor_violations report the named breach, while
        the unmutated text reports none (the control runs through the same function first)."""
        text = (ROOT / 'gpu_engine' / 'transition.py').read_text()
        self.assertEqual(anchor_violations(text), [])
        gate = "        if (order in residual_order.POSITIONS['ability'] or _all_positions or (_lifecycle_trace and order == 0)):\n"
        anchor = ('                if _lifecycle_trace:\n'
                  '                    # The attempt exists at stage+6 too, even if min leaves no write.\n'
                  '                    _public_trace=execution_accounting.unhandled_attempt(_public_trace,\n'
                  '                        execution_accounting.Site.SPEED_BOOST,side,active=speed_boost)\n')
        after_encore = '        # fieldEvent runs faintMessages after EACH callback.'
        moved = (gate + '            if table.entry is not None:\n' + anchor)
        call = ('                    _public_trace=execution_accounting.unhandled_attempt(_public_trace,\n'
                '                        execution_accounting.Site.SPEED_BOOST,side,active=speed_boost)\n')
        for good in (gate, anchor, after_encore, call):
            self.assertEqual(text.count(good), 1, good)
        mutants = {
            'extra clause removed': (
                text.replace(gate, "        if order in residual_order.POSITIONS['ability'] or _all_positions:\n"),
                ['anchor nesting', 'emission at order 0 (lifecycle True, entry True)']),
            'anchor moved after the first Encore risk observation': (
                text.replace(anchor, '').replace(after_encore, moved + after_encore),
                ['the anchor does not precede the first refusal reader']),
            'anchor conditioned on an active ability (inner guard)': (
                text.replace(anchor, anchor.replace('if _lifecycle_trace:', 'if _lifecycle_trace and bool(jnp.any(speed_boost)):')),
                ['anchor nesting']),
            'anchor conditioned on an active ability (own guard)': (
                text.replace(call, call.replace('                    _public_trace=',
                                                '                    if jnp.any(ability_event):_public_trace=', 1)),
                ['anchor nesting']),
            'anchor conditioned on an active ability (gate clause)': (
                text.replace(gate, gate.replace('order == 0)', 'order == 0 and bool(jnp.any(ability_event)))')),
                ['anchor nesting']),
        }
        for name, (changed, expected) in mutants.items():
            with self.subTest(mutant=name):
                self.assertNotEqual(changed, text)
                ast.parse(changed)
                violations = anchor_violations(changed)
                self.assertTrue(violations, name)
                for prefix in expected:
                    self.assertTrue(any(v.startswith(prefix) for v in violations), (prefix, violations))
        # The moved anchor keeps its nesting and its emission (only the source order catches it).
        moved_violations = anchor_violations(mutants['anchor moved after the first Encore risk observation'][0])
        self.assertEqual(moved_violations, ['the anchor does not precede the first refusal reader in the loop body'])

    def test_the_per_position_common_code_is_not_gated(self):
        """eligible, battle_continues, the faint snapshot, the device baseline, the fainted-boost clear and the two observer
        retains with eligible (the status residual and Leftovers contexts' per-position profile carry) run at every position."""
        top = self.loop.body
        found, _ = self.gates()
        self.assertTrue(same(top[0], '_faint_before_hp=work.hp'))
        self.assertTrue(same(top[-1], 'work=_clear_fainted_boosts(work,_faint_before_hp,eligible=eligible)'))
        for source in ('battle_continues = jnp.all(jnp.any(work.hp > 0, axis=2), axis=1)',
                       'eligible = residual_ready & battle_continues', 'hp = _active(work.hp,work,side)',
                       'if _device_public is not None:_device_residual_before=work'):
            self.assertEqual(len([n for n in top if same(n, source)]), 1, source)
        inner = {id(n) for g in found for n in ast.walk(g)}
        retains = [n for n in ast.walk(ast.Module(body=top, type_ignores=[])) if isinstance(n, ast.Call)
                   and ast.unparse(n.func).endswith('.retain_profile_device')
                   and any(k.arg == 'eligible' and ast.unparse(k.value) == 'eligible' for k in n.keywords)]
        self.assertEqual(sorted(ast.unparse(n.func) for n in retains),
                         ['leftovers_callbacks.retain_profile_device', 'status_residual_callbacks.retain_profile_device'])
        self.assertFalse([n for n in retains if id(n) in inner])


class OrderElevenTests(unittest.TestCase):
    """Gen 3 batch W08 (M07): the order-11 slot pass (Future Sight / Doom Desire impacts) runs after the order-10 list and
    before Perish Song (12), by the occupants' Speed with an exact tie from W13's resolved residual_ties column 6 only; the
    order-10 tables and both invariants above are untouched. Pure Python: AST and constants, no JAX import."""

    @classmethod
    def setUpClass(cls):
        cls.fn = step_source()
        body = cls.fn.body
        cls.loop = next(n for n in body if isinstance(n, ast.For) and same(ast.Expr(n.iter), 'range(residual_order.EVENTS)'))
        passes = [n for n in body if isinstance(n, ast.If) and same(ast.Expr(n.test), 'table.future_attack is not None')
                  and any(isinstance(x, ast.For) for x in n.body)]
        assert len(passes) == 1, 'one top-level order-11 pass'
        cls.block = passes[0]
        cls.perish = next(n for n in body if isinstance(n, ast.Assign)
                          and any(isinstance(t, ast.Name) and t.id == '_perish_continues' for t in n.targets))
        cls.body = body

    def test_constants(self):
        self.assertEqual((ro.SLOT_ORDER, ro.SLOT_KINDS, ro.SLOT_EVENT_SIDES, ro.SLOT_SUBORDER), (11, ('future',), (0, 1), 3))
        self.assertEqual(ro.RESIDUAL_TIE_COLUMNS,
                         ('ingrain', 'nightmare', 'curse', 'uproar', 'taunt', 'disable', 'future', 'spare'))
        self.assertEqual(ro.FUTURE_TIE_COLUMN, 6)
        # The order-10 tables are unchanged by the slot kind (W13's 20 + W06's uproar -> 22 + W10's taunt -> 24
        # events; W23's Rain Dish shares the ability pair and adds none).
        self.assertNotIn('future', ro.KINDS);self.assertEqual(ro.EVENTS, 24)

    def test_slot_order_is_speed_then_column_six_bit(self):
        self.assertEqual(sorted(ro.slot_orders()), [(-1, 0, (1, 0)), (-1, 1, (1, 0)), (0, 0, (0, 1)), (0, 1, (1, 0)),
                                                     (1, 0, (0, 1)), (1, 1, (0, 1))])
        for tie in range(-3, 200):
            self.assertEqual(ro.slot_first(5, 5, tie), tie & 1)
            self.assertEqual(ro.slot_first(6, 5, tie), 0);self.assertEqual(ro.slot_first(5, 6, tie), 1)

    def test_the_pass_sits_between_order_ten_and_perish(self):
        self.assertLess(self.body.index(self.loop), self.body.index(self.block))
        self.assertLess(self.body.index(self.block), self.body.index(self.perish))
        # Directly after the order-10 loop: nothing else runs between them.
        self.assertEqual(self.body.index(self.block), self.body.index(self.loop) + 1)

    def test_the_tie_is_column_six_of_residual_ties_and_never_an_ordinary_draw(self):
        """The tie is the step's RESOLVED residual_tie_draws (key-derived when the caller gives none, the saved copy on a
        resumed turn), as the three order-10 columns read it: no second lookup of the input or the state."""
        first = [n for n in ast.walk(self.block) if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == '_w08_first' for t in n.targets)]
        self.assertEqual(len(first), 1)
        self.assertTrue(same(first[0], '_w08_first=jnp.where(end_speed[:,0]!=end_speed[:,1],'
                                       '(end_speed[:,1]>end_speed[:,0]).astype(jnp.int32),'
                                       'residual_tie_draws[:,residual_order.FUTURE_TIE_COLUMN] & 1)'))
        self.assertEqual(loaded(first), {'jnp', 'end_speed', 'residual_tie_draws', 'residual_order'})
        readers = [ast.unparse(n) for n in ast.walk(self.fn) if isinstance(n, ast.Attribute) and n.attr == 'FUTURE_TIE_COLUMN']
        self.assertEqual(readers, ['residual_order.FUTURE_TIE_COLUMN'])
        guarded = [ast.unparse(n) for n in ast.walk(self.fn) if isinstance(n, ast.Call) and ast.unparse(n.func) == 'getattr'
                   and any(isinstance(a, ast.Constant) and a.value in ('residual_ties', 'residual_tie_draws') for a in n.args)]
        self.assertEqual(guarded, [])

    def test_nothing_in_the_pass_reorders_and_the_battle_gate_is_taken_once(self):
        """Verdict W08 AMEND: a due visit's KO is queued, so checkWin cannot end the battle between two expiries and the
        gate is taken once, before the loop."""
        loop = next(n for n in self.block.body if isinstance(n, ast.For))
        self.assertTrue(same(ast.Expr(loop.iter), 'range(2)'))
        writes = stored(loop.body)
        for name in ('_w08_first', 'end_speed', 'residual_tie_draws', 'order', '_w08_continues'):
            self.assertNotIn(name, writes, name)
        calls = [n.func.attr for n in ast.walk(loop) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
        self.assertFalse({'argsort', 'sort', 'lexsort', 'sort_key_val'} & set(calls))
        self.assertTrue(same(loop.body[0], 'side=jnp.where(order==0,_w08_first,1-_w08_first)'))
        gate = '_w08_continues=residual_ready & jnp.all(jnp.any(work.hp>0,axis=2),axis=1)'
        self.assertEqual(len([n for n in self.block.body if same(n, gate)]), 1)


if __name__ == '__main__':
    unittest.main()
