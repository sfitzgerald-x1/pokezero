"""Static observer wiring checks: no engine import, device, or game execution."""
import ast
import builtins
import hashlib
from pathlib import Path
import subprocess
import symtable
from types import SimpleNamespace
import unittest


ROOT = Path(__file__).resolve().parents[1]
PARENT = "c1faadcc20345261b13fd9d0eab208e19577f77b"
SOURCE = ROOT / "gpu_engine/transition.py"
# The reviewed transition-domain membership, in module order: a deliberate literal, not read from the source it guards.
# Gen 3 enrolments, each in its sorted position: formula_moves (W03), ohko (OHKO enrolment), random_power (W03b),
# residual_volatiles (wave-1 integration, W13: after residual_order), side_conditions (W04), held_extra, markers
# and multihit (wave-2 integration, W05), berries and power_markers (RL / W09 / W14), future_attack (W08) and
# gated_moves (W12, wave-3 integration), stockpile (W16, wave-4 integration), locked_moves (W06, wave-5 integration),
# two_turn (W07, wave-6 integration), restrictions (W10, wave-7 integration), party_order and special_damage (W17),
# item_transfer (W24, wave-10 integration), copy_moves (W26, wave-11 integration), reflect_steal (W27, wave-12
# integration), and caller_wire / callers (W25, wave-13 integration).
REVIEWED_DOMAIN_MODULES = tuple((
    "absorption action_history baton berries caller_wire callers combat copy_moves critical damage_moves effects encore "
    "entry focus_punch forecast formula_moves future_attack gated_moves held_extra infatuation item_transfer items linked_traps locked_moves markers mechanics multihit ohko "
    "party_order phazing power_markers pressure pursuit "
    "random_power reflect_steal request_law residual_order residual_volatiles restrictions secondary "
    "self_destruct side_conditions sleep_talk solar_beam special_damage state stockpile sustain transform transition two_turn variable_moves "
    "weather").split())


def _step(source):
    return next(n for n in ast.parse(source).body
                if isinstance(n, ast.FunctionDef) and n.name == "step_with_chance")


def _calls(source):
    step = _step(source)
    found = {}
    for node in ast.walk(step):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "substitute_damage_callbacks"):
            if node.func.attr in ("route", "Pending"):
                if node.func.attr in found:
                    raise AssertionError("duplicate Substitute observer call")
                found[node.func.attr] = node
    if set(found) != {"route", "Pending"}:
        raise AssertionError("missing original Substitute observer calls")
    return found


def _undefined_step_globals(source):
    module = symtable.symtable(source, str(SOURCE), "exec")
    bound = {s.get_name() for s in module.get_symbols()
             if s.is_assigned() or s.is_imported() or s.is_namespace()}
    bound.update(vars(builtins))
    bound.update(("__name__", "__file__", "__package__", "__doc__",
                  "__builtins__", "__spec__", "__loader__"))
    step = next(t for t in module.get_children() if t.get_name() == "step_with_chance")

    def descend(table):
        yield table
        for child in table.get_children():
            yield from descend(child)

    referenced = {s.get_name() for table in descend(step) for s in table.get_symbols()
                  if s.is_referenced() and s.is_global()}
    return referenced - bound


class _Grid:
    def __init__(self, values):
        self.values = values

    def __getitem__(self, key):
        rows, side = key
        if rows != (0,):
            raise AssertionError("foreign fixture row")
        return self.values[side]


def _lexical_fixture(source, resolve):
    """Evaluate the original type assignment/resolve with inert scalar operands."""
    move = 130
    work = SimpleNamespace(active=_Grid((3, 4)), happiness=(255, 0), level=(80, 81),
                           hidden_power_type=(7, 10), hidden_power_power=(63, 50),
                           hp=(100, 90), max_hp=(100, 100), substitute_hp=(0, 25))
    env = dict(table=SimpleNamespace(power={move: 70}, type={move: 1}, variable_moves=object()),
               work=work, move=move, side=0, foe=1, rows=(0,), physical=False,
               _active=lambda value, state, side: value[side],
               _direct_hit_context=object(), _sub_damage_ticket=object(),
               _sub_damage_requested=True, acts=True, hit=True, immune=False,
               _risk_protected=False, _risk_absorbed=False, bypass_sub=False,
               enduring=_Grid((False, False)), caller_move=move)

    def variable_resolve(table, actual_move, power, typ, physical, hp_type, hp_power,
                         happiness, hp, max_hp):
        if (actual_move, power, typ, hp_type, hp_power) != (move, 70, 1, 7, 63):
            raise AssertionError("original current-member resolver operands changed")
        return hp_power, hp_type, physical

    env["variable"] = SimpleNamespace(resolve=variable_resolve)
    step = _step(source)
    initial = next(n for n in ast.walk(step) if isinstance(n, ast.Assign)
                   and ast.unparse(n.targets[0]) == "(power, typ)")
    exec(compile(ast.fix_missing_locations(ast.Module(body=[initial], type_ignores=[])),
                 str(SOURCE), "exec"), {}, env)
    if resolve:
        assignment = next(n for n in ast.walk(step) if isinstance(n, ast.Assign)
                          and isinstance(n.value, ast.Call)
                          and ast.unparse(n.value.func) == "variable.resolve")
        exec(compile(ast.fix_missing_locations(ast.Module(body=[assignment], type_ignores=[])),
                     str(SOURCE), "exec"), {}, env)
    env["substitute_damage_callbacks"] = SimpleNamespace(
        route=lambda *args, **kwargs: kwargs,
        Pending=lambda *args: args)
    return env


class TransitionObserverWiringTests(unittest.TestCase):
    def test_actual_observer_calls_resolve_current_type(self):
        source = SOURCE.read_text()
        for resolve, expected_type in ((False, 1), (True, 7)):
            env = _lexical_fixture(source, resolve)
            self.assertNotIn("move_type", env)
            for name, call in _calls(source).items():
                with self.subTest(resolve=resolve, observer=name):
                    result = eval(compile(ast.Expression(call), str(SOURCE), "eval"), {}, env)
                    actual = result["resolved_type"] if name == "route" else result[-1]
                    self.assertEqual(actual, expected_type)
                    self.assertEqual(actual, env["typ"])

    def test_current_function_has_no_undefined_observer_global(self):
        source = SOURCE.read_text()
        self.assertEqual(_undefined_step_globals(source), set())
        broken = source.replace("resolved_type=typ)", "resolved_type=observer_type_typo)", 1)
        self.assertNotEqual(source, broken)
        self.assertEqual(_undefined_step_globals(broken), {"observer_type_typo"})

    def test_parent_failure_and_only_two_name_repair(self):
        parent = subprocess.check_output(
            ["git", "show", PARENT + ":gpu_engine/transition.py"], cwd=ROOT, text=True)
        self.assertEqual(_undefined_step_globals(parent), {"move_type"})
        env = _lexical_fixture(parent, True)
        for name, call in _calls(parent).items():
            with self.subTest(parent_observer=name):
                with self.assertRaisesRegex(NameError, "move_type"):
                    eval(compile(ast.Expression(call), str(SOURCE), "eval"), {}, env)
        fixed = subprocess.check_output(
            ["git", "show", "afc80dc70525b7eb8723233015ce6495614bef08:gpu_engine/transition.py"],
            cwd=ROOT, text=True)
        self.assertEqual(parent.count("resolved_type=move_type)"), 1)
        self.assertEqual(parent.count(",move_type)"), 1)
        expected = parent.replace("resolved_type=move_type)", "resolved_type=typ)").replace(
            ",move_type)", ",typ)")
        self.assertEqual(fixed, expected)

    def test_owned_source_bindings_match_actual_files(self):
        def literal(file, name):
            tree = ast.parse((ROOT / "gpu_engine" / file).read_text())
            return ast.literal_eval(next(n.value for n in tree.body
                if isinstance(n, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == name for t in n.targets)))

        from tests._source_pins import PIN_COUNTS   # the counts' one home (tests/_source_pins.py)
        for file, name in (
                ("engine_source_frame_witness.py", "SOURCE_PINS"),
                ("chance_consumers_pins.py", "SOURCE_PINS"),
                ("chance_consumers_pins.py", "DOMAIN_PINS"),
                ("ordinary_law.py", "MAPPING_PINS"),
                ("ordinary_law.py", "DOMAIN_PINS"),
                ("conditional_law.py", "MAPPING_PINS"),
                ("conditional_law.py", "KERNEL_PINS")):
            pins = literal(file, name)
            self.assertEqual(len(pins), PIN_COUNTS[(file, name)])
            for target, expected in pins.items():
                with self.subTest(binding=file, target=target):
                    actual = hashlib.sha256((ROOT / "gpu_engine" / target).read_bytes()).hexdigest()
                    self.assertEqual(actual, expected)
        modules = REVIEWED_DOMAIN_MODULES
        self.assertEqual(list(modules), sorted(modules))
        self.assertEqual(len(modules), len(set(modules)))
        # The per-module domain pins replaced one DOMAIN_SHA256 / KERNEL_SHA256 over these modules: each table names
        # every module, in this order (each entry's bytes are checked in the loop above).
        for file, name in (("chance_consumers_pins.py", "DOMAIN_PINS"),
                           ("phase_d_chance.py", "DOMAIN_PINS"),
                           ("ordinary_law.py", "DOMAIN_PINS"),
                           ("conditional_law.py", "KERNEL_PINS")):
            self.assertEqual(list(literal(file, name)), [module + ".py" for module in modules])
        # ... and so does each production module list the gates walk (a module enrolled there but not here fails).
        from tests._source_pins import modules as module_list
        for file, name in (("chance_consumers.py", "DOMAIN_MODULES"),
                           ("phase_d_chance.py", "DOMAIN_MODULES"),
                           ("conditional_law.py", "KERNEL_MODULES")):
            self.assertEqual(module_list(file, name), list(modules), (file, name))


if __name__ == "__main__":
    unittest.main()
