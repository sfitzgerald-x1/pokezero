"""The public PP hook's callers in the engine step: a closed, reviewed inventory.

engine_device_public_hooks.move decides Pressure's extra public PP from the opposing active's HP. Each caller in
transition.py either runs before any damage of its turn segment (so the state's HP is the pre-event HP) or passes the
pre-event HP as target_hp. This test pins the set of callers by their arguments: a new caller, or a changed one,
fails here until it is reviewed and added with its reason. A caller on a post-hit state (one that passes from_tag,
the Pursuit interception's mark) must pass target_hp.
"""
import ast
import unittest
from pathlib import Path

TRANSITION = Path(__file__).resolve().parents[1] / 'gpu_engine' / 'transition.py'

# keyword names of each reviewed caller -> why the HP it reads is the pre-event HP
REVIEWED = {
    ('count_turn', 'pp_use', 'preparation'):
        "Focus Punch's preparation line: charges no PP (pp_use=False) and runs before any move of the turn",
    ('from_tag', 'pp_use', 'target_hp'):
        "Pursuit's interception: runs after the hit, so it passes the pre-hit target HP",
    ('original', 'pp_use', 'pressure_table'):
        "the ordinary move: runs right after the physical PP cost, before the move's damage, recoil or self-KO; "
        "pressure_table (W13 amend) only decides whether a Curse is foe-targeted, by the user's current types, and "
        "reads no HP: the foe's HP is still the state's, read before this move's damage",
    ('caller_move', 'count_turn', 'pp_use', 'pressure_table'):
        "a Sleep Talk-called move: charges no PP itself and runs before the called move's damage; pressure_table "
        "(W13 amend) only decides whether a called Curse is foe-targeted, by the user's current types (so whether "
        "the caller pays Pressure's extra PP), and reads no HP: the foe's HP is still the state's, read before that damage",
}


def hook_calls():
    tree = ast.parse(TRANSITION.read_text())
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'move'
                and isinstance(node.func.value, ast.Name) and node.func.value.id == 'device_public'):
            yield node


class PublicPressureSiteTests(unittest.TestCase):
    def test_the_hook_callers_are_the_reviewed_inventory(self):
        found = sorted(tuple(sorted(k.arg for k in call.keywords)) for call in hook_calls())
        self.assertEqual(found, sorted(REVIEWED), 'a public PP hook caller was added or changed: review whether it '
                                                  'runs on a post-event state and add it to REVIEWED with its reason')

    def test_a_post_hit_caller_passes_the_pre_hit_target_hp(self):
        for call in hook_calls():
            names = {k.arg for k in call.keywords}
            if 'from_tag' in names:
                with self.subTest(line=call.lineno):
                    self.assertIn('target_hp', names)
                    target = next(k.value for k in call.keywords if k.arg == 'target_hp')
                    self.assertIn('_device_pursuit_before', ast.unparse(target))


if __name__ == '__main__':
    unittest.main()
