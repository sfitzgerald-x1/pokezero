"""The sleep-refund witness against the simulators themselves (both registered checkouts, through Node).

Plays the witness's choices (tests/sleep_refund_witness.py): Rest, a plain sleeping attempt, a Sleep Talk attempt,
then a switch-out. Requires the simulator's own statusState at both boundaries to equal SIMULATOR_STATE, and its
public lines to have the witness's sleep-relevant skeleton. The reader tests take their expected values from
SIMULATOR_STATE, so this is what ties them to the simulator rather than to a reader.
"""
import json
import os
import shutil
import subprocess
import unittest

import sleep_refund_witness as witness
from _showdown_root import engine_showdown_root, requires_showdown, showdown_root
from pokezero.local_showdown import checkout_simulator_revision

PROGRAM = r"""
const {createRequire} = await import('node:module');
const require = createRequire(import.meta.url);
const {Battle} = require(process.argv[1] + '/dist/sim');
const b = new Battle({formatid: 'gen3customgame', seed: [1, 2, 3, 4]});
b.setPlayer('p1', {team: [
  {species: 'Snorlax', ability: 'Thick Fat', moves: ['rest', 'sleeptalk', 'tackle'], level: 80, gender: 'M'},
  {species: 'Gardevoir', ability: 'Synchronize', moves: ['splash'], level: 80, gender: 'F'}]});
b.setPlayer('p2', {team: [{species: 'Absol', ability: 'Super Luck', moves: ['splash'], level: 80, gender: 'M'}]});
b.p1.active[0].hp -= 1;   // Rest needs missing HP
const state = () => {
  const s = b.p1.pokemon.find(p => p.species.id === 'snorlax').statusState;
  return {time: s.time, skippedTime: s.skippedTime, startTime: s.startTime};
};
b.makeChoices('move rest', 'move splash');
b.makeChoices('move tackle', 'move splash');
b.makeChoices('move sleeptalk', 'move splash');
const active = state();
b.makeChoices('switch 2', 'move splash');
const bench = state();
const lines = [];
for (let i = 0; i < b.log.length; i++) {
  if (b.log[i].startsWith('|split|')) { lines.push(b.log[i + 2]); i += 2; } else lines.push(b.log[i]);
}
process.stdout.write(JSON.stringify({active, bench, lines}));
"""


def play(root):
    node = os.environ.get("A_NODE") or shutil.which("node")
    result = subprocess.run([node, "--input-type=module", "--eval", PROGRAM, str(root)],
                            check=True, capture_output=True, text=True, timeout=60)
    return json.loads(result.stdout)


@requires_showdown()
class SleepRefundWitnessSimulatorTests(unittest.TestCase):
    def check(self, root, revision):
        self.assertEqual(checkout_simulator_revision(root), revision)
        got = play(root)
        self.assertEqual(got["active"], witness.SIMULATOR_STATE[revision]["active"])
        self.assertEqual(got["bench"], witness.SIMULATOR_STATE[revision]["bench"])
        self.assertEqual(witness.normalised(got["lines"]), witness.normalised(witness.WITNESS_LINES))

    def test_april_simulator_keeps_the_run_until_the_next_switch_in(self):
        self.check(showdown_root(), witness.APRIL)

    def test_december_simulator_refunds_the_run_at_the_switch_out(self):
        self.check(engine_showdown_root(), witness.DECEMBER)


if __name__ == "__main__":
    unittest.main()
