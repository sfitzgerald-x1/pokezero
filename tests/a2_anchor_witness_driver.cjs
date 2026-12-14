// Test-only simulator driver for the field-anchor witness check (tests/test_gpu_engine_a2_anchors_more_witness.py).
// One battle per process, driven step by step with the probe's own setup, sets and chance tape
// (gpu_engine/effect_probe.cjs), so a witness plays exactly as the two-engine probe plays it. After the start and every
// step it returns the simulator's serialized battle (battle.toJSON) and each side's active request: the inputs an
// anchor reads at a request boundary. JSON lines on stdin/stdout; usage: node a2_anchor_witness_driver.cjs ROOT
const path = require('node:path');
const readline = require('node:readline');
const probe = require(path.join(__dirname, '..', 'gpu_engine', 'effect_probe.cjs'));

function boundary(b) {
  return {battle:b.toJSON(), requests:b.sides.map(s => s.activeRequest || null),
    pending:b.queue.list.some(a => a.choice === 'residual'), ended:!!b.ended};
}

function main() {
  const env = probe.setup(process.argv[2]);
  let b = null;
  const handlers = {
    start(cmd) {
      const sets = cmd.teams.map(team => team.map(set => probe.fill(env, set)));
      const genderSensitive = sets.some(team => team.some(set =>
        set.moves.includes('attract') || env.pool.toID(set.ability) === 'cutecharm'));
      env.setTape(null); env.takeAudit();
      env.setInitializing({allow_inert_gender:!genderSensitive, initial_tie:cmd.initial_tie});
      try {
        b = new env.Battle({formatid:cmd.format, seed:cmd.seed});
        sets.forEach((team, s) => b.setPlayer(`p${s + 1}`, {name:`p${s + 1}`, team:team.map(x => ({...x}))}));
        for (const side of b.sides) side.pokemon.forEach((p, i) => {p.pzIndex = i;});
      } finally {env.setInitializing(null);}
      return {...boundary(b), physical:sets.map(team => team.map(set => env.pool.toID(set.species))),
        audit:env.takeAudit()};
    },
    step(cmd) {
      env.setTape(cmd.tape); env.takeAudit();
      let error = null;
      try {
        const choices = cmd.choices.map((text, s) => {
          const req = b.sides[s].activeRequest, asked = !!req && !req.wait;
          if (!asked) return '';
          if (!text) throw new Error(`SCRIPT_MISSING_CHOICE: side ${s} is requested`);
          return probe.choice(b, s, text);
        });
        b.makeChoices(...choices);
      } catch (e) {error = String(e && e.message || e);}
      env.setTape(null);
      return {...boundary(b), error, audit:env.takeAudit()};
    },
  };
  const lines = readline.createInterface({input:process.stdin});
  lines.on('line', line => {
    if (!line.trim()) return;
    let reply;
    try {
      const cmd = JSON.parse(line);
      reply = {ok:true, ...handlers[cmd.cmd](cmd)};
    } catch (e) {reply = {ok:false, error:String(e && e.stack || e)};}
    process.stdout.write(JSON.stringify(reply) + '\n');
  });
}

main();
