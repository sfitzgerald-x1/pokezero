// One scripted battle on the pinned Showdown simulator, for the shared set-posterior law's gate R fixtures
// (scripts/set_posterior_law_fixtures.py). Prints the owner's protocol channel as the player stream would see it: the
// battle log split for that player (sim/battle.ts extractChannelMessages: own |split| lines exact, the foe's shared
// percent lines), with the owner's |request| line after each batch whenever the owner is asked to choose.
// usage: node set_posterior_law_battle.cjs SHOWDOWN_ROOT < recipe.json   (recipe: format, seed, owner, teams, turns)
const path = require('node:path');
const fs = require('node:fs');

const DEFAULT_EVS = {hp:85, atk:85, def:85, spa:85, spd:85, spe:85};   // gen3 randbats (teams.ts)
const DEFAULT_IVS = {hp:31, atk:31, def:31, spa:31, spd:31, spe:31};

function main() {
  const root = process.argv[2];
  const recipe = JSON.parse(fs.readFileSync(0, 'utf8'));
  const {Battle, extractChannelMessages} = require(path.join(root, 'dist/sim/battle.js'));
  const owner = recipe.owner === 'p2' ? 1 : 0;
  const battle = new Battle({formatid:recipe.format, seed:recipe.seed});
  battle.reportExactHP = false;   // the foe's HP as Gen 3 Random Battle's percent (display only)
  recipe.teams.forEach((team, s) => battle.setPlayer(`p${s + 1}`, {name:`p${s + 1}`, team:team.map(set => ({
    species:set.species, level:set.level, moves:set.moves, item:set.item || '', ability:set.ability,
    evs:{...DEFAULT_EVS, ...(set.evs || {})}, ivs:{...DEFAULT_IVS, ...(set.ivs || {})}, gender:set.gender,
  }))}));
  const lines = [];
  let cursor = 0;
  const flush = () => {
    const fresh = battle.log.slice(cursor);
    cursor = battle.log.length;
    const channel = extractChannelMessages(fresh.join('\n'), [owner + 1])[owner + 1];
    for (const line of channel) if (line.startsWith('|') || line === '') lines.push(line === '' ? '|' : line);
    const request = battle.sides[owner].activeRequest;
    if (request && !request.wait && !battle.ended) lines.push('|request|' + JSON.stringify(request));
  };
  flush();
  const errors = [];
  for (const turn of recipe.turns) {
    if (battle.ended) break;
    const choices = turn.map((text, s) => {
      const req = battle.sides[s].activeRequest;
      if (!req || req.wait) return '';
      return text || 'default';
    });
    try {battle.makeChoices(...choices);} catch (e) {errors.push(String(e && e.message || e)); break;}
    flush();
  }
  const sides = battle.sides.map(side => side.pokemon.map(p => ({species:p.species.name, hp:p.hp, maxhp:p.maxhp,
    item:p.item || '', ability:p.ability, fainted:!!p.fainted})));
  process.stdout.write(JSON.stringify({lines, errors, ended:!!battle.ended, turn:battle.turn, sides}) + '\n');
}

main();
