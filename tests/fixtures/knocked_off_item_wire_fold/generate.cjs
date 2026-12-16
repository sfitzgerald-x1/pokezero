// Seeded generator for the knocked_off_item wire-fold fixtures, recorded on both described Showdown
// checkouts (April champion f76228a1 and December successor 24c80eef).
//
// Usage:
//   node tests/fixtures/knocked_off_item_wire_fold/generate.cjs <april_showdown_root> <december_showdown_root> <out_dir>
//
// Determinism: fixed PRNG seeds, |t:| wall-clock lines dropped, canonical key-sorted JSON. Two independent
// regenerations against the same Showdown checkouts must be byte-identical by cmp.
'use strict';

const crypto = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');
const {execFileSync} = require('node:child_process');

const GENERATOR = 'tests/fixtures/knocked_off_item_wire_fold/generate.cjs';
const INVOCATION = `node ${GENERATOR} <april_showdown_root> <december_showdown_root> <out_dir>`;
const SCHEMA = 'pokezero.knocked_off_item_wire_fold_fixture.v1';
const FIELD = 'knocked_off_item';
const FORMAT_ID = 'gen3customgame';

const mon = (species, ability, item, moves, gender = 'M', level = 80) => ({
  name: species,
  species,
  item,
  ability,
  moves,
  nature: 'Hardy',
  gender,
  level,
  evs: {hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0},
  ivs: {hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31},
});

const P1_TEAM = [
  mon('Banette', 'Insomnia', 'Leftovers', ['Knock Off', 'Thunder Wave', 'Calm Mind', 'Protect'], 'M', 80),
  mon('Kecleon', 'Color Change', 'Choice Band', ['Trick', 'Protect', 'Return', 'Shadow Ball'], 'F', 80),
  mon('Skarmory', 'Keen Eye', 'Leftovers', ['Whirlwind', 'Agility', 'Spikes', 'Rest'], 'M', 80),
];

const p2Team = (snorlaxItem) => [
  mon('Snorlax', 'Immunity', snorlaxItem, ['Amnesia', 'Body Slam', 'Protect', 'Rest'], 'M', 80),
  mon('Gardevoir', 'Synchronize', 'Leftovers', ['Calm Mind', 'Psychic', 'Recover', 'Protect'], 'F', 80),
];

const CASES = {
  switch_in: {
    role: 'witness_switch_in',
    description: 'p1 Banette knocks off p2 Snorlax Leftovers; p1 Kecleon Tricks Choice Band onto Snorlax; p1 switches to Skarmory while Snorlax switches out and switches back in.',
    seed: [1, 3, 5, 101],
    p1: P1_TEAM,
    p2: p2Team('Leftovers'),
    turns: [
      ['move 1', 'move 1'],     // Banette Knock Off -> Snorlax Leftovers removed & marked
      ['switch 2', 'move 1'],   // Kecleon enters
      ['move 1', 'move 1'],     // Kecleon Trick -> succeeds at Dec, fails at Apr (Choice-locked)
      ['switch 3', 'switch 2'], // Skarmory enters (legal even when Choice-locked); Snorlax switches out
      ['move 2', 'switch 2'],   // Skarmory Agility; Snorlax switches back in (stripped at Dec with -hint)
    ],
  },
  drag_in: {
    role: 'witness_drag_in',
    description: 'p1 Banette knocks off p2 Snorlax Leftovers; p1 Kecleon Tricks Choice Band onto Snorlax; p1 switches to Skarmory while Snorlax switches out, then Skarmory drags Snorlax back in with Whirlwind.',
    seed: [2, 10, 18, 102],
    p1: P1_TEAM,
    p2: p2Team('Leftovers'),
    turns: [
      ['move 1', 'move 1'],     // Banette Knock Off
      ['switch 2', 'move 1'],   // Kecleon enters
      ['move 1', 'move 1'],     // Kecleon Trick
      ['switch 3', 'switch 2'], // Skarmory enters; Snorlax switches out
      ['move 1', 'move 1'],     // Skarmory Whirlwind drags Snorlax back in (stripped at Dec with -hint)
    ],
  },
  control_holding_on_bench: {
    role: 'positive_control_holding_on_bench',
    description: 'Same prefix as switch_in, stopping on turn 4 with knocked-off Snorlax on the bench before re-entry: still holds Choice Band at December.',
    seed: [1, 3, 5, 101],
    p1: P1_TEAM,
    p2: p2Team('Leftovers'),
    turns: [
      ['move 1', 'move 1'],
      ['switch 2', 'move 1'],
      ['move 1', 'move 1'],
      ['switch 3', 'switch 2'],
    ],
  },
  near_miss_consumed_then_trick: {
    role: 'near_miss_consumed_then_trick',
    description: 'p1 Banette paralyzes Lum Berry p2 Snorlax (berry consumed without Knock Off); p1 Kecleon Tricks Choice Band onto Snorlax; p1 switches to Skarmory while Snorlax switches out and back in keeping Choice Band at both revisions.',
    seed: [3, 17, 31, 103],
    p1: P1_TEAM,
    p2: p2Team('Lum Berry'),
    turns: [
      ['move 2', 'move 1'],     // Banette Thunder Wave -> Snorlax eats Lum Berry (CONSUME, no mark)
      ['switch 2', 'move 1'],   // Kecleon enters
      ['move 1', 'move 1'],     // Kecleon Trick -> succeeds at both revisions
      ['switch 3', 'switch 2'], // Skarmory enters; Snorlax switches out
      ['move 2', 'switch 2'],   // Skarmory Agility; Snorlax switches back in (keeps Choice Band at both revisions)
    ],
  },
  near_miss_plain_trick: {
    role: 'near_miss_plain_trick',
    description: 'No Knock Off (Banette uses Calm Mind on turn 1); p1 Kecleon Tricks Choice Band for p2 Snorlax Leftovers; p1 switches to Skarmory while Snorlax switches out and back in keeping Choice Band at both revisions.',
    seed: [4, 24, 44, 104],
    p1: P1_TEAM,
    p2: p2Team('Leftovers'),
    turns: [
      ['move 3', 'move 1'],     // Banette Calm Mind (no removal, no mark)
      ['switch 2', 'move 1'],   // Kecleon enters
      ['move 1', 'move 1'],     // Kecleon Trick -> swaps Choice Band <-> Leftovers at both revisions
      ['switch 3', 'switch 2'], // Skarmory enters; Snorlax switches out
      ['move 2', 'switch 2'],   // Skarmory Agility; Snorlax switches back in (keeps Choice Band at both revisions)
    ],
  },
};

function filterChannel(log, viewer) {
  const out = [];
  for (let i = 0; i < log.length; i++) {
    const line = log[i];
    if (line.startsWith('|split|')) {
      const owner = line.slice(7);
      const chosen = viewer && owner === viewer ? log[i + 1] : log[i + 2];
      if (chosen) out.push(chosen);
      i += 2;
      continue;
    }
    if (line.startsWith('|t:|')) continue;
    out.push(line);
  }
  return out;
}

function snapshotSides(battle) {
  const out = {};
  for (const side of battle.sides) {
    const ordered = side.pokemon.slice().sort((a, b) => a.pzIndex - b.pzIndex);
    out[side.id] = ordered.map((p) => ({
      party_index: p.pzIndex,
      species: p.species.name,
      ability: p.baseAbility || p.ability || '',
      item: p.item || '',
      item_knocked: !!p.itemKnockedOff,
      level: p.level,
      gender: p.gender || '',
      types: p.getTypes ? p.getTypes() : p.types.slice(),
      hp: p.hp,
      max_hp: p.maxhp,
      status: p.status || '',
      stats: {
        hp: p.maxhp,
        atk: p.storedStats.atk,
        def: p.storedStats.def,
        spa: p.storedStats.spa,
        spd: p.storedStats.spd,
        spe: p.storedStats.spe,
      },
      moves: p.moveSlots.map((m) => ({id: m.id, pp: m.pp, maxpp: m.maxpp})),
      active: p === side.active[0],
      fainted: !!p.fainted,
    }));
  }
  return out;
}

function recordCase(root, head, spec) {
  const {Battle} = require(path.join(root, 'dist/sim/battle.js'));
  const battle = new Battle({formatid: FORMAT_ID, seed: spec.seed.slice()});
  battle.setPlayer('p1', {name: 'p1', team: spec.p1.map((m) => ({...m, moves: m.moves.slice(), evs: {...m.evs}, ivs: {...m.ivs}}))});
  battle.setPlayer('p2', {name: 'p2', team: spec.p2.map((m) => ({...m, moves: m.moves.slice(), evs: {...m.evs}, ivs: {...m.ivs}}))});
  for (const side of battle.sides) {
    side.pokemon.forEach((p, idx) => { p.pzIndex = idx; });
  }

  const checkpoints = [];
  for (let t = 0; t < spec.turns.length; t++) {
    const [c1, c2] = spec.turns[t];
    const ok1 = battle.choose('p1', c1);
    const ok2 = battle.choose('p2', c2);
    if (!ok1 || !ok2) {
      throw new Error(`choice rejected at turn ${t + 1} (${head.slice(0, 8)}): p1=${c1}(${ok1}) p2=${c2}(${ok2})`);
    }
    if (battle.turn !== t + 2) {
      throw new Error(`battle did not advance to turn ${t + 2} (at ${battle.turn}) for ${head.slice(0, 8)}`);
    }
    checkpoints.push({
      turn: t + 1,
      choices: [c1, c2],
      sides: snapshotSides(battle),
    });
  }

  const linesPublic = filterChannel(battle.log, null);
  const linesP1 = filterChannel(battle.log, 'p1');
  const linesP2 = filterChannel(battle.log, 'p2');
  const hintStripped = linesPublic.some(
    (l) => l.startsWith('|-hint|') && l.includes('lose its held item every time it switches in'),
  );
  const trickFailed = linesPublic.some((l) => l.startsWith('|-fail|'));
  const trickSucceeded = linesPublic.some((l) => l.startsWith('|-item|') && l.includes('[from] move: Trick'));
  const finalSides = snapshotSides(battle);
  const subjectAt = (idx) => checkpoints[idx].sides.p2[0];
  const giverAt = (idx) => checkpoints[idx].sides.p1[1];
  const afterTrick = checkpoints.length >= 3 ? {
    subject_item: subjectAt(2).item,
    giver_item: giverAt(2).item,
    subject_knocked: subjectAt(2).item_knocked,
    trick_succeeded: trickSucceeded,
    trick_failed: trickFailed,
  } : null;
  const onBench = checkpoints.length >= 4 ? {
    subject_item: subjectAt(3).item,
    subject_knocked: subjectAt(3).item_knocked,
    subject_active: subjectAt(3).active,
  } : null;
  const finalSubject = finalSides.p2[0];
  const finalGiver = finalSides.p1[1];
  const possession = {
    subject: {side: 'p2', party_index: 0, species: finalSubject.species},
    giver: {side: 'p1', party_index: 1, species: finalGiver.species},
    boundary_turn: checkpoints.length,
    after_trick: afterTrick,
    on_bench: onBench,
    at_boundary: {
      subject_item: finalSubject.item,
      giver_item: finalGiver.item,
      subject_knocked: finalSubject.item_knocked,
      subject_active: finalSubject.active,
      stripped_on_reentry: hintStripped,
      trick_succeeded: trickSucceeded,
      trick_failed: trickFailed,
    },
  };

  return {
    actor: 'p2',
    member: finalSubject.species,
    decision_boundary: `turn-${checkpoints.length}-${spec.boundarySlug}`,
    provenance: {
      format_id: FORMAT_ID,
      invocation: INVOCATION,
      revision: head,
      seed: spec.seed.slice(),
      simulator_head: head,
      tool: GENERATOR,
    },
    possession,
    lines_public: linesPublic,
    lines_p1: linesP1,
    lines_p2: linesP2,
    requests: {
      p1: battle.p1.activeRequest,
      p2: battle.p2.activeRequest,
    },
    raw: {
      hint_stripped: hintStripped,
      trick_failed: trickFailed,
      trick_succeeded: trickSucceeded,
      possession,
      sides: finalSides,
    },
    checkpoints,
  };
}

function verifyCase(name, records, aprilHead, decemberHead) {
  const apr = records[aprilHead];
  const dec = records[decemberHead];
  const snorlax = (rec, turnIdx) => (turnIdx === undefined ? rec.raw.sides.p2[0] : rec.checkpoints[turnIdx].sides.p2[0]);
  const fail = (msg) => {
    throw new Error(`${name}: ${msg}\nAPR=${JSON.stringify(apr.lines_public)}\nDEC=${JSON.stringify(dec.lines_public)}`);
  };

  if (name === 'switch_in' || name === 'drag_in') {
    if (!dec.raw.hint_stripped || dec.raw.trick_failed || !dec.raw.trick_succeeded) {
      fail('December must receive by Trick and strip on re-entry with -hint');
    }
    if (snorlax(dec, 3).item !== 'choiceband' || !snorlax(dec, 3).item_knocked || snorlax(dec, 3).active) {
      fail('December turn 4 bench must hold choiceband with knocked mark');
    }
    if (snorlax(dec).item !== '' || !snorlax(dec).item_knocked || !snorlax(dec).active) {
      fail('December re-entry must strip item while keeping knocked mark');
    }
    if (apr.raw.hint_stripped || !apr.raw.trick_failed || apr.raw.trick_succeeded) {
      fail('April must fail Trick on knocked-off target without -hint');
    }
    if (snorlax(apr, 3).active || !snorlax(apr).active || snorlax(apr).item !== '') {
      fail('April target must switch out on turn 4, return on turn 5, and hold no item');
    }
  } else if (name === 'control_holding_on_bench') {
    if (dec.raw.hint_stripped || dec.raw.trick_failed || !dec.raw.trick_succeeded) {
      fail('December bench control must succeed Trick and not strip before re-entry');
    }
    if (snorlax(dec).item !== 'choiceband' || !snorlax(dec).item_knocked || snorlax(dec).active) {
      fail('December bench control must hold choiceband on bench with knocked mark');
    }
    if (!apr.raw.trick_failed || apr.raw.trick_succeeded || snorlax(apr).item !== '' || snorlax(apr).active) {
      fail('April bench control must fail Trick and switch out to bench');
    }
  } else if (name === 'near_miss_consumed_then_trick') {
    for (const [label, rec] of [['April', apr], ['December', dec]]) {
      if (rec.raw.hint_stripped || rec.raw.trick_failed || !rec.raw.trick_succeeded) {
        fail(`${label} consumed near miss must succeed Trick and not strip`);
      }
      if (snorlax(rec, 0).item !== '' || snorlax(rec, 0).item_knocked) {
        fail(`${label} turn 1 must consume Lum Berry without knocked mark`);
      }
      if (snorlax(rec).item !== 'choiceband' || snorlax(rec).item_knocked) {
        fail(`${label} re-entry must keep choiceband without knocked mark`);
      }
    }
  } else if (name === 'near_miss_plain_trick') {
    for (const [label, rec] of [['April', apr], ['December', dec]]) {
      if (rec.raw.hint_stripped || rec.raw.trick_failed || !rec.raw.trick_succeeded) {
        fail(`${label} plain Trick near miss must succeed Trick and not strip`);
      }
      if (snorlax(rec).item !== 'choiceband' || snorlax(rec).item_knocked) {
        fail(`${label} re-entry must keep choiceband without knocked mark`);
      }
    }
  }
}

function canonicalize(value) {
  if (Array.isArray(value)) return value.map(canonicalize);
  if (value && typeof value === 'object') {
    const sorted = {};
    for (const key of Object.keys(value).sort()) {
      const v = value[key];
      if (v !== undefined) sorted[key] = canonicalize(v);
    }
    return sorted;
  }
  return value;
}

function main(argv) {
  if (argv.length !== 5) {
    process.stderr.write(`Usage: ${INVOCATION}\n`);
    process.exit(2);
  }
  const [aprilRoot, decemberRoot, outDir] = argv.slice(2);
  const roots = [aprilRoot, decemberRoot].map((root) => {
    const resolved = path.resolve(root);
    const head = execFileSync('git', ['-C', resolved, 'rev-parse', 'HEAD'], {encoding: 'utf8'}).trim();
    return {root: resolved, head};
  });
  if (roots[0].head === roots[1].head) {
    throw new Error(`Expected two distinct Showdown revisions, got ${roots[0].head} twice`);
  }

  fs.mkdirSync(outDir, {recursive: true});
  const digests = {};
  for (const name of Object.keys(CASES).sort()) {
    const spec = {...CASES[name], boundarySlug: name.replace(/_/g, '-')};
    const records = {};
    for (const {root, head} of roots) {
      records[head] = recordCase(root, head, spec);
    }
    verifyCase(name, records, roots[0].head, roots[1].head);
    const dec = records[roots[1].head];
    const payload = {
      schema: SCHEMA,
      field: FIELD,
      name,
      role: spec.role,
      description: spec.description,
      actor: 'p2',
      member: 'Snorlax',
      decision_boundary: `turn-${spec.turns.length}-${spec.boundarySlug}`,
      format_id: FORMAT_ID,
      seed: spec.seed,
      teams: {p1: spec.p1, p2: spec.p2},
      turns: spec.turns,
      compile_inputs: {
        checkpoint_sha256: 'a'.repeat(64),
        with_law: true,
        species: ['banette', 'kecleon', 'skarmory', 'snorlax', 'gardevoir'],
      },
      inputs: {
        case: name,
        lines_p1: dec.lines_p1,
        request_p1: dec.requests.p1,
        checkpoints: dec.checkpoints,
        observer_side: 0,
        target_side: 1,
        target_slot: 0,
      },
      generator: GENERATOR,
      invocation: INVOCATION,
      records,
    };
    const file = `${name}.json`;
    const body = JSON.stringify(canonicalize(payload), null, 2) + '\n';
    fs.writeFileSync(path.join(outDir, file), body, 'utf8');
    digests[file] = crypto.createHash('sha256').update(body, 'utf8').digest('hex');
  }
  process.stdout.write(JSON.stringify(canonicalize({digests, revisions: roots.map((r) => r.head)}), null, 2) + '\n');
}

main(process.argv);
