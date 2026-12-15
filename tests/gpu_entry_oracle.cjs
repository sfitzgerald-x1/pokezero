// A single authored switch turn and pinned handlers, not a scientific roster.
const path = require('node:path');
const {Dex} = require(path.join(process.argv[2],'dist/sim/dex.js'));
const {Battle} = require(path.join(process.argv[2],'dist/sim/battle.js'));
const dex = Dex.mod('gen3');
const set = (species,ability)=>({species,ability,moves:['splash'],level:100});
const battle = new Battle({formatid:'gen3customgame',seed:[11,22,33,44]});
battle.setPlayer('p1',{name:'a',team:[set('Ditto','Limber'),set('Salamence','Intimidate')]});
battle.setPlayer('p2',{name:'b',team:[set('Ditto','Limber'),set('Salamence','Intimidate')]});
battle.p1.active[0].storedStats.spe=300;
battle.p2.active[0].storedStats.spe=100;
battle.updateSpeed();
battle.makeChoices('switch 2','switch 2');
const stages = [battle.p1.active[0].boosts.atk,battle.p2.active[0].boosts.atk];
function forcedFixture(hazard,suppression=false) {
  const b = new Battle({formatid:'gen3customgame',seed:[11,22,33,44]});
  b.setPlayer('p1',{name:'a',team:[set('Ditto','Limber'),set('Salamence','Intimidate'),set('Ditto','Limber')]});
  b.setPlayer('p2',{name:'b',team:[set('Ditto','Limber'),set('Salamence','Intimidate'),set('Ditto','Limber')]});
  b.p1.active[0].storedStats.spe=300;
  b.p2.active[0].storedStats.spe=100;
  b.p1.pokemon[1].storedStats.spe=300;
  b.p2.pokemon[1].storedStats.spe=100;
  if(suppression) {
    b.field.setWeather('raindance',b.p1.active[0],{effectType:'Ability',name:'Drizzle'});
    b.p1.active[0].storedStats.spe=400;b.p2.active[0].storedStats.spe=100;
    b.p1.pokemon[1].ability=b.p1.pokemon[1].baseAbility='swiftswim';
    b.p2.pokemon[1].ability=b.p2.pokemon[1].baseAbility='cloudnine';
    b.p1.pokemon[1].storedStats.spe=100;b.p2.pokemon[1].storedStats.spe=150;
  }
  b.updateSpeed();
  if(hazard) {
    // Ground the authored incoming fixtures and use exact HP for the oracle.
    for(const p of [b.p1.pokemon[1],b.p2.pokemon[1]]) {p.types=['Normal'];p.maxhp=101;p.hp=101;}
    b.p1.pokemon[1].hp=1;
    if(suppression) b.p2.pokemon[1].hp=1;
    b.p1.addSideCondition('spikes',b.p2.active[0]);
    b.p2.addSideCondition('spikes',b.p1.active[0]);
  }
  b.p1.active[0].faint();b.p2.active[0].faint();b.resolveFaints();
  b.p1.active[0].storedStats.spe=suppression?400:300;
  b.p2.active[0].storedStats.spe=100;
  b.updateSpeed();
  b.checkFainted();b.midTurn=true;b.makeRequest('switch');
  b.makeChoices('switch 2','switch 2');
  if (hazard && b.p2.active[0] === b.p2.pokemon[1]) {
    throw new Error('second entrant should stay suspended after first Spikes KO');
  }
  const result = hazard ? [b.p1.pokemon[1].hp,b.p2.pokemon[1].hp]
    : [b.p1.active[0].boosts.atk,b.p2.active[0].boosts.atk];
  b.destroy();return result;
}
function toxicReplacement(hazard) {
  const b = new Battle({formatid:'gen3customgame',seed:[11,22,33,44]});
  b.setPlayer('p1',{name:'a',team:[set('Ditto','Limber'),set('Arbok','Shed Skin'),set('Ditto','Limber')]});
  b.setPlayer('p2',{name:'b',team:[set('Ditto','Limber'),set('Sandslash','Sand Veil')]});
  const first = b.p1.pokemon[1];
  const waiting = b.p2.pokemon[1];
  b.p1.active[0].storedStats.spe = 300;
  b.p2.active[0].storedStats.spe = 100;
  first.storedStats.spe = 300;
  waiting.storedStats.spe = 100;
  b.updateSpeed();
  waiting.baseMaxhp = waiting.maxhp = waiting.hp = 101;
  waiting.status = 'tox';
  waiting.statusState = b.initEffectState({id: 'tox', target: waiting, stage: 1});
  if (hazard) {
    first.hp = 1;
    b.p1.addSideCondition('spikes', b.p2.active[0]);
  }
  b.p1.active[0].faint();
  b.p2.active[0].faint();
  b.resolveFaints();
  b.p1.active[0].storedStats.spe = 300;
  b.p2.active[0].storedStats.spe = 100;
  b.updateSpeed();
  b.checkFainted();
  b.midTurn = true;
  b.queue.addChoice({choice:'residual'});
  b.makeRequest('switch');
  b.makeChoices('switch 2','switch 2');
  if (hazard) {
    if (b.p2.active[0] === waiting) throw new Error('second entrant should stay suspended after first Spikes KO');
  } else if (b.p2.active[0] !== waiting) {
    throw new Error('second entrant was not installed');
  }
  const stages = [[waiting.statusState.stage, waiting.hp]];
  if (hazard) {
    b.makeChoices('switch 3','');
    if (b.p2.active[0] !== waiting) throw new Error('second entrant was not installed on resume');
    stages.push([waiting.statusState.stage, waiting.hp]);
  }
  b.destroy();
  return stages;
}
const weatherBattle = new Battle({formatid:'gen3customgame',seed:[11,22,33,44]});
const fast = {...set('Kyogre','Drizzle'),nature:'Timid',evs:{spe:252}};
const slow = {...set('Groudon','Drought'),nature:'Brave',ivs:{spe:0}};
weatherBattle.setPlayer('p1',{name:'a',team:[fast]});
weatherBattle.setPlayer('p2',{name:'b',team:[slow]});
const spikes = dex.moves.get('spikes').condition;
const damages=[1,2,3].map(layers=>{
  let damage=0;
  spikes.onEntryHazard.call({effectState:{layers},damage:n=>{damage=Math.max(1,Math.floor(n));}},
    {isGrounded:()=>true,hasItem:()=>false,maxhp:101});
  return damage;
});
const cured={status:'tox',counter:4,clearStatus(){this.status='';this.counter=0;}};
dex.abilities.get('naturalcure').onSwitchOut.call({add:()=>{}},cured);
let drops=0;
dex.abilities.get('intimidate').onStart.call({hint:()=>{},add:()=>{},boost:()=>{drops++;}},
  {adjacentFoes:()=>[{volatiles:{substitute:{}}}],side:{}});
process.stdout.write(JSON.stringify({double_switch_attack_stages:stages,weather_start:weatherBattle.field.weather,
  spikes_damage:damages,natural_cure:{status:cured.status,counter:cured.counter},intimidate_substitute_drop_calls:drops,
  forced_attack_stages:forcedFixture(false),forced_hazard_hp:forcedFixture(true),
  forced_suppression_hazard_hp:forcedFixture(true,true),
  toxic_replacement:toxicReplacement(false),
  toxic_replacement_after_spikes:toxicReplacement(true)}));
battle.destroy();
weatherBattle.destroy();
