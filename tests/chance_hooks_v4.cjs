// Real Showdown callback tests. No engine is loaded by this script.
const assert=require('node:assert/strict'),path=require('node:path');
const root=process.argv[2],hooks=process.argv[3],version=Number(process.argv[4]||4);
const {Battle}=require(path.join(root,'dist/sim/battle.js'));
const {PRNG}=require(path.join(root,'dist/sim/prng.js'));
let tape=null,initial=null,events=[];
require(hooks).install(Battle,PRNG,()=>tape,e=>events.push(e),()=>initial,path.join(root,'dist/sim/pokemon.js'));
const row=()=>[0,99,99,99,15,0,0,0,0,0,0,0];let nonce=0;
function tapeFor(version){
  const t={schema:'pokezero.gpu_chance_tape.v'+version,nonce:String(++nonce),draws:[row(),row()],
    secondary:[99,99],sleep_talk:[0,0]};
  if(version>=2)t.effect=Array.from({length:2},()=>version>=5?[15,0,0,0,1]:[15,0,0,0]);
  if(version>=3)t.phazing=[0,0];
  if(version===4||version===6){t.entry_ties=[0,0];t.resuming=false;}
  return t;
}
function T(){return tapeFor(version);}
const mon=(species='Snorlax',ability='Thick Fat',item='')=>({species,ability,item,gender:'M',level:100,moves:['splash','tackle'],
  evs:{hp:0,atk:0,def:0,spa:0,spd:0,spe:0},ivs:{hp:31,atk:31,def:31,spa:31,spd:31,spe:31}});
function battle(a=[mon()],b=[mon()]){
  tape=null;const x=new Battle({formatid:'gen3customgame@@@sleepclausemod',seed:[1,2,3,4]});
  x.setPlayer('p1',{name:'p1',team:a});x.setPlayer('p2',{name:'p2',team:b});return x;
}
const view=b=>b.sides.map(s=>s.pokemon.map(p=>({hp:p.hp,status:p.status,item:p.item,boosts:p.boosts,
  volatiles:Object.keys(p.volatiles).sort(),truant:p.truantTurn,moves:p.moveSlots.map(m=>[m.id,m.pp,!!m.disabled])})));
function controlled(t,fn){events=[];tape=t;try{return fn();}finally{tape=null;}}
function coupled(role){return events.filter(e=>e.kind==='COUPLED'&&e.role===role);}
let checks=0;
const updateCases=[['magmaarmor','','frz'],['limber','','par'],['insomnia','','slp'],['vitalspirit','','slp'],['immunity','','tox'],['waterveil','','brn'],
  ['owntempo','','confusion'],['oblivious','','attract'],['thickfat','lumberry','tox'],['thickfat','cheriberry','par'],
  ['thickfat','chestoberry','slp'],['thickfat','pechaberry','psn'],['thickfat','rawstberry','brn'],
  ['thickfat','aspearberry','frz'],['thickfat','persimberry','confusion'],['thickfat','leppaberry','pp']];
for(const [ability,item,condition] of updateCases){
  function run(order,tied){
    const b=battle([mon('Snorlax',ability,item)],[mon('Snorlax',ability,item)]);
    for(const s of b.sides){const p=s.active[0];
      if(condition==='pp')p.moveSlots[0].pp=0;
      else if(['confusion','attract'].includes(condition))p.volatiles[condition]={id:condition,target:p,source:b.sides[1-s.n].active[0]};
      else{p.status=condition;p.statusState={id:condition,target:p,time:3};}
    }
    const before=JSON.stringify(view(b));
    try{controlled(T(),()=>{if(tied)b.eachEvent('Update');else for(const s of order)b.runEvent('Update',b.sides[s].active[0]);});}
    catch(e){throw new Error(`${ability}/${item}: ${e.message}`);}
    if(tied)assert(events.some(e=>e.kind==='INERT_EACH_EVENT_TIE'));
    assert.notEqual(JSON.stringify(view(b)),before,`${ability}/${item} must actually change state`);
    return view(b);
  }
  assert.deepEqual(run([0,1]),run([1,0]));assert.deepEqual(run([0,1],true),run([1,0]));checks++;
}
// Attract's own Update cleanup (distinct from Oblivious): the source has left
// before either holder's handler executes. Neither execution changes membership.
function sourceLeft(order,tied){
  const b=battle([mon(),mon('Blissey')],[mon(),mon('Blissey')]);
  for(const s of b.sides){const p=s.active[0];p.volatiles.attract={id:'attract',target:p,source:b.sides[1-s.n].pokemon[1]};}
  controlled(T(),()=>{if(tied)b.eachEvent('Update');else for(const s of order)b.runEvent('Update',b.sides[s].active[0]);});
  assert(b.sides.every(s=>!s.active[0].volatiles.attract));return view(b);
}
assert.deepEqual(sourceLeft([0,1]),sourceLeft([1,0]));assert.deepEqual(sourceLeft([0,1],true),sourceLeft([1,0]));checks++;
// Weather chip is applied to both holders before the faint queue is drained.
// Exercise immunity, suppression, a single KO and the double-last-mon tie.
for(const weather of ['sandstorm','hail'])for(const scenario of ['chip','immune','suppressed','one-ko','double-ko']){
  function weatherRun(order,tied){
    const immune=weather==='hail'?'Articuno':'Tyranitar';
    const b=battle([mon(scenario==='immune'?immune:'Snorlax',scenario==='suppressed'?'Cloud Nine':'Thick Fat')],[mon()]);
    for(const s of b.sides)s.active[0].speed=100;
    b.field.setWeather(weather,b.p1.active[0]);
    if(scenario==='one-ko'||scenario==='double-ko')b.p1.active[0].hp=1;
    if(scenario==='double-ko')b.p2.active[0].hp=1;
    controlled(T(),()=>{if(tied)b.eachEvent('Weather');else for(const s of order)b.runEvent('Weather',b.sides[s].active[0]);});
    if(tied)assert(events.some(e=>e.kind==='INERT_EACH_EVENT_TIE'&&e.event==='Weather'));
    (b.resolveFaints||b.faintMessages).call(b);return {state:view(b),ended:b.ended,winner:b.winner};
  }
  assert.deepEqual(weatherRun([0,1]),weatherRun([1,0]));assert.deepEqual(weatherRun([0,1],true),weatherRun([1,0]));checks++;
}
// WeatherChange with Forecast (data/abilities.ts:1476-1505): own-holder formeChange only; commutes
// for two equal-Speed Forecast holders and Forecast vs non-holder across setWeather and clearWeather.
for(const [p1Spec,p1Ab,p2Spec,p2Ab] of [
  ['Castform','Forecast','Castform','Forecast'],
  ['Castform','Forecast','Politoed','Water Absorb'],
  ['Politoed','Water Absorb','Castform','Forecast'],
])for(const [startWeather,endWeather] of [['','raindance'],['raindance','sunnyday'],['sunnyday','hail'],['raindance','']]){
  function wcRun(order,tied){
    const b=battle([mon(p1Spec,p1Ab)],[mon(p2Spec,p2Ab)]);
    if(startWeather){b.field.weather=startWeather;b.field.weatherState=b.initEffectState({id:startWeather,duration:5});b.eachEvent('WeatherChange');}
    for(const s of b.sides)s.active[0].speed=100;
    b.field.weather=endWeather;
    b.field.weatherState=endWeather?b.initEffectState({id:endWeather,duration:5}):b.initEffectState({id:''});
    controlled(T(),()=>{if(tied)b.eachEvent('WeatherChange');else for(const s of order)b.runEvent('WeatherChange',b.sides[s].active[0]);});
    if(tied)assert(events.some(e=>e.kind==='INERT_EACH_EVENT_TIE'&&e.event==='WeatherChange'&&e.own_holder===true));
    return b.sides.map(s=>({species:s.active[0].species.id,types:s.active[0].getTypes(),hp:s.active[0].hp}));
  }
  assert.deepEqual(wcRun([0,1]),wcRun([1,0]));assert.deepEqual(wcRun([0,1],true),wcRun([1,0]));checks++;
}
// Any other WeatherChange handler, forged callback, foreign holder, or non-Ability effect stays UNRESOLVED.
for(const mode of ['other-ability','forged-callback','foreign-holder','wrong-effect-type']){
  const b=battle([mon('Castform','Forecast')],[mon('Politoed','Water Absorb')]);
  for(const s of b.sides)s.active[0].speed=100;
  const orig=b.findEventHandlers;
  b.findEventHandlers=function(target,eventid,...rest){
    const hs=orig.call(this,target,eventid,...rest);
    if(eventid!=='WeatherChange'||!hs.length)return hs;
    if(mode==='other-ability')return hs.map(h=>({...h,effect:b.dex.abilities.get('flowergift'),callback:b.dex.abilities.get('flowergift').onWeatherChange}));
    if(mode==='forged-callback')return hs.map(h=>({...h,callback(){}}));
    if(mode==='foreign-holder')return hs.map(h=>({...h,effectHolder:b.sides[1-target.side.n].active[0]}));
    return hs.map(h=>({...h,effect:{...h.effect,effectType:'Item'}}));
  };
  assert.throws(()=>controlled(T(),()=>b.eachEvent('WeatherChange')),/SPIKE_UNRESOLVED:TIE_ORDER/);checks++;
}
for(const event of ['TrapPokemon','MaybeTrapPokemon'])for(const steel of [false,true]){
  function trapRun(reverse,tied){
    const b=battle([mon(steel?'Magneton':'Nosepass','Magnet Pull')],[mon('Nosepass','Magnet Pull')]),p=b.p1.active[0];
    for(const s of b.sides)s.active[0].speed=100;
    p.trapped=false;p.maybeTrapped=false;
    controlled(T(),()=>{if(tied)b.runEvent(event,p);else{
      const holders=reverse?[b.p2.active[0],p]:[p,b.p2.active[0]];
      for(const holder of holders)b.singleEvent('Any'+event,holder.getAbility(),holder.abilityState,p);
    }});
    if(tied)assert(events.some(e=>e.kind==='INERT_MAGNET_PULL_TIE'));
    assert.equal(event==='TrapPokemon'?!!p.trapped:!!p.maybeTrapped,steel);
    return [p.trapped,p.maybeTrapped];
  }
  assert.deepEqual(trapRun(false),trapRun(true));assert.deepEqual(trapRun(false,true),trapRun(true));checks++;
}
// Truant is inert only in Residual; both flags really change in both orders.
for(const reverse of [false,true]){
  const b=battle([mon('Slaking','Truant')],[mon('Slaking','Truant')]);
  b.sides[0].active[0].truantTurn=false;b.sides[1].active[0].truantTurn=true;
  controlled(T(),()=>{if(!reverse)b.fieldEvent('Residual');else for(const s of [1,0]){
    const p=b.sides[s].active[0];b.singleEvent('Residual',p.getAbility(),p.abilityState,p);
  }});
  if(!reverse)assert(events.some(e=>e.kind==='INERT_TRUANT_TIE'));
  assert.deepEqual(b.sides.map(s=>s.active[0].truantTurn),[true,false]);
  checks++;
}
// DisableMove: the enabled-move intersection is independent of handler order,
// including stale Choice lock removal when the item or remembered move is gone.
for(const mode of ['normal','missing-item','missing-move']){
  const run=reverse=>{
    const b=battle([mon('Snorlax','Thick Fat',mode==='missing-item'?'':'choiceband')],[mon('Blissey')]),p=b.p1.active[0];
    p.volatiles.choicelock={id:'choicelock',target:p,move:mode==='missing-move'?'surf':'splash'};
    p.volatiles.encore={id:'encore',target:p,move:'tackle',duration:3};
    const hs=b.findEventHandlers(p,'DisableMove').filter(h=>['choicelock','encore'].includes(h.effect.id));
    assert.equal(hs.length,2);
    if(reverse)hs.reverse();
    controlled(T(),()=>{for(const h of hs)b.singleEvent('DisableMove',h.effect,h.state,p);});
    return view(b);
  };
  assert.deepEqual(run(false),run(true));checks++;
  const b=battle([mon('Snorlax','Thick Fat','choiceband')],[mon('Blissey')]),p=b.p1.active[0];
  p.volatiles.choicelock={id:'choicelock',target:p,move:'splash'};p.volatiles.encore={id:'encore',target:p,move:'tackle'};
  controlled(T(),()=>b.runEvent('DisableMove',p));assert(events.some(e=>e.kind==='INERT_DISABLE_MOVE_TIE'));
}
// Gen 3 batch W10: Taunt, Torment and Disable join the same own-holder DisableMove rule, in any handler order.
{
  const restrict=()=>{
    const b=battle([mon()],[mon('Blissey')]),p=b.p1.active[0];
    p.lastMove=b.dex.moves.get('tackle');
    p.volatiles.taunt={id:'taunt',target:p,duration:2};p.volatiles.torment={id:'torment',target:p};
    p.volatiles.disable={id:'disable',target:p,move:'tackle',duration:3};
    return [b,p];
  };
  const run=reverse=>{
    const [b,p]=restrict(),ids=['taunt','torment','disable'];
    const hs=b.findEventHandlers(p,'DisableMove').filter(h=>ids.includes(h.effect.id));
    assert.equal(hs.length,3);if(reverse)hs.reverse();
    controlled(T(),()=>{for(const h of hs)b.singleEvent('DisableMove',h.effect,h.state,p);});
    return view(b);
  };
  assert.deepEqual(run(false),run(true));checks++;
  const [b,p]=restrict();
  controlled(T(),()=>b.runEvent('DisableMove',p));
  assert(events.some(e=>e.kind==='INERT_DISABLE_MOVE_TIE'));assert.deepEqual(view(b),run(false));checks++;
}
// Disable's unnumbered residual ties with the silent local expiries and with the other side's Disable; a forged
// handler of the same name stays unresolved.
for(const mode of ['own-stall','both-sides','forged']){
  const b=battle([mon()],[mon()]);
  for(const s of b.sides){const p=s.active[0];p.speed=100;
    if(s.n===0||mode!=='own-stall')p.volatiles.disable={id:'disable',target:p,move:'splash',duration:1};
    if(s.n===0&&mode==='own-stall')p.volatiles.stall={id:'stall',target:p,duration:2,counter:2};
  }
  if(mode==='forged'){const original=b.findPokemonEventHandlers;
    b.findPokemonEventHandlers=function(...args){return original.apply(this,args).map(h=>
      h.effect?.id==='disable'?{...h,callback(){}}:h);};}
  const go=()=>controlled(T(),()=>b.fieldEvent('Residual'));
  if(mode==='forged')assert.throws(go,/SPIKE_UNRESOLVED:TIE_ORDER/);
  else{go();assert(events.some(e=>e.kind==='INERT_RESIDUAL_TIE'&&e.effects.includes('disable')));
    assert(b.sides.every(s=>!s.active[0].volatiles.disable));}
  checks++;
}
// Every residual family reads its own bit, with both bit values. Real handlers
// are driven by fieldEvent, so event/callback guards are exercised too.
for(const [id,role,r,c] of [['leftovers','heal_tie',0,9],['psn','status_tie',1,9],['speedboost','ability_tie',1,0],
  ['leechseed','seed_tie',0,10],['encore','encore_tie',1,11]])for(const bit of [0,1]){
  const b=battle([mon('Snorlax',id==='speedboost'?'Speed Boost':'Thick Fat',id==='leftovers'?id:'')],
    [mon('Snorlax',id==='speedboost'?'Speed Boost':'Thick Fat',id==='leftovers'?id:'')]);
  for(const s of b.sides){const p=s.active[0];p.hp=Math.floor(p.maxhp/2);p.activeTurns=2;
    if(id==='psn'){p.status=id;p.statusState={id,target:p};}
    if(id==='leechseed')p.volatiles[id]={id,target:p,sourceSlot:b.sides[1-s.n].active[0].getSlot()};
    if(id==='encore')p.volatiles[id]={id,target:p,move:'splash',duration:3};
  }
  const actual=[],single=b.singleEvent;
  b.singleEvent=function(event,effect,state,p,...rest){
    if(event==='Residual'&&effect.id===id)actual.push(p.side.n);
    return single.call(this,event,effect,state,p,...rest);
  };
  const t=T();t.draws[r][c]=bit;controlled(t,()=>b.fieldEvent('Residual'));
  assert.deepEqual(coupled(role).map(e=>e.raw),[bit]);assert.deepEqual(actual,[bit,1-bit]);checks++;
}
// Entry insertion has absolute bounds, both incoming seats and queue offsets.
for(const incoming of [0,1])for(const offset of [0,1])for(const bit of [0,1])for(const resumed of [false,true]){
  const b=battle(),p=b.sides[incoming].active[0],q=b.sides[1-incoming].active[0];
  b.queue.clear();if(offset)b.queue.addChoice({choice:'start'});
  b.queue.addChoice({choice:'runSwitch',pokemon:q});
  const t=T();t.draws[1][10]=bit;t.resuming=resumed;t.entry_ties[1]=bit;
  controlled(t,()=>b.queue.insertChoice({choice:'runSwitch',pokemon:p}));
  assert.equal(b.queue.list.find(a=>a.choice==='runSwitch').pokemon.side.n,bit);assert.equal(coupled('entry_tie').length,1);checks++;
}
// Forced singles Trace samples consume no random draw even without an actor.
for(const initialPhase of [false,true]){
  const b=battle([mon('Porygon2','Trace')],[mon('Blissey','Natural Cure')]);b.effect=b.dex.abilities.get('trace');b.activePokemon=null;
  if(initialPhase)initial={initial_tie:0,allow_inert_gender:true};
  controlled(initialPhase?null:T(),()=>assert.equal(b.p1.randomFoe(),b.p2.active[0]));initial=null;
  assert(events.some(e=>e.kind==='INERT_FORCED_FOE'));assert(!events.some(e=>e.kind==='COUPLED'));checks++;
}
// Phazing uses original team identity even after the mutable party is reordered.
for(let n=1;n<=5;n++)for(let raw=0;raw<60;raw++){
  const team=['Blissey','Chansey','Ditto','Eevee','Pikachu','Mew'].map(s=>mon(s));
  const b=battle([mon('Skarmory')],team);b.activePokemon=b.p1.active[0];b.activeMove=b.dex.getActiveMove('whirlwind');
  for(let i=n+1;i<6;i++){b.p2.pokemon[i].fainted=true;b.p2.pokemon[i].hp=0;}
  const wanted=b.p2.pokemon[1+raw%n];b.p2.pokemon.splice(1,5,...b.p2.pokemon.slice(1).reverse());
  const t=T();t.phazing[0]=raw;
  controlled(t,()=>assert.equal(b.getRandomSwitchable(b.p2),wanted));checks++;
}
// Older effect-probe callers omit the initial coordinate. They must still
// receive an uncoupled-draw audit, so their case stays unresolved, not matched.
initial={allow_inert_gender:true};events=[];
battle([mon('Groudon','Drought')],[mon('Kyogre','Drizzle')]);initial=null;
assert(events.some(e=>e.kind==='INITIAL_RANDOM'));
assert(!events.some(e=>e.kind==='COUPLED_INITIAL'));checks++;
for(const value of [undefined,null,-1,2,true,false,'0','1',NaN,0.5]){
  initial={initial_tie:value,allow_inert_gender:true};events=[];
  try{assert.throws(()=>battle([mon('Groudon','Drought')],[mon('Kyogre','Drizzle')]),/INITIAL_TIE_ABSENT/);}
  finally{initial=null;}
  assert(events.some(e=>e.kind==='UNRESOLVED'));checks++;
}
for(const bit of [0,1]){
  initial={initial_tie:bit,allow_inert_gender:true};events=[];
  const b=battle([mon('Groudon','Drought')],[mon('Kyogre','Drizzle')]);initial=null;
  assert.equal(b.field.weather,bit?'sunnyday':'raindance');
  assert(events.some(e=>e.kind==='COUPLED_INITIAL'));assert(!events.some(e=>e.kind==='INITIAL_RANDOM'),JSON.stringify(events));checks++;
  const sw=battle([mon(),mon('Groudon','Drought')],[mon(),mon('Kyogre','Drizzle')]);
  const t=T();t.draws[0][11]=bit;
  controlled(t,()=>sw.makeChoices('switch 2','switch 2'));
  assert.equal(sw.field.weather,bit?'sunnyday':'raindance');assert.equal(coupled('switch_tie').length,1);checks++;
  const replacement=battle([mon(),mon('Groudon','Drought')],[mon(),mon('Kyogre','Drizzle')]);
  for(const s of replacement.sides){s.active[0].faint();s.active[0].switchFlag=true;}
  (replacement.resolveFaints||replacement.faintMessages).call(replacement);replacement.makeRequest('switch');
  const rt=T();rt.resuming=true;rt.entry_ties=[1-bit,bit];
  controlled(rt,()=>replacement.makeChoices('switch 2','switch 2'));
  assert.equal(replacement.field.weather,bit?'sunnyday':'raindance');
  assert.deepEqual(coupled('switch_tie').map(e=>e.raw),[1-bit]);
  assert.deepEqual(coupled('entry_tie').map(e=>e.raw),[bit]);checks++;
}
// Actual double KOs create replacement requests. With unequal lead Speeds the
// insertion tie is the first consumer; equal leads also exercise instaswitch.
// Legacy tapes lack the phase and fresh coins, so cannot claim a coupling.
for(const equalLeads of [false,true])for(const version of [1,2,3,4,5,6]){
  const first={...mon('Electrode','Soundproof'),moves:['explosion']};
  const foe=equalLeads?{...first}:mon('Magikarp','Swift Swim');
  const b=battle([first,mon('Groudon','Drought')],[foe,mon('Kyogre','Drizzle')]);
  const make=resuming=>{
    const t=tapeFor(version);t.draws[0][11]=1;t.draws[1][10]=1;
    if(version===4||version===6){t.resuming=resuming;t.entry_ties=[0,0];}
    return t;
  };
  controlled(make(false),()=>b.makeChoices('move 1','move 1'));
  assert(b.sides.every(s=>s.active[0].fainted));
  if(version===4||version===6){
    controlled(make(true),()=>b.makeChoices('switch 2','switch 2'));
    assert.equal(b.field.weather,'raindance');assert.equal(coupled('entry_tie')[0].raw,0);
    if(equalLeads)assert.equal(coupled('switch_tie')[0].raw,0);
  }else{
    assert.throws(()=>controlled(make(true),()=>b.makeChoices('switch 2','switch 2')),/ENTRY_PHASE_ABSENT/);
    assert(events.some(e=>e.kind==='UNRESOLVED'));
    assert(!events.some(e=>e.kind==='COUPLED'&&['entry_tie','switch_tie'].includes(e.role)));
  }
  checks++;
}
// A handler with the same name but a different callback never inherits an
// order-irrelevance proof. Nor does an unreviewed own-holder ability.
for(const forged of [false,true]){
  const b=battle([mon('Snorlax',forged?'Limber':'Disguise')],[mon('Snorlax',forged?'Limber':'Disguise')]);
  if(forged){const original=b.findEventHandlers;b.findEventHandlers=function(...args){return original.apply(this,args).map(h=>({...h,callback(){}}));};}
  assert.throws(()=>controlled(T(),()=>b.eachEvent('Update')),/SPIKE_UNRESOLVED:TIE_ORDER/);checks++;
}
for(const field of ['phazing','entry_ties','resuming']){
  const t=T();t.schema='pokezero.gpu_chance_tape.v2';
  for(const key of ['phazing','entry_ties','resuming'])if(key!==field)delete t[key];
  assert.equal(require(hooks).validTape(t),false);checks++;
}
// Every supported schema keeps its exact appended-field contract, including
// legacy widths. Appended coordinates may not silently upgrade an older tape.
for(const version of [1,2,3,4,5,6]){
  const t=tapeFor(version);
  assert.equal(require(hooks).validTape(t),true);checks++;
  for(const field of ['effect','phazing','entry_ties','resuming']){
    const bad=structuredClone(t);
    if(field in t)delete bad[field];else bad[field]=field==='resuming'?false:[0,0];
    assert.equal(require(hooks).validTape(bad),false);checks++;
  }
  if(version>=2){
    for(const width of [0,3,4,5,6]){
      if(width===(version>=5?5:4))continue;
      const bad=structuredClone(t);bad.effect=[Array(width).fill(0),Array(width).fill(0)];
      assert.equal(require(hooks).validTape(bad),false);checks++;
    }
    for(const value of [-1,2,0.5,true,'1',null]){
      const bad=structuredClone(t);bad.effect[0][version>=5?4:3]=value;
      assert.equal(require(hooks).validTape(bad),false);checks++;
    }
  }
}
// Retained construction genders and the initial insertion coin must coexist.
// All six party identities are verified; the ten mixed slots still advance the
// native PRNG once each, while the tied lead abilities use the supplied coin.
for(const bit of [0,1]){
  const sets=[['Groudon','Drought'],['Kyogre','Drizzle']].map(([species,ability])=>[
    {species,ability,moves:['splash'],level:100},
    ...Array.from({length:5},()=>({species:'Snorlax',ability:'Thick Fat',moves:['splash'],level:100}))]);
  const genders=[[0,1,2,1,2,1],[0,2,1,2,1,2]];
  initial={genders,allow_inert_gender:false,initial_tie:bit};events=[];
  let b;try{b=battle(...sets);}finally{initial=null;}
  assert.deepEqual(b.sides.map(s=>s.pokemon.map(p=>({M:1,F:2})[p.gender]||0)),genders);
  assert.equal(b.field.weather,bit?'sunnyday':'raindance');
  assert.equal(events.filter(e=>e.kind==='COUPLED_INITIAL_GENDER').length,10);
  assert(events.some(e=>e.kind==='COUPLED_INITIAL'&&e.raw===bit));
  assert(!events.some(e=>['INITIAL_RANDOM','INERT_GENDER','UNRESOLVED'].includes(e.kind)));checks++;
}
for(const side of [0,1])for(const ko of [false,true])for(let roll=0;roll<60;roll++){
  const teams=[[mon()],[mon('Pikachu','Static')]];if(side)teams.reverse();
  const b=battle(...teams),t=T();t.phazing[side]=roll;
  if(ko)b.sides[1-side].active[0].hp=1;
  controlled(t,()=>b.makeChoices(...(side?['move 1','move 2']:['move 2','move 1'])));
  assert.equal(b.sides[side].active[0].status,roll<20?'par':'');
  assert.deepEqual(coupled('static').map(e=>[e.side,e.raw]),[[side,roll]]);checks++;
}
{
  const special=mon();special.moves=['psychic'];const b=battle([special],[mon('Pikachu','Static')]);
  controlled(T(),()=>b.makeChoices('move 1','move 1'));assert.equal(coupled('static').length,0);checks++;
}
{
  const b=battle([mon()],[mon('Pikachu','Static'),mon('Blissey')]),source=b.p1.active[0],target=b.p2.active[0];
  b.activePokemon=source;
  assert.throws(()=>controlled(T(),()=>{
    b.activeMove=b.dex.getActiveMove('whirlwind');b.getRandomSwitchable(b.p2);
    b.activeMove=b.dex.getActiveMove('tackle');
    b.singleEvent('DamagingHit',target.getAbility(),target.abilityState,target,source,b.activeMove,1);
  }),/SPIKE_UNRESOLVED:REPEATED_ROLE/);checks++;
}
process.stdout.write(JSON.stringify({checks})+'\n');
