// Diagnostic-only semantic coupling. Never imported by the production bridge.
//
// Tape v1: draws [2][12], secondary [2], sleep_talk [2]. Tape v2 adds
// effect [2][4] with bounds (16,16,4,2): the engine's appended ChanceInputs.effect
// stream (fidelity-patch design 2.1). Roles that read it on a v1 tape stay
// unresolved (EFFECT_STREAM_ABSENT); a v1 tape never carries `effect`.
//   effect[s][0] second-hit critical, effect[s][1] second-hit damage roll (one
//   multihit move, per hit index; the engine consumes both for Bonemerang since
//   fidelity R, and a third hit stays unresolved); effect[s][2] Yawn's residual sleep duration
//   (s = the drowsy mon's side); effect[0][3] partial-trap residual pair tie;
//   effect[1][3] Perish residual pair tie. A residual pair tie puts the side
//   whose n equals the tape value first, as move_tie does with draws[0][0].
// draws[s][7] is shared by sleep, Encore, partial-trap (3+d) and confusion (2+d)
// durations; a second duration consumer on one side in one nonce stays REPEATED.
// selfDrops' random(100) (self.boosts with no chance) is an inert, audited role, as is a
// residual tie among one mon's callback-free countdowns (stall + protect).
// Fidelity M2: a Yawn pair (both actives drowsy at equal Speed) is an inert residual tie:
// each countdown and its sleep attempt touch only their holder (Sleep Clause reads the
// holder's own side, the duration is that side's effect[s][2]). An eachEvent (BeforeTurn,
// Update) Pokemon-order tie between equal-Speed actives is inert when neither Pokemon has a
// handler for that event (findEventHandlers is empty, so both runEvent calls do nothing);
// Tape v4 also permits the reviewed own-holder Update callbacks below. Unknown
// callbacks still stop unresolved; an effect name alone is never a proof.
// Fidelity WH: White Herb handlers of two holders at equal Speed (onAnyAfterMove, onResidual order 29; SwitchIn ties
// are broken by effectOrder), with a Choice Band user's own onAfterMove (addVolatile choicelock) beside them, are an
// inert tie: each Item handler touches only its own holder and draws nothing, so the order cannot change the battle.
// Tape v4 supplies entry_ties/resuming; v5 supplies the fifth effect column.
// Tape v6 combines both without changing either historical schema's shape; its optional multihit bank: end of install().
// Ordinary switch/entry ties use draws[0][11]/draws[1][10]; resumed requests
// use fresh entry_ties while the saved turn's other coordinates are replayed.
const TAPE_V1='pokezero.gpu_chance_tape.v1',TAPE_V2='pokezero.gpu_chance_tape.v2',TAPE_V3='pokezero.gpu_chance_tape.v3';
const TAPE_V4='pokezero.gpu_chance_tape.v4',TAPE_V5='pokezero.gpu_chance_tape.v5',TAPE_V6='pokezero.gpu_chance_tape.v6';
const DRAW_BOUNDS=[2,100,100,100,16,16,100,4,8,2,2,2],EFFECT_BOUNDS=[16,16,4,2];
// Gen 3 batch W03b (X10): optional random_power [2] in [0,30300) on any tape schema, the engine's appended
// ChanceInputs.random_power. Psywave's damageCallback random(50,151) on side s returns 50 + random_power[s] % 101,
// exactly the r the engine reads (formula_moves.psywave_percent). Inverse: a simulator r is the engine class
// {r-50+101k : k=0..299}, least member r-50. A tape without the field leaves Psywave unresolved (RANDOM_POWER_STREAM_ABSENT).
const RANDOM_POWER_BOUND=30300,PSYWAVE_MIN=50,PSYWAVE_SPAN=101;
// Gen 3 batch W15 (M11c): the same column feeds three more readers, one read per side per nonce (key random_power:s):
// Magnitude's onModifyMove random(100) returns random_power[s] % 100 (engine random_power.magnitude_band), Present's
// onModifyMove random(10) returns random_power[s] % 10 (random_power.present_band), and Tri Attack's secondary onHit
// sample(['brn','par','frz']) returns that list's [random_power[s] % 3] (random_power.tri_attack_status). Inverses: a
// simulator i (Magnitude) is the engine class {i+100k : k=0..302}, least member i; a Present rand is {rand+10k :
// k=0..3029}, least member rand; a Tri Attack index j (0 brn, 1 par, 2 frz) is {j+3k : k=0..10099}, least member j.
const MAGNITUDE_SPAN=100,PRESENT_SPAN=10,TRI_ATTACK_STATUSES=['brn','par','frz'];
// Gen 3 batch W06 (M03.R8 P4): optional lock_fatigue [2] in [0,4) on any tape schema, the engine's appended
// ChanceInputs.lock_fatigue (the saved copy on a resumed turn). lockedmove's onEnd confusion (data/conditions.ts:278-281;
// gen4 removes onAfterMove, so in Gen 3 it ends only at its residual expiry) starts confusion with sourceEffect lockedmove,
// whose onStart random(2,6) (data/conditions.ts:173-174) returns 2 + lock_fatigue[holder side]: exactly the engine's
// 2 + v (locked_moves.fatigue_confusion). Inverse: a simulator t is v = t - 2. A tape without the field leaves the draw
// unresolved (LOCK_FATIGUE_STREAM_ABSENT); it is never coupled to draws[s][7].
const LOCK_FATIGUE_BOUND=4,LOCK_FATIGUE_MIN=2;
// Gen 3 batch W19 (wave 6; WIRE-RULINGS "W19: I2"): optional item_pick [2] in [0,60) on any tape schema, the engine's
// appended ChanceInputs.item_pick (the saved copy on a resumed turn). A flavour berry's onEat addVolatile('confusion')
// runs confusion's onStart random(2,6) under the berry's Eat (this.event.effect is the berry, this.event.target the
// holder); it returns 2 + item_pick[holder side] % 4, the engine's berries.consume_i2_berry duration (role
// item_pick_confusion). An already-confused or Own Tempo holder never reaches that roll. Each side's column is read at
// most once per nonce (key item_pick:side), so both holders may start confusion in one residual. A tape without the field
// leaves the duration unresolved (ITEM_PICK_STREAM_ABSENT). Inverse: a simulator duration t is the engine class
// {t-2+4k : k=0..14}, least member t-2.
const ITEM_PICK_BOUND=60,ITEM_PICK_CONFUSION_SPAN=4;
const FLAVOUR_BERRIES=['figyberry','wikiberry','magoberry','aguavberry','iapapaberry'];
// Gen 3 batch W26 (M13): optional conversion_type [2] in [0, lcm(1..17)) (ChanceInputs.conversion_type).
const CONVERSION_TYPE_BOUND=12252240;
// Gen 3 batch W27 (M15.R6 / G9): optional bounce_accuracy [2] in [0,100) on any tape schema, the engine's appended
// ChanceInputs.bounce_accuracy, indexed by the Magic Coat holder (see the randomChance tryMoveHit branch).
const BOUNCE_ACCURACY_BOUND=100;
// Gen 3 batch W25 (M12.R7): optional caller_pick [2] and metronome [2] on any tape schema, the engine's appended
// ChanceInputs streams. Assist's onHit sample(moves) (data/mods/gen4/moves.ts:64-68) returns moves[caller_pick[s] % length]
// (length <= 20, which divides the bound); Metronome's sample over its num-sorted candidates (:871-875) returns
// moves[metronome[s]] and refuses any list but the 336 the engine's rank assumes. Sleep Talk keeps sleep_talk.
const CALLER_PICK_BOUND=232792560,METRONOME_COUNT=336,ASSIST_MAX=20;
const hasPhazing=c=>[TAPE_V3,TAPE_V4,TAPE_V5,TAPE_V6].includes(c.schema);
const hasEntryTies=c=>c.schema===TAPE_V4||c.schema===TAPE_V6;
const hasInfatuation=c=>c.schema===TAPE_V5||c.schema===TAPE_V6;
function validTape(c){
  const v2=[TAPE_V2,TAPE_V3,TAPE_V4,TAPE_V5,TAPE_V6].includes(c.schema),row=(x,bounds)=>Array.isArray(x)&&x.length===bounds.length
    &&x.every((v,i)=>Number.isInteger(v)&&v>=0&&v<bounds[i]);
  return (c.schema===TAPE_V1||v2)&&typeof c.nonce==='string'&&!!c.nonce
    &&Array.isArray(c.draws)&&c.draws.length===2&&c.draws.every(x=>row(x,DRAW_BOUNDS))
    &&['secondary','sleep_talk'].every(k=>Array.isArray(c[k])&&c[k].length===2
      &&c[k].every(v=>Number.isInteger(v)&&v>=0&&v<(k==='secondary'?100:60)))
    &&(v2?Array.isArray(c.effect)&&c.effect.length===2
      &&c.effect.every(x=>row(x,hasInfatuation(c)?[...EFFECT_BOUNDS,2]:EFFECT_BOUNDS)):c.effect===undefined)
    &&(hasPhazing(c)?row(c.phazing,[60,60]):c.phazing===undefined)
    &&(hasEntryTies(c)?(row(c.entry_ties,[2,2])&&typeof c.resuming==='boolean'):
      c.entry_ties===undefined&&c.resuming===undefined)
    &&(c.shed_skin===undefined||row(c.shed_skin,[100,100]))
    &&(c.random_power===undefined||row(c.random_power,[RANDOM_POWER_BOUND,RANDOM_POWER_BOUND]))&&(c.residual_ties===undefined||row(c.residual_ties,[2,2,2,2,2,2,2,2]))&&(c.multihit===undefined||validMultihit(c.multihit))
    &&(c.lock_fatigue===undefined||row(c.lock_fatigue,[LOCK_FATIGUE_BOUND,LOCK_FATIGUE_BOUND]))
    &&(c.item_pick===undefined||row(c.item_pick,[ITEM_PICK_BOUND,ITEM_PICK_BOUND]))
    &&(c.quick_claw===undefined||(Number.isInteger(c.quick_claw)&&c.quick_claw>=NO_QUICK_CLAW_ROLL&&c.quick_claw<QUICK_CLAW_BOUND))
    &&(c.held_extra===undefined||(Array.isArray(c.held_extra)&&c.held_extra.length===2&&c.held_extra.every(r=>row(r,HELD_EXTRA_BOUNDS))))
    &&(c.protect_stall_order===undefined||c.protect_stall_order===0||c.protect_stall_order===1)
    &&(c.crit_third===undefined||Array.isArray(c.crit_third)&&c.crit_third.length===2
      &&c.crit_third.every(x=>row(x,CRIT_THIRD_ROW)))
    &&(c.conversion_type===undefined||row(c.conversion_type,[CONVERSION_TYPE_BOUND,CONVERSION_TYPE_BOUND]))
    &&(c.bounce_accuracy===undefined||row(c.bounce_accuracy,[BOUNCE_ACCURACY_BOUND,BOUNCE_ACCURACY_BOUND]))
    &&(c.caller_pick===undefined||row(c.caller_pick,[CALLER_PICK_BOUND,CALLER_PICK_BOUND]))
    &&(c.metronome===undefined||row(c.metronome,[METRONOME_COUNT,METRONOME_COUNT]));
}
// Gen 3 batch W18 (F-CRIT): optional crit_third [2][6] in {0,1,2} on any tape schema, the engine's appended
// ChanceInputs.crit_third. The Gen 3 getDamage critical roll at ratio 4 is randomChance(1, 3) (critMult [0,16,8,4,3,2]):
// it is true exactly when crit_third[s][hit-1] is 0 (hit h -> column h-1; hits 2-5 of a W05 multi-hit move included).
// There is no 5/16 stand-in. A tape without the field leaves a ratio-4 roll unresolved (CRIT_THIRD_STREAM_ABSENT); a hit
// beyond 5 is refused (MULTIHIT_HIT_RANGE) except for Beat Up's sixth hit.
const CRIT_THIRD_ROW=[3,3,3,3,3,3];
function install(Battle,PRNG,load,audit,initializing=()=>null,pokemonPath='',options={}) {
  const strictNoRng=options.strictNoRng===true;
  if(strictNoRng&&(!Battle.prototype.setPlayer||!Battle.prototype.getTeam||!PRNG.prototype.setSeed))
    throw Error('strict sealed replay requires original constructor/PRNG APIs');
  let nonce,used=new Set(),inert=0,insertionEntryNonce=null,runSwitchEntryNonce=null,runSwitchCount=0,mhFrames=[null,null];
  let construction=null,coupledGender=null;
  const control=()=>{
    const c=load();if(!c)return null;
    if(!validTape(c))throw Error('invalid chance tape');
    if(c.nonce!==nonce){nonce=c.nonce;used=new Set();insertionEntryNonce=null;runSwitchEntryNonce=null;runSwitchCount=0;mhFrames=[null,null];}return c;
  };
  function unknown(kind,detail){audit({kind:'UNRESOLVED',role:kind,detail});throw Error('SPIKE_UNRESOLVED:'+kind);}
  if(strictNoRng){
    PRNG.generateSeed=function(){return unknown('UNSEALED_SEED',null);};
    const setSeed=PRNG.prototype.setSeed;
    PRNG.prototype.setSeed=function(seed){
      if(seed===null||seed===undefined)return unknown('UNSEALED_SEED',null);
      const result=setSeed.call(this,seed);
      if(!this.rng||typeof this.rng.next!=='function')return unknown('RAW_RNG_BACKEND',null);
      this.rng.next=function(...args){return unknown('UNMAPPED_RNG_NEXT',args);};
      return result;
    };
  }
  function take(c,role,side,value,key=role+':'+side,threshold,extra){
    if(used.has(key))return unknown('REPEATED_ROLE',key);
    // threshold: the simulator's own threshold for this draw (accuracy after modifiers, the secondary chance after
    // Serene Grace), audited so the move proof can bind a boundary case to the value the simulator used.
    used.add(key);audit(threshold===undefined?{kind:'COUPLED',nonce:c.nonce,role,side,raw:value,...extra}
      :{kind:'COUPLED',nonce:c.nonce,role,side,raw:value,threshold,...extra});return value;
  }
  function effectDraw(c,role,side,column,extra){
    if(!Array.isArray(c.effect)||c.effect[side]?.[column]===undefined)return unknown('EFFECT_STREAM_ABSENT',{role,side});
    return take(c,role,side,c.effect[side][column],undefined,undefined,extra);
  }
  // Tier D: effect[s][2] has two consumers (Yawn's residual sleep, an Effect Spore sleep): one read per seat per nonce.
  function sleepColumn(c,role,side,extra){
    const key='effect_draw2:'+side;if(used.has(key))return unknown('REPEATED_ROLE',key);
    used.add(key);return effectDraw(c,role,side,2,extra);
  }
  // Tier D: the attacker's phazing[s] (tape v3), one use per seat per nonce (drag and contact moves are disjoint).
  let spore=null;
  function auxiliary(c,role,side,extra){
    if(!hasPhazing(c))return unknown('PHAZING_STREAM_ABSENT',{role,side});
    const key='phazing_draw:'+side;if(used.has(key))return unknown('REPEATED_ROLE',key);
    used.add(key);return take(c,role,side,c.phazing[side],undefined,undefined,extra);
  }
  // Hit index inside one multihit move (gen3 trySpreadMoveHit sets move.hit=i+1).
  const multihitIndex=b=>b.activeMove?.multihit?b.activeMove.hit:undefined;
  // Yawn's residual sleep: slp onStart with no active move, from yawn's onEnd
  // (removeVolatile -> trySetStatus) while the drowsy mon still holds the volatile.
  const yawnSleeper=b=>{
    const t=b.effectState?.target;
    return b.effect?.id==='slp'&&!b.activeMove&&t?.volatiles?.yawn&&(t.side?.n===0||t.side?.n===1)
      &&new Error().stack.includes('trySetStatus')?t:null;
  };
  // Sleep and Encore share the SAME engine coordinate draws[actor][7].
  // An unexpected second duration consumer must remain unresolved, not become
  // two independent roles which silently reuse one finite tape coordinate.
  function duration(c,role,side){
    const key='duration_draw7:'+side;
    if(used.has(key))return unknown('REPEATED_ROLE',key);
    used.add(key);return take(c,role,side,c.draws[side][7]);
  }
  const seat=b=>b.activePokemon?.side?.n;
  const encoreFrames=new WeakMap();let boundRandom;
  const insertionFrames=new WeakMap();let gen3Dex;
  let fieldEventId=null,runEventId=null;
  const singles=b=>b.gen===3&&b.sides?.length===2&&b.sides.every(s=>s?.active?.length===1);
  const active=(b,p)=>p?.side&&b.sides[p.side.n]===p.side&&p.side.active[0]===p;
  const localPreparations=new Set(['focuspunch','counter','mirrorcoat']);
  const silentVolatileExpiry=(b,h)=>{
    const p=h.effectHolder,id=h.effect?.id;
    // twoturnmove's onEnd only removes its own move's volatile from the same holder (data/conditions.ts twoturnmove),
    // so its expiry is as local as one with no onEnd.
    return active(b,p)&&!p.fainted&&!h.callback&&h.end===p.removeVolatile
      &&h.effect===gen3Dex?.conditions.get(id)&&(!h.effect.onEnd||id==='twoturnmove')
      &&h.state===p.volatiles[id]&&Number.isInteger(h.state?.duration)&&h.state.duration>0
      &&!h.state.linkedPokemon;
  };
  // Gen 3 batch W10 (WIRE-RULINGS X12): Disable's countdown has no residual order in Gen 3, so it ties with the other
  // unnumbered expiries. Its onEnd only prints its own holder's -end line; no battle state depends on the order.
  const localDisableExpiry=(b,h)=>{
    const p=h.effectHolder;
    return h.effect?.id==='disable'&&active(b,p)&&!p.fainted&&!h.callback&&h.end===p.removeVolatile
      &&h.effect===gen3Dex?.conditions.get('disable')&&h.state===p.volatiles.disable
      &&Number.isInteger(h.state?.duration)&&h.state.duration>0&&!h.state.linkedPokemon;
  };
  const localWish=(b,h)=>{
    const p=h.effectHolder;
    return active(b,p)&&!p.fainted&&h.order===7&&h.effect===gen3Dex?.conditions.get('wish')
      &&!h.callback&&h.end===p.side.removeSlotCondition
      &&h.endCallArgs?.[0]===p.side&&h.endCallArgs[1]===p&&h.endCallArgs[2]==='wish'
      &&h.state?.isSlotCondition===true&&h.state===p.side.slotConditions[p.position].wish
      &&(h.state.duration===1||h.state.duration===2)
      &&!b.findEventHandlers(p,'TryHeal',p).length&&!b.findEventHandlers(p,'Heal',p).length;
  };
  const ownUpdates={Ability:new Set(['magmaarmor','limber','insomnia','vitalspirit','immunity','owntempo','oblivious','waterveil']),
    Item:new Set(['lumberry','cheriberry','chestoberry','pechaberry','rawstberry','aspearberry','persimberry','leppaberry']),
    // Attract's Update only removes its holder's volatile if the source left;
    // none of these Update handlers changes active membership.
    Condition:new Set(['attract'])};
  const originalCallback=(h,event)=>{
    const table={Ability:gen3Dex?.abilities,Item:gen3Dex?.items}[h.effect?.effectType]||gen3Dex?.conditions;
    return table&&typeof h.callback==='function'&&h.callback===table.get(h.effect.id)['on'+event];
  };
  const ownUpdate=(h,p)=>h.effectHolder===p&&ownUpdates[h.effect?.effectType]?.has(h.effect.id)&&originalCallback(h,'Update');
  function insertion(b,c,m,n){
    const frame=insertionFrames.get(b),other=b.queue?.list[m],p=frame?.pokemon;
    if(!frame||frame.choice!=='runSwitch'||n!==m+2||other?.choice!=='runSwitch'
      ||!singles(b)||!active(b,p)||!active(b,other.pokemon)||p.side===other.pokemon.side)
      return unknown('ENTRY_INSERTION_CONTEXT',{m,n});
    let first;
    if(c){
      // Legacy tapes cannot distinguish ordinary entry from a resumed request,
      // whose engine coins come from the fresh entry stream instead.
      if(!hasEntryTies(c))return unknown('ENTRY_PHASE_ABSENT',{role:'entry_tie'});
      first=take(c,'entry_tie',0,c.resuming?c.entry_ties[1]:c.draws[1][10]);
      insertionEntryNonce=c.nonce;
    }
    else{
      first=initializing()?.initial_tie;
      if(first!==0&&first!==1)return unknown('INITIAL_TIE_ABSENT',null);
      audit({kind:'COUPLED_INITIAL',role:'initial_tie',raw:first});
    }
    // insertChoice samples an absolute queue index; insert before the existing
    // action exactly when the incoming side is the engine's first side.
    return m+(p.side.n===first?0:1);
  }
  let encoreCallbackPath='',trapCallbackPath='',genderLine=0;
  if(pokemonPath){
    const fs=require('fs'),path=require('path'),crypto=require('crypto');
    const resolved=require.resolve(pokemonPath),{Pokemon}=require(resolved);
    const genderMatches=fs.readFileSync(resolved,'utf8').split('\n')
      .map((l,i)=>l.includes('this.gender = genders[set.gender] || this.species.gender || this.battle.sample(["M", "F"]);')?i+1:0)
      .filter(Boolean);
    genderLine=genderMatches.length===1?genderMatches[0]:0;
    // Gen 3 inherits gen4's partiallytrapped.durationCallback: random(3,7).
    trapCallbackPath=path.resolve(path.dirname(resolved),'../data/mods/gen4/conditions.js');
    const {Dex}=require(path.join(path.dirname(resolved),'dex.js'));
    const dex=Dex.mod('gen3'),condition=dex.conditions.get('encore');gen3Dex=dex;
    const {BattleQueue}=require(path.join(path.dirname(resolved),'battle-queue.js'));
    const insert=BattleQueue.prototype.insertChoice;
    BattleQueue.prototype.insertChoice=function(choice,...rest){
      const outer=insertionFrames.get(this.battle);insertionFrames.set(this.battle,choice);
      try{return insert.call(this,choice,...rest);}finally{
        if(outer)insertionFrames.set(this.battle,outer);else insertionFrames.delete(this.battle);
      }
    };
    const original=condition.durationCallback,start=condition.onStart,add=Pokemon.prototype.addVolatile;
    const hash=f=>typeof f==='function'?crypto.createHash('sha256').update(f.toString()).digest('hex'):'';
    const encoreStartHashes=new Set([
      '65cca25468443dea05dd74c855318f3668d29f5a791838ef10d845536937eeca', // April (f76228a1)
      'd8eaf449a1013a4f047d9c3217e84134f009a6bb33ee590aadd8a7d65d522cc2', // December (24c80eef)
    ]);
    const sourceOK=hash(original)==='5fa95c56ee1187568ff774129ba7816873d4d6a4806130268725463caea45786'
      &&encoreStartHashes.has(hash(start))
      &&hash(add)==='cddf90eeb6711d33592f46b063e3f804f395d5dfe9ec8ccd833540d4280add51';
    encoreCallbackPath=path.resolve(path.dirname(resolved),'../data/mods/gen3/moves.js');
    // Original condition tables are frozen. Scope the original addVolatile
    // caller instead; never replace a condition/callback or fabricate a draw.
    Pokemon.prototype.addVolatile=function scopedEncoreAdd(status,source,effect,linkedStatus){
      const c=control();
      if(!c||(status!=='encore'&&status!==condition))return add.apply(this,arguments);
      if(!sourceOK||condition.durationCallback!==original||condition.onStart!==start
        ||Pokemon.prototype.addVolatile!==scopedEncoreAdd)return unknown('ENCORE_DURATION_SOURCE',null);
      const battle=this.battle,actor=battle?seat(battle):undefined,target=this,sides=battle?.sides;
      const same=(actor===0||actor===1)&&battle.gen===3&&battle.dex===dex
        &&source instanceof Pokemon&&target instanceof Pokemon&&source.battle===battle
        &&battle.activePokemon===source&&battle.activeTarget===target&&effect===battle.activeMove
        &&effect?.id==='encore'&&!effect.sourceEffect&&battle.random===boundRandom
        &&source.hp>0&&target.hp>0&&source.side?.n===actor&&target.side?.n===1-actor
        &&sides?.length===2&&sides[actor]===source.side&&sides[1-actor]===target.side
        &&source.side.active?.length===1&&source.side.active[0]===source
        &&target.side.active?.length===1&&target.side.active[0]===target
        &&target.addVolatile===scopedEncoreAdd;
      if(!same||encoreFrames.has(battle))return unknown('ENCORE_DURATION_CONTEXT',{actor});
      encoreFrames.set(battle,{nonce:c.nonce,actor,target,source,effect,pokemonPath:resolved});
      try{return add.apply(this,arguments);}finally{encoreFrames.delete(battle);}
    };
  }
  const caller=()=>new Error().stack.split('\n')[3]||'';
  const oldChance=Battle.prototype.randomChance,oldRandom=Battle.prototype.random,oldSample=Battle.prototype.sample;
  // Gen3 randomSet retains fixed species gender, leaving mixed sets undefined.
  // getTeam precedes Side's ordered Pokemon construction within setPlayer.
  // Only the actual constructor fallback may consume these initial coordinates.
  const setPlayer=Battle.prototype.setPlayer,getTeam=Battle.prototype.getTeam;
  if(setPlayer&&getTeam){
    Battle.prototype.setPlayer=function(slot,options){
      const genders=initializing()?.genders;
      if(!genders)return setPlayer.call(this,slot,options);
      if(!Array.isArray(genders)||genders.length!==2||genders.some(row=>!Array.isArray(row)||row.length!==6
          ||row.some(g=>![0,1,2].includes(g))))throw Error('invalid construction genders');
      const previous=construction;
      construction={battle:this,side:({p1:0,p2:1})[slot],genders,rows:null,index:0};
      if(construction.side===undefined)throw Error('invalid construction side');
      try{
        const result=setPlayer.call(this,slot,options);
        if(!construction.rows||construction.index!==construction.rows.length)
          return unknown('GENDER_CONSTRUCTION_COUNT',construction.index);
        return result;
      }finally{construction=previous;}
    };
    Battle.prototype.getTeam=function(options){
      if(strictNoRng&&(!options||!options.team
        ||!(typeof options.team==='string'&&options.team.split(']').length===6
            &&options.team.split(']').every(set=>set.includes('|'))
          ||Array.isArray(options.team)&&options.team.length===6)))
        return unknown('EXPLICIT_TEAM_REQUIRED',null);
      const team=getTeam.call(this,options);
      if(construction?.battle===this){
        if(team.length!==6||construction.rows!==null)throw Error('invalid construction team');
        construction.rows=[];
        team.forEach((set,slot)=>{
          const fixed=({M:1,F:2,N:0})[set.gender] ?? ({M:1,F:2,N:0})[this.dex.species.get(set.species).gender];
          const value=construction.genders[construction.side][slot];
          if(fixed!==undefined){if(value!==fixed)throw Error('fixed construction gender differs');}
          else{
            if(value!==1&&value!==2)throw Error('mixed construction gender must be M/F');
            construction.rows.push({side:construction.side,slot,value});
          }
        });
      }
      return team;
    };
  }
  // Gen 3 batch W21 (WIRE-RULINGS I4.R3, P8): battle.quickClawRoll = randomChance(1, 5) runs at the END of endTurn, just before
  // the move request (sim/battle.ts:1831-1832), so it belongs to the NEXT tape, which is not loaded yet. When a party holds
  // Quick Claw and the tape carries the optional `quick_claw` value (an initial roll: initializing().quick_claw_deferred),
  // the hook answers false there, records the deferral, and sets the roll from the tape that answers the request, at
  // commitChoices, before updateSpeed and the queue sort first read it. The value is the engine's effective draw of the step
  // (0 active, 1-4 not, -1 no roll yet). A replacement or resumed request keeps the turn's roll: a tape that would change
  // it is refused. A deferred roll that meets a tape without the value is refused, never defaulted.
  // The deferral is per battle: one probe process interleaves the steps of many battles.
  const quickClawDeferred=new WeakSet();
  const quickClawParty=b=>b.sides.some(x=>x.pokemon.some(p=>p?.item==='quickclaw'));
  const oldCommit=Battle.prototype.commitChoices;
  if(oldCommit)Battle.prototype.commitChoices=function(...rest){
    const c=control();
    if(c&&(quickClawDeferred.has(this)||(c.quick_claw!==undefined&&quickClawParty(this)))){
      if(c.quick_claw===undefined)return unknown('QUICK_CLAW_STREAM_ABSENT',null);
      const on=c.quick_claw===0;
      if(this.requestState==='move')this.quickClawRoll=on;
      else if(Boolean(this.quickClawRoll)!==on)return unknown('QUICK_CLAW_ROLL_CHANGED',{request:this.requestState,raw:c.quick_claw});
      quickClawDeferred.delete(this);
      take(c,'quick_claw',null,c.quick_claw,'quick_claw',1);
    }
    return oldCommit.apply(this,rest);
  };
  // Gen 3 batch W21 (I4.R1/R2): Focus Band's randomChance(1, 10) is the first operand of its onDamage (data/items.ts:2273), so it
  // runs for every Damage event that reaches it. Only a Move effect can activate, so any other event's roll is inert. A hit
  // reads held_extra[attacker][5 + hit] (hits 1-5, plus Beat Up hit 6 = col 11); a delayed impact (W08) reads
  // held_extra[holder][12]; the holder's own confusion self-hit reads held_extra[holder][13]; a kick crash (W17) reads
  // held_extra[holder][14]; Bide's self-target release (W06) reads held_extra[holder][6].
  function focusBand(b,c){
    const holder=b.effectState?.target,side=holder?.side?.n,cause=b.event?.effect;
    if((side!==0&&side!==1)||!singles(b)||!active(b,holder)||b.event?.id!=='Damage')return unknown('FOCUS_BAND_CONTEXT',{side});
    if(cause?.effectType!=='Move'){audit({kind:'INERT_FOCUS_BAND_ROLL',nonce:c.nonce,side,cause:cause?.id});return false;}
    if(!Array.isArray(c.held_extra))return unknown('HELD_EXTRA_STREAM_ABSENT',{role:'focus_band',side});
    const read=(role,row,column,extra)=>take(c,role,row,c.held_extra[row][column],'held_extra:'+row+':'+column,1,extra)<1;
    if(cause.id==='confused')return read('focus_band_confusion',side,FOCUS_BAND_CONFUSION_COLUMN,{holder:side});
    if(cause.id==='futuresight'||cause.id==='doomdesire')return read('focus_band_delayed',side,FOCUS_BAND_DELAYED_COLUMN,{holder:side});
    const s=seat(b),hit=multihitIndex(b)??1;
    if((cause.id==='jumpkick'||cause.id==='highjumpkick')&&s===side&&b.event.source===holder)
      return read('focus_band_crash',side,FOCUS_BAND_CRASH_COLUMN,{holder:side});
    if(cause.id==='bide'&&s===side&&b.event.source===holder)
      return read('focus_band',side,FOCUS_BAND_BASE+1,{holder:side});
    if(s!==1-side||b.activeMove?.id!==cause.id||b.event.source!==b.activePokemon)
      return unknown('FOCUS_BAND_CAUSE',{side,cause:cause.id,move:b.activeMove?.id});
    const maxHit=b.activeMove?.id==='beatup'?MULTIHIT_BEAT_UP_HITS:MULTIHIT_MAX_HITS;
    if(!Number.isInteger(hit)||hit<1||hit>maxHit)return unknown('FOCUS_BAND_HIT',{side,hit});
    return read(hit>1?'focus_band_hit'+hit:'focus_band',s,FOCUS_BAND_BASE+hit,hitTag(b,c,s,hit,{holder:side},null)??{holder:side});
  }
  // Gen 3 batch W21 (I4.R2, X18): King's Rock pushes {chance: 10, volatileStatus: 'flinch'} LAST onto the active move's own
  // secondaries at ModifyMove (data/mods/gen3/items.ts:138-152), so on each hit it is the roll after the move's own ones
  // (sim/battle-actions.ts:1396-1411), a Substitute hit included. It reads held_extra[s][hit - 1].
  let secondaryFrame=null;
  function kingsRockSecondary(b,c,s){
    const move=b.activeMove,list=move?.secondaries||[],own=(b.dex?.moves?.get(move?.id)?.secondaries||[]).length;
    const last=list[list.length-1];
    if(list.length!==own+1||last?.volatileStatus!=='flinch'||![10,20].includes(last.chance))return undefined;
    const hit=multihitIndex(b)??1;let f=secondaryFrame;
    if(!f||f.nonce!==c.nonce||f.move!==move||f.hit!==hit)f=secondaryFrame={nonce:c.nonce,move,hit,index:0};
    if(f.index++<own)return undefined;
    if(!Array.isArray(c.held_extra))return unknown('HELD_EXTRA_STREAM_ABSENT',{role:'kings_rock',side:s});
    const maxHit=move?.id==='beatup'?MULTIHIT_BEAT_UP_HITS:MULTIHIT_MAX_HITS;
    if(!Number.isInteger(hit)||hit<1||hit>maxHit)return unknown('KINGS_ROCK_HIT',{side:s,hit});
    return take(c,hit>1?'kings_rock_hit'+hit:'kings_rock',s,c.held_extra[s][hit-1],'held_extra:'+s+':'+(hit-1),last.chance,
      hitTag(b,c,s,hit,{},null));
  }
  Battle.prototype.randomChance=function(n,d){
    const c=control();
    if(!c){
      if(initializing()?.quick_claw_deferred===true&&oldCommit&&caller().includes('Battle.endTurn')&&n===1&&d===5
        &&quickClawParty(this)){
        quickClawDeferred.add(this);audit({kind:'DEFERRED_QUICK_CLAW_ROLL',phase:'initial'});return false;
      }
      if(initializing()&&caller().includes('Battle.endTurn')&&n===1&&d===5
        &&!this.sides.some(x=>x.pokemon.some(p=>p?.item==='quickclaw'))){
        audit({kind:'INERT_QUICK_CLAW_ROLL',phase:'initial'});return false;
      }
      return oldChance.call(this,n,d);
    }
    const from=caller(),s=seat(this),effect=this.effect?.id;
    if(from.includes('Battle.endTurn')&&n===1&&d===5){
      if(quickClawParty(this)){
        if(c.quick_claw===undefined||!oldCommit)return unknown('QUICK_CLAW',from);
        quickClawDeferred.add(this);audit({kind:'DEFERRED_QUICK_CLAW_ROLL',nonce:c.nonce});return false;
      }
      audit({kind:'INERT_QUICK_CLAW_ROLL',nonce:c.nonce});return false;
    }
    if(effect==='focusband'&&this.effect.effectType==='Item'&&n===1&&d===10)return focusBand(this,c);
    if(effect==='shedskin'&&n===33&&d===100&&from.includes('onResidual')){
      const holder=this.effectState?.target,side=holder?.side?.n;
      if((side!==0&&side!==1)||!holder.hp||!holder.status||holder.getAbility().id!=='shedskin'
        ||holder!==this.sides[side].active[0])return unknown('SHED_SKIN_HOLDER',from);
      if(!Array.isArray(c.shed_skin))return unknown('SHED_SKIN_STREAM_ABSENT',{side});
      return take(c,'shed_skin',side,c.shed_skin[side])<33;
    }
    if(s!==0&&s!==1)return unknown('MISSING_ACTOR',from);
    if(effect==='static'&&n===1&&d===3&&singles(this)&&from.includes('Battle.onDamagingHit')
      &&this.activeMove?.flags?.contact&&this.effectState?.target===this.sides[1-s].active[0])
      return contactRoll(this,c,(c.schema===TAPE_V3||c.schema===TAPE_V5)?'contact_static':'static',s)<20;
    // Gen 3 batch W27 (M15.R6 / G9): Magic Coat's onTryHit (data/moves.ts magiccoat) runs a fresh useMove of the reflected
    // copy with hasBounced set, its user the holder; Gen 3 useMove sets activePokemon to the holder, so s is the
    // reflecting seat. The copy's numeric accuracy roll reads the tape's optional bounce_accuracy[s] (the engine's
    // ChanceInputs.bounce_accuracy, indexed by the holder; the saved copy on a resumed turn), never the holder's own
    // draws[s][6]. One read per holder per nonce (key bounce_accuracy:s); a tape without the field leaves the bounced roll
    // unresolved (BOUNCE_ACCURACY_STREAM_ABSENT). Before W05's accuracyRoll: no reflectable move has a multihit count.
    // Snatch never draws here: every snatchable move is accuracy-true (transition.W27_INTERCEPT_DOMAIN).
    if(from.includes('tryMoveHit')&&d===100&&this.activeMove?.hasBounced){
      if(!Array.isArray(c.bounce_accuracy))return unknown('BOUNCE_ACCURACY_STREAM_ABSENT',{side:s});
      return take(c,'bounce_accuracy',s,c.bounce_accuracy[s],undefined,n)<n;
    }
    if(from.includes('tryMoveHit')&&d===100)return accuracyRoll(this,c,s,n);
    if(from.includes('getDamage')&&Number.isInteger(16*n/d)){
      const hit=multihitIndex(this);
      if(hit===2)return effectDraw(c,'critical_hit2',s,0,hitTag(this,c,s,2,{threshold:16*n/d},behindSubstitute))<16*n/d;
      if(hit>2)return multihitTake(this,c,'critical_hit'+hit,s,2*hit-5,hit,16*n/d,{},behindSubstitute)<16*n/d;
      return take(c,'critical',s,c.draws[s][4],undefined,16*n/d,hitTag(this,c,s,1,{},behindSubstitute))<16*n/d;
    }
    if(from.includes('getDamage')&&n===1&&d===3){
      const hit=multihitIndex(this)??1;
      const maxHit=this.activeMove?.id==='beatup'?MULTIHIT_BEAT_UP_HITS:MULTIHIT_MAX_HITS;
      if(!Number.isInteger(hit)||hit<1||hit>maxHit)return unknown('MULTIHIT_HIT_RANGE',{role:'critical_third',side:s,hit});
      if(!Array.isArray(c.crit_third))return unknown('CRIT_THIRD_STREAM_ABSENT',{side:s,hit});
      return take(c,'critical_third',s,c.crit_third[s][hit-1],'crit_third:'+s+':'+(hit-1),1,
        hitTag(this,c,s,hit,{},behindSubstitute))<1;
    }
    if(effect==='par'&&n===1&&d===4)return take(c,'paralysis',s,c.draws[s][2])<25;
    if(effect==='frz'&&n===1&&d===5)return take(c,'thaw',s,c.draws[s][1])<20;
    if(effect==='confusion'&&n===1&&d===2)return take(c,'confusion',s,c.draws[s][3])<50;
    if(effect==='attract'&&n===1&&d===2&&from.includes('onBeforeMove'))
      return effectDraw(c,'infatuation',s,4)<1;
    if(effect==='stall'&&n===1&&[1,2,4,8].includes(d))return take(c,'stall',s,c.draws[s][8])*d<8;
    // Cute Charm uses the attacker's auxiliary coordinate only for the current
    // opposing holder's contact callback; another holder's state is unresolved.
    if(effect==='cutecharm'&&n===1&&d===3&&singles(this)&&from.includes('Battle.onDamagingHit')
      &&this.activeMove?.flags?.contact&&this.activePokemon===this.sides[s].active[0]
      &&this.effect===this.dex.abilities.get('cutecharm')
      &&this.effectState===this.sides[1-s].active[0]?.abilityState
      &&this.effectState?.target===this.sides[1-s].active[0])
      return contactRoll(this,c,'contact_cutecharm',s)<20;
    // Tier D: the contact abilities' onDamagingHit (this.effect is the ability; s is the attacker's seat).
    if((effect==='poisonpoint'||effect==='flamebody')&&n===1&&d===3&&from.includes('onDamagingHit'))
      return contactRoll(this,c,'contact_'+effect,s)<20;
    if(effect==='effectspore'&&n===1&&d===10&&from.includes('onDamagingHit')){
      const raw=contactRoll(this,c,'contact_effectspore',s);spore={nonce:c.nonce,side:s,raw,hit:multihitIndex(this)};return raw<6;
    }
    return unknown('RANDOM_CHANCE',{from,n,d,effect});
  };
  Battle.prototype.random=function(m,n){
    const c=control(),init=c?null:initializing();
    // Legacy probe initialization has no engine coordinate: keep its native
    // draw and INITIAL_RANDOM audit, which makes that case unresolved.
    // A supplied coordinate, including a malformed one, must use validation.
    if((c||(init&&Object.prototype.hasOwnProperty.call(init,'initial_tie')))
      &&insertionFrames.has(this)&&caller().includes('BattleQueue.insertChoice'))return insertion(this,c,m,n);
    if(!c)return oldRandom.call(this,m,n);
    const from=caller(),s=seat(this);
    if(m===2&&n===6){const t=yawnSleeper(this);if(t)return 2+sleepColumn(c,'yawn_sleep_duration',t.side.n);}
    // Gen 3 batch W19: a flavour-berry confusion Start at residual 10/4 (no acting Pokemon: checked before MISSING_ACTOR).
    if(this.effect?.id==='confusion'&&m===2&&n===6&&FLAVOUR_BERRIES.includes(this.event?.effect?.id)){
      const side=this.event?.target?.side?.n;
      if(side!==0&&side!==1)return unknown('ITEM_PICK_CONTEXT',{berry:this.event.effect.id});
      if(!Array.isArray(c.item_pick))return unknown('ITEM_PICK_STREAM_ABSENT',{side});
      return 2+take(c,'item_pick_confusion',side,c.item_pick[side],'item_pick:'+side)%ITEM_PICK_CONFUSION_SPAN;
    }
    // Gen 3 batch W06: the lockedmove fatigue confusion's duration, read from the HOLDER's side (the residual expiry has no
    // acting Pokemon of its own), before the actor check and before the generic confusion_duration role.
    if(m===LOCK_FATIGUE_MIN&&n===6&&this.effect?.id==='confusion'&&this.event?.id==='Start'
      &&this.event.effect?.id==='lockedmove'){
      const t=this.effectState?.target,side=t?.side?.n;
      if(!singles(this)||(side!==0&&side!==1)||!active(this,t))return unknown('LOCK_FATIGUE_CONTEXT',{from});
      if(!Array.isArray(c.lock_fatigue))return unknown('LOCK_FATIGUE_STREAM_ABSENT',{side});
      return LOCK_FATIGUE_MIN+take(c,'lock_fatigue',side,c.lock_fatigue[side]);
    }
    if(s!==0&&s!==1)return unknown('MISSING_ACTOR',from);
    if(from.includes('randomizer')&&m===16&&n===undefined){
      const hit=multihitIndex(this);
      if(hit===2)return 15-effectDraw(c,'damage_hit2',s,1,hitTag(this,c,s,2,{},behindSubstitute));
      if(hit>2)return 15-multihitTake(this,c,'damage_hit'+hit,s,2*hit-4,hit,undefined,{},behindSubstitute);
      return 15-take(c,'damage',s,c.draws[s][5],undefined,undefined,hitTag(this,c,s,1,{},behindSubstitute));
    }
    // Gen 3 batch W03b: Psywave's damageCallback (data/moves.ts:14301-14303, this.random(50, 151) * pokemon.level / 100;
    // the Gen 3 view inherits it, only data/mods/gen5/moves.ts:651-654 changes accuracy) is called from getDamage
    // (sim/battle-actions.ts:1665; data/mods/gen3/scripts.ts does not override it). random(50, 151) is 50 inclusive to
    // 151 exclusive (sim/prng.ts:91-103): 101 values. It is the ACTING side's random_power draw (s = activePokemon's side,
    // the user, also when Sleep Talk called it), one read per side per nonce; the engine reads 50 + v % 101.
    if(m===PSYWAVE_MIN&&n===PSYWAVE_MIN+PSYWAVE_SPAN&&this.activeMove?.id==='psywave'&&from.includes('damageCallback')){
      if(!Array.isArray(c.random_power))return unknown('RANDOM_POWER_STREAM_ABSENT',{side:s});
      return PSYWAVE_MIN+take(c,'random_power',s,c.random_power[s])%PSYWAVE_SPAN;
    }
    // Gen 3 batch W15: Magnitude's onModifyMove i = this.random(100) (data/moves.ts:10907-10908) and Present's onModifyMove
    // rand = this.random(10) (data/moves.ts:13933-13934), both run by useMoveInner's singleEvent('ModifyMove')
    // (data/mods/gen3/scripts.ts:163), before the move line (:188), Pressure (:196-210), TryMove (:212) and the accuracy
    // roll, so they are read on a miss, Protect or an immunity too. random(m) with no second bound is [0, m)
    // (sim/prng.ts:91-103). The ACTING side's random_power draw (s = activePokemon's side, the user, also when Sleep Talk
    // called the move, data/mods/gen3/scripts.ts:161); the engine reads v % 100 and v % 10 (random_power.resolve_power).
    if(m===MAGNITUDE_SPAN&&n===undefined&&this.activeMove?.id==='magnitude'&&from.includes('onModifyMove')){
      if(!Array.isArray(c.random_power))return unknown('RANDOM_POWER_STREAM_ABSENT',{side:s});
      return take(c,'random_power',s,c.random_power[s])%MAGNITUDE_SPAN;
    }
    if(m===PRESENT_SPAN&&n===undefined&&this.activeMove?.id==='present'&&from.includes('onModifyMove')){
      if(!Array.isArray(c.random_power))return unknown('RANDOM_POWER_STREAM_ABSENT',{side:s});
      return take(c,'random_power',s,c.random_power[s])%PRESENT_SPAN;
    }
    if(from.includes('secondaries')&&m===100&&n===undefined)
      return kingsRockSecondary(this,c,s)??secondaryRoll(this,c,s,(this.activeMove?.secondaries||[])[0]?.chance);
    if(from.includes('selfDrops')&&m===100&&n===undefined){
      // BA selfDrops rolls random(100) even for an unconditional self.boosts; the
      // value is unused when the chance is undefined. Any other shape stays unknown.
      const move=this.activeMove;
      if(!move?.self?.boosts||move.self.chance!==undefined)return unknown('SELF_DROPS_CHANCE',{move:move?.id});
      audit({kind:'INERT_SELF_DROPS',nonce:c.nonce,side:s,move:move.id});return 0;
    }
    const encore=encoreFrames.get(this);
    if(encore&&m===3&&n===7){
      const stack=new Error().stack.split('\n'),v=encore.target.volatiles?.encore;
      if(encore.nonce!==c.nonce||encore.actor!==s||this.activePokemon!==encore.source
        ||this.activeTarget!==encore.target||this.activeMove!==encore.effect
        ||v?.target!==encore.target||v.source!==encore.source||v.sourceEffect!==encore.effect
        ||!from.includes('durationCallback ('+encoreCallbackPath+':')
        ||!stack.some(x=>x.includes('Pokemon.addVolatile ('+encore.pokemonPath+':')))
        return unknown('ENCORE_DURATION_CONTEXT',{from,s});
      return 3+duration(c,'encore_duration',s);
    }
    // Tier D: an Effect Spore sleep (slp onStart under setStatus's Start event, whose effect is the ability).
    if(this.effect?.id==='slp'&&m===2&&n===6&&this.event?.effect?.id==='effectspore'){
      if(!spore||spore.nonce!==c.nonce||spore.side!==s||spore.raw>=6||spore.hit!==multihitIndex(this))return unknown('EFFECT_SPORE_CONTEXT',{s});
      return 2+(spore.hit>1?multihitTake(this,c,'effect_spore_sleep_duration_hit'+spore.hit,s,MULTIHIT_SLEEP_BASE+spore.hit,spore.hit,undefined,{},null):sleepColumn(c,'effect_spore_sleep_duration',s,hitTag(this,c,s,1,{},null)));
    }
    // Magic Coat runs useMove as the holder. Its primary Start event carries the bounced
    // move and targets the original actor, so no bounce state survives a miss or exception.
    if(m===2&&n===6&&this.event?.id==='Start'&&this.event.effect?.hasBounced){
      const {effect:move,target}=this.event;
      const sleep=this.effect?.id==='slp'&&move.status==='slp';
      const confusion=this.effect?.id==='confusion'&&move.volatileStatus==='confusion';
      if(sleep||confusion){
        if(!singles(this)||!active(this,target)||target.side.n!==1-s)return unknown('BOUNCE_DURATION_CONTEXT',{s});
        return 2+duration(c,sleep?'sleep_duration':'confusion_duration',target.side.n);
      }
    }
    if(this.effect?.id==='slp'&&m===2&&n===6)return 2+duration(c,'sleep_duration',s);
    if(this.effect?.id==='confusion'&&m===2&&n===6)return 2+duration(c,'confusion_duration',s);if(m===2&&n===6){/* W10 (M08.R3/R4): Disable's durationCallback, Spite's onHit; user's draws[s][7] */const id=this.activeMove?.id;if(id==='disable'&&from.includes('durationCallback'))return 2+duration(c,'disable_duration',s);if(id==='spite'&&from.includes('onHit'))return 2+duration(c,'spite_pp',s);}
    if(m===3&&n===7&&trapCallbackPath&&from.includes('durationCallback ('+trapCallbackPath+':'))
      return 3+duration(c,'partial_trap_duration',s);
    return unknown('RANDOM',{from,m,n,effect:this.effect?.id});
  };
  boundRandom=Battle.prototype.random;
  Battle.prototype.sample=function(items){
    const c=control();
    if((c||initializing())&&singles(this)&&this.effect?.id==='trace'&&caller().includes('Side.randomFoe')
      &&items.length===1&&active(this,items[0])){
      audit({kind:'INERT_FORCED_FOE',phase:c?'turn':'initial',nonce:c?.nonce});return items[0];
    }
    if(c&&caller().includes('Battle.getRandomSwitchable')){
      // Gen <= 4 December clears activeMove/activePokemon before dragIn; fall back to lastMove + forceSwitchFlag.
      const move=this.activeMove||(!this.activePokemon&&!this.activeTarget&&this.lastMove);
      if(['roar','whirlwind'].includes(move?.id)){
        const s=this.activeMove?seat(this):(items[0]?.side?.n===0||items[0]?.side?.n===1?1-items[0].side.n:undefined);
        const foe=(s===0||s===1)?this.sides[1-s]:null;
        if(!singles(this)||!foe||(!this.activeMove&&!foe.active[0]?.forceSwitchFlag)
          ||!items.length||items.length>5||items.some(p=>p.side!==foe||p.isActive||p.fainted))
          return unknown('PHAZING_CONTEXT',null);
        // Team sets retain identity when Showdown swaps side.pokemon entries.
        const original=foe.team,ordered=items.slice().sort((a,b)=>original.indexOf(a.set)-original.indexOf(b.set));
        if(ordered.some(p=>!original.includes(p.set))||new Set(ordered.map(p=>original.indexOf(p.set))).size!==items.length)
          return unknown('PHAZING_IDENTITY',null);
        return ordered[auxiliary(c,'phazing',s)%ordered.length];
      }
    }
    if(!c){
      const from=caller();
      if(initializing()?.genders&&pokemonPath&&genderLine&&from.includes('new Pokemon ('+pokemonPath+':'+genderLine+':')
          &&items.length===2&&items[0]==='M'&&items[1]==='F'){
        if(construction?.battle!==this||!construction.rows||construction.index>=construction.rows.length)
          return unknown('GENDER_CONSTRUCTION_CONTEXT',from);
        coupledGender=construction.rows[construction.index++];
        try{return oldSample.call(this,items);}finally{coupledGender=null;}
      }
      if(initializing()?.allow_inert_gender&&pokemonPath&&genderLine
        &&from.includes('new Pokemon ('+pokemonPath+':'+genderLine+':')
        &&items.length===2&&items[0]==='M'&&items[1]==='F'){
        inert++;
        try{return oldSample.call(this,items);}finally{inert--;}
      }
      return oldSample.call(this,items);
    }
    if(this.effect?.id==='starfberry')return starfPick(this,c,items);const s=seat(this);if(s!==0&&s!==1)return unknown('MISSING_ACTOR','sample');
    if(this.activeMove?.id==='sleeptalk'&&items.length>=1&&items.length<=4)
      return items[take(c,'sleep_talk',s,c.sleep_talk[s])%items.length];
    // Gen 3 batch W25: a singleton pool still samples, so it consumes its draw as the engine counts it.
    if(this.activeMove?.id==='assist'&&items.length>=1&&items.length<=ASSIST_MAX&&caller().includes('onHit')){
      if(!Array.isArray(c.caller_pick))return unknown('CALLER_PICK_STREAM_ABSENT',{side:s});
      return items[take(c,'caller_pick',s,c.caller_pick[s])%items.length];
    }
    if(this.activeMove?.id==='metronome'&&caller().includes('onHit')){
      if(!Array.isArray(c.metronome))return unknown('METRONOME_STREAM_ABSENT',{side:s});
      if(items.length!==METRONOME_COUNT)return unknown('METRONOME_COUNT',{side:s,length:items.length});
      return items[take(c,'metronome',s,c.metronome[s])];
    }
    // Gen 3 batch W15: Tri Attack's secondary onHit status = this.sample(['brn', 'par', 'frz']) (data/moves.ts:19863-19864),
    // reached only after its chance-20 secondary roll passed (sim/battle-actions.ts:1403-1408, the 'secondary' role above)
    // through moveHit's singleEvent('Hit', secondary) (:1338). sample is items[random(items.length)] (sim/battle.ts:366-367,
    // sim/prng.ts:132-137). The ACTING side's random_power draw; the engine reads v % 3 in the same list order
    // (random_power.tri_attack_status, TRI_ATTACK_STATUSES = BRN, PAR, FRZ).
    if(this.activeMove?.id==='triattack'&&items.length===TRI_ATTACK_STATUSES.length
      &&items.join()===TRI_ATTACK_STATUSES.join()&&caller().includes('onHit')){
      if(!Array.isArray(c.random_power))return unknown('RANDOM_POWER_STREAM_ABSENT',{side:s});
      return items[take(c,'random_power',s,c.random_power[s])%TRI_ATTACK_STATUSES.length];
    }
    // Gen 3 batch W26 (M13): Conversion's onHit type = this.sample(possibleTypes) (data/mods/gen3/moves.ts:133, one entry
    // per qualifying move slot in slot order, duplicates kept) and Conversion 2's randomType = this.sample(possibleTypes)
    // (:157, candidates in this.dex.types.names() order). The ACTING side's optional conversion_type [2] draw in
    // [0, 12252240) (the engine's ChanceInputs.conversion_type; the saved copy on a resumed turn, fidelity.chance_tape);
    // the engine reads v % n (copy_moves.pick). One read per side per nonce (key conversion_type:s). A tape without the
    // field leaves the pick unresolved (CONVERSION_TYPE_STREAM_ABSENT).
    if((this.activeMove?.id==='conversion'||this.activeMove?.id==='conversion2')&&items.length>=1
      &&caller().includes('onHit')){
      if(!Array.isArray(c.conversion_type))return unknown('CONVERSION_TYPE_STREAM_ABSENT',{side:s});
      return items[take(c,'conversion_type',s,c.conversion_type[s])%items.length];
    }
    // Tier D: Effect Spore's status pick, from the same phazing[s] draw its randomChance(1,10) just passed (raw < 6).
    if(this.effect?.id==='effectspore'&&items.length===3&&items.join()==='slp,par,psn'){
      if(!spore||spore.nonce!==c.nonce||spore.side!==s||spore.raw>=6||spore.hit!==multihitIndex(this))return unknown('EFFECT_SPORE_CONTEXT',{s});
      audit({kind:'COUPLED',nonce:c.nonce,role:'effect_spore_status',side:s,raw:spore.raw,...hitTag(this,c,s,spore.hit,{},null)});
      return items[spore.raw>>1];
    }
    return countSample(this,items)?items[multihitCount(this,c,s)]:unknown('SAMPLE',{move:this.activeMove?.id,length:items.length});
  };
  const eachEvent=Battle.prototype.eachEvent;let eachEventId=null;
  Battle.prototype.eachEvent=function(eventid,...rest){
    const outer=eachEventId;eachEventId=eventid;
    try{return eachEvent.call(this,eventid,...rest);}finally{eachEventId=outer;}
  };
  let origFieldEvent,origRunEvent;for(const name of ['fieldEvent','runEvent']){
    const original=Battle.prototype[name];if(name==='fieldEvent')origFieldEvent=original;else origRunEvent=original;
    Battle.prototype[name]=function(id,...rest){
      const outer=name==='fieldEvent'?fieldEventId:runEventId;
      if(name==='fieldEvent')fieldEventId=id;else runEventId=id;
      try{return original.call(this,id,...rest);}finally{
        if(name==='fieldEvent')fieldEventId=outer;else runEventId=outer;
      }
    };
  }
  const speedSort=Battle.prototype.speedSort;
  Battle.prototype.speedSort=function(list,comparator){
    const c=control();if(!c&&!initializing())return speedSort.call(this,list,comparator);
    const fromRunSwitch=caller().includes('BattleActions.runSwitch');
    const fromDrag=fromRunSwitch&&new Error().stack.includes('BattleActions.dragIn');
    const runSwitchIdx=(c&&fromRunSwitch&&!fromDrag&&!eachEventId&&!fieldEventId&&!runEventId)?runSwitchCount++:0;
    const shuffle=this.prng.shuffle,battle=this;
    this.prng.shuffle=(items,start=0,end=items.length)=>{
      if(end-start<2)return;
      const group=items.slice(start,end);
      if(eachEventId&&group.every(x=>x&&x.side&&Array.isArray(x.moveSlots))
        &&group.every(x=>battle.findEventHandlers(x,eachEventId).every(h=>
          singles(battle)&&active(battle,x)&&(
            (eachEventId==='Update'&&ownUpdate(h,x))||
            // Gen3 Weather/WeatherChange: field sand/hail chip before faintMessages; Forecast re-formes only its own holder.
            (eachEventId==='Weather'&&['sandstorm','hail'].includes(h.effect?.id)
              &&h.effectHolder===battle.field&&originalCallback(h,'Weather'))||
            (eachEventId==='WeatherChange'&&h.effect?.effectType==='Ability'&&h.effect.id==='forecast'
              &&h.effectHolder===x&&originalCallback(h,'WeatherChange')))))){
        audit({kind:'INERT_EACH_EVENT_TIE',nonce:c?.nonce,phase:c?'turn':'initial',own_holder:eachEventId==='Update'||eachEventId==='WeatherChange',event:eachEventId,sides:group.map(x=>x.side.n)});return;
      }
      // December's unified runSwitch sorts allActive to set battle.speedOrder before fieldEvent('SwitchIn').
      if(fromRunSwitch&&singles(battle)&&!eachEventId&&!fieldEventId&&!runEventId
        &&group.length===2&&group.every(x=>active(battle,x))&&group[0].side!==group[1].side){
        if(!c){
          const init=initializing();
          if(init&&Object.prototype.hasOwnProperty.call(init,'initial_tie')){
            const first=init.initial_tie;
            if(first!==0&&first!==1)return unknown('INITIAL_TIE_ABSENT',null);
            group.sort((a,b)=>a.side.n===first?-1:1);items.splice(start,2,...group);
            audit({kind:'COUPLED_INITIAL',role:'initial_tie',raw:first});return;
          }
          return shuffle.call(battle.prng,items,start,end);
        }
        if(!hasEntryTies(c))return unknown('ENTRY_PHASE_ABSENT',{role:'entry_tie'});
        let first;
        if(fromDrag){
          first=take(c,'drag_entry_tie',0,c.resuming?c.draws[1][10]:c.entry_ties[1]);
        }else if(runSwitchIdx===0&&insertionEntryNonce===c.nonce&&runSwitchEntryNonce!==c.nonce){
          runSwitchEntryNonce=c.nonce;
          first=c.resuming?c.entry_ties[1]:c.draws[1][10];
          audit({kind:'COUPLED',nonce:c.nonce,role:'run_switch_tie',side:0,raw:first});
        }else if(runSwitchIdx===0){
          runSwitchEntryNonce=c.nonce;
          first=take(c,'entry_tie',0,c.resuming?c.entry_ties[1]:c.draws[1][10]);
        }else if(runSwitchIdx===1&&!c.resuming){
          first=take(c,'entry_tie',1,c.entry_ties[0]);
        }else{
          return unknown('ENTRY_TIE_OVERFLOW',{runSwitchIdx,resuming:c.resuming});
        }
        group.sort((a,b)=>a.side.n===first?-1:1);items.splice(start,2,...group);return;
      }
      // The guarded v4 Update rule above covers Transform's own-holder cures.
      // Residual Truant and Speed Boost use the guarded rules below.
      if(matchMagnetPullTie(battle,c,comparator,group,fromRunSwitch,fromDrag)){
        // In singles the holder is not adjacent to itself; only the foe can
        // set the target's trapped/maybeTrapped flag. Neither handler clears it.
        group.sort((a,b)=>a.effectHolder.side.n-b.effectHolder.side.n);
        items.splice(start,2,...group);
        audit({kind:'INERT_MAGNET_PULL_TIE',nonce:c?.nonce,phase:c?'turn':'initial',event:runEventId,
          holders:group.map(h=>({side:h.effectHolder.side.n,species:h.effectHolder.species?.id,ability:h.effectHolder.ability}))});
        return;
      }
      if(!c)return shuffle.call(battle.prng,items,start,end);
      if(group.length===2&&group.every(x=>x.choice==='move')&&new Set(group.map(x=>x.pokemon.side.n)).size===2){
        const first=take(c,'move_tie',0,c.draws[0][0]);
        group.sort((a,b)=>(a.pokemon.side.n===first?-1:1));items.splice(start,2,...group);return;
      }
      if(singles(battle)&&hasEntryTies(c)&&!c.resuming&&list===battle.queue.list&&group.length===2
        &&group.every(x=>x.choice==='beforeTurnMove'&&x.order===5&&localPreparations.has(x.move?.id)
          &&typeof x.move.beforeTurnCallback==='function'
          &&x.move.beforeTurnCallback===gen3Dex?.moves.get(x.move.id).beforeTurnCallback
          &&active(battle,x.pokemon)&&x.pokemon.hp>0
          &&list.some(a=>a.choice==='move'&&a.pokemon===x.pokemon&&a.move?.id===x.move.id))
        &&group[0].pokemon.side!==group[1].pokemon.side&&Number.isFinite(group[0].speed)&&group[0].speed===group[1].speed){
        // Both choices are moves, so the ordinary switch-order coordinate is free.
        const first=take(c,'before_turn_move_tie',0,c.draws[0][11],'switch_tie:0');
        group.sort((a,b)=>a.pokemon.side.n===first?-1:1);items.splice(start,2,...group);return;
      }
      if(singles(battle)&&hasEntryTies(c)&&c.resuming===true&&group.length>=2
        &&group.every(x=>x?.choice==='beforeTurnMove')){
        return unknown('BEFORE_TURN_RESUMED',{moves:group.map(x=>x.move?.id),sides:group.map(x=>x.pokemon?.side?.n)});
      }
      if(matchPursuitBeforeTurnTie(battle,c,list,comparator,group,fromRunSwitch,fromDrag)){
        const prepKey='before_turn_prep:0';
        if(used.has(prepKey))return unknown('REPEATED_ROLE',prepKey);
        used.add(prepKey);
        group.sort((a,b)=>a.pokemon.side.n-b.pokemon.side.n);
        items.splice(start,2,...group);
        audit({kind:'INERT_BEFORE_TURN_TIE',nonce:c.nonce,
          moves:group.map(x=>x.move.id),sides:group.map(x=>x.pokemon.side.n),speeds:group.map(x=>x.speed)});
        return;
      }
      if(singles(battle)&&group.length===2&&['switch','instaswitch'].includes(group[0].choice)
        &&group.every(x=>x.choice===group[0].choice&&active(battle,x.pokemon))
        &&group[0].pokemon.side!==group[1].pokemon.side){
        if(!hasEntryTies(c))return unknown('ENTRY_PHASE_ABSENT',{role:'switch_tie'});
        const first=take(c,'switch_tie',0,c.resuming?c.entry_ties[0]:c.draws[0][11]);
        group.sort((a,b)=>a.pokemon.side.n===first?-1:1);items.splice(start,2,...group);return;
      }
      // Gen 3 batch W10: Taunt, Torment and Disable join the two older request restrictions. Each reviewed callback only
      // disables slots of its own holder, so a tie of any distinct subset leaves the same enabled set.
      // Imprison's onFoeDisableMove is not in this rule: a tie with it still stops at TIE_ORDER.
      if(singles(battle)&&runEventId==='DisableMove'&&group.length>=2
        &&new Set(group.map(h=>h.effect?.id)).size===group.length
        &&group.every(h=>['choicelock','encore','taunt','torment','disable'].includes(h.effect?.id)&&h.effectHolder===group[0].effectHolder
          &&active(battle,h.effectHolder)&&originalCallback(h,'DisableMove'))){
        audit({kind:'INERT_DISABLE_MOVE_TIE',nonce:c.nonce});return;
      }
      if(singles(battle)&&fieldEventId==='Residual'&&group.length===2
        &&group.every(h=>active(battle,h.effectHolder))&&group[0].effectHolder.side!==group[1].effectHolder.side){
        if(matchWishTie(battle,comparator,group)){
          // Slot countdowns are independent. An expiry heals only its own
          // recipient, and both V2 folds record HP and Wish state by side.
          group.sort((a,b)=>a.effectHolder.side.n-b.effectHolder.side.n);
          items.splice(start,2,...group);
          audit({kind:'INERT_WISH_TIE',nonce:c.nonce,sides:[0,1]});return;
        }
        if(group.every(h=>h.effect?.id==='truant'&&h.order===27&&originalCallback(h,'Residual'))){
          audit({kind:'INERT_TRUANT_TIE',nonce:c.nonce});return;
        }
        const heals=new Set(['leftovers','oranberry','sitrusberry',...FLAVOUR_BERRIES,'liechiberry','ganlonberry','salacberry','petayaberry','apicotberry','lansatberry','starfberry']);
        const category=h=>heals.has(h.effect?.id)?['heal_tie',0,9,4]:
          ['psn','tox','brn'].includes(h.effect?.id)?['status_tie',1,9,6]:
          {speedboost:['ability_tie',1,0,3],shedskin:['ability_tie',1,0,3],raindish:['ability_tie',1,0,3],leechseed:['seed_tie',0,10,5],encore:['encore_tie',1,11,14]}[h.effect?.id];
        // Gen 3 batch W23: Rain Dish (data/mods/gen3/abilities.ts:189-199, order 10, subOrder 3) is the ability pair's third
        // handler; an equal-Speed pair with the other side's Speed Boost, Shed Skin or Rain Dish reads the same draws[1][0].
        const row=category(group[0]);
        if(row&&group.every(h=>category(h)?.[0]===row[0]&&h.order===10&&h.subOrder===row[3]&&originalCallback(h,'Residual'))){
          const [role,side,column]=row,first=take(c,role,side,c.draws[side][column]);
          group.sort((a,b)=>a.effectHolder.side.n===first?-1:1);items.splice(start,2,...group);return;
        }
        // Gen 3 wave-1 integration (W13 binding; WIRE-RULINGS X12): the order-10 Ingrain (subOrder 1), Nightmare (7) and
        // Curse (8) pairs on two equal-Speed actives. In the pinned simulator these are fieldEvent('Residual')'s handlers
        // (sim/battle.ts:499-522: one per active volatile, order/subOrder from data/mods/gen4/moves.ts:703-704, :991-992,
        // :284-285 via resolvePriority :967-971), sorted by speedSort (:522 -> :444-475). comparePriority (:419-426) ties
        // two such handlers exactly when order, priority, speed and subOrder agree (effectOrder is set only for SwitchIn /
        // RedirectTarget, :1011-1017, so it is 0 for both), and speedSort breaks the tie by prng.shuffle (:470-471): this
        // hook. Each pair reads its own FROZEN column of the tape's optional residual_ties [8] (the engine's
        // ChanceInputs.residual_ties; the saved copy on a resumed turn, fidelity.chance_tape): column 0 Ingrain, 1
        // Nightmare, 2 Curse, the engine's transition.py tie concatenation (residual_tie_draws[:,k] ^ side). The side whose
        // n equals the value goes first, as the draws-column pairs above. One read per column per nonce (key
        // residual_tie:k); `side` in the audit row carries the column, as the effect pairs carry their row. A tape without
        // the field leaves the pair unresolved (RESIDUAL_TIES_STREAM_ABSENT). Gen 3 batch W06: column 3 is Uproar's
        // pair (order 10, subOrder 11, data/mods/gen4/moves.ts:1487-1488; the engine's UPROAR_RESIDUAL_TIE_COLUMN,
        // residual_order events 20-21). Gen 3 batch W10 (X12) adds the order-10 subOrder-15 Taunt pair on column 4
        // (data/mods/gen4/moves.ts:1413-1414). Taunt has no onResidual callback: its handler is the duration countdown
        // alone, so it is matched by its missing callback, not originalCallback. Columns 5-7 have no coupling here:
        // 5 Disable (its Gen 3 residual has no order; its ties are the inert local expiries below), 6 the delayed
        // order-11 pair (W08's, which still stops at TIE_ORDER) and 7 spare.
        const tieColumn={ingrain:[0,1],nightmare:[1,7],curse:[2,8],uproar:[3,11],taunt:[4,15]}[group[0].effect?.id];
        if(tieColumn&&group.every(h=>h.effect?.id===group[0].effect.id&&h.order===10&&h.subOrder===tieColumn[1]
          &&(h.effect.id==='taunt'?!h.callback:originalCallback(h,'Residual')))){
          if(!Array.isArray(c.residual_ties))return unknown('RESIDUAL_TIES_STREAM_ABSENT',{effect:group[0].effect.id});
          const first=take(c,group[0].effect.id+'_tie',tieColumn[0],c.residual_ties[tieColumn[0]],'residual_tie:'+tieColumn[0]);
          group.sort((a,b)=>a.effectHolder.side.n===first?-1:1);items.splice(start,2,...group);return;
        }
      }
      // The panel replays both orders from the same request and checks the
      // next boundary. Only the witnessed expiry group is eligible.
      if(c.protect_stall_order!==undefined&&singles(battle)&&fieldEventId==='Residual'
        &&group.length===3&&group.map(h=>h.effect?.id).sort().join(',')==='focuspunch,protect,stall'){
        const protect=group.find(h=>h.effect.id==='protect'),stall=group.find(h=>h.effect.id==='stall');
        const focus=group.find(h=>h.effect.id==='focuspunch');
        if(protect.effectHolder===stall.effectHolder&&focus.effectHolder!==protect.effectHolder
          &&group.every(h=>silentVolatileExpiry(battle,h))){
          if(c.protect_stall_order===1){group.reverse();items.splice(start,end-start,...group);}
          audit({kind:'PROTECT_STALL_ORDER',nonce:c.nonce,order:c.protect_stall_order,
            effects:group.map(h=>h.effect.id)});return;
        }
      }
      // Callback-free local expiries commute across holders as well as within
      // one holder (Protect/stall, Focus Punch, Counter and Mirror Coat).
      if(singles(battle)&&fieldEventId==='Residual'
        &&group.every(h=>silentVolatileExpiry(battle,h)||localDisableExpiry(battle,h))){
        audit({kind:'INERT_RESIDUAL_TIE',nonce:c.nonce,effects:group.map(x=>x.effect.id)});return;
      }
      if(group.length===2&&group.every(x=>x.effect?.id==='yawn'&&(x.effectHolder?.side?.n===0||x.effectHolder?.side?.n===1))
        &&new Set(group.map(x=>x.effectHolder.side.n)).size===2){
        audit({kind:'INERT_RESIDUAL_TIE',nonce:c.nonce,effects:['yawn','yawn']});return;
      }
      // Fidelity WH: White Herb (and Choice Band's onAfterMove) Item handlers on distinct holders commute.
      if(group.every(x=>x&&x.effect?.effectType==='Item'&&(x.effect.id==='whiteherb'||x.effect.id==='choiceband')
        &&x.effectHolder&&Array.isArray(x.effectHolder.moveSlots))&&group.some(x=>x.effect.id==='whiteherb')
        &&new Set(group.map(x=>x.effectHolder)).size===group.length){
        audit({kind:'INERT_ITEM_TIE',nonce:c.nonce,effects:group.map(x=>x.effect.id),sides:group.map(x=>x.effectHolder.side?.n)});return;
      }
      // Residual handler pairs on both actives: partiallytrapped (subOrder 9) and Perish.
      const residual={partiallytrapped:['partial_trap_tie',0],perishsong:['perish_tie',1]}[group[0]?.effect?.id];
      if(residual&&group.length===2&&group.every(x=>x.effect?.id===group[0].effect.id)
        &&group.every(x=>x.effectHolder?.side?.n===0||x.effectHolder?.side?.n===1)
        &&new Set(group.map(x=>x.effectHolder.side.n)).size===2){
        const [role,row]=residual,first=effectDraw(c,role,row,3);
        group.sort((a,b)=>(a.effectHolder.side.n===first?-1:1));items.splice(start,2,...group);return;
      }
      return unknown('TIE_ORDER',group.map(x=>x.choice||x.effect?.id||x.constructor?.name));
    };
    try{return speedSort.call(this,list,comparator);}finally{this.prng.shuffle=shuffle;}
  };
  const raw=PRNG.prototype.random;
  PRNG.prototype.random=function(...args){
    if(control())return unknown('UNMAPPED_RAW_RNG',args);
    // Strict same-prefix replay must not advance an unrecorded Native stream,
    // even for constructor genders whose returned value is later replaced.
    if(strictNoRng){
      if(initializing()&&coupledGender&&args.length===1&&args[0]===2){
        audit({kind:'COUPLED_INITIAL_GENDER',...coupledGender,raw:coupledGender.value-1});
        return coupledGender.value-1;
      }
      return unknown('UNMAPPED_RAW_RNG',args);
    }
    const value=raw.apply(this,args);
    if(initializing()){
      if(coupledGender&&args.length===1&&args[0]===2){
        audit({kind:'COUPLED_INITIAL_GENDER',...coupledGender,raw:coupledGender.value-1});
        return coupledGender.value-1;
      }
      if(inert&&args.length===1&&args[0]===2)audit({kind:'INERT_GENDER',args,raw:value});
      else audit({kind:'INITIAL_RANDOM',args,raw:value,stack:new Error().stack.split('\n').slice(1,9)});
    }
    return value;
  };
  const pursuitPreparations=new Set(['pursuit','focuspunch','counter','mirrorcoat']);
  const queueSortFrames=new WeakMap();
  const observerWrappers=new WeakMap();
  const observedTargets=new WeakMap();
  const origComparePriority=Battle.prototype.comparePriority;
  const wrappedSpeedSort=Battle.prototype.speedSort;
  const wrappedRunEvent=Battle.prototype.runEvent;
  let BattleQueueRef=null,SideRef=null,origQueueSort=null,wrappedQueueSort=null,pinnedOriginals=null;
  const origBattleHeal=Battle.prototype.heal;
  function fnDigest(fn){
    if(typeof fn!=='function')return '';
    return NODE_CRYPTO.createHash('sha256').update(INTRINSIC_APPLY(INTRINSIC_FN_TO_STRING,fn,[])).digest('hex');
  }
  function canonValue(v,seen){
    if(v===null)return ['null'];
    if(v===undefined)return ['undef'];
    const t=typeof v;
    if(t==='boolean'||t==='string')return [t,v];
    if(t==='number')return Number.isNaN(v)?['num','NaN']:['num',Object.is(v,-0)?'-0':String(v)];
    if(t==='function')return ['fn',fnDigest(v)];
    if(t!=='object')return ['other',t];
    if(seen.has(v))return null;
    seen.add(v);
    try{
      if(Object.getOwnPropertySymbols(v).length)return null;
      if(Array.isArray(v)){
        const arr=[];
        for(const x of v){const cx=canonValue(x,seen);if(cx===null)return null;arr.push(cx);}
        return ['arr',arr];
      }
      const keys=Object.getOwnPropertyNames(v).sort();
      const out=[];
      for(const k of keys){
        const d=Object.getOwnPropertyDescriptor(v,k);
        if(!d||!Object.prototype.hasOwnProperty.call(d,'value')||d.get||d.set)return null;
        const cv=canonValue(d.value,seen);
        if(cv===null)return null;
        out.push([k,cv]);
      }
      return ['obj',out];
    }finally{seen.delete(v);}
  }
  function digestObj(obj){
    if(obj===null||obj===undefined)return 'null';
    const c=canonValue(obj,new Set());
    if(c===null)return '';
    return NODE_CRYPTO.createHash('sha256').update(JSON.stringify(c)).digest('hex');
  }
  function snapshotProps(obj){
    if(obj===null||obj===undefined)return null;
    if(typeof obj!=='object')return obj;
    if(Object.getOwnPropertySymbols(obj).length)return null;
    const keys=Object.getOwnPropertyNames(obj).sort();
    const entries=[];
    for(const k of keys){
      const d=Object.getOwnPropertyDescriptor(obj,k);
      if(!d||!Object.prototype.hasOwnProperty.call(d,'value')||d.get||d.set)return null;
      const v=d.value;
      if(typeof v==='object'&&v!==null){
        const sub=snapshotProps(v);
        if(sub===null)return null;
        entries.push([k,sub]);
      }else entries.push([k,v]);
    }
    return Object.freeze({proto:Object.getPrototypeOf(obj),keys:Object.freeze(keys),entries:Object.freeze(entries)});
  }
  function sameProps(obj,snap){
    if(snap===null)return obj===null||obj===undefined;
    if(typeof snap!=='object')return Object.is(obj,snap);
    if(!obj||typeof obj!=='object'||Object.getPrototypeOf(obj)!==snap.proto)return false;
    if(Object.getOwnPropertySymbols(obj).length)return false;
    const keys=Object.getOwnPropertyNames(obj).sort();
    if(keys.length!==snap.keys.length)return false;
    for(let i=0;i<keys.length;i++){
      if(keys[i]!==snap.keys[i])return false;
      const d=Object.getOwnPropertyDescriptor(obj,keys[i]);
      if(!d||!Object.prototype.hasOwnProperty.call(d,'value')||d.get||d.set)return false;
      const v=d.value,sv=snap.entries[i][1];
      if(sv&&typeof sv==='object'&&Array.isArray(sv.keys)){if(!sameProps(v,sv))return false;}
      else if(!Object.is(v,sv))return false;
    }
    return true;
  }
  function matchCoherentRevision(actual){
    for(const [rev,pin] of Object.entries(PINNED_SHOWDOWN_ORIGINALS)){
      let ok=true;
      for(const [k,v] of Object.entries(pin.core)){if(actual.core[k]!==v){ok=false;break;}}
      if(!ok)continue;
      for(const [id,mp] of Object.entries(pin.moves)){
        const am=actual.moves[id];
        if(!am||am.beforeTurnCallback!==mp.beforeTurnCallback||am.moveCondition!==mp.moveCondition||am.dexCondition!==mp.dexCondition){ok=false;break;}
      }
      if(!ok)continue;
      const amp=actual.abilities.magnetpull,pmp=pin.abilities.magnetpull;
      if(!amp||amp.ability!==pmp.ability||amp.onAnyTrapPokemon!==pmp.onAnyTrapPokemon||amp.onAnyMaybeTrapPokemon!==pmp.onAnyMaybeTrapPokemon)continue;
      const aw=actual.wish,pw=pin.wish;
      if(!aw||aw.condition!==pw.condition||aw.onEnd!==pw.onEnd)continue;
      return rev;
    }
    return null;
  }
  if(pokemonPath&&gen3Dex){
    const pathMod=require('path');
    const resolvedPk=require.resolve(pokemonPath);
    BattleQueueRef=require(pathMod.join(pathMod.dirname(resolvedPk),'battle-queue.js')).BattleQueue;
    SideRef=require(pathMod.join(pathMod.dirname(resolvedPk),'side.js')).Side;
    origQueueSort=BattleQueueRef.prototype.sort;
    const origRemoveSlot=SideRef?.prototype?.removeSlotCondition;
    const actualDigests={
      core:{
        comparePriority:fnDigest(origComparePriority),
        speedSort:fnDigest(speedSort),
        runEvent:fnDigest(origRunEvent),
        fieldEvent:fnDigest(origFieldEvent),
        heal:fnDigest(origBattleHeal),
        queueSort:fnDigest(origQueueSort),
        removeSlotCondition:fnDigest(origRemoveSlot),
      },
      moves:{},
      abilities:{},
      wish:null,
    };
    const movePins={};
    for(const id of pursuitPreparations){
      const mv=gen3Dex.moves.get(id),cond=gen3Dex.conditions.get(id);
      if(!mv||typeof mv.beforeTurnCallback!=='function'||!cond)continue;
      const mcSnap=mv.condition==null?null:snapshotProps(mv.condition);
      const dcSnap=snapshotProps(cond);
      if((mv.condition!=null&&mcSnap===null)||dcSnap===null)continue;
      actualDigests.moves[id]={
        beforeTurnCallback:fnDigest(mv.beforeTurnCallback),
        moveCondition:digestObj(mv.condition),
        dexCondition:digestObj(cond),
      };
      movePins[id]=Object.freeze({
        beforeTurnCallback:mv.beforeTurnCallback,
        moveCondition:mcSnap,
        dexCondition:dcSnap,
      });
    }
    const abilityPins={};
    const mp=gen3Dex.abilities.get('magnetpull');
    const mpSnap=mp?snapshotProps(mp):null;
    if(mp&&mpSnap&&typeof mp.onAnyTrapPokemon==='function'&&typeof mp.onAnyMaybeTrapPokemon==='function'){
      actualDigests.abilities.magnetpull={
        ability:digestObj(mp),
        onAnyTrapPokemon:fnDigest(mp.onAnyTrapPokemon),
        onAnyMaybeTrapPokemon:fnDigest(mp.onAnyMaybeTrapPokemon),
      };
      abilityPins.magnetpull=Object.freeze({
        ability:mpSnap,
        onAnyTrapPokemon:mp.onAnyTrapPokemon,
        onAnyMaybeTrapPokemon:mp.onAnyMaybeTrapPokemon,
      });
    }
    const wishCond=gen3Dex.conditions.get('wish');
    const wishSnap=wishCond?snapshotProps(wishCond):null;
    let wishPin=null;
    if(wishCond&&wishSnap&&typeof wishCond.onEnd==='function'&&typeof origRemoveSlot==='function'&&typeof origBattleHeal==='function'){
      actualDigests.wish={condition:digestObj(wishCond),onEnd:fnDigest(wishCond.onEnd)};
      wishPin=Object.freeze({
        condition:wishSnap,
        onEnd:wishCond.onEnd,
        removeSlotCondition:origRemoveSlot,
        battleHeal:origBattleHeal,
      });
    }
    wrappedQueueSort=function scopedQueueSort(...rest){
      const prev=queueSortFrames.get(this.battle);queueSortFrames.set(this.battle,true);
      try{return origQueueSort.apply(this,rest);}finally{
        if(prev)queueSortFrames.set(this.battle,prev);else queueSortFrames.delete(this.battle);
      }
    };
    BattleQueueRef.prototype.sort=wrappedQueueSort;
    const admittedRev=matchCoherentRevision(actualDigests);
    if(admittedRev&&Object.keys(movePins).length===pursuitPreparations.size&&abilityPins.magnetpull&&wishPin){
      pinnedOriginals=Object.freeze({
        revision:admittedRev,
        moves:Object.freeze(movePins),
        abilities:Object.freeze(abilityPins),
        wish:wishPin,
      });
    }else{
      pinnedOriginals=null;
    }
  }
  function authPinnedMove(x){
    const id=x?.move?.id,pin=pinnedOriginals?.moves?.[id];
    if(!pin)return false;
    const liveMv=gen3Dex.moves.get(id),liveCond=gen3Dex.conditions.get(id);
    if(!liveMv||!liveCond)return false;
    if(x.move.beforeTurnCallback!==pin.beforeTurnCallback||liveMv.beforeTurnCallback!==pin.beforeTurnCallback)return false;
    if(!sameProps(x.move.condition,pin.moveCondition)||!sameProps(liveMv.condition,pin.moveCondition))return false;
    if(!sameProps(liveCond,pin.dexCondition))return false;
    return true;
  }
  function authPinnedAbilityCallback(battle,h,abilityId,cbKey){
    const pin=pinnedOriginals?.abilities?.[abilityId];
    if(!pin||battle.dex!==gen3Dex)return false;
    if(!h.effect||h.effect.effectType!=='Ability'||h.effect.id!==abilityId)return false;
    if(typeof pin[cbKey]!=='function'||h.callback!==pin[cbKey]||h.effect[cbKey]!==pin[cbKey])return false;
    const liveAb=gen3Dex.abilities.get(abilityId);
    if(!liveAb||liveAb[cbKey]!==pin[cbKey])return false;
    if(!sameProps(h.effect,pin.ability)||!sameProps(liveAb,pin.ability))return false;
    return true;
  }
  function matchPursuitBeforeTurnTie(battle,c,list,comparator,group,fromRunSwitch,fromDrag){
    if(!c||!hasEntryTies(c)||c.resuming!==false)return false;
    if(!singles(battle)||!pinnedOriginals?.moves||battle.dex!==gen3Dex)return false;
    if(eachEventId||fieldEventId||runEventId||fromRunSwitch||fromDrag)return false;
    if(!queueSortFrames.get(battle)||list!==battle.queue?.list)return false;
    if(!wrappedQueueSort||!matchMethod(battle.queue.sort,wrappedQueueSort,battle.queue,'sort')||BattleQueueRef.prototype.sort!==wrappedQueueSort)return false;
    if((comparator!==undefined&&comparator!==origComparePriority)||battle.comparePriority!==origComparePriority
      ||Battle.prototype.comparePriority!==origComparePriority||Battle.prototype.speedSort!==wrappedSpeedSort
      ||!matchMethod(battle.speedSort,wrappedSpeedSort,battle,'speedSort'))return false;
    if(group.length!==2||!group.some(x=>x?.move?.id==='pursuit'))return false;
    if(!group.every(x=>x&&x.choice==='beforeTurnMove'&&x.order===5
      &&(x.priority===undefined||x.priority===0)&&(x.fractionalPriority===undefined||x.fractionalPriority===0)
      &&pursuitPreparations.has(x.move?.id)))return false;
    if(!group.every(x=>active(battle,x.pokemon)&&x.pokemon.hp>0&&!x.pokemon.fainted))return false;
    if(group[0].pokemon.side===group[1].pokemon.side)return false;
    const s0=group[0].pokemon.side.n,s1=group[1].pokemon.side.n;
    if(!((s0===0&&s1===1)||(s0===1&&s1===0)))return false;
    if(typeof group[0].speed!=='number'||typeof group[1].speed!=='number'
      ||!Number.isFinite(group[0].speed)||!Number.isFinite(group[1].speed)||group[0].speed!==group[1].speed)return false;
    for(const x of group){
      const id=x.move.id;
      if(!authPinnedMove(x))return false;
      const btMatches=list.filter(a=>a&&a.choice==='beforeTurnMove'&&a.pokemon===x.pokemon);
      if(btMatches.length!==1||btMatches[0]!==x)return false;
      const mvMatches=list.filter(a=>a&&a.choice==='move'&&a.pokemon===x.pokemon);
      if(mvMatches.length!==1)return false;
      const mv=mvMatches[0];
      if(mv.move?.id!==id||mv.side!==x.pokemon.side)return false;
      if(id==='pursuit'){
        const foe=battle.sides[1-x.pokemon.side.n]?.active?.[0];
        if(!active(battle,foe)||foe.hp<=0||foe.fainted)return false;
        if(x.targetLoc!==1||mv.targetLoc!==1||typeof x.pokemon.getAtLoc!=='function')return false;
        if(x.pokemon.getAtLoc(x.targetLoc)!==foe||mv.pokemon.getAtLoc(mv.targetLoc)!==foe)return false;
        if(x.originalTarget&&x.originalTarget!==foe)return false;
        if(mv.originalTarget&&mv.originalTarget!==foe)return false;
      }
    }
    return true;
  }
  function matchMagnetPullTie(battle,c,comparator,group,fromRunSwitch,fromDrag){
    if(!pinnedOriginals?.abilities?.magnetpull)return false;
    if(!c){
      const init=initializing();
      if(!init||typeof init!=='object'||!Object.prototype.hasOwnProperty.call(init,'initial_tie')
        ||(init.initial_tie!==0&&init.initial_tie!==1))return false;
    }
    if(!singles(battle)||!['TrapPokemon','MaybeTrapPokemon'].includes(runEventId))return false;
    if(eachEventId||fieldEventId||fromRunSwitch||fromDrag)return false;
    if((comparator!==undefined&&comparator!==origComparePriority)||battle.comparePriority!==origComparePriority
      ||Battle.prototype.comparePriority!==origComparePriority||Battle.prototype.speedSort!==wrappedSpeedSort
      ||!matchMethod(battle.speedSort,wrappedSpeedSort,battle,'speedSort')
      ||Battle.prototype.runEvent!==wrappedRunEvent||!matchMethod(battle.runEvent,wrappedRunEvent,battle,'runEvent'))return false;
    if(group.length!==2)return false;
    const h0=group[0],h1=group[1];
    if(!h0||!h1||h0.effectHolder===h1.effectHolder)return false;
    if(!group.every(h=>active(battle,h.effectHolder)&&h.effectHolder.hp>0&&!h.effectHolder.fainted))return false;
    if(h0.effectHolder.side===h1.effectHolder.side)return false;
    const s0=h0.effectHolder.side.n,s1=h1.effectHolder.side.n;
    if(!((s0===0&&s1===1)||(s0===1&&s1===0)))return false;
    if(typeof h0.speed!=='number'||typeof h1.speed!=='number'
      ||!Number.isFinite(h0.speed)||!Number.isFinite(h1.speed)||h0.speed!==h1.speed)return false;
    const cbKey='onAny'+runEventId;
    for(const h of group){
      if(h.effectHolder.ability!=='magnetpull')return false;
      if(h.state!==h.effectHolder.abilityState||h.state?.id!=='magnetpull'||h.state?.target!==h.effectHolder)return false;
      if(!authPinnedAbilityCallback(battle,h,'magnetpull',cbKey))return false;
    }
    return true;
  }
  function matchWishTie(battle,comparator,group){
    const pin=pinnedOriginals?.wish;
    if(!pin||battle.dex!==gen3Dex)return false;
    if((comparator!==undefined&&comparator!==origComparePriority)||battle.comparePriority!==origComparePriority
      ||Battle.prototype.comparePriority!==origComparePriority||Battle.prototype.speedSort!==wrappedSpeedSort
      ||!matchMethod(battle.speedSort,wrappedSpeedSort,battle,'speedSort'))return false;
    if(battle.heal!==pin.battleHeal||Battle.prototype.heal!==pin.battleHeal)return false;
    const liveRemoveSlot=SideRef.prototype.removeSlotCondition;
    if(!matchMethod(liveRemoveSlot,pin.removeSlotCondition,SideRef.prototype,'removeSlotCondition'))return false;
    if(group.length!==2)return false;
    if(typeof group[0].speed!=='number'||typeof group[1].speed!=='number'
      ||!Number.isFinite(group[0].speed)||!Number.isFinite(group[1].speed)||group[0].speed!==group[1].speed)return false;
    const liveWish=gen3Dex.conditions.get('wish');
    if(!liveWish||liveWish.onEnd!==pin.onEnd||!sameProps(liveWish,pin.condition))return false;
    for(const h of group){
      if(!localWish(battle,h))return false;
      if(h.effect?.onEnd!==pin.onEnd||!sameProps(h.effect,pin.condition))return false;
      if(h.end!==liveRemoveSlot||h.effectHolder.side.removeSlotCondition!==liveRemoveSlot)return false;
    }
    return true;
  }
  function expectedObservedOriginal(target,name){
    if(!target||(typeof target!=='object'&&typeof target!=='function'))return null;
    if(name==='runEvent'&&target instanceof Battle)return wrappedRunEvent;
    if(name==='speedSort'&&target instanceof Battle)return wrappedSpeedSort;
    if(name==='sort'&&BattleQueueRef&&target instanceof BattleQueueRef)return wrappedQueueSort;
    if(name==='removeSlotCondition'&&SideRef&&target===SideRef.prototype&&pinnedOriginals?.wish)return pinnedOriginals.wish.removeSlotCondition;
    return null;
  }
  function installObservedMethod(target,name,buildWrapper){
    const expected=expectedObservedOriginal(target,name);
    if(!expected)return null;
    if(typeof buildWrapper!=='function')throw Error('OBSERVER_WRAPPER_BUILDER_REQUIRED');
    let seen=observedTargets.get(target);
    if(seen&&seen.has(name))throw Error('DUPLICATE_OBSERVER_WRAPPER_REGISTRATION:'+name);
    const descriptor=Object.getOwnPropertyDescriptor(target,name);
    if(!descriptor||!Object.prototype.hasOwnProperty.call(descriptor,'value')||typeof descriptor.value!=='function'){
      throw Error('OBSERVER_WRAPPER_DESCRIPTOR_REQUIRED:'+name);
    }
    if(observerWrappers.has(descriptor.value))throw Error('DUPLICATE_OBSERVER_WRAPPER_REGISTRATION:'+name);
    if(descriptor.value!==expected)throw Error('OBSERVER_WRAPPER_INNER_MISMATCH:'+name);
    const original=descriptor.value;
    const wrapped=buildWrapper(original);
    if(typeof wrapped!=='function'||wrapped===original||observerWrappers.has(wrapped)){
      throw Error('INVALID_OBSERVER_WRAPPER:'+name);
    }
    Object.defineProperty(target,name,{...descriptor,value:wrapped});
    if(Object.getOwnPropertyDescriptor(target,name)?.value!==wrapped){
      throw Error('OBSERVER_WRAPPER_INSTALL_FAILED:'+name);
    }
    if(!seen){seen=new Set();observedTargets.set(target,seen);}
    seen.add(name);
    observerWrappers.set(wrapped,Object.freeze({target,name,original}));
    return {original,wrapped};
  }
  function matchMethod(liveFn,expectedFn,target,name){
    if(liveFn===expectedFn)return true;
    const rec=observerWrappers.get(liveFn);
    return Boolean(rec&&rec.original===expectedFn&&rec.target===target&&rec.name===name);
  }
  // Gen 3 batch W05 (design ruling Q6; V05 section 3 item 6): the readers of the tape's OPTIONAL appended `multihit`
  // bank [2][20] (the engine's ChanceInputs.multihit, bounds MULTIHIT_BOUNDS below, validated whole by validTape) and the
  // per-hit attribution audit. The simulator facts are the ones gpu_engine/multihit.py records (its docstring and
  // tables, :9-112 and :123-173) and the W05 hit loop in transition.py follows; the pinned simulator source itself is
  // not in the repository. Gen 3's loop is data/mods/gen3/scripts.ts tryMoveHit: one accuracy roll before any hit, then
  // for a [2,5] move `sample([2,2,2,3,3,3,4,5])` (:419-420), then per hit i+1 (move.hit, read by multihitIndex): Triple
  // Kick's re-rolled randomChance(accuracy,100) on hits 2-3 (:436-462, a failed roll breaks with no -miss line), getDamage's
  // critical randomChance and randomizer's random(16) (inside the Substitute's onTryPrimaryHit when one takes the hit),
  // the move's surviving secondaries' random(100) (Twineedle's psn only), and the target's contact ability on positive
  // real damage (never on a Substitute hit). Columns, per seat s (the attacker), as multihit.py and the engine read them:
  //   0 the [2,5] sample index (hit count HIT_SAMPLE[v]; the engine's multihit.hit_count reads the same index);
  //   1..6 critical / damage of hits 3, 4, 5 (hit h: 2h-5 critical, 2h-4 damage; hits 1 and 2 keep draws[s][4]/[5] and
  //        effect[s][0]/[1]); 7..8 critical / damage of hit 6, read by Beat Up alone (Gen 3 batch W17: one hit per eligible
  //        party member). A sixth hit of any other move, any other sixth-hit role and a hit beyond 6 are refused
  //        (MULTIHIT_HIT_RANGE): the bank has no sixth-hit accuracy, secondary, contact or sleep column;
  //   9..10 Triple Kick's re-rolled accuracy of hits 2 and 3 (hit 1 keeps draws[s][6]);
  //   11 Twineedle's second-hit secondary (hit 1 keeps secondary[s]);
  //   12..15 the contact ability roll of hits 2..5 (hit 1 keeps phazing[s]; same law: < 20, Effect Spore < 6, its status
  //        [slp,par,psn][v>>1]); 16..19 an Effect Spore sleep's 2 + v on hits 2..5 (hit 1 keeps effect[s][2]).
  // Every column is read at most once per seat per nonce (key multihit:s:column). A tape WITHOUT the bank keeps every
  // earlier coupling; a reader that needs the bank on such a tape is refused (MULTIHIT_STREAM_ABSENT), never defaulted.
  // Attribution (only when the tape carries the bank and the active move is multi-hit, so every earlier tape's audit rows
  // are unchanged): each COUPLED row of that move use carries `hit` (1-based), `move`, the bank `column` when it is one,
  // and on critical / damage rows `substitute` (the roll ran inside the Substitute's onTryPrimaryHit); secondary and
  // contact rows repeat that hit's `substitute`. hitFrame refuses a row for an earlier hit after a later one or one that
  // skips a hit (MULTIHIT_HIT_ORDER), any roll at or after a failed later accuracy roll or beyond the count
  // (MULTIHIT_ROLL_AFTER_STOP), and a second multi-hit use by one seat in one nonce (MULTIHIT_REPEATED_USE). The executed
  // hit count is the highest hit with a damage row, never the sampled count (effect_probe.multihit_attribution).
  const behindSubstitute=()=>new Error().stack.includes('onTryPrimaryHit');
  function hitFrame(b,c,s,hit){
    const move=b.activeMove;let f=mhFrames[s];
    if(f&&f.nonce===c.nonce&&f.move!==move)return unknown('MULTIHIT_REPEATED_USE',{side:s,move:move?.id});
    if(!f||f.nonce!==c.nonce)f=mhFrames[s]={nonce:c.nonce,move,last:0,stop:null,sub:[],
      count:Number.isInteger(move.multihit)?move.multihit:null};
    if(!Number.isInteger(hit)||hit<f.last||hit>f.last+1)return unknown('MULTIHIT_HIT_ORDER',{side:s,hit,last:f.last});
    if((f.stop!==null&&hit>=f.stop)||(f.count!==null&&hit>f.count))
      return unknown('MULTIHIT_ROLL_AFTER_STOP',{side:s,hit,stop:f.stop,count:f.count});
    f.last=hit;return f;
  }
  // The attribution fields of one row (undefined when not attributing). sub: undefined no field; null repeat the hit's
  // recorded Substitute flag; a function records it (behindSubstitute) first.
  function hitTag(b,c,s,hit,extra,sub){
    if(!Array.isArray(c.multihit)||!b.activeMove?.multihit)return undefined;
    const f=hitFrame(b,c,s,hit),tag={hit,move:b.activeMove.id,...extra};
    if(typeof sub==='function')f.sub[hit]=sub();
    if(sub!==undefined)tag.substitute=f.sub[hit]===true;
    return tag;
  }
  function multihitTake(b,c,role,side,column,hit,threshold,extra,sub){
    if(!Array.isArray(c.multihit))return unknown('MULTIHIT_STREAM_ABSENT',{role,side,hit});
    const sixth=MULTIHIT_SIXTH_COLUMNS.includes(column);
    if(!b.activeMove?.multihit||!Number.isInteger(hit)||hit<1||hit>MULTIHIT_BEAT_UP_HITS
      ||(hit>MULTIHIT_MAX_HITS)!==sixth||(sixth&&b.activeMove.id!=='beatup')
      ||!Number.isInteger(column)||column<0||column>=MULTIHIT_BOUNDS.length)
      return unknown('MULTIHIT_HIT_RANGE',{role,side,hit,column});
    return take(c,role,side,c.multihit[side][column],'multihit:'+side+':'+column,threshold,
      hitTag(b,c,side,hit,{column,...extra},sub));
  }
  // tryMoveHit's randomChance(accuracy,100): hit 1 is draws[s][6] as before; Triple Kick's (multiaccuracy) hits 2 and 3
  // read columns 9 and 10. A failed later roll ends the loop with no public miss: no roll of that or a later hit follows.
  function accuracyRoll(b,c,s,n){
    const hit=multihitIndex(b);
    if(b.activeMove?.multiaccuracy&&hit>1){
      const passed=multihitTake(b,c,'accuracy_hit'+hit,s,MULTIHIT_ACCURACY_COLUMNS[hit],hit,n)<n;
      if(!passed)mhFrames[s].stop=hit;
      return passed;
    }
    return take(c,'accuracy',s,c.draws[s][6],undefined,n,hitTag(b,c,s,1))<n;
  }
  // secondaries' random(100): hit 1 is secondary[s] as before; Twineedle's hit 2 reads column 11 (drawn on a Substitute
  // hit too, where the poison cannot land: the row's `substitute` is true). Any other later-hit secondary is refused.
  function secondaryRoll(b,c,s,threshold){
    const hit=multihitIndex(b);
    if(hit>1){
      if(b.activeMove.id!=='twineedle'||hit>2)return unknown('MULTIHIT_SECONDARY',{side:s,hit,move:b.activeMove.id});
      return multihitTake(b,c,'secondary_hit2',s,MULTIHIT_SECONDARY_COLUMN,2,threshold,{},null);
    }
    return take(c,'secondary',s,c.secondary[s],undefined,threshold,hitTag(b,c,s,1,{},null));
  }
  // A contact ability's roll: hit 1 is phazing[s] as before; hit h of a multi-hit move reads column 10 + h.
  function contactRoll(b,c,role,s){
    const hit=multihitIndex(b);
    if(hit>1)return multihitTake(b,c,role+'_hit'+hit,s,hit<=MULTIHIT_MAX_HITS?MULTIHIT_CONTACT_BASE+hit:undefined,hit,
      undefined,{},null);
    return auxiliary(c,role,s,hitTag(b,c,s,1,{},null));
  }
  // The [2,5] count: sample([2,2,2,3,3,3,4,5]) from tryMoveHit on a move whose multihit is a range.
  function countSample(b,items){
    return Array.isArray(b.activeMove?.multihit)&&items.length===MULTIHIT_HIT_SAMPLE.length
      &&items.every((v,i)=>v===MULTIHIT_HIT_SAMPLE[i])&&new Error().stack.includes('tryMoveHit');
  }
  function multihitCount(b,c,s){
    const raw=multihitTake(b,c,'multihit_count',s,0,1,undefined,{count:MULTIHIT_HIT_SAMPLE[c.multihit?.[s]?.[0]]});
    mhFrames[s].count=MULTIHIT_HIT_SAMPLE[raw];return raw;
  }
  // Gen 3 batch W20 (I3): Starf Berry's onEat sample(stats) (data/items.ts:6029-6042), a residual with no acting move, so
  // the seat is the holder's (eatItem's singleEvent('Eat') state target), not seat(this). items is the simulator's own list
  // of stages below +6 in boost-key order; the optional tape field item_pick [2] in [0,60) (W19's ChanceInputs.item_pick)
  // answers items[v % n], as held_extra.consume_pinch_extra. n = 1 still reads it; n = 0 never calls sample.
  function starfPick(b,c,items){
    const holder=b.effectState?.target,s=holder?.side?.n,order=['atk','def','spa','spd','spe'];
    if((s!==0&&s!==1)||!singles(b)||!active(b,holder)||!items.length
      ||items.join()!==order.filter(k=>holder.boosts[k]<6).join())return unknown('ITEM_PICK_CONTEXT',{items});
    if(!Array.isArray(c.item_pick))return unknown('ITEM_PICK_STREAM_ABSENT',{side:s});
    return items[take(c,'item_pick',s,c.item_pick[s])%items.length];
  }
  return Object.freeze({pinnedRevision:()=>pinnedOriginals?.revision??null,installObservedMethod});
}
const NODE_CRYPTO=require('node:crypto');
const INTRINSIC_FN_TO_STRING=Function.prototype.toString;
const INTRINSIC_APPLY=Reflect.apply;
const PINNED_SHOWDOWN_ORIGINALS=Object.freeze({
  '24c80eef':Object.freeze({
    core:Object.freeze({
      comparePriority:'6037e6f1ce0144cd4075a939b5e14f1a9829fc760056a4eda58e0afda57f4015',
      speedSort:'bb743bd89b65e5fa2270d62c2011946312a66bfbabab1f0b1ba923e6943c26bb',
      runEvent:'4d79d4bc71b87c778497652eb0b1ec8cfcf81e902e51b202096d3688f387e5d5',
      fieldEvent:'831eda2173d74fdcd1fce4e5a17febf9436ce265fe224b7b91ad084289f390ba',
      heal:'75d2b2e30f95f52a9adc9847fae763fe92145535416f69ebb0ec0782d9d65ddb',
      queueSort:'ed71f702b6540a564e420c47beeaca7f4da5ea94b0587f82e2133dfd32bbf0a0',
      removeSlotCondition:'99a72915ab35f238bf40d715ad5df1ef1203670664dfe0c6a12589e3d8f3ba6a',
    }),
    moves:Object.freeze({
      pursuit:Object.freeze({
        beforeTurnCallback:'a5a3b15653b70a01b8d97d03406f164c4e6ce4c73ca0b7aa46ea9fb4d892b686',
        moveCondition:'192ef77669232eaf2e757e0b0f2ba739b47c02ed8122c841f33dabb2fb4150f3',
        dexCondition:'caf6d3b0a3357f02b1618a9bc8295d0e9637841a17b176f1e5461b26de870da3',
      }),
      focuspunch:Object.freeze({
        beforeTurnCallback:'545f74252c2c68e0eef833663a1a64997c2f424ed8b102485ed09808d0240d7b',
        moveCondition:'a5f6a91e5cfd8add84a3706a556db77236e1a7a91cb93e46467b7754bdd01b43',
        dexCondition:'626ca21b43eafaffc1efda70068d8fbf95aafec01a012bbee800add533be1c1d',
      }),
      counter:Object.freeze({
        beforeTurnCallback:'1e7ca8d98633912c41d4a2c4ca4829a739a42a3d7328cb134ecfb262373c5362',
        moveCondition:'ced0c8b50f477b6dcf42ced5ebbd0bc8c1e5f3aef971b8df8839f874ca958b55',
        dexCondition:'09edbbd4420c5100cf9903bb24afb79867984791b4a72662a9abae51f8a0a704',
      }),
      mirrorcoat:Object.freeze({
        beforeTurnCallback:'337026e0631c763503a28a7e9d13b2d4f31ac312bad6df6766012cb7a1cb5b4d',
        moveCondition:'f1c7434d9f9d1909468b2b5453c16d79fc58696f7216407a264e7f249988b193',
        dexCondition:'00b66d9657a798cadcf155a93a5bc37c44594972dd1b2386bb6b41f43875c1ae',
      }),
    }),
    abilities:Object.freeze({
      magnetpull:Object.freeze({
        ability:'f6c8b7a722088c483ef2a12e461a5eb24cf6da41081b972e552d1303eb88f148',
        onAnyTrapPokemon:'2d81d02b8604a58a7a605db2898fd18e1cfa6d5c00ef52e6658ab0afc491c8e7',
        onAnyMaybeTrapPokemon:'2b05125440fbe70cf193a2034e63dc7bb7b7b6ccdabbe1d28d494739788d7b98',
      }),
    }),
    wish:Object.freeze({
      condition:'5b544529e233d45a3146c78cda3fde672cb0c4db949bb9f4bf2a1edbcf6bf121',
      onEnd:'8f43feb1254f761b08f8e40b8d82d5de7874a9ddc7577292284ca23cc1b930df',
    }),
  }),
  'f76228a1':Object.freeze({
    core:Object.freeze({
      comparePriority:'6037e6f1ce0144cd4075a939b5e14f1a9829fc760056a4eda58e0afda57f4015',
      speedSort:'bb743bd89b65e5fa2270d62c2011946312a66bfbabab1f0b1ba923e6943c26bb',
      runEvent:'31073834bc7e32183c732d4111665889f50490636f08353a1c821c40e1b5bbed',
      fieldEvent:'5ada727300458c9350861313d56328944a13360b80efba54eca9bcdee979a879',
      heal:'75d2b2e30f95f52a9adc9847fae763fe92145535416f69ebb0ec0782d9d65ddb',
      queueSort:'ed71f702b6540a564e420c47beeaca7f4da5ea94b0587f82e2133dfd32bbf0a0',
      removeSlotCondition:'99a72915ab35f238bf40d715ad5df1ef1203670664dfe0c6a12589e3d8f3ba6a',
    }),
    moves:Object.freeze({
      pursuit:Object.freeze({
        beforeTurnCallback:'0c7f4f29c4f0d038b3f1b6eba99804ef01e62649df629aab1248fac081e785e4',
        moveCondition:'4e1d033c3ae3a324f3f44ecac738e64b51f7e4c3db29b05b786fdeafa7dfb341',
        dexCondition:'b080bb2a3b045666754f248ff3b74db59a4e04385576eef4dc85d5c764481c79',
      }),
      focuspunch:Object.freeze({
        beforeTurnCallback:'545f74252c2c68e0eef833663a1a64997c2f424ed8b102485ed09808d0240d7b',
        moveCondition:'a5f6a91e5cfd8add84a3706a556db77236e1a7a91cb93e46467b7754bdd01b43',
        dexCondition:'3a94bf5c1c81c81a6aa221e31eaf68ad6756d28463987c61191d2ea4646c9f6c',
      }),
      counter:Object.freeze({
        beforeTurnCallback:'1e7ca8d98633912c41d4a2c4ca4829a739a42a3d7328cb134ecfb262373c5362',
        moveCondition:'ced0c8b50f477b6dcf42ced5ebbd0bc8c1e5f3aef971b8df8839f874ca958b55',
        dexCondition:'8522770074021435b150773b4004785b06deb75579dc3da30addbc8785ffc07a',
      }),
      mirrorcoat:Object.freeze({
        beforeTurnCallback:'337026e0631c763503a28a7e9d13b2d4f31ac312bad6df6766012cb7a1cb5b4d',
        moveCondition:'f1c7434d9f9d1909468b2b5453c16d79fc58696f7216407a264e7f249988b193',
        dexCondition:'35af32ecbe0eb4f262a81af635a2c3157aad95a7987d20df21d70b3fd8f5249c',
      }),
    }),
    abilities:Object.freeze({
      magnetpull:Object.freeze({
        ability:'92b121093ee49281b9a4a6f8e7cf8f6d976b3d32615ad1b4141366812c82f5f2',
        onAnyTrapPokemon:'2d81d02b8604a58a7a605db2898fd18e1cfa6d5c00ef52e6658ab0afc491c8e7',
        onAnyMaybeTrapPokemon:'2b05125440fbe70cf193a2034e63dc7bb7b7b6ccdabbe1d28d494739788d7b98',
      }),
    }),
    wish:Object.freeze({
      condition:'2ef6a5b452ad005864823e6d65fdda406aa58bafd70c8ba35dfa761d73f2cf6f',
      onEnd:'8f43feb1254f761b08f8e40b8d82d5de7874a9ddc7577292284ca23cc1b930df',
    }),
  }),
});
// Gen 3 batch W05 (design ruling Q6; frozen layout Q1-Q2): the optional appended `multihit` bank of tape v6 (and of any
// earlier schema, as random_power and residual_ties), the engine's ChanceInputs.multihit [2][20] (gpu_engine/multihit.py
// MULTIHIT_BOUNDS, salt 2645751): bounds 8 | 16 x8 | 100 x3 | 60 x4 | 4 x4. validTape checks both rows and all twenty
// column bounds (integers only, so a float or boolean refuses); an absent bank is valid and keeps every earlier reading.
const MULTIHIT_BOUNDS=Object.freeze([8,16,16,16,16,16,16,16,16,100,100,100,60,60,60,60,4,4,4,4]);
const MULTIHIT_HIT_SAMPLE=Object.freeze([2,2,2,3,3,3,4,5]);   // data/mods/gen3/scripts.ts:420 (multihit.HIT_SAMPLE)
const MULTIHIT_MAX_HITS=5,MULTIHIT_SECONDARY_COLUMN=11,MULTIHIT_CONTACT_BASE=10,MULTIHIT_SLEEP_BASE=14;
// Gen 3 batch W17: Beat Up's sixth hit (critical, damage), the only reader of columns 7 and 8.
const MULTIHIT_BEAT_UP_HITS=6,MULTIHIT_SIXTH_COLUMNS=Object.freeze([7,8]);
const MULTIHIT_ACCURACY_COLUMNS=Object.freeze({2:9,3:10});
function validMultihit(x){
  return Array.isArray(x)&&x.length===2&&x.every(r=>Array.isArray(r)&&r.length===MULTIHIT_BOUNDS.length
    &&r.every((v,i)=>Number.isInteger(v)&&v>=0&&v<MULTIHIT_BOUNDS[i]));
}
// Gen 3 batch W21 (WIRE-RULINGS I4.R5): the optional appended `quick_claw` value (the engine's effective battle-wide draw, -1
// no roll, 0 active) and `held_extra` bank [2][15] (gpu_engine/held_extra.py HELD_EXTRA_BOUNDS, salt 4242640): columns 0-5
// King's Rock hits 1-6, 6-11 Focus Band hits 1-6, 12 delayed impact, 13 confusion self-hit, 14 kick crash. An absent field
// is valid and keeps every earlier reading.
const NO_QUICK_CLAW_ROLL=-1,QUICK_CLAW_BOUND=5,FOCUS_BAND_BASE=5,FOCUS_BAND_DELAYED_COLUMN=12,FOCUS_BAND_CONFUSION_COLUMN=13,FOCUS_BAND_CRASH_COLUMN=14;
const HELD_EXTRA_BOUNDS=Object.freeze([100,100,100,100,100,100,10,10,10,10,10,10,10,10,10]);
module.exports={install,validTape,TAPE_V1,TAPE_V2,TAPE_V3,TAPE_V4,TAPE_V5,TAPE_V6,DRAW_BOUNDS,EFFECT_BOUNDS,MULTIHIT_BOUNDS,HELD_EXTRA_BOUNDS};
