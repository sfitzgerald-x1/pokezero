// Authored real Gen3 move/entry boundaries, not scientific games or roster replay.
const path=require('node:path');
const {execFileSync}=require('node:child_process');
const root=process.argv[2];
const full=process.argv.includes('--full');
const {Battle}=require(path.join(root,'dist/sim/battle.js'));
function snap(b,orig,incoming){
  const slotOf=p=>(p&&p.side&&orig[p.side.n])?orig[p.side.n].indexOf(p):null;
  return {
    turn:b.turn,ended:b.ended,
    activeSlots:b.sides.map((s,i)=>orig[i].indexOf(s.active[0])),
    activeIsIncoming:b.sides.map((s,i)=>s.active[0]===incoming[i]),
    partyHp:orig.map(team=>team.map(p=>p.hp)),
    partyStatus:orig.map(team=>team.map(p=>p.status)),
    incomingHp:incoming.map(p=>p.hp),
    requested:b.sides.map(s=>s.activeRequest?.forceSwitch?.[0]===true),
    wait:b.sides.map(s=>s.activeRequest?.wait===true),
    queue:b.queue.list.map(a=>({
      choice:a.choice,side:a.side?a.side.n:null,
      pokemonSlot:slotOf(a.pokemon),targetSlot:slotOf(a.target),
      order:a.order??null,priority:a.priority??null,speed:a.speed??null,
    })),
  };
}
const rows=[];
for(const hazardSide of [0,1])for(const layers of [0,1,2,3])for(const terminal of [false,true])for(const late of [false,true]){
  if((!layers&&terminal)||(!layers&&late))continue;
  const b=new Battle({formatid:'gen3customgame',seed:[1,2,3,4]});
  for(let side=0;side<2;side++)b.setPlayer(`p${side+1}`,{name:`seat${side}`,team:[
    {species:side===0?'Electrode':'Snorlax',moves:[side===0?'Explosion':'Body Slam'],level:100},
    {species:'Swampert',ability:'Torrent',moves:['Protect'],level:100,item:'Leftovers'},
    {species:'Swampert',ability:'Torrent',moves:['Protect'],level:100}]});
  const orig=b.sides.map(s=>s.pokemon.slice());
  const old=orig.map(t=>t[0]),incoming=orig.map(t=>t[1]),later=orig.map(t=>t[2]);
  for(let side=0;side<2;side++)for(const p of orig[side]){
    p.baseMaxhp=p.maxhp=p.hp=1000;p.types=['Normal'];
    for(const key of Object.keys(p.storedStats))p.storedStats[key]=200;
    p.storedStats.spe=side===0?301:101;p.updateSpeed();
  }
  for(let side=0;side<2;side++){
    old[side].hp=1;incoming[side].hp=800;
    // Showdown 24c80eef sim/pokemon.ts:1714 refuses setStatus on an inactive bench Pokemon;
    // on f76228a1 sim/pokemon.ts:1691 the first call succeeds directly (no-op fallback).
    if(!incoming[side].setStatus('psn')){
      incoming[side].isActive=true;
      const ok=incoming[side].setStatus('psn');
      incoming[side].isActive=false;
      if(!ok)throw new Error(`setStatus('psn') refused on side ${side}`);
    }
    if(incoming[side].status!=='psn')throw new Error(`expected psn status on side ${side}`);
    incoming[side].storedStats.spe=(side===hazardSide)!==late?401:201;incoming[side].updateSpeed();
  }
  if(layers){
    for(let n=0;n<layers;n++)b.sides[hazardSide].addSideCondition('spikes',old[1-hazardSide],b.dex.moves.get('spikes'));
    if(late)for(let n=0;n<layers;n++)b.sides[1-hazardSide].addSideCondition('spikes',old[hazardSide],b.dex.moves.get('spikes'));
    incoming[hazardSide].hp=[0,125,166,250][layers];incoming[hazardSide].item='';
  }
  // Showdown 24c80eef sim/battle.ts:2578 renamed f76228a1 sim/battle.ts:2548 faintMessages to resolveFaints.
  if(terminal){later[hazardSide].faint();(b.resolveFaints||b.faintMessages).call(b);}
  b.choose('p1','move 1');b.choose('p2','move 1');
  const requested=b.sides.map(s=>s.activeRequest?.forceSwitch?.[0]===true);
  const afterExplosion=full?snap(b,orig,incoming):null;
  b.choose('p1','switch 2');b.choose('p2','switch 2');
  const first=full?snap(b,orig,incoming):{activeIsIncoming:b.sides.map((s,i)=>s.active[0]===incoming[i]),
    hp:incoming.map(p=>p.hp),requested:b.sides.map(s=>s.activeRequest?.forceSwitch?.[0]===true),ended:b.ended};
  let afterChain=null;
  if(layers&&!terminal){
    const idx=b.sides[hazardSide].pokemon.indexOf(later[hazardSide])+1;
    b.choose(`p${hazardSide+1}`,`switch ${idx}`);
    afterChain=full?snap(b,orig,incoming):{hp:b.sides.map(s=>s.active[0].hp),ended:b.ended,
      requested:b.sides.map(s=>s.activeRequest?.forceSwitch?.[0]===true)};
  }
  if(full){
    const log=b.log.filter(line=>!line.startsWith('|t:|'));
    rows.push({hazardSide,layers,terminal,late,afterExplosion,first,afterChain,log});
  }else{
    rows.push({hazardSide,layers,terminal,late,requested,first,afterChain});
  }
  b.destroy();
}
if(full){
  const head=execFileSync('git',['-C',root,'rev-parse','HEAD'],{encoding:'utf8'}).trim();
  process.stdout.write(JSON.stringify({
    schema:'pokezero.faint-replacement-recording.v2',
    scientific_measurement:false,
    seed:[1,2,3,4],
    formatid:'gen3customgame',
    showdown_head:head,
    rows,
  },null,2)+'\n');
}else{
  process.stdout.write(JSON.stringify({scientific_measurement:false,rows}));
}
