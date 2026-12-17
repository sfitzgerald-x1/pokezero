// Selected Gen 3 source events on authored states, not the 200-game panel.
const path=require('node:path');
const {Battle}=require(path.join(process.argv[2],'dist/sim/battle.js'));
const {Dex}=require(path.join(process.argv[2],'dist/sim/dex.js'));
// Usage: node gpu_secondary_oracle.cjs SHOWDOWN_ROOT MOVEID...
// The caller names the ids (the engine's catalogue keys, in order), so this list cannot lag the engine.
// Every value below is read from the simulator's Gen 3 dex at run time, never from the caller.
const names=process.argv.slice(3);
if(!names.length) {
  process.stderr.write('gpu_secondary_oracle: no move ids given (usage: SHOWDOWN_ROOT MOVEID...)\n');
  process.exit(2);
}
// FIXED membership floor: the catalogue this oracle listed before the caller supplied the ids (gpu_engine/secondary.py
// EFFECTS before Gen 3 batch R1). The caller's ids come from the engine, so deleting one of these engine rows would
// otherwise shrink both sides of the comparison silently. Every one must be named; additions stay free.
const REQUIRED=['rockslide','icebeam','icepunch','thunderbolt','thunderpunch','thunder',
  'bodyslam','sludgebomb','fireblast','flamethrower','firepunch','shadowball','crunch','psychic','sacredfire',
  'headbutt','needlearm','blizzard'];
const missing=REQUIRED.filter(id=>!names.includes(id));
if(missing.length) {
  process.stderr.write(`gpu_secondary_oracle: required catalogue ids missing: ${missing.join(',')}\n`);
  process.exit(2);
}
const dex=Dex.mod('gen3');
// A catalogue row encodes one target-side entry: chance, major status, SpD -1, flinch.
// Anything else in the simulator's entry is listed in `refused` (with the reason) instead of being dropped silently.
const modelled=new Set(['chance','status','volatileStatus','boosts']);
const refused=[];
const catalog=names.map(id=>{
  const move=dex.moves.get(id);
  const all=move.secondaries||[];
  const s=all[0]||{};
  const why=[];
  if(!move.exists||move.id!==id) why.push('not a Showdown move id');
  else if(move.gen>3) why.push(`introduced in gen ${move.gen}`);
  if(all.length!==1) why.push(`${all.length} secondary entries`);
  const extra=Object.keys(s).filter(key=>!modelled.has(key));
  if(extra.length) why.push(`unmodelled keys: ${extra.join(',')}`);
  if(s.volatileStatus&&s.volatileStatus!=='flinch') why.push(`volatileStatus ${s.volatileStatus}`);
  if(s.boosts&&JSON.stringify(s.boosts)!=='{"spd":-1}') why.push(`boosts ${JSON.stringify(s.boosts)}`);
  if(why.length) refused.push({id,why});
  return {id,chance:s.chance??null,status:s.status||'',spd:!!s.boosts?.spd,flinch:s.volatileStatus==='flinch'};
});
function sample(name,options={}) {
  const b=new Battle({formatid:'gen3customgame',seed:[1,2,3,4]});
  for(let i=0;i<2;i++) b.setPlayer(`p${i+1}`,{name:`seat${i}`,team:[
    {species:'Mew',ability:(i?options.target:options.source)||'Run Away',
      moves:['splash'],level:100,item:i?(options.item||''):''},
    {species:'Ditto',ability:'Run Away',moves:['splash'],level:100}]});
  const p=b.p1.active[0],q=b.p2.active[0];
  p.baseMaxhp=p.maxhp=p.hp=q.baseMaxhp=q.maxhp=q.hp=1000;
  q.types=[options.type||'Water'];
  if(options.status) q.setStatus(options.status);
  if(options.sub) {q.addVolatile('substitute');q.volatiles.substitute.hp=1;q.hp=1000;}
  if(options.sun) b.field.setWeather('sunnyday',p,b.dex.moves.get('sunnyday'));
  b.random=(a,z)=>z===undefined && a===100?(options.roll||0):0;
  b.randomizer=x=>x;
  const move=b.dex.getActiveMove(name);move.accuracy=true;move.willCrit=false;
  b.actions.useMove(move,p,q);
  const result={status:q.status,spd:q.boosts.spd,flinch:!!q.volatiles.flinch,
    substitute:!!q.volatiles.substitute,item:q.item};
  b.destroy();return result;
}
const cases={
  flinch:sample('rockslide'),focus:sample('rockslide',{target:'Inner Focus'}),
  dust_status:sample('icebeam',{target:'Shield Dust'}),dust_drop:sample('crunch',{target:'Shield Dust'}),
  clear:sample('crunch',{target:'Clear Body'}),smoke:sample('shadowball',{target:'White Smoke'}),
  limber:sample('bodyslam',{target:'Limber'}),veil:sample('firepunch',{target:'Water Veil'}),
  magma:sample('icebeam',{target:'Magma Armor'}),immunity:sample('sludgebomb',{target:'Immunity'}),
  broken_sub:sample('thunderbolt',{sub:true}),sun:sample('icebeam',{sun:true}),
  suppressed_sun:sample('icebeam',{sun:true,target:'Cloud Nine'}),
  grace:sample('bodyslam',{source:'Serene Grace',roll:55}),ordinary:sample('bodyslam',{roll:55}),
  thaw_burn:sample('firepunch',{status:'frz'}),electric:sample('bodyslam',{type:'Electric'}),
  lum:sample('bodyslam',{item:'Lum Berry'}),ice:sample('icebeam',{type:'Ice'}),
};
process.stdout.write(JSON.stringify({catalog,refused,cases}));
