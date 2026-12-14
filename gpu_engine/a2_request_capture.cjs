// Preload for effect_probe.cjs (node -r ./a2_request_capture.cjs effect_probe.cjs ROOT), diagnostic only.
// Adds `requests` to each start/step reply: per battle, each side's current request as [side, request JSON], the
// object the simulator's makeRequest stores in side.activeRequest and a player stream sends after `|request|`
// (sim/side.ts emitRequest, called from sim/battle.ts sendUpdates). The probe drives Battle directly and never calls
// sendUpdates, so the request is read from the side. No battle state, log or PRNG is touched.
const Module = require('node:module');
const load = Module._load;
let registered = [], current = [];

function requests(battle) {
  return battle.sides.filter(side => side.activeRequest).map(side => [side.n, JSON.stringify(side.activeRequest)]);
}

Module._load = function (request, parent, isMain) {
  const out = load.apply(this, arguments);
  // Only the probe's own top-level requires: by then the simulator module is fully initialised (an export read during
  // the simulator's internal circular requires would throw).
  if (!parent || !String(parent.filename || '').endsWith('effect_probe.cjs')) return out;
  if (out && out.Battle && out.Battle.prototype && out.Battle.prototype.setPlayer && !out.Battle.prototype.pzCapture) {
    const setPlayer = out.Battle.prototype.setPlayer;
    out.Battle.prototype.setPlayer = function (slot, ...rest) {
      if (!this.pzRegistered) {this.pzRegistered = true; registered.push(this);}
      return setPlayer.call(this, slot, ...rest);
    };
    out.Battle.prototype.pzCapture = true;
  }
  return out;
};

const write = process.stdout.write.bind(process.stdout);
process.stdout.write = function (chunk, ...rest) {
  try {
    const value = JSON.parse(String(chunk));
    if (value && value.ok && Array.isArray(value.snapshots)) {
      current = registered; registered = [];
      value.requests = current.map(requests);
      chunk = JSON.stringify(value) + '\n';
    } else if (value && value.ok && Array.isArray(value.results)) {
      value.requests = current.map((b, i) => value.results[i] ? requests(b) : null);
      chunk = JSON.stringify(value) + '\n';
    }
  } catch (e) { /* not a reply line */ }
  return write(chunk, ...rest);
};
