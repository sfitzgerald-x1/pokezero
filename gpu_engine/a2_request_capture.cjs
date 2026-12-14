// Preload for effect_probe.cjs (node -r ./a2_request_capture.cjs effect_probe.cjs ROOT), diagnostic only.
// Adds `requests` to each start/step reply: per battle, the [side, request JSON] pairs the simulator emitted since the
// previous reply (sim/side.ts emitRequest, the text a player's stream carries after `|request|`). No battle state,
// log or PRNG is touched.
const Module = require('node:module');
const load = Module._load;
let registered = [], current = [];

function take(battle) {
  const out = battle.pzRequests || [];
  battle.pzRequests = [];
  return out;
}

Module._load = function (request, parent, isMain) {
  const out = load.apply(this, arguments);
  // Only the probe's own top-level requires: by then the simulator module is fully initialised (an export read during
  // the simulator's internal circular requires would throw).
  if (!parent || !String(parent.filename || '').endsWith('effect_probe.cjs')) return out;
  if (out && out.Side && out.Side.prototype && out.Side.prototype.emitRequest && !out.Side.prototype.pzCapture) {
    const emit = out.Side.prototype.emitRequest;
    out.Side.prototype.emitRequest = function (update, ...rest) {
      const result = emit.call(this, update, ...rest);
      (this.battle.pzRequests = this.battle.pzRequests || []).push([this.n, JSON.stringify(this.activeRequest || update)]);
      return result;
    };
    out.Side.prototype.pzCapture = true;
  }
  if (out && out.Battle && out.Battle.prototype && out.Battle.prototype.setPlayer && !out.Battle.prototype.pzCapture) {
    const setPlayer = out.Battle.prototype.setPlayer;
    out.Battle.prototype.setPlayer = function (slot, ...rest) {
      if (!this.pzRegistered) {this.pzRegistered = true; this.pzRequests = []; registered.push(this);}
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
      value.requests = current.map(take);
      chunk = JSON.stringify(value) + '\n';
    } else if (value && value.ok && Array.isArray(value.results)) {
      value.requests = current.map((b, i) => value.results[i] ? take(b) : null);
      chunk = JSON.stringify(value) + '\n';
    }
  } catch (e) { /* not a reply line */ }
  return write(chunk, ...rest);
};
