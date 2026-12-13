"""Forced-switch harness for the local websocket client (pokezero.websocket_owning): drives the REAL client, live, through
both outcomes of a maybe-trapped switch on a LOCAL Showdown server, and plays every game on to its terminal.

Two clients play each game on one local server (loopback only, --no-security; no account, no credentials):
- Client A plays with maybe-trapped switches ON (`maybe_trapped_switches=True`) and leads a grounded Snorlax (Blissey on
  the bench); its policy is deterministic: on the first decision of a game at which a switch is legal it switches (the
  first legal switch), otherwise it plays the first legal move (also when it re-decides after a refused switch).
- Client B leads a Dugtrio, so A's first request says maybeTrapped (an unrevealed Dugtrio may have Arena Trap), and
  plays the first legal move.
Two matchups (the formats the raw-client probes established):
- `refused`: gen3ou, Dugtrio with Arena Trap. The server refuses A's switch (the trapped error, then the request re-sent
  with `trapped: true`); A re-decides among its moves and the game goes on.
- `accepted`: gen3ubers, Dugtrio with Sand Veil (banned in gen3ou). The server accepts A's switch silently; the next
  battle event confirms it.

The actors are the real `LiveProtocolActor` (its tentative switch, retry, confirm and abandon logic), with a deterministic
policy and a protocol-only backend (it records what it is fed and takes the legal mask from the request; no encoder or
model): the v5 owning actor refuses a policy override (its provider-drift check), and its encoder is built for random
battles. Records per game: the client's game record (sends, counters including tentative switches, trapped rejections,
retries and confirmations, the close receipt, the terminal) and every frame client A received (the wire trace).

    python scripts/websocket_forced_switch.py --url ws://127.0.0.1:8000/showdown/websocket --matchup refused --games 2 --out DIR
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

from pokezero import websocket_owning as ws  # noqa: E402
from pokezero.live_protocol_actor import (ActorContract, LiveProtocolActor, OwnedProvider, RawPolicy, SHAPES,  # noqa: E402
                                          _request_targets)
from pokezero.policy import PolicyDecision  # noqa: E402
from pokezero.showdown import _legal_action_mask  # noqa: E402

TEAM_A = ('Snorlax|snorlax||thickfat|bodyslam,rest|Adamant|252,252,4,,,|||||]'
          'Blissey|blissey||naturalcure|seismictoss,softboiled|Calm|252,,4,,252,|||||')
MATCHUPS = dict(
    refused=dict(format='gen3ou', ability='arenatrap', outcome='refused'),
    accepted=dict(format='gen3ubers', ability='sandveil', outcome='accepted'),
)


def team_b(ability: str) -> str:
    # Two Pokemon: the actor's protocol parser requires a team of at least two.
    return (f'Dugtrio|dugtrio||{ability}|earthquake,slash|Jolly|,252,4,,,252|||||]'
            'Raticate|raticate||guts|return,quickattack|Jolly|,252,4,,,252|||||')


class ProtocolBackend(OwnedProvider):
    """No encoder: records the lines the actor feeds it, and encodes only the request's legal mask."""

    def __init__(self, contract, fed):
        super().__init__(contract)
        self.fed = fed

    def ingest(self, lines):
        self.fed.append(tuple(lines))

    def encode(self, snapshot):
        import numpy as np
        packet = json.loads(snapshot.own_request_line[len('|request|'):])
        arrays = {k: np.zeros(s, np.float32 if k == 'numeric_features' else bool if k.endswith('mask') else np.int32)
                  for k, s in SHAPES.items()}
        arrays['attention_mask'][:] = True
        arrays['legal_action_mask'][:] = _legal_action_mask(packet)
        return arrays, _request_targets(packet)


def forcing_select(log):
    """A per-game policy: the first legal switch at the first decision where one is legal, then the first legal move."""
    state = dict(switched=False)

    def select(observation, *, rng):
        legal = observation.legal_action_mask
        if not state['switched'] and any(legal[4:]):
            state['switched'] = True
            action = next(a for a in range(4, 9) if legal[a])
        else:
            action = next((a for a in range(4) if legal[a]), None)
            if action is None:
                action = legal.index(True)
        log.append(action)
        return PolicyDecision(action, 'forced-switch-harness')
    return select


def first_move_select(observation, *, rng):
    legal = observation.legal_action_mask
    return PolicyDecision(next((a for a in range(4) if legal[a]), legal.index(True)), 'forced-switch-harness')


def build_actor(*, forcing: bool, fed: list, choices: list):
    def policy_factory(contract):
        return RawPolicy(contract, forcing_select(choices) if forcing else first_move_select, lambda: None)
    return LiveProtocolActor(ActorContract.champion(), backend_factory=lambda c, **kw: ProtocolBackend(c, fed),
                             policy_factory=policy_factory, allow_maybe_trapped_switches=forcing)


def run(url: str, matchup: str, *, games: int = 1, names=('pzforceda', 'pzforcedb'), budget: float = 600.,
        on_frame=None) -> dict:
    """Play `games` games of `matchup` on the local server at `url`; return the records, the wire trace of client A and
    what each actor's backend was fed."""
    spec = MATCHUPS[matchup]
    fed_a, fed_b, choices_a = [], [], []
    actor_a = build_actor(forcing=True, fed=fed_a, choices=choices_a)
    actor_b = build_actor(forcing=False, fed=fed_b, choices=[])
    records, trace = {'a': [], 'b': []}, []
    lock = threading.Lock()   # one decision at a time across the two actors (as the gates' shared model)

    def decide_for(actor):
        def decide(snapshot, rng):
            with lock:
                actor.decide(snapshot, rng=rng)
                return actor.choice(snapshot)
        return decide

    def retry_for(actor):
        def retry(snapshot, rng):
            with lock:
                return actor.retry_trapped_switch(snapshot, rng=rng)
        return retry

    def opener_a(numerics, port, path):
        inner = ws._open_websocket(numerics, port, path)

        class Traced:
            def send(self, text):
                trace.append(dict(at=time.monotonic(), sent=text))
                inner.send(text)

            def recv(self, timeout=None):
                raw = inner.recv(timeout=timeout)
                trace.append(dict(at=time.monotonic(), frame=raw))
                if on_frame is not None:
                    on_frame(raw)
                return raw

            def close(self):
                inner.close()
        return Traced()

    common = dict(websocket_url=url, games=games, battle_format=spec['format'])
    a = ws.WebsocketOwningClient(actor_a, username=names[0], opponent=names[1], mode='accept', team=TEAM_A,
                                 on_game=lambda r: records['a'].append(r.to_dict()), decide=decide_for(actor_a),
                                 retry=retry_for(actor_a), maybe_trapped_switches=True, battle_tag=matchup, **common)
    b = ws.WebsocketOwningClient(actor_b, username=names[1], opponent=names[0], mode='challenge', team=team_b(spec['ability']),
                                 on_game=lambda r: records['b'].append(r.to_dict()), decide=decide_for(actor_b),
                                 retry=retry_for(actor_b), stream_start=500, battle_tag=matchup, **common)
    errors = []

    def runner(client, opener, tag):
        try:
            client._run(opener) if opener is not None else client.run()
        except BaseException as error:
            errors.append(f'{tag}: {error!r}'[:500])
    ta = threading.Thread(target=runner, args=(a, opener_a, 'A'), daemon=True)
    ta.start()
    for _ in range(600):
        if a.named:
            break
        time.sleep(.1)
    tb = threading.Thread(target=runner, args=(b, None, 'B'), daemon=True)
    tb.start()
    deadline = time.monotonic() + budget
    for t in (ta, tb):
        t.join(max(0., deadline - time.monotonic()))
    for c in (a, b):
        if c.game is not None and c.game['record'].status == 'RUNNING':
            c.stop_cause = ('budget', 'the harness budget ended')
            c.finished = True
    for t in (ta, tb):
        t.join(60)
    return dict(matchup=matchup, format=spec['format'], ability=spec['ability'], expected_outcome=spec['outcome'],
                records=records, trace=trace, choices_a=choices_a, fed_a=[list(x) for x in fed_a], errors=errors,
                clients_not_returned=sum(t.is_alive() for t in (ta, tb)), refusals=dict(a=dict(a.refusals), b=dict(b.refusals)))


def summarize(result: dict) -> dict:
    """Per game of client A: status, cause, terminal, close receipt, the counts of the maybe-trapped state, the sends
    (kind, rqid, choice), whether the trapped error reached the backend, and what B recorded."""
    out = []
    for r in result['records']['a']:
        c = r['counts']
        out.append(dict(room=r['room'], status=r['status'], cause=r['cause'], terminal=r['terminal'], winner=r['winner'],
                        close=r['close'], sends=[(s['kind'], s['rqid'], s['choice']) for s in r['sends']],
                        tentative_switches=c.get('tentative_switches', 0), trapped_rejections=c.get('trapped_rejections', 0),
                        trapped_retries=c.get('trapped_retries', 0), confirmed_choices=c.get('confirmed_choices', 0),
                        abandoned_choices=c.get('abandoned_choices', 0), choices_sent=len(r['sends'])))
    error_fed = sum(1 for lines in result['fed_a'] for line in lines if line == ws.TRAPPED_SWITCH_ERROR)
    return dict(matchup=result['matchup'], format=result['format'], expected_outcome=result['expected_outcome'], games_a=out,
                games_b=[dict(status=r['status'], cause=r['cause'], close=r['close'], choices_sent=len(r['sends']))
                         for r in result['records']['b']],
                trapped_error_fed_to_backend=error_fed, errors=result['errors'],
                clients_not_returned=result['clients_not_returned'], refusals=result['refusals'])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--url', required=True, help='a LOCAL server: ws://127.0.0.1:PORT/showdown/websocket')
    p.add_argument('--matchup', choices=sorted(MATCHUPS), required=True)
    p.add_argument('--games', type=int, default=1)
    p.add_argument('--budget', type=float, default=600.)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args(argv)
    result = run(args.url, args.matchup, games=args.games, budget=args.budget)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f'trace-{args.matchup}.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in result['trace']))
    summary = summarize(result)
    (args.out / f'summary-{args.matchup}.json').write_text(json.dumps(summary, indent=1) + '\n')
    (args.out / f'records-{args.matchup}.json').write_text(json.dumps(result['records'], indent=1, default=str) + '\n')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
