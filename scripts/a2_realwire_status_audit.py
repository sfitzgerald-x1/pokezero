"""Audit S-STATUS.token failures on a persisted real-wire run:
1. Re-evaluate stored facts offline against the registered predicates (0364a3f8...) to collect every own and opponent
   S-STATUS.token failure coordinate.
2. Replay the persisted games offline on CPU (no simulator) through production W and P backends, inspecting the ACTUAL
   encoded categorical status token (categorical_ids[token, 1]) in W and P at every failing own and opponent cell,
   and re-evaluating anchors on the post-fix extracted facts.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from gpu_engine import a2_facts
from gpu_engine import a2_manifest
from gpu_engine import a2_realwire as rw
from gpu_engine import a2_replay as rp
from gpu_engine import a2_wire as wire
from gpu_engine import observation_parity_gate as opg


def _token_status_label(view, catalog, tokens_range, species, carry_species, vocab_tokens):
    if view is None:
        return None
    tok = a2_facts.token_of_mon(view, catalog, tokens_range, species, carry_species)
    if tok is None:
        return '<no-token>'
    cat_id = int(np.asarray(view['categorical_ids'])[tok, 1])
    if 0 <= cat_id < len(vocab_tokens):
        return vocab_tokens[cat_id]
    return f'<id:{cat_id}>'


def main(argv=None):
    p = argparse.ArgumentParser(description='Audit S-STATUS.token encoded status in W and P on a persisted real-wire run.')
    p.add_argument('--online', required=True)
    p.add_argument('--pool', required=True)
    p.add_argument('--showdown-root', required=True)
    p.add_argument('--node', required=True)
    p.add_argument('--recipe', required=True)
    p.add_argument('--manifest', required=True)
    p.add_argument('--capabilities', required=True)
    p.add_argument('--capabilities-tree', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)

    import jax
    jax.config.update('jax_enable_x64', False)
    jax.config.update('jax_default_matmul_precision', 'highest')

    root = str(Path(a.showdown_root).resolve())
    for name in ('POKEZERO_ENGINE_SHOWDOWN_ROOT', 'POKEZERO_SHOWDOWN_ROOT', 'SHOWDOWN_ROOT'):
        os.environ[name] = root

    online_dir = Path(a.online)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = a2_manifest.load(a.manifest)
    capabilities, _ = rp._load_capabilities(a.capabilities, a.capabilities_tree)

    # Step 1: Collect all S-STATUS.token failures on the stored (pre-fix) facts.
    pre_own = {}
    pre_opp = {}
    with tempfile.TemporaryDirectory() as td:
        pre_out = Path(td) / 'pre'
        pre_summary = rp.reevaluate_anchors_offline(online_dir, pre_out, manifest=manifest, capabilities=capabilities)
        for line in (pre_out / 'anchors.jsonl').open('r', encoding='utf-8'):
            row = json.loads(line)
            if row.get('status') != 'fail' or row.get('anchor') != 'S-STATUS.token':
                continue
            coord = (row['case'], int(row['step']), int(row['observer']), int(row['side']), int(row['physical']))
            entry = {k: row.get(k) for k in ('case', 'step', 'observer', 'side', 'physical', 'role', 'reason',
                                             'failed', 'expected', 'W', 'P')}
            if row.get('role') == 'own':
                pre_own[coord] = entry
            else:
                pre_opp[coord] = entry

    # Step 2: Replay every game with any failing coordinate (or all 20 games) offline through W & P with fixed a2_facts.
    with np.load(a.pool, allow_pickle=False) as archive:
        metadata = json.loads(archive['metadata_utf8'].tobytes())
    recipe = opg.load_recipe(a.recipe)
    readers = opg.prepare_readers(root, a.node, metadata, recipe)
    vocab_tokens = json.loads(Path(recipe['category_vocabulary']['path']).read_text())['tokens']

    online_games = rp.read_jsonl(online_dir, 'games')
    own_encoded = Counter()
    own_non_none = []
    own_spot_check = None
    opp_encoded_examples = []
    post_status = Counter()
    post_family = Counter()
    post_fail_breakdown = Counter()
    post_failures = []

    for g_entry in online_games:
        idx = int(g_entry['game'])
        case = g_entry['case']
        offline_data = rw._load_offline_game(online_dir, case)
        game = rw.Game(idx, readers, root, a.node, capabilities, None, request_cap=512,
                       manifest=manifest, offline=offline_data)
        # Hook _observe_boundary to inspect the ACTUAL encoded W and P views at pre_own / pre_opp coordinates.
        orig_observe = game._observe_boundary

        def _wrapped(step, battle, sim_requests, owner_lines, *, terminal=False):
            # Capture views by wrapping compare_PW or inspecting right inside a light copy:
            # Instead, call orig_observe and inspect game.w[s].view() / game.p[s] via monkey-patched compare?
            # Even cleaner: inspect right before orig_observe returns by intercepting facts_W / facts_P!
            return orig_observe(step, battle, sim_requests, owner_lines, terminal=terminal)

        # Intercept W and P views cleanly via a lightweight wrapper around a2_facts.facts_W and facts_P.
        captured_views = {}
        orig_fw = a2_facts.facts_W
        from gpu_engine import a2_python_view as pv
        orig_fp = pv.facts_P
        cur_step = [None]

        def _track_fw(state, view, observer, physical_species, catalog, *args, **kwargs):
            captured_views[('W', cur_step[0], observer)] = (view, physical_species)
            return orig_fw(state, view, observer, physical_species, catalog, *args, **kwargs)

        def _track_fp(owner, view, physical_species, catalog, *args, **kwargs):
            captured_views[('P', cur_step[0], owner.owner_side)] = (view, physical_species)
            return orig_fp(owner, view, physical_species, catalog, *args, **kwargs)

        def _step_wrap(step, battle, sim_requests, owner_lines, *, terminal=False):
            cur_step[0] = int(step)
            res = orig_observe(step, battle, sim_requests, owner_lines, terminal=terminal)
            if not terminal:
                for s in (0, 1):
                    wv, phys = captured_views.get(('W', int(step), s), (None, None))
                    pv_view, _ = captured_views.get(('P', int(step), s), (None, None))
                    if phys is None:
                        continue
                    for physical in range(6):
                        coord_own = (case, int(step), s, s, physical)
                        if coord_own in pre_own:
                            sp = phys[s][physical]
                            wl = _token_status_label(wv, readers.catalog, a2_facts.OWN_TOKENS, sp, None, vocab_tokens)
                            pl = _token_status_label(pv_view, readers.catalog, a2_facts.OWN_TOKENS, sp, None, vocab_tokens)
                            own_encoded[(wl, pl)] += 1
                            if wl != 'status:none' or pl != 'status:none':
                                if len(own_non_none) < 16:
                                    own_non_none.append(dict(coord=list(coord_own), species=sp, w_token=wl, p_token=pl))
                            if coord_own == ('realwire:81000', 29, 0, 0, 5):
                                own_spot_check = dict(coord=list(coord_own), species=sp, w_token=wl, p_token=pl,
                                                      pre_fact=pre_own[coord_own])
                        coord_opp = (case, int(step), s, 1 - s, physical)
                        if coord_opp in pre_opp:
                            sp = phys[1 - s][physical]
                            wl = _token_status_label(wv, readers.catalog, a2_facts.OPP_TOKENS, sp, None, vocab_tokens)
                            pl = _token_status_label(pv_view, readers.catalog, a2_facts.OPP_TOKENS, sp, None, vocab_tokens)
                            opp_encoded_examples.append(dict(pre_opp[coord_opp], species=sp, w_token=wl, p_token=pl))
            return res

        a2_facts.facts_W = _track_fw
        pv.facts_P = _track_fp
        game._observe_boundary = _step_wrap
        try:
            game.run()
        finally:
            a2_facts.facts_W = orig_fw
            pv.facts_P = orig_fp
            game.close()

        for arow in game.anchor_rows:
            jrow = arow if isinstance(arow, dict) else dict(arow)
            st = jrow.get('status')
            fam = str(jrow.get('anchor') or '').split('.')[0]
            post_status[st] += 1
            post_family[f'{fam}:{st}'] += 1
            if st == 'fail':
                post_fail_breakdown[(jrow.get('anchor'), jrow.get('role'), jrow.get('reason'),
                                     tuple(jrow.get('failed') or ()))] += 1
                if len(post_failures) < 64:
                    post_failures.append({k: jrow.get(k) for k in ('case', 'step', 'anchor', 'role', 'observer',
                                                                   'side', 'physical', 'key', 'reason', 'failed',
                                                                   'expected', 'W', 'P') if k in jrow})

    report = dict(
        pre_fix_own_fails=len(pre_own),
        pre_fix_opp_fails=len(pre_opp),
        own_encoded_token_counts={f'{k[0]} / {k[1]}': v for k, v in sorted(own_encoded.items())},
        own_encoded_non_none=own_non_none,
        own_spot_check_81000_29=own_spot_check,
        opp_encoded_all=opp_encoded_examples,
        post_fix_status_counts=dict(sorted(post_status.items())),
        post_fix_family_counts=dict(sorted(post_family.items())),
        post_fix_fail_count=int(post_status.get('fail', 0)),
        post_fix_fail_breakdown=[dict(anchor=k[0], role=k[1], reason=k[2], failed=list(k[3]), cells=n)
                                 for k, n in post_fail_breakdown.most_common()],
        post_fix_failures=post_failures,
    )
    (out_dir / 'status_audit.json').write_text(json.dumps(report, indent=1, sort_keys=True) + '\n')
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
