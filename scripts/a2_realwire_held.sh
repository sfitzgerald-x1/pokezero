#!/bin/sh
# One shard of the real-wire observation leg on a held CPU runner (run from the unpacked source archive).
# usage: scripts/a2_realwire_held.sh SOURCE_COMMIT FIRST:LAST OUT [extra driver arguments]
# Environment: POKEZERO_ENGINE_SHOWDOWN_ROOT (the 24c80eef checkout), A_NODE (node binary), and optionally
# A2_RECIPE_LAW: the recipe's set_posterior_law, 3 (default, the qualified recipe) or none (development only);
# A2_DEV_SOURCE=from-root: development only, the simulator root's own randbat source (MISMATCH);
# A2_SET_SOURCE_ROOT: the verified sets-24c80eef checkout (the recipe's set_source.root; the mechanics root is unchanged).
set -eu
COMMIT=$1; GAMES=$2; OUT=$3; shift 3
WORK=$(mktemp -d)
mkdir -p "$WORK/bin"
# The archive carries no git metadata: the source tree is named by the commit it was archived from. A real git, where
# the pod has one, still answers for any checkout that has git metadata (the verified mechanics checkout).
REAL_GIT=$(command -v git || true)
cat > "$WORK/bin/git" <<EOF
#!/bin/sh
if [ -n "$REAL_GIT" ] && [ "\$1" = "-C" ] && [ -e "\$2/.git" ]; then exec "$REAL_GIT" "\$@"; fi
echo $COMMIT
EOF
chmod +x "$WORK/bin/git"
export PATH="$WORK/bin:$PATH" A2_SOURCE_COMMIT="$COMMIT"
SD=$POKEZERO_ENGINE_SHOWDOWN_ROOT
# Every Showdown root variable names the run's December checkout for every process this script starts.
export POKEZERO_SHOWDOWN_ROOT="$SD" SHOWDOWN_ROOT="$SD"
# Pool metadata only (vocabulary and tables for the reader construction); no pool team is played.
python -B -m gpu_engine.team_pool --showdown-root "$SD" --source-commit-label 24c80eefdadc02bbcac1d3a3e69c9f89dad244f7 \
  --node "$A_NODE" --teams 8 --seed-start 3508020000 --out "$WORK/pool.npz" > "$WORK/pool.log" 2>&1
python -B - "$SD" "$WORK" "${A2_RECIPE_LAW:-3}" "${A2_DEV_SOURCE:-}" "${A2_SET_SOURCE_ROOT:-}" <<'PY'
import hashlib, json, sys
from pokezero.randbat_vocab import gen3_category_vocabulary
root, work, law, dev, set_root = sys.argv[1:6]
law = None if law == 'none' else int(law)
if set_root:
    # the set-source lineage's vocabulary: the declared checkout's set list, the mechanics checkout's dex
    from pokezero import set_source
    v = set_source.category_vocabulary(set_root, root)
else:
    v = gen3_category_vocabulary(root, include_feature_pack_v4=True)
blob = json.dumps(dict(tokens=list(v.tokens), oov_buckets=v.oov_buckets, aliases=dict(v.aliases))).encode()
open(work + '/vocab.json', 'wb').write(blob)
sha = hashlib.sha256(blob).hexdigest()
recipe = dict(self_moves=True, set_posterior_law=law, learner='selfplay',
              category_vocabulary=dict(path=work + '/vocab.json', sha256=sha))
if dev:
    recipe['development_source'] = dev           # development only: the simulator root's own source (MISMATCH)
if set_root:
    recipe.update(set_source='sets-24c80eef', set_source_root=set_root,
                  mechanics_revision='24c80eefdadc02bbcac1d3a3e69c9f89dad244f7')
json.dump(recipe, open(work + '/recipe.json', 'w'))
print('vocabulary rows', len(v.tokens), 'sha256', sha)
PY
python -B -m gpu_engine.a2_realwire --games "$GAMES" --pool "$WORK/pool.npz" --showdown-root "$SD" --node "$A_NODE" \
  --recipe "$WORK/recipe.json" --capabilities a2_inputs/reader_capabilities.json --out "$OUT" "$@"
cp "$WORK/recipe.json" "$WORK/vocab.json" "$OUT/"
