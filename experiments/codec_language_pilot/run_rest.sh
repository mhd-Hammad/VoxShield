set -e
cd /projects/sandbox/experiments/codec_language_pilot
PY=../venv/bin/python
echo "== $(date +%T) resume antideepfake shard 1/2 (original)"
THREADS=8 $PY score_antideepfake.py --shard 1/2 >> logs/score_antideepfake.log 2>&1
echo "== $(date +%T) normalize"
export COND_DIR=/projects/sandbox/experiments/data/conditions_norm
$PY normalize.py > logs/normalize.log 2>&1
echo "== $(date +%T) codecs on normalized"
$PY make_conditions.py > logs/make_conditions_norm.log 2>&1
echo "== $(date +%T) voxshield on normalized"
$PY score_voxshield.py --out results/scores_voxshield_norm.csv > logs/score_voxshield_norm.log 2>&1
echo "== $(date +%T) antideepfake on normalized (2 shards)"
THREADS=4 $PY score_antideepfake.py --shard 0/2 --out results/scores_antideepfake_norm.csv > logs/score_antideepfake_norm0.log 2>&1 &
THREADS=4 $PY score_antideepfake.py --shard 1/2 --out results/scores_antideepfake_norm.csv > logs/score_antideepfake_norm1.log 2>&1 &
wait
echo "== $(date +%T) ALL DONE"
