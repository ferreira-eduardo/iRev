#!/usr/bin/env bash
set -u -o pipefail
cd "$(dirname "$0")"

PY=.venv/bin/python
N_JOBS=${N_JOBS:-2}
SELECTION=${SELECTION:-ndcg}
#Tune_Imdb_data Tune_Rotten_Tomatoes_data Tune_Amazon_data  finished
DATASETS=(Tune_Video_Games_data Tune_Yelp_Philadelphia_data)

# Paper baselines (ConvMF, DAML, DeepCoNN, KANN, LETTER, TARMF, LightGCN) + added CF baselines.
MODELS=(EASE MultiDAE MultiVAE TARMF LETTER LightGCN MAGCL)

# model -> max epochs / patience. Patience counts validation checks: main.py validates every
# epoch, and every 10 epochs for the graph models (LightGCN, MAGCL, RLMRec).
declare -A OPTS=(
    [LETTER]="--num_epochs=10 --patience=3"       # grid 72  -> 30 TPE
    [TARMF]="--num_epochs=10 --patience=3"        # grid 3   -> exhaustive
    [LightGCN]="--num_epochs=1000 --patience=5 --n_trials=10"   # grid 48  -> 10 TPE
#    [RLMRec]="--num_epochs=1000 --patience=5"     # grid 27  -> exhaustive
    [MultiVAE]="--num_epochs=200 --patience=200 --n_trials=10 "  # grid 18  -> exhaustive
    [MultiDAE]="--num_epochs=200 --patience=200"  # grid 6   -> exhaustive
    [EASE]="--num_epochs=1"                       # grid 9   -> exhaustive, closed form
    [MAGCL]="--num_epochs=1000 --patience=5 --n_trials=7"      # grid 18  -> 10 TPE
)

# Inputs each model needs in <dataset dir>/train (built from the tuning train split only).
declare -A NEEDS=(
#    [RLMRec]="rlmrec_user_prf_emb.npy rlmrec_item_prf_emb.npy"
    [MAGCL]="magcl_user_graph.npz magcl_item_graph.npz"
    [LETTER]="letter_user_review_emb.npy letter_item_review_emb.npy"
#    [KANN]="kann_user_entities.npy kann_item_entities.npy"
)

sel_d=(); sel_m=()
for a in "$@"; do
    if [[ $a == Tune_* ]]; then sel_d+=("$a"); else sel_m+=("$a"); fi
done
[ ${#sel_d[@]} -gt 0 ] && DATASETS=("${sel_d[@]}")
[ ${#sel_m[@]} -gt 0 ] && MODELS=("${sel_m[@]}")

mkdir -p logs/grid_tune
failed=()
for ds in "${DATASETS[@]}"; do
    dir=dataset/$(echo "$ds" | sed 's/_data$//' | tr 'A-Z' 'a-z')_data
    for m in "${MODELS[@]}"; do
        if [ -z "${OPTS[$m]:-}" ]; then
            echo "!! unknown model $m"; failed+=("$ds/$m:unknown"); continue
        fi
        missing=""
        for f in ${NEEDS[$m]:-}; do
            [ -f "$dir/train/$f" ] || missing+=" $f"
        done
        if [ -n "$missing" ]; then
            echo "!! MISSING INPUTS $ds $m:$missing (in $dir/train)"; failed+=("$ds/$m:inputs"); continue
        fi

        log=logs/grid_tune/${ds}_${m}_${SELECTION}.log
        echo "== $ds $m ($(date '+%F %T')) -> $log"
        if $PY grid_search.py --model="$m" --dataset="$ds" --selection="$SELECTION" \
               --n_jobs="$N_JOBS" ${OPTS[$m]} > "$log" 2>&1; then
            grep "BEST" "$log" | tail -1
        else
            echo "!! FAILED $ds $m (see $log)"; failed+=("$ds/$m:run")
        fi
    done
done

echo "== done ($(date '+%F %T'))"
if [ ${#failed[@]} -gt 0 ]; then
    echo "!! ${#failed[@]} model/dataset pairs did not finish: ${failed[*]}"
    exit 1
fi