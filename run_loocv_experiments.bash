#!/usr/bin/env bash

set -uo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1

PY=.venv/bin/python
ENC_PY=~/PycharmProjects/ghc2f/.venv/bin/python   # has transformers / sentence-transformers
SEED=23
FOLDS=(0 1 2 3 4)
DATASETS=(rotten_tomatoes imdb video_games yelp_philadelphia amazon)   # small first
[ $# -gt 0 ] && DATASETS=("$@")
LIGHT_MODELS=(EASE MultiDAE MultiVAE LightGCN LETTER)

LOG_DIR=logs/loocv
FAILED_FILE=$LOG_DIR/failed.txt
mkdir -p "$LOG_DIR"
: > "$FAILED_FILE"
export OMP_NUM_THREADS=6   # 7 jobs x 6 threads ~ 48 cores

# rotten_tomatoes -> Tune_Rotten_Tomatoes_data (the config class and the tuned params use this name)
tune_name() {
  local cap
  cap=$(echo "$1" | sed -E 's/(^|_)([a-z])/\1\u\2/g')
  echo "Tune_${cap}_data"
}

# ---------------------------------------------------------------------------
# one training run: dataset, model, fold
# ---------------------------------------------------------------------------
run() {
  local name=$1 model=$2 k=$3
  local out="results_ghcf/$name/fold_$k"
  local log="$LOG_DIR/${name}_fold${k}_${model}.log"
  if [ -f "$out/${model}_seed${SEED}.csv" ]; then
    echo "[skip] $name fold_$k $model"
    return
  fi
  echo "[start $(date +%T)] $name fold_$k $model -> $log"
  if $PY finalize_best_hyperparams.py --model="$model" --dataset="$(tune_name "$name")" \
       --sampler=ndcg --selection=ndcg --seeds="[$SEED]" --emb_opt="loocv_fold$k" \
       --setting_path="${name}_loocv_data" --fold_idx="$k" \
       --results_dir="$out" --checkpoint_dir="checkpoints/loocv_ghcf/$name/fold_$k" \
       > "$log" 2>&1; then
    echo "[done  $(date +%T)] $name fold_$k $model"
  else
    echo "[FAIL  $(date +%T)] $name fold_$k $model (see $log)"
    echo "$name fold_$k $model" >> "$FAILED_FILE"
  fi
}

# ---------------------------------------------------------------------------
# inputs the LOOCV build does not make (skipped when already there)
# ---------------------------------------------------------------------------
prepare() {
  local name=$1 tune k n
  tune=$(tune_name "$name")

  # LETTER review embeddings + MAGCL review graphs (one encoding per dataset, then per fold)
  if [ ! -f "dataset/${name}_loocv_data/fold_4/train/magcl_item_graph.npz" ]; then
    echo "[prep] $name: review embeddings (LETTER, MAGCL)"
    (cd preprocess_data && $ENC_PY encode_loocv_reviews.py "$name" && \
                           ../$PY build_loocv_review_inputs.py "$name") \
      > "$LOG_DIR/${name}_prep_reviews.log" 2>&1 || echo "$name prep reviews" >> "$FAILED_FILE"
  fi

  # TARMF's PMF features, sized by its tuned id_emb_size
  n=$($PY -c "import json; print(json.load(open('results/optuna/$tune/TARMF_ndcg_best.json'))['best_params']['id_emb_size'])")
  local suffix; suffix=$([ "$n" = 32 ] && echo "" || echo "_pmf$n")
  for k in "${FOLDS[@]}"; do
    [ -f "checkpoints/user_features_pmf_${tune}_loocv_fold${k}${suffix}.npy" ] && continue
    echo "[prep] $name fold_$k: PMF features ($n factors)"
    $PY preprocess_data/build_pmf_features.py --datasets="$tune" --setting_path="${name}_loocv_data" \
      --fold="$k" --emb_opt="loocv_fold$k" --n_factors_list="$n" \
      >> "$LOG_DIR/${name}_prep_pmf.log" 2>&1 || echo "$name fold_$k prep PMF" >> "$FAILED_FILE"
  done
}

# ---------------------------------------------------------------------------
# lanes
# ---------------------------------------------------------------------------
light_lane() {          # each model: 5 folds at once
  local name m k
  for name in "${DATASETS[@]}"; do
    for m in "${LIGHT_MODELS[@]}"; do
      for k in "${FOLDS[@]}"; do run "$name" "$m" "$k" & done
      wait
    done
  done
}

sequential_lane() {     # one model, one fold at a time
  local model=$1 name k
  for name in "${DATASETS[@]}"; do
    for k in "${FOLDS[@]}"; do run "$name" "$model" "$k"; done
  done
}

echo "=== prepare inputs ($(date '+%F %T'))"
for name in "${DATASETS[@]}"; do prepare "$name"; done

echo "=== train ($(date '+%F %T'))"
light_lane &
sequential_lane TARMF &
sequential_lane MAGCL &
wait

# parallel runs in the same fold dir may race on summary.csv: rebuild them once at the end
for name in "${DATASETS[@]}"; do
  for k in "${FOLDS[@]}"; do
    d="results_ghcf/$name/fold_$k"
    [ -d "$d" ] && $PY -c "import main; main.summary('$name', results_dir='$d')" > /dev/null 2>&1
  done
done

echo "=== finished ($(date '+%F %T'))"
if [ -s "$FAILED_FILE" ]; then
  echo "Failed (logs in $LOG_DIR):"; sed 's/^/  /' "$FAILED_FILE"
  exit 1
fi
echo "All runs finished."
