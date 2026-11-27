# -*- coding: utf-8 -*-
"""
Optuna hyperparameter search for the iRev baselines, aligned with the GHC2F tuner
(optimizer_hyper.py):

- Same budget: at most --n_trials (default 30) configurations per model and dataset.
  Grids with <= n_trials combinations are evaluated exhaustively; larger grids are
  sampled with TPE (seed 42).
- Same selection metric: validation nDCG@10 by default. --selection=mse reproduces the
  original rating-prediction protocol; both metrics are stored for every trial.
- Same leakage-free tuning data: --dataset must point to the tuning dataset built from
  fold 5 (5 most recent interactions of every user removed) and the same 50% user
  sample used by optimizer_hyper.py.
- No pruning: trials run as subprocesses and only report a final value.

main.py must accept --selection and use it for early stopping, and must print at the
end of a tuning run:
    GRID_SEARCH_NDCG=<validation nDCG@10>
    GRID_SEARCH_MSE=<validation MSE>

The best params are saved to <results_dir>/<dataset>/<model>_<selection>_best.json,
which finalize_best_hyperparams.py reads.

Usage:
    python grid_search.py --model=LightGCN --dataset=Imdb_tune_data
    python grid_search.py --model=DeepCoNN --dataset=Imdb_tune_data --selection=mse
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys

import optuna
from tqdm import tqdm

PARAM_GRIDS = {
    "CARL": {
        "id_emb_size": [15, 50, 150, 200, 300],
        "filters_num": [50],
        "kernel_size": [3],
        "word_dim": [300],
        "weight_decay": [0.001, 0.005, 0.01, 0.05, 0.1],  # regularization_lambda
        "lr": [0.001],  # learning_rate
        "batch_size": [100, 200, 256],
    },
    "ConvMF": {
        "word_dim": [300],  # see word_dim note below
        "filters_num": [50, 100, 200],
        "kernel_size": [3, 4, 5],
        "fc_dim": [50, 100],
        "drop_out": [0.2, 0.5],
    },
    "DAML": {
        "weight_decay": [0.001, 0.01, 1, 10, 100],  # regularization
        "lr": [0.00001, 0.00005],  # learning_rate
        "id_emb_size": [8, 16, 32],
        "kernel_size": [3],
        "filters_num": [100],
        "word_dim": [300],  # see word_dim note below
    },
    "DeepCoNN": {
        "fc_dim": [25, 50, 100],
        "filters_num": [50, 100, 200],
        "kernel_size": [3],
        "word_dim": [300],  # see word_dim note below
        "drop_out": [0.2, 0.5],
        "weight_decay": [0.001, 0.002, 0.01],  # regularization_lambda
        "batch_size": [100],
    },
    # Paper: lr in {0.0005, 0.001, 0.005}, L2 in {0.001, 0.01, 0.05, 0.1}, d in {4..128}
    "APH": {
        "aph_dim": [8, 16, 32, 64],
        "lr": [0.0005, 0.001, 0.005],
        "weight_decay": [0.001, 0.01, 0.05, 0.1],
        "batch_size": [128, 256],
    },
    "KANN": {
        "kann_d_model": [50],  # see kann_d_model note below
        "kann_dff": [512, 1024, 2048],
        "kann_num_heads": [2, 4, 8],
        "kann_num_layers": [1, 2, 3],
        "drop_out": [0.1, 0.2, 0.5],
        "batch_size": [64, 128, 256],
    },
    "LETTER": {
        "letter_hidden_dim": [32, 64, 128],
        "drop_out": [0.3],
        "letter_edge_ratio": [1, 5, 10, 20],
        "lr": [0.0005, 0.00001, 0.001],  # learning_rate
        "batch_size": [128, 256],
    },
    # Paper: d=64, lr=0.001, batch 2048; searched K in {1..4} and L2 decay in {1e-5..1e-2}
    # Released code: lr 0.005, regularizer 8e-5 (never applied), ssl weight 0.05; batch as LightGCN
    # Full grid (18 <= n_trials, so it is evaluated exhaustively, like every small grid).
    # Do not shrink it from earlier results on the target datasets: that selects on them.
    "MAGCL": {
        "lr": [0.001, 0.005],
        "magcl_decay": [0, 0.00008, 0.001],
        "magcl_ssl_weight": [0.01, 0.05, 0.1],
        "batch_size": [2048],
    },
    # Released configs (amazon/yelp/steam): kd_weight 1e-3..1e-2, kd_temperature 0.1..0.2,
    # reg_weight 1e-8..1e-7; lr 1e-3, batch 4096
    "RLMRec": {
        "rlmrec_kd_weight": [0.001, 0.01, 0.1],
        "rlmrec_kd_temperature": [0.1, 0.2, 0.5],
        "rlmrec_reg_weight": [1e-8, 1e-7, 1e-6],
        "lr": [0.001],
        "batch_size": [4096],
    },
    "LightGCN": {
        "lgcn_layers": [1, 2, 3, 4],
        "lgcn_decay": [0.00001, 0.0001, 0.001, 0.01],
        "lr": [0.0005, 0.001, 0.005],
        "batch_size": [2048],
    },
    # Released code: [n_items, 600, 200], dropout 0.5, anneal cap 0.2 (picked on val), lr 1e-3, batch 500.
    # 200k anneal steps never reach the cap on small datasets (IMDb tune: ~8 updates/epoch), so searched.
    "MultiVAE": {
        "vae_anneal_cap": [0.1, 0.2, 0.5],
        "vae_total_anneal_steps": [2000, 20000, 200000],
        "vae_dropout": [0.3, 0.5],
        "lr": [0.001],
        "batch_size": [500],
    },
    # Same paper: [n_items, 600, 200, 600, n_items], dropout 0.5, lam 0.01, lr 1e-3, batch 500.
    "MultiDAE": {
        "dae_lam": [0.0, 0.001, 0.01],
        "dae_dropout": [0.3, 0.5],
        "lr": [0.001],
        "batch_size": [500],
    },
    # Paper: lambda 200-500 (ML-20M, Netflix), 3000 (MSD); a single knob, so the grid is just a sweep.
    "EASE": {
        "ease_reg": [1, 10, 50, 100, 250, 500, 1000, 2500, 5000],
    },
    "TARMF": {
        "word_dim": [300],  # see word_dim note below
        "id_emb_size": [64, 128, 256],
    },
}

FIXED_ARGS = {
    "CARL": {"num_fea": 3},
    "ConvMF": {"num_fea": 1},
    "DAML": {"num_fea": 2},
    "DeepCoNN": {"num_fea": 1},
    "TARMF": {"num_fea": 2},
    "APH": {"direct_output": True},
    "KANN": {"direct_output": True},
    "LETTER": {"direct_output": True},
    "LightGCN": {"direct_output": True},
    "MultiVAE": {"direct_output": True},
    "MultiDAE": {"direct_output": True},
    "EASE": {"direct_output": True},
    "MAGCL": {"direct_output": True},
    "RLMRec": {"direct_output": True},
}

DERIVED_ARGS = {
    "DeepCoNN": {"id_emb_size": "fc_dim"},
    "ConvMF": {"id_emb_size": "fc_dim"},
}

PMF_DIM_PARAM = {
    "ConvMF": "fc_dim",
    "TARMF": "id_emb_size",
}

TRAINING_VARIANTS = {
    "APH": {"aph_exclude_target": True, "bias_no_decay": True},
}

# selection -> (name printed by main.py, Optuna direction)
SELECTIONS = {
    "ndcg": ("NDCG", "maximize"),
    "mse": ("MSE", "minimize"),
}
METRIC_RE = re.compile(r"GRID_SEARCH_(NDCG|MSE)=([\-+0-9.eEnaif]+)")

DATA_FINGERPRINT_FILES = ("Train.npy", "Train_Score.npy", "w2v.npy")
MODEL_FINGERPRINT_FILES = {
    "LETTER": ("Rating_Matrix_sparse.npz",) + tuple(
        f"letter_{side}_review_emb{suffix}.npy" for side in ("user", "item") for suffix in ("", "_pos", "_neg")),
    "KANN": ("kann_entity_re_emb.npy", "kann_entity_ori_emb.npy",
             "kann_user_entities.npy", "kann_item_entities.npy"),
    "APH": ("aph_user_edges.npy", "aph_item_edges.npy", "aph_stats.json"),
    "MAGCL": ("magcl_user_graph.npz", "magcl_item_graph.npz"),
    "RLMRec": ("rlmrec_user_prf_emb.npy", "rlmrec_item_prf_emb.npy"),
}


def emb_opt_for_trial(model, params, base_emb_opt):
    dim_param = PMF_DIM_PARAM.get(model)
    if dim_param is None:
        return base_emb_opt
    n_factors = params[dim_param]
    return base_emb_opt if n_factors == 32 else f"{base_emb_opt}_pmf{n_factors}"


def grid_size(space):
    size = 1
    for values in space.values():
        size *= len(values)
    return size


def data_fingerprint(dataset, model):
    import config
    train_dir = os.path.join("dataset", getattr(config, f"{dataset}_Config").setting_path, "train")
    h = hashlib.sha1()
    for name in DATA_FINGERPRINT_FILES + MODEL_FINGERPRINT_FILES.get(model, ()):
        path = os.path.join(train_dir, name)
        if os.path.exists(path):
            with open(path, "rb") as f:
                h.update(f.read())
    return h.hexdigest()[:8]


def search_space_signature(search_space, settings):
    payload = json.dumps({"space": {k: list(v) for k, v in search_space.items()}, "settings": settings},
                         sort_keys=True)
    return hashlib.sha1(payload.encode()).hexdigest()[:8]


def run_trial(args, params):
    """Runs one main.py training process and returns its validation metrics,
    e.g. {"NDCG": 0.031, "MSE": 1.02}."""
    cmd = [
        args.python_bin, "main.py", "train",
        f"--model={args.model}",
        f"--dataset={args.dataset}",
        f"--num_epochs={args.num_epochs}",
        f"--patience={args.patience}",
        f"--seeds={args.seeds}",
        f"--emb_opt={emb_opt_for_trial(args.model, params, args.emb_opt)}",
        f"--selection={args.selection}",
        "--tuning=True",
    ]
    for k, v in FIXED_ARGS.get(args.model, {}).items():
        cmd.append(f"--{k}={v}")
    for k, src in DERIVED_ARGS.get(args.model, {}).items():
        cmd.append(f"--{k}={params[src]}")
    for k, v in params.items():
        cmd.append(f"--{k}={v}")
    cmd.extend(args.extra_args)

    env = os.environ.copy()
    if args.gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    tqdm.write(f"[grid_search] running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)

    metrics = {name: float(value) for name, value in METRIC_RE.findall(proc.stdout)}  # last value wins
    if not metrics:
        sys.stderr.write(proc.stdout[-4000:])
        sys.stderr.write(proc.stderr[-4000:])
        raise RuntimeError(f"No GRID_SEARCH_NDCG/MSE in trial output "
                           f"(model={args.model}, dataset={args.dataset}, params={params})")
    return metrics


def make_objective(args, search_space):
    metric_name, _ = SELECTIONS[args.selection]

    def objective(trial):
        params = {name: trial.suggest_categorical(name, values) for name, values in search_space.items()}

        # TPE can propose a configuration it has already evaluated. Skip it (marked as
        # PRUNED, so it does not count) and let the sampler propose another one.
        done = trial.study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
        if any(past.params == params for past in done):
            raise optuna.TrialPruned("duplicate configuration")

        metrics = run_trial(args, params)
        for name, value in metrics.items():
            trial.set_user_attr(name.lower(), value)
        if metric_name not in metrics:
            raise RuntimeError(f"main.py did not print GRID_SEARCH_{metric_name}")
        return metrics[metric_name]

    return objective


def main():
    parser = argparse.ArgumentParser(description="Optuna hyperparameter search for iRev baselines")
    parser.add_argument("--model", required=True, choices=sorted(PARAM_GRIDS))
    parser.add_argument("--dataset", required=True, help="Tuning dataset config, e.g. Imdb_tune_data")
    parser.add_argument("--selection", choices=sorted(SELECTIONS), default="ndcg",
                        help="Validation metric for model selection and early stopping")
    parser.add_argument("--n_trials", type=int, default=30,
                        help="Max configurations; smaller grids are evaluated exhaustively")
    parser.add_argument("--seed", type=int, default=42, help="Sampler seed")
    parser.add_argument("--num_epochs", type=int, default=30, help="Max epochs (GHC2F uses 30)")
    parser.add_argument("--patience", type=int, default=5,
                        help="Validation checks without improvement of the selection metric "
                             "(main.py validates every epoch, or every 10 epochs for graph models)")
    parser.add_argument("--seeds", default="[23]", help="Python list literal forwarded to main.py train")
    parser.add_argument("--emb_opt", default="default")
    parser.add_argument("--gpu_id", type=int, default=None)
    parser.add_argument("--n_jobs", type=int, default=1,
                        help="Trials run concurrently (each its own main.py process on the same GPU)")
    parser.add_argument("--python_bin", default=sys.executable)
    parser.add_argument("--study_dir", default="optuna_studies")
    parser.add_argument("--results_dir", default="results/optuna")
    parser.add_argument("--extra_args", nargs="*", default=[],
                        help="Extra --key=value args forwarded verbatim to main.py train")
    args = parser.parse_args()

    search_space = PARAM_GRIDS[args.model]
    size = grid_size(search_space)
    exhaustive = size <= args.n_trials
    n_trials = size if exhaustive else args.n_trials
    _, direction = SELECTIONS[args.selection]

    settings = {"num_epochs": args.num_epochs, "patience": args.patience, "seeds": args.seeds,
                "selection": args.selection, "n_trials": n_trials,
                "data": data_fingerprint(args.dataset, args.model)}
    if not FIXED_ARGS.get(args.model, {}).get("direct_output"):
        with open("framework/prediction.py", "rb") as f:
            settings["head"] = hashlib.sha1(f.read()).hexdigest()[:8]
    settings.update(TRAINING_VARIANTS.get(args.model, {}))

    study_dir = os.path.join(args.study_dir, args.dataset)
    os.makedirs(study_dir, exist_ok=True)
    storage = f"sqlite:///{os.path.join(study_dir, args.model)}.db"
    study_name = f"{args.dataset}_{args.model}_{search_space_signature(search_space, settings)}"

    study = optuna.create_study(study_name=study_name, storage=storage, direction=direction,
                                load_if_exists=True)
    if exhaustive:
        study.sampler = optuna.samplers.GridSampler(search_space, seed=args.seed)
    else:
        # On resume, offset the seed so TPE does not replay the first run's suggestions.
        study.sampler = optuna.samplers.TPESampler(seed=args.seed + len(study.trials), constant_liar=True)

    completed = len(study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,)))
    remaining = max(0, n_trials - completed)
    print(f"[grid_search] model={args.model} dataset={args.dataset} selection={args.selection} "
          f"grid_size={size} sampler={'grid' if exhaustive else 'tpe'} target_trials={n_trials} "
          f"completed={completed} remaining={remaining} storage={storage}")

    if remaining > 0:
        # Stops once n_trials distinct configurations have COMPLETEd (duplicates don't count).
        stop = optuna.study.MaxTrialsCallback(n_trials, states=(optuna.trial.TrialState.COMPLETE,))
        study.optimize(make_objective(args, search_space), n_jobs=args.n_jobs, callbacks=[stop])

    results_dir = os.path.join(args.results_dir, args.dataset)
    os.makedirs(results_dir, exist_ok=True)
    prefix = os.path.join(results_dir, f"{args.model}_{args.selection}")
    study.trials_dataframe().to_csv(f"{prefix}_trials.csv", index=False)

    best = study.best_trial
    with open(f"{prefix}_best.json", "w") as f:
        json.dump({"study_name": study_name, "storage": storage,
                   "sampler": "grid" if exhaustive else "tpe", "best_value": best.value,
                   "best_val_ndcg": best.user_attrs.get("ndcg"), "best_val_mse": best.user_attrs.get("mse"),
                   "best_params": best.params, "emb_opt": args.emb_opt, **settings}, f, indent=2)

    print(f"[grid_search] BEST for {args.model}/{args.dataset} ({args.selection}): "
          f"value={best.value:.6f} params={best.params}")


if __name__ == "__main__":
    main()