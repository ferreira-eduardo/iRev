"""Where a dataset's fixed train/val/test splits live: $IREV_SPLITS_DIR when set, else
dataset/<name>/splits (all_beauty) or dataset/<name> (imdb, musical_instruments)."""
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def data_dir(name, fold=0):
    """Built model inputs of dataset <name>: dataset/<name>_data/fold_<k> when it exists
    (older builds, LOOCV), else dataset/<name>_data -- the same rule as config.set_path."""
    root = os.path.join(REPO_ROOT, "dataset", f"{name}_data")
    fold_dir = os.path.join(root, f"fold_{fold}")
    return fold_dir if os.path.isdir(fold_dir) else root


def splits_dir(name):
    if os.environ.get("IREV_SPLITS_DIR"):
        return os.environ["IREV_SPLITS_DIR"]
    base = os.path.join(REPO_ROOT, "dataset", name)
    nested = os.path.join(base, "splits")
    return nested if os.path.isfile(os.path.join(nested, "train.parquet")) else base


# --- LOOCV sources (preprocess_data/build_loocv_folds.py and the review encoders) ---
GHC2F = os.environ.get("GHC2F_DIR", os.path.expanduser("~/PycharmProjects/ghc2f"))
DATASETS = os.environ.get("DATASETS_DIR", os.path.expanduser("~/PycharmProjects/datasets"))
LOOCV_TEXT_COL = {"amazon": "text", "imdb": "text", "rotten_tomatoes": "review",
                  "video_games": "text", "yelp_philadelphia": "text"}


# dataset/<name>_loocv_data built from a differently named source: amazon comes from
# $DATASETS_DIR/amazon_sample.parquet, split into ghc2f/splits/amazon_sample_fold<k>.csv
LOOCV_SOURCE_NAME = {"amazon": "amazon_sample"}


def loocv_source(name):
    """Parquet the LOOCV folds of <name> were cut from (row i == split csv row_id i):
    ghc2f/data has imdb/rotten_tomatoes, $DATASETS_DIR the newer ones."""
    src = LOOCV_SOURCE_NAME.get(name, name)
    path = os.path.join(GHC2F, "data", f"{src}.parquet")
    return path if os.path.exists(path) else os.path.join(DATASETS, f"{src}.parquet")


def loocv_split_csv(name, fold):
    return os.path.join(GHC2F, "splits", f"{LOOCV_SOURCE_NAME.get(name, name)}_fold{fold}.csv")
