"""Writes the review inputs LETTER and MAGCL need into each LOOCV fold, from the
embeddings encode_loocv_reviews.py made (build_loocv_folds.py leaves LETTER's files as
zeros and writes no MAGCL graphs):

    LETTER: Rating_Matrix_sparse.npz + letter_{user,item}_review_emb{,_pos,_neg}.npy
            (complement_folds.save_letter_files, mean of e5 vectors of TRAIN reviews)
    MAGCL:  magcl_{user,item}_graph.npz
            (build_magcl_fixed_split.similarity_graph on summed MiniLM vectors of TRAIN reviews)

    ~/PycharmProjects/ghc2f/.venv/bin/python preprocess_data/encode_loocv_reviews.py yelp_philadelphia
    cd preprocess_data && ../.venv/bin/python build_loocv_review_inputs.py yelp_philadelphia [--folds 0,1]

Ids are remapped with each fold's user_ids.npy/item_ids.npy and the train pairs are
checked against fold_k/train/Train.npy, so the files cannot disagree with the fold.
"""
import argparse
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp

from build_magcl_fixed_split import similarity_graph
from complement_folds import remap_ids, save_letter_files
from splits_location import REPO_ROOT, loocv_source, loocv_split_csv

EMB_DIR = os.path.join(REPO_ROOT, "embeddings_reviews")


def fold_rows(raw, name, k):
    """train/val rows of fold k with raw ids and the source-parquet row index."""
    lab = pd.read_csv(loocv_split_csv(name, k), usecols=["split"])["split"].values
    assert len(lab) == len(raw), f"{name} fold {k}: split csv and parquet differ in length"
    return raw[lab == "train"], raw[lab == "val"]


def check_train(train, train_path):
    """Same (user, item) multiset as the fold's Train.npy (row order may differ)."""
    def by_pair(x):
        return x[np.lexsort((x[:, 1], x[:, 0]))]

    expected = np.load(f"{train_path}/Train.npy")
    got = train[["user_id", "item_id"]].values
    if expected.shape != got.shape or not np.array_equal(by_pair(expected), by_pair(got)):
        raise SystemExit(f"train pairs differ from {train_path}/Train.npy; rebuild with build_loocv_folds.py")


def main(name, folds):
    raw = pd.read_parquet(loocv_source(name), columns=["userId", "itemId", "rating"])
    raw = pd.DataFrame({"user_id": raw["userId"].values, "item_id": raw["itemId"].values,
                        "ratings": raw["rating"].astype(float).values, "row": np.arange(len(raw))})
    e5 = np.load(os.path.join(EMB_DIR, f"{name}_loocv_e5.npy"), mmap_mode="r")
    minilm = np.load(os.path.join(EMB_DIR, f"{name}_loocv_minilm.npy"), mmap_mode="r")
    assert len(e5) == len(minilm) == len(raw), "embeddings are stale; rerun encode_loocv_reviews.py"

    for k in folds:
        fold_folder = os.path.join(REPO_ROOT, "dataset", f"{name}_loocv_data", f"fold_{k}")
        train_path = os.path.join(fold_folder, "train")
        u_map = {u: i for i, u in enumerate(np.load(f"{fold_folder}/user_ids.npy"))}
        i_map = {it: i for i, it in enumerate(np.load(f"{fold_folder}/item_ids.npy"))}
        n_users, n_items = len(u_map) + 2, len(i_map) + 2  # +2: padding rows, as config_stats

        train, val = (remap_ids(df.copy(), u_map, i_map) for df in fold_rows(raw, name, k))
        check_train(train, train_path)

        # LETTER (val is accepted but unused by save_letter_files: train reviews only)
        train["review_emb"] = list(np.asarray(e5[train["row"].values], dtype=np.float32))
        save_letter_files(train_path, train, val, n_users, n_items, e5.shape[1])
        train = train.drop(columns="review_emb")

        # MAGCL
        emb = np.asarray(minilm[train["row"].values])
        for side, col, n in (("user", "user_id", n_users), ("item", "item_id", n_items)):
            doc = np.zeros((n, emb.shape[1]), dtype=np.float32)
            np.add.at(doc, train[col].to_numpy(), emb)
            graph = similarity_graph(doc)
            sp.save_npz(f"{train_path}/magcl_{side}_graph.npz", graph)
            print(f"[{name}] fold {k} MAGCL {side}: {n} nodes, {graph.nnz / n:.1f} edges/node", flush=True)
        print(f"[{name}] fold {k}: LETTER + MAGCL inputs -> {train_path}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    p.add_argument("--folds", default="0,1,2,3,4")
    args = p.parse_args()
    for n in args.names:
        main(n, [int(f) for f in args.folds.split(",")])
