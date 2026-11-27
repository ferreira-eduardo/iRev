"""Encodes every review of a LOOCV dataset once, row-aligned with its source parquet
(splits_location.loocv_source), for build_loocv_review_inputs.py:

    embeddings_reviews/<name>_loocv_e5.npy      LETTER: ghc2f's TextEncoder (e5-base-v2, 768-d),
                                                the same encoder as encode_split_reviews.py
    embeddings_reviews/<name>_loocv_minilm.npy  MAGCL: all-MiniLM-L6-v2 (384-d), as encode_magcl_reviews.py

Every fold is a subset of these rows, so the encoders run once per dataset, not once per fold.
Needs `transformers`/`sentence-transformers`, which live in ghc2f's venv:

    ~/PycharmProjects/ghc2f/.venv/bin/python preprocess_data/encode_loocv_reviews.py yelp_philadelphia
"""
import os
import sys

import numpy as np
import pandas as pd
import torch

from splits_location import LOOCV_TEXT_COL, REPO_ROOT, loocv_source
from text_encoder import TextEncoder

OUT_DIR = os.path.join(REPO_ROOT, "embeddings_reviews")
CHUNK = 100_000  # rows per warm_up; bounds the encoder's text cache
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def encode_e5(texts):
    encoder = TextEncoder().to(DEVICE)
    # float16: the encoder's own cache precision; halves disk (Amazon: 4.5GB -> 2.2GB)
    out = np.zeros((len(texts), encoder.dim), dtype=np.float16)  # empty reviews stay zero
    for start in range(0, len(texts), CHUNK):
        chunk = texts[start:start + CHUNK]
        encoder.warm_up([t for t in chunk if t.strip()])
        for i, t in enumerate(chunk):
            if t.strip():
                out[start + i] = encoder.cache[t].numpy()
        encoder.cache.clear()
        print(f"  e5: {min(start + CHUNK, len(texts)):,}/{len(texts):,}", flush=True)
    return out


def encode_minilm(texts):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=DEVICE)
    # unnormalized, as MAGCL sums the raw S-BERT vectors
    emb = model.encode(texts, batch_size=256, show_progress_bar=True, convert_to_numpy=True)
    emb[[not t.strip() for t in texts]] = 0.0
    return emb.astype(np.float32)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    for name in sys.argv[1:]:
        texts = (pd.read_parquet(loocv_source(name), columns=[LOOCV_TEXT_COL[name]])
                 .iloc[:, 0].fillna("").astype(str).tolist())
        for tag, encode in (("e5", encode_e5), ("minilm", encode_minilm)):
            path = os.path.join(OUT_DIR, f"{name}_loocv_{tag}.npy")
            if os.path.exists(path) and len(np.load(path, mmap_mode="r")) == len(texts):
                print(f"[{name}] {tag}: already encoded -> {path}")
                continue
            print(f"[{name}] {tag}: encoding {len(texts):,} reviews", flush=True)
            np.save(path, encode(texts))
            print(f"[{name}] {tag} -> {path}", flush=True)
