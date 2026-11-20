
import os

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn


class EASE(nn.Module):
    """EASE^R (Steck, WWW 2019): item-item linear autoencoder with a closed-form solution.

        G = X^T X + lambda I,   P = G^-1,   B_ij = -P_ij / P_jj  (B_jj = 0),   score(u) = X_u B

    X is the binary user x item matrix of Train.npy (as LightGCN's R). There is nothing to
    train with SGD: B is solved in __init__ and main.py skips the epoch loop
    (objective = "closed_form"). B and X are not registered buffers, like LightGCN's graph:
    they are rebuilt from Train.npy and would make every checkpoint item_num^2 floats.
    """
    objective = "closed_form"

    def __init__(self, opt):
        super(EASE, self).__init__()
        self.opt = opt
        self.num_fea = 1  # direct_output: bypasses fusion/prediction layers

        self.num_users = opt.user_num
        self.num_items = opt.item_num
        self.reg = opt.ease_reg
        self.device = torch.device('cuda' if opt.use_gpu else 'cpu')

        train = np.load(os.path.join(opt.data_root, "train", "Train.npy"))
        pairs = np.unique(train[:, :2].astype(np.int64), axis=0)
        self.X = sp.csr_matrix((np.ones(len(pairs), dtype=np.float32), (pairs[:, 0], pairs[:, 1])),
                               shape=(self.num_users, self.num_items))
        self.B = self._solve(self.X, self.reg, self.device)

    @staticmethod
    def _solve(X, reg, device):
        """B = I - P diagMat(1 / diag(P)), P = (X^T X + reg I)^-1, written in place to keep the
        peak at about two item_num x item_num matrices (Amazon: 27k items, ~3 GB each in float32)."""
        G = torch.from_numpy((X.T @ X).toarray()).to(device)
        G.diagonal().add_(reg)
        P = torch.cholesky_inverse(torch.linalg.cholesky(G))  # G is symmetric positive definite
        del G
        P.div_(-P.diagonal().clone())  # column j divided by -P_jj
        P.fill_diagonal_(0.)
        return P

    def _rows(self, uids):
        rows = self.X[uids.cpu().numpy()].toarray()
        return torch.from_numpy(rows).to(self.device)

    # Full-catalog ranking (main.factorized_scorer): user_side is the score of every item,
    # item_side only carries the item ids, so B is never copied per catalog item.
    def user_side(self, uids):
        return self._rows(uids) @ self.B

    def item_side(self, iids):
        return iids.reshape(-1)

    def score_matrix(self, user_side, item_side):
        return user_side[:, item_side]

    def forward(self, datas):
        _, _, uids, iids, _, _, _, _ = datas
        prediction = (self._rows(uids) * self.B[:, iids].t()).sum(dim=1)
        return prediction, prediction
