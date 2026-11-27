import os

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiDAE(nn.Module):
    """Mult-DAE (Liang et al., WWW 2018), ported from the released TensorFlow code.

    Each user is their binary train row x_u (Train.npy, as EASE's X). The L2-normalized,
    dropped-out row goes through [n_items, hidden..., latent, ..., hidden, n_items] (tanh
    between layers, no activation on the latent code or the output) and the loss is the
    multinomial log-likelihood

        loss = -sum_i x_ui log softmax(f(x_u))_i + lam * sum ||W||^2

    main.py trains it on batches of users (objective = "multinomial") and selects the epoch
    by validation nDCG@10, as MultiVAE. In eval mode there is no dropout, so the score of
    item i for user u is the output logit f(x_u)_i.

    X is not a registered buffer (as EASE/MultiVAE): it is rebuilt from Train.npy.
    """
    objective = "multinomial"

    def __init__(self, opt):
        super(MultiDAE, self).__init__()
        self.opt = opt
        self.num_fea = 1  # direct_output: bypasses fusion/prediction layers

        self.num_users = opt.user_num
        self.num_items = opt.item_num
        self.lam = opt.dae_lam
        self.device = torch.device('cuda' if opt.use_gpu else 'cpu')

        # q: [n_items, hidden..., latent]; p mirrors it back to n_items (dims = q_dims + p_dims[1:])
        q_dims = [self.num_items] + list(opt.dae_dims)
        dims = q_dims + q_dims[::-1][1:]
        self.layers = nn.ModuleList(nn.Linear(d_in, d_out) for d_in, d_out in zip(dims[:-1], dims[1:]))
        self.drop = nn.Dropout(opt.dae_dropout)  # applied to the input, keep_prob = 1 - dae_dropout
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight)  # tf.contrib.layers.xavier_initializer
            nn.init.normal_(layer.bias, std=0.001)  # truncated_normal(stddev=0.001)

        train = np.load(os.path.join(opt.data_root, "train", "Train.npy"))
        pairs = np.unique(train[:, :2].astype(np.int64), axis=0)
        self.X = sp.csr_matrix((np.ones(len(pairs), dtype=np.float32), (pairs[:, 0], pairs[:, 1])),
                               shape=(self.num_users, self.num_items))
        self.train_users = np.unique(pairs[:, 0])  # users main.py batches over

    def _rows(self, uids):
        rows = self.X[uids.cpu().numpy()].toarray()
        return torch.from_numpy(rows).to(self.device)

    def logits(self, x):
        h = self.drop(F.normalize(x, dim=1))
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i != len(self.layers) - 1:
                h = torch.tanh(h)
        return h

    def multinomial_loss(self, uids):
        """Per-user average multinomial NLL of a batch of users plus the weights' L2."""
        x = self._rows(uids)
        neg_ll = -(F.log_softmax(self.logits(x), dim=1) * x).sum(dim=1).mean()
        # released code: 2 * tf l2_regularizer(lam) = lam * sum ||W||^2 over weights, not biases
        reg = sum(layer.weight.pow(2).sum() for layer in self.layers)
        return neg_ll + self.lam * reg

    # Full-catalog ranking (main.factorized_scorer): user_side is the score of every item,
    # item_side only carries the item ids.
    def user_side(self, uids):
        return self.logits(self._rows(uids))

    def item_side(self, iids):
        return iids.reshape(-1)

    def score_matrix(self, user_side, item_side):
        return user_side[:, item_side]

    def forward(self, datas):
        _, _, uids, iids, _, _, _, _ = datas
        logits = self.logits(self._rows(uids))
        prediction = logits.gather(1, iids.reshape(-1, 1)).squeeze(1)
        return prediction, prediction
