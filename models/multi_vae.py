import os

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiVAE(nn.Module):
    """Mult-VAE^PR (Liang et al., WWW 2018), ported from the released TensorFlow code.

    Each user is their binary train row x_u (Train.npy, as EASE's X). The encoder maps the
    L2-normalized, dropped-out row to q(z|x_u) = N(mu, diag(sigma^2)); the decoder maps z
    to logits over the item catalog and the loss is the multinomial log-likelihood

        loss = -sum_i x_ui log softmax(f(z))_i + beta * KL(q(z|x_u) || N(0, I)) + lam * sum ||W||^2

    with beta annealed linearly from 0 to vae_anneal_cap over vae_total_anneal_steps updates.
    main.py trains it on batches of users (objective = "multinomial") and selects the epoch
    by validation nDCG@10, as LightGCN. In eval mode z = mu and there is no dropout, so the
    score of item i for user u is the decoder logit f(mu(x_u))_i.

    X is not a registered buffer (as EASE/LightGCN): it is rebuilt from Train.npy.
    """
    objective = "multinomial"

    def __init__(self, opt):
        super(MultiVAE, self).__init__()
        self.opt = opt
        self.num_fea = 1  # direct_output: bypasses fusion/prediction layers

        self.num_users = opt.user_num
        self.num_items = opt.item_num
        self.lam = opt.vae_lam
        self.anneal_cap = opt.vae_anneal_cap
        self.total_anneal_steps = opt.vae_total_anneal_steps
        self.update_count = 0  # training updates so far, drives the KL annealing
        self.device = torch.device('cuda' if opt.use_gpu else 'cpu')

        # q: [n_items, hidden..., latent] (last layer outputs mu and logvar); p mirrors it
        q_dims = [self.num_items] + list(opt.vae_dims)
        p_dims = q_dims[::-1]
        self.latent_dim = q_dims[-1]
        self.q_layers = nn.ModuleList(
            nn.Linear(d_in, 2 * d_out if i == len(q_dims) - 2 else d_out)
            for i, (d_in, d_out) in enumerate(zip(q_dims[:-1], q_dims[1:])))
        self.p_layers = nn.ModuleList(nn.Linear(d_in, d_out) for d_in, d_out in zip(p_dims[:-1], p_dims[1:]))
        self.drop = nn.Dropout(opt.vae_dropout)  # applied to the input, keep_prob = 1 - vae_dropout
        for layer in list(self.q_layers) + list(self.p_layers):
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

    def encode(self, x):
        h = self.drop(F.normalize(x, dim=1))
        for i, layer in enumerate(self.q_layers):
            h = layer(h)
            if i != len(self.q_layers) - 1:
                h = torch.tanh(h)
        return h[:, :self.latent_dim], h[:, self.latent_dim:]  # mu, logvar

    def decode(self, z):
        h = z
        for i, layer in enumerate(self.p_layers):
            h = layer(h)
            if i != len(self.p_layers) - 1:
                h = torch.tanh(h)
        return h

    def logits(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if self.training else mu
        kl = (0.5 * (-logvar + logvar.exp() + mu ** 2 - 1)).sum(dim=1).mean()
        return self.decode(z), kl

    def anneal(self):
        if self.total_anneal_steps > 0:
            return min(self.anneal_cap, self.update_count / self.total_anneal_steps)
        return self.anneal_cap

    def multinomial_loss(self, uids):
        """Negative ELBO of a batch of users; one call = one training update (annealing step)."""
        x = self._rows(uids)
        logits, kl = self.logits(x)
        neg_ll = -(F.log_softmax(logits, dim=1) * x).sum(dim=1).mean()
        # released code: 2 * tf l2_regularizer(lam) = lam * sum ||W||^2 over weights, not biases
        reg = sum(layer.weight.pow(2).sum() for layer in list(self.q_layers) + list(self.p_layers))
        beta = self.anneal()
        if self.training:
            self.update_count += 1
        return neg_ll + beta * kl + self.lam * reg

    # Full-catalog ranking (main.factorized_scorer): user_side is the score of every item,
    # item_side only carries the item ids.
    def user_side(self, uids):
        return self.logits(self._rows(uids))[0]

    def item_side(self, iids):
        return iids.reshape(-1)

    def score_matrix(self, user_side, item_side):
        return user_side[:, item_side]

    def forward(self, datas):
        _, _, uids, iids, _, _, _, _ = datas
        logits = self.logits(self._rows(uids))[0]
        prediction = logits.gather(1, iids.reshape(-1, 1)).squeeze(1)
        return prediction, prediction
