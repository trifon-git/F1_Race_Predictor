"""RaceBERT: a BERT-style transformer encoder trained from scratch on race data.

A race is treated as a "sentence" and every driver on the grid as a "token".
A token is the driver's pre-race feature vector (the same features as the
main model) plus learned embeddings for the driver and the team. A
bidirectional transformer encoder (the BERT architecture, without positional
encodings because a grid has no word order) lets each driver's representation
attend to the rest of the field, so the model can learn interactions such as
"a fast car starting behind a slower one".

Training follows BERT's two stages:
  1. Pre-training with a masked-token objective: 15% of drivers have their
     features replaced by a [MASK] vector and the encoder must reconstruct
     them from the rest of the field and the driver/team embeddings.
  2. Fine-tuning a scoring head with a listwise Plackett-Luce loss on the
     actual finishing order.

It plugs into the same calibration and race simulation as RacePredictor.
Requires PyTorch (`pip install torch`).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .model import RacePredictor, _zscore_by_race, _sample_weights

try:
    import torch
    from torch import nn
except ImportError as e:  # pragma: no cover
    raise ImportError("RaceBERT needs PyTorch: pip install torch") from e


@dataclass
class BertConfig:
    d_model: int = 32
    n_heads: int = 4
    n_layers: int = 2
    ff_mult: int = 2
    dropout: float = 0.3
    id_dim: int = 16
    mask_prob: float = 0.15
    pretrain_epochs: int = 20
    finetune_epochs: int = 40
    lr: float = 1e-3
    weight_decay: float = 1e-2
    batch_races: int = 16
    n_seeds: int = 3          # small ensemble of independently trained encoders
    use_ids: bool = False     # learned driver/team embeddings
    early_stop_races: int = 20  # most recent training races used to pick the fine-tune epoch


class RaceBERTNet(nn.Module):
    def __init__(self, n_feat: int, n_drivers: int, n_teams: int, cfg: BertConfig):
        super().__init__()
        d = cfg.d_model
        # numeric features + missing-value indicators
        self.inp = nn.Sequential(nn.Linear(2 * n_feat, d), nn.GELU(), nn.LayerNorm(d))
        self.driver = nn.Embedding(n_drivers, cfg.id_dim, padding_idx=0)
        self.team = nn.Embedding(n_teams, cfg.id_dim, padding_idx=0)
        self.id_proj = nn.Linear(2 * cfg.id_dim, d)
        self.mask_token = nn.Parameter(torch.zeros(d))
        layer = nn.TransformerEncoderLayer(d, cfg.n_heads, cfg.ff_mult * d, cfg.dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.mlm_head = nn.Linear(d, n_feat)   # reconstruct masked features
        self.score_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.use_ids = cfg.use_ids

    def encode(self, x, miss, drv, team, pad, mask=None):
        h = self.inp(torch.cat([x, miss], -1))
        if mask is not None:
            h = torch.where(mask[..., None], self.mask_token.expand_as(h), h)
        if self.use_ids:
            h = h + self.id_proj(torch.cat([self.driver(drv), self.team(team)], -1))
        return self.norm(self.encoder(h, src_key_padding_mask=pad))

    def forward(self, x, miss, drv, team, pad):
        return self.score_head(self.encode(x, miss, drv, team, pad)).squeeze(-1)


def pl_loss(scores, order, pad, weights):
    """Listwise Plackett-Luce negative log-likelihood of the observed order."""
    big = torch.finfo(scores.dtype).max / 4
    s = scores.masked_fill(pad, -big)
    # sort each race by actual finishing order (pads last)
    o = order.masked_fill(pad, 10_000)
    idx = torch.argsort(o, dim=1)
    s_sorted = torch.gather(s, 1, idx)
    valid = ~torch.gather(pad, 1, idx)
    # log-sum-exp over the drivers still "in the race" at each step
    rev_lse = torch.logcumsumexp(s_sorted.flip(1), dim=1).flip(1)
    ll = (s_sorted - rev_lse) * valid
    return -(ll.sum(1) * weights).sum() / weights.sum()


class _Batcher:
    """Pads a feature table into [races, max_drivers, ...] tensors."""

    def __init__(self, features: list[str]):
        self.features = features
        self.driver_ix: dict[str, int] = {}
        self.team_ix: dict[str, int] = {}
        self.mu = self.sd = None

    def fit(self, df: pd.DataFrame):
        X = df[self.features].astype(float)
        self.mu = X.mean().fillna(0).to_numpy()
        self.sd = X.std().replace(0, 1).fillna(1).to_numpy()
        # index 0 = padding, 1 = unknown (new driver or team)
        self.driver_ix = {d: i + 2 for i, d in enumerate(sorted(df["driverId"].unique()))}
        self.team_ix = {t: i + 2 for i, t in enumerate(sorted(df["constructorId"].unique()))}
        return self

    def tensors(self, df: pd.DataFrame, with_target: bool):
        races = df["raceId"].drop_duplicates().tolist()
        n_max = int(df.groupby("raceId").size().max())
        R, F = len(races), len(self.features)
        x = np.zeros((R, n_max, F), np.float32)
        miss = np.ones((R, n_max, F), np.float32)
        drv = np.zeros((R, n_max), np.int64)
        team = np.zeros((R, n_max), np.int64)
        pad = np.ones((R, n_max), bool)
        order = np.zeros((R, n_max), np.float32)
        rows = np.full((R, n_max), -1, np.int64)
        pos = {r: i for i, r in enumerate(races)}
        df = df.reset_index(drop=True)
        X = ((df[self.features].astype(float).to_numpy() - self.mu) / self.sd).clip(-6, 6)
        M = np.isnan(X)
        X = np.nan_to_num(X)
        counters = np.zeros(R, int)
        for i, (rid, d, t) in enumerate(zip(df["raceId"], df["driverId"], df["constructorId"])):
            r = pos[rid]
            j = counters[r]
            counters[r] += 1
            x[r, j], miss[r, j] = X[i], M[i]
            drv[r, j] = self.driver_ix.get(d, 1)
            team[r, j] = self.team_ix.get(t, 1)
            pad[r, j] = False
            rows[r, j] = i
            if with_target:
                order[r, j] = df.at[i, "order"]
        t = lambda a: torch.from_numpy(a)
        return dict(x=t(x), miss=t(miss), drv=t(drv), team=t(team), pad=t(pad), order=t(order)), rows


def _train_one(df: pd.DataFrame, features: list[str], cfg: BertConfig, seed: int):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    b = _Batcher(features).fit(df)
    T, _ = b.tensors(df, with_target=True)
    season = df.groupby("raceId", sort=False)["season"].first()
    w = torch.tensor(_sample_weights(season.to_frame(), int(season.max())), dtype=torch.float32)
    net = RaceBERTNet(len(features), len(b.driver_ix) + 2, len(b.team_ix) + 2, cfg)
    R = T["x"].shape[0]

    def batches():
        perm = rng.permutation(R)
        for k in range(0, R, cfg.batch_races):
            yield torch.from_numpy(perm[k:k + cfg.batch_races])

    def id_dropout(drv, team):
        # randomly hide identities so the model also learns to rely on features
        # (that is what it sees for rookies and new teams)
        drop = torch.rand(drv.shape) < 0.1
        return drv.masked_fill(drop & (drv > 0), 1), team.masked_fill(drop & (team > 0), 1)

    # ---- stage 1: masked-token pre-training
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    net.train()
    for _ in range(cfg.pretrain_epochs):
        for ix in batches():
            x, miss, pad = T["x"][ix], T["miss"][ix], T["pad"][ix]
            drv, team = id_dropout(T["drv"][ix], T["team"][ix])
            m = (torch.rand(pad.shape) < cfg.mask_prob) & ~pad
            if not m.any():
                continue
            h = net.encode(x, miss, drv, team, pad, mask=m)
            rec = net.mlm_head(h)
            obs = (miss == 0) & m[..., None]
            loss = ((rec - x) ** 2 * obs).sum() / obs.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()

    # ---- stage 2: fine-tune for the finishing order, early-stopped on the
    # most recent training races (they are excluded from fine-tuning batches)
    import copy
    n_val = cfg.early_stop_races if R > 4 * cfg.early_stop_races else 0
    val = torch.arange(R - n_val, R)
    fit_ix = np.arange(R - n_val)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr / 2, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.finetune_epochs)
    best, best_state = np.inf, None
    for _ in range(cfg.finetune_epochs):
        net.train()
        perm = rng.permutation(fit_ix)
        for k in range(0, len(perm), cfg.batch_races):
            ix = torch.from_numpy(perm[k:k + cfg.batch_races])
            drv, team = id_dropout(T["drv"][ix], T["team"][ix])
            s = net(T["x"][ix], T["miss"][ix], drv, team, T["pad"][ix])
            loss = pl_loss(s, T["order"][ix], T["pad"][ix], w[ix])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()
        if n_val:
            net.eval()
            with torch.no_grad():
                sv = net(T["x"][val], T["miss"][val], T["drv"][val], T["team"][val], T["pad"][val])
                vl = float(pl_loss(sv, T["order"][val], T["pad"][val], torch.ones(n_val)))
            if vl < best:
                best, best_state = vl, copy.deepcopy(net.state_dict())
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return net, b


class RaceBERT:
    """Ensemble of a few RaceBERT encoders trained with different seeds."""

    def __init__(self, features: list[str], cfg: BertConfig | None = None, seed: int = 0):
        self.features, self.cfg, self.seed = features, cfg or BertConfig(), seed
        self.members = []

    def fit(self, df: pd.DataFrame) -> "RaceBERT":
        df = df.dropna(subset=["order"]).sort_values(["date", "raceId"])
        torch.set_num_threads(max(1, torch.get_num_threads()))
        self.members = [_train_one(df, self.features, self.cfg, self.seed + k) for k in range(self.cfg.n_seeds)]
        return self

    @torch.no_grad()
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        df = df.reset_index(drop=True)
        out = np.zeros(len(df))
        for net, b in self.members:
            T, rows = b.tensors(df, with_target=False)
            s = net(T["x"], T["miss"], T["drv"], T["team"], T["pad"]).numpy()
            valid = rows >= 0
            out[rows[valid]] += _zscore_by_race(s[valid], np.repeat(np.arange(len(rows)), rows.shape[1])[valid.ravel()])
        return out / len(self.members)


    @torch.no_grad()
    def embed(self, df: pd.DataFrame) -> np.ndarray:
        """Contextual driver embeddings (encoder output), averaged over members."""
        df = df.reset_index(drop=True)
        out = np.zeros((len(df), self.cfg.d_model))
        for net, b in self.members:
            T, rows = b.tensors(df, with_target=False)
            h = net.encode(T["x"], T["miss"], T["drv"], T["team"], T["pad"]).numpy()
            valid = rows >= 0
            out[rows[valid]] += h[valid]
        return out / len(self.members)


@dataclass
class BertRacePredictor(RacePredictor):
    """RaceBERT scores, optionally blended with the main ensemble ("hybrid")."""
    hybrid: bool = False
    cfg: BertConfig = field(default_factory=BertConfig)

    def _fit_models(self, df: pd.DataFrame):
        bert = RaceBERT(self.features, self.cfg, self.seed).fit(df)
        base = RacePredictor._fit_models(self, df) if self.hybrid else None
        return bert, base

    def _raw_scores(self, df: pd.DataFrame, bert, base) -> np.ndarray:
        rid = df["raceId"].to_numpy()
        s = _zscore_by_race(bert.predict(df), rid)
        if base is not None:
            s = s + RacePredictor._raw_scores(self, df, *base) / 2
        return s

    def fit(self, df: pd.DataFrame) -> "BertRacePredictor":
        RacePredictor.fit(self, df)
        self.bert, self.base = self.ridge, self.gbm   # parent stores the pair in ridge/gbm
        return self

    def feature_importance(self) -> pd.Series:
        return pd.Series(dtype=float)
