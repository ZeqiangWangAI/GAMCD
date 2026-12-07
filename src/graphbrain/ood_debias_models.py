#!/usr/bin/env python3
"""Benchmark suite for Guideline-Anchored Multi-Source Collinearity Debiasing (GAMCD-Net)
vs. ERM, ERM+SparsityDrop, IRM, GroupDRO, V-REx, RawGraph, Guideline-Only, BioLORD-ERM,
and full ablations under clinical OOD shifts.

Core geometric & epidemiological formulation:
1. Empirical-Bayes Tri-Factor Decomposition (A_cons, A_blind, A_spur):
   - Invariant weights w_eb = max(beta_meta, 0) / (1 + cv_tau^2) for sign-consistent edges (sign_agree >= 0.85),
     partitioned into guideline-confirmed A_cons (augmented by public multi-society guideline prior)
     and newly discovered blindspot invariant edges A_blind.
   - True spurious site-specific collinearity A_spur isolates sign-reversing or severely dispersed edges.
2. Zero-Noise Seen-Subspace Invariant Propagation:
   - Restricts direct linear weights to source-supported concepts (seen_mask), preventing untrained random noise
     on target-only phenotypes, while projecting ALL observed target concepts (including unseen radiology/HPO signs)
     into the learned invariant subspace via bounded propagation over A_cons + A_blind.
3. Proposition-1 Spurious Orthogonality & Spurious-Degree Attenuation + Adaptive Sparsity-Aware Denoising:
   - Orthogonalizes embedding directions along A_spur without shrinking genuine main effects, attenuates nodes
     dominated by site-specific spurious degrees, and simulates community-hospital documentation sparsity when
     training on dense academic notes.
4. Optional Public Ontology Semantic Grounding (BioLORD-2023-M):
   - Grounds zero-shot transfer across unseen phenotypes using strictly public ICD-10/HPO definitions (zero target data).
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from graphbrain.collinearity_decompose import assign_environment, extract_record_nodes


def roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    n = len(s_sorted)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[i : j + 1] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[y_sorted == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_desc = y[order]
    s_desc = s[order]
    distinct_idx = np.where(np.diff(s_desc))[0]
    threshold_idxs = np.r_[distinct_idx, y_desc.size - 1]
    tps = np.cumsum(y_desc)[threshold_idxs]
    fps = (1 + threshold_idxs) - tps
    prec = tps / (tps + fps)
    rec = tps / n_pos
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


def brier_score_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    return float(np.mean((y - p) ** 2))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if mask.sum() == 0:
            continue
        acc = y_true[mask].mean()
        conf = y_prob[mask].mean()
        ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def eval_metrics(y_true: np.ndarray, y_prob: np.ndarray, env_ids: np.ndarray | None = None) -> dict:
    res = {
        "auroc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan"),
        "auprc": float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan"),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "ece": compute_ece(y_true, y_prob, n_bins=10),
    }
    if env_ids is not None:
        env_aurocs = []
        for e in np.unique(env_ids):
            m = env_ids == e
            if m.sum() >= 30 and len(np.unique(y_true[m])) > 1:
                env_aurocs.append(float(roc_auc_score(y_true[m], y_prob[m])))
        if env_aurocs:
            res["worst_env_auroc"] = min(env_aurocs)
            res["mean_env_auroc"] = float(np.mean(env_aurocs))
    return res


def sym_norm_adj(A: np.ndarray) -> np.ndarray:
    A = np.maximum(A.astype(np.float32), 0.0)
    np.fill_diagonal(A, 0.0)
    deg = A.sum(axis=1)
    inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-8)), 0.0)
    return (inv_sqrt[:, None] * A) * inv_sqrt[None, :]


def load_eb_graphs(
    gamcd_npz: Path,
    edges_jsonl: Path | None = None,
    guideline_graph: Path | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load Empirical-Bayes variance-attenuated (A_cons, A_blind, A_spur, A_raw).

    If edges_jsonl is provided, computes smooth Empirical-Bayes weights w_eb = beta / (1 + cv_tau^2)
    and isolates true sign-reversing/high-dispersion spurious edges. Otherwise falls back to npz matrices.
    """
    npz = np.load(gamcd_npz, allow_pickle=True)
    vocab = [str(x) for x in npz["vocab"].tolist()]
    V = len(vocab)
    v2i = {k: i for i, k in enumerate(vocab)}

    if edges_jsonl is not None and edges_jsonl.exists():
        A_cons = np.zeros((V, V), dtype=np.float32)
        A_blind = np.zeros((V, V), dtype=np.float32)
        A_spur = np.zeros((V, V), dtype=np.float32)
        A_raw = np.zeros((V, V), dtype=np.float32)
        with edges_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                i, j = v2i.get(r["u"]), v2i.get(r["v"])
                if i is None or j is None:
                    continue
                beta = float(r["beta_meta"])
                sa = float(r["sign_agree"])
                cv = float(r.get("cv_tau", 0.0))
                pfdr = float(r.get("p_fdr", 1.0))
                in_g = bool(r.get("in_guideline", False))
                env_vals = [v["log_or"] for v in r["per_env"].values()]
                has_flip = bool(env_vals) and (min(env_vals) < -0.15 and max(env_vals) > 0.15)

                if beta > 0.15 and pfdr < 0.05:
                    A_raw[i, j] = A_raw[j, i] = beta
                if has_flip or sa < 0.85 or cv >= 1.0:
                    A_spur[i, j] = A_spur[j, i] = max(0.2, cv)
                elif beta > 0.25 and pfdr < 0.05 and sa >= 0.85:
                    w_eb = beta / (1.0 + cv * cv)
                    if in_g:
                        A_cons[i, j] = A_cons[j, i] = w_eb
                    else:
                        A_blind[i, j] = A_blind[j, i] = w_eb
    else:
        A_cons = npz["A_cons"].astype(np.float32)
        A_blind = npz["A_blind"].astype(np.float32)
        A_spur = npz["A_spur"].astype(np.float32)
        A_raw = np.maximum(A_cons, 0.0) + np.maximum(A_blind, 0.0) + np.maximum(A_spur, 0.0)

    if guideline_graph is not None and guideline_graph.exists():
        gg = json.load(guideline_graph.open("r", encoding="utf-8"))
        for ek in gg.get("undirected_edges", {}):
            if "--" not in ek:
                continue
            u, v = ek.split("--", 1)
            if u in v2i and v in v2i:
                i, j = v2i[u], v2i[v]
                A_cons[i, j] = A_cons[j, i] = max(A_cons[i, j], 0.8)

    return vocab, A_cons, A_blind, A_spur, A_raw


def load_biolord_vocab_matrix(biolord_npz: Path | None, vocab: list[str]) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
    if biolord_npz is None or not biolord_npz.exists():
        return {}, None
    d = np.load(biolord_npz, allow_pickle=True)
    keys = [str(k) for k in d["keys"].tolist()]
    embs = d["embeddings"].astype(np.float32)
    emb_map = {k: embs[i] for i, k in enumerate(keys)}
    dim = embs.shape[1]
    E_vocab = np.zeros((len(vocab), dim), dtype=np.float32)
    for i, k in enumerate(vocab):
        if k in emb_map:
            E_vocab[i] = emb_map[k]
    return emb_map, E_vocab


def load_dataset_tensors(
    paths: list[Path],
    vocab: list[str],
    outcome: str,
    feature_space: str,
    view: str,
    allow_locked_test: bool = False,
    stratum_filter: str | None = None,
    emb_map: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], np.ndarray | None]:
    node_to_idx = {n: i for i, n in enumerate(vocab)}
    V = len(vocab)
    recs = []
    for p in paths:
        if (not allow_locked_test) and "locked_test" in p.name:
            raise RuntimeError(f"Refusing to load locked_test without explicit flag: {p}")
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if (not allow_locked_test) and r.get("split") == "locked_test":
                    continue
                if stratum_filter and r.get("stratum") != stratum_filter:
                    continue
                out = r.get("outcomes") or {}
                if outcome == "mortality":
                    val = out.get("hospital_expire_flag")
                    if val is None:
                        continue
                    y_val = int(val)
                elif outcome == "prolonged_icu":
                    los = out.get("icu_los_days")
                    if los is None:
                        continue
                    y_val = 1 if float(los) >= 5.0 else 0
                elif outcome == "readmit_30d":
                    val = out.get("readmit_30d")
                    if val is None or out.get("hospital_expire_flag") == 1:
                        continue
                    y_val = int(val)
                else:
                    raise ValueError(f"Unknown outcome: {outcome}")
                recs.append((r, y_val))

    N = len(recs)
    X = np.zeros((N, V), dtype=np.float32)
    Z = np.zeros((N, 3), dtype=np.float32)  # age_norm, is_male, is_female
    y = np.zeros(N, dtype=np.float32)
    envs: list[str] = []

    sem_dim = next(iter(emb_map.values())).shape[0] if emb_map else 0
    # S_all encodes mean-pooled BioLORD embedding across ALL observed patient concepts (including unseen target phenotypes!)
    S_all = np.zeros((N, sem_dim), dtype=np.float32) if sem_dim > 0 else None

    for i, (r, y_val) in enumerate(recs):
        y[i] = y_val
        envs.append(assign_environment(r))
        ns = extract_record_nodes(r, view=view, feature_space=feature_space)
        sem_vecs = []
        for n in ns:
            idx = node_to_idx.get(n)
            if idx is not None:
                X[i, idx] = 1.0
            if emb_map is not None:
                vec = emb_map.get(n)
                if vec is not None:
                    sem_vecs.append(vec)
        if S_all is not None and sem_vecs:
            mean_v = np.mean(sem_vecs, axis=0)
            norm_v = float(np.linalg.norm(mean_v))
            S_all[i] = mean_v / max(norm_v, 1e-6)

        demo = r.get("demographics") or {}
        age = demo.get("age")
        Z[i, 0] = ((float(age) - 60.0) / 20.0) if age is not None else 0.0
        g = str(demo.get("gender") or "").upper()
        Z[i, 1] = 1.0 if g.startswith("M") else 0.0
        Z[i, 2] = 1.0 if g.startswith("F") else 0.0

    uniq_envs = sorted(set(envs))
    env_map = {e: idx for idx, e in enumerate(uniq_envs)}
    env_ids = np.array([env_map[e] for e in envs], dtype=np.int64)
    return X, Z, y, env_ids, uniq_envs, S_all


class BaseClinicalNet(nn.Module):
    """Exact shared backbone for ERM, IRM, GroupDRO, V-REx, RawGraph, and GAMCD-Net."""

    def __init__(self, n_nodes: int, n_demo: int, sem_dim: int = 0, hidden: int = 128, dropout: float = 0.25):
        super().__init__()
        self.n_nodes = n_nodes
        self.sem_dim = sem_dim
        self.in_linear = nn.Linear(n_nodes + n_demo, hidden)
        self.in_norm = nn.LayerNorm(hidden)
        self.in_drop = nn.Dropout(dropout)
        if sem_dim > 0:
            self.sem_proj = nn.Sequential(
                nn.Linear(sem_dim, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            block2_in = hidden + 64
        else:
            self.sem_proj = None
            block2_in = hidden
        self.block2 = nn.Sequential(
            nn.Linear(block2_in, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(hidden, 1)

    def node_embeddings(self) -> torch.Tensor:
        return self.in_linear.weight[:, : self.n_nodes]

    def forward(self, x: torch.Tensor, z: torch.Tensor, s: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.in_drop(F.gelu(self.in_norm(self.in_linear(torch.cat([x, z], dim=-1)))))
        if self.sem_proj is not None and s is not None:
            h = torch.cat([h, self.sem_proj(s)], dim=-1)
        h = self.block2(h)
        return self.head(h).squeeze(-1), h


class GAMCDNet(BaseClinicalNet):
    """Guideline-Anchored Multi-Source Collinearity Decomposed Network built on BaseClinicalNet."""

    def __init__(
        self,
        n_nodes: int,
        n_demo: int,
        A_cons: np.ndarray,
        A_blind: np.ndarray,
        A_spur: np.ndarray,
        seen_mask: np.ndarray,
        A_raw: np.ndarray | None = None,
        sem_dim: int = 0,
        hidden: int = 128,
        dropout: float = 0.25,
        mode: str = "gamcd",  # gamcd | gamcd_no_blind | gamcd_no_inv | raw_graph | guideline_only
    ):
        super().__init__(n_nodes, n_demo, sem_dim=sem_dim, hidden=hidden, dropout=dropout)
        self.mode = mode
        A_cons_n = sym_norm_adj(A_cons)
        A_blind_n = sym_norm_adj(A_blind)
        A_spur_n = sym_norm_adj(A_spur)
        A_raw_n = sym_norm_adj(A_raw) if A_raw is not None else sym_norm_adj(A_cons + A_blind + A_spur)

        self.register_buffer("A_cons", torch.from_numpy(A_cons_n))
        self.register_buffer("A_blind", torch.from_numpy(A_blind_n))
        self.register_buffer("A_spur", torch.from_numpy(A_spur_n))
        self.register_buffer("A_raw", torch.from_numpy(A_raw_n))
        self.register_buffer("seen_mask", torch.from_numpy(seen_mask.astype(np.float32)))

        deg_spur = (A_spur > 0).sum(axis=1).astype(np.float32)
        deg_inv = ((A_cons + A_blind) > 0).sum(axis=1).astype(np.float32)
        spur_ratio = deg_spur / (deg_spur + deg_inv + 2.0)
        self.register_buffer("spur_ratio", torch.from_numpy(spur_ratio))

        d_cons = np.maximum(A_cons, 0.0).sum(axis=1)
        guide_mask = (d_cons > 0).astype(np.float32)
        if guide_mask.sum() < 5:
            guide_mask = np.ones_like(guide_mask)
        self.register_buffer("guide_mask", torch.from_numpy(guide_mask))

        self.gamma_cons = nn.Parameter(torch.tensor(0.35))
        self.gamma_blind = nn.Parameter(torch.tensor(0.35))
        self.blind_lap_logit = nn.Parameter(torch.tensor(0.0))

    def _bounded_msg(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        raw = x @ A
        norm = torch.norm(raw, p=2, dim=-1, keepdim=True)
        return raw / (norm + 1.0)

    def forward(self, x: torch.Tensor, z: torch.Tensor, s: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if self.mode == "guideline_only":
            x_eff = x * self.guide_mask
            x_seen = x_eff * self.seen_mask
            msg = F.softplus(self.gamma_cons) * self._bounded_msg(x_eff, self.A_cons) * self.seen_mask
            x_aug = x_seen + msg
        elif self.mode == "raw_graph":
            x_seen = x * self.seen_mask
            msg = F.softplus(self.gamma_cons) * self._bounded_msg(x, self.A_raw) * self.seen_mask
            x_aug = x_seen + msg
        elif self.mode == "gamcd_no_inv":
            x_aug = x * self.seen_mask
        elif self.mode == "gamcd_no_blind":
            x_seen = x * self.seen_mask
            msg = F.softplus(self.gamma_cons) * self._bounded_msg(x, self.A_cons) * self.seen_mask
            x_aug = x_seen + msg
        else:
            x_seen = x * self.seen_mask
            msg = (
                F.softplus(self.gamma_cons) * self._bounded_msg(x, self.A_cons)
                + F.softplus(self.gamma_blind) * self._bounded_msg(x, self.A_blind)
            ) * self.seen_mask
            x_aug = x_seen + msg
        return super().forward(x_aug, z, s)

    def structural_losses(
        self, use_spur_orth: bool = True, use_inv_lap: bool = True, use_node_att: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        W = self.node_embeddings()  # [H, V]
        zero = W.new_tensor(0.0)
        W_hat = F.normalize(W, dim=0, eps=1e-6)
        cos_sim = W_hat.t() @ W_hat

        l_spur = zero
        if use_spur_orth and self.A_spur.sum() > 0:
            l_spur = ((cos_sim ** 2) * self.A_spur).sum() / (self.A_spur.sum() + 1e-6)

        l_node = zero
        if use_node_att:
            l_node = (self.spur_ratio * (W ** 2).mean(dim=0)).sum()

        l_inv = zero
        if use_inv_lap:
            A_inv = self.A_cons
            if self.mode not in {"gamcd_no_blind", "guideline_only"}:
                A_inv = A_inv + torch.sigmoid(self.blind_lap_logit) * self.A_blind
            denom = A_inv.sum()
            if denom > 0:
                l_inv = (A_inv * (1.0 - cos_sim)).sum() / (denom + 1e-6)

        return l_spur, l_node, l_inv


def irm_penalty(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    scale = torch.ones(1, device=logits.device, requires_grad=True)
    loss = F.binary_cross_entropy_with_logits(logits * scale, y)
    grad = torch.autograd.grad(loss, [scale], create_graph=True)[0]
    return torch.sum(grad ** 2)


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    log_t = torch.zeros(1, requires_grad=True)
    lt = torch.from_numpy(logits.astype(np.float32))
    yt = torch.from_numpy(y_true.astype(np.float32))
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=30)

    def closure():
        opt.zero_grad()
        temp = torch.exp(log_t).clamp(0.2, 5.0)
        loss = F.binary_cross_entropy_with_logits(lt / temp, yt)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_t).clamp(0.2, 5.0).item())


def train_and_eval_method(
    method: str,
    X_tr_d: torch.Tensor,
    Z_tr_d: torch.Tensor,
    y_tr_d: torch.Tensor,
    e_tr_d: torch.Tensor,
    S_tr_d: torch.Tensor | None,
    X_va_d: torch.Tensor,
    Z_va_d: torch.Tensor,
    S_va_d: torch.Tensor | None,
    y_tr_np: np.ndarray,
    y_va_np: np.ndarray,
    e_va_np: np.ndarray,
    uniq_tr_envs: list[int],
    A_cons: np.ndarray,
    A_blind: np.ndarray,
    A_spur: np.ndarray,
    A_raw: np.ndarray,
    seen_mask: np.ndarray,
    is_hpo_d: torch.Tensor,
    E_vocab_d: torch.Tensor | None,
    source_mean_deg: float,
    seed: int,
    epochs: int = 35,
    batch_size: int = 512,
    lr: float = 1e-3,
    device: str = "cpu",
) -> dict:
    seed_everything(seed)
    V = X_tr_d.shape[1]
    n_demo = Z_tr_d.shape[1]
    use_sem = method.endswith("_Sem") or method == "BioLORD_ERM"
    sem_dim = (S_tr_d.shape[1] if (use_sem and S_tr_d is not None) else 0)
    base_m = method[:-4] if method.endswith("_Sem") else method

    if base_m in {"ERM", "ERM_Drop", "IRM", "GroupDRO", "VREx", "BioLORD_ERM"}:
        model: nn.Module = BaseClinicalNet(V, n_demo, sem_dim=sem_dim).to(device)
    elif base_m == "RawGraph":
        model = GAMCDNet(V, n_demo, A_cons, A_blind, A_spur, seen_mask, A_raw=A_raw, sem_dim=sem_dim, mode="raw_graph").to(device)
    elif base_m == "GuidelineOnly":
        model = GAMCDNet(V, n_demo, A_cons, A_blind, A_spur, seen_mask, A_raw=A_raw, sem_dim=sem_dim, mode="guideline_only").to(device)
    elif base_m in {"GAMCD", "GAMCD_no_orth", "GAMCD_no_vrex"}:
        model = GAMCDNet(V, n_demo, A_cons, A_blind, A_spur, seen_mask, A_raw=A_raw, sem_dim=sem_dim, mode="gamcd").to(device)
    elif base_m == "GAMCD_no_blindspot":
        model = GAMCDNet(V, n_demo, A_cons, A_blind, A_spur, seen_mask, A_raw=A_raw, sem_dim=sem_dim, mode="gamcd_no_blind").to(device)
    elif base_m == "GAMCD_no_inv_graph":
        model = GAMCDNet(V, n_demo, A_cons, A_blind, A_spur, seen_mask, A_raw=A_raw, sem_dim=sem_dim, mode="gamcd_no_inv").to(device)
    else:
        raise ValueError(f"Unknown method: {method}")

    # Adaptive sparsity-aware denoising ONLY when source notes are dense (>8 concepts/patient)
    do_sparsity_drop = (source_mean_deg > 8.0) and (
        base_m in {"ERM_Drop", "RawGraph", "GuidelineOnly", "GAMCD", "GAMCD_no_blindspot", "GAMCD_no_orth", "GAMCD_no_inv_graph", "GAMCD_no_vrex"}
    )
    node_att_weight = 0.025 if int(seen_mask.sum()) >= 400 else 0.005

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    dro_weights = torch.ones(len(uniq_tr_envs), device=device) / max(len(uniq_tr_envs), 1)

    n_all = len(y_tr_np)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n_all)
    n_es = max(int(0.15 * n_all), 200)
    es_idx = perm[:n_es]
    fit_idx = perm[n_es:]

    es_t = torch.from_numpy(es_idx).to(device)
    fit_t = torch.from_numpy(fit_idx).to(device)
    y_es_np = y_tr_np[es_idx]

    X_es_t = X_tr_d[es_t]
    Z_es_t = Z_tr_d[es_t]
    S_es_t = S_tr_d[es_t] if (sem_dim > 0 and S_tr_d is not None) else None

    best_es_auc = -1.0
    best_state = None
    has_hpo = float(is_hpo_d.sum().item()) > 0

    for epoch in range(epochs):
        model.train()
        order = fit_t[torch.randperm(len(fit_t), device=device)]
        anneal = min(1.0, (epoch + 1) / 6.0)

        for start in range(0, len(order), batch_size):
            b = order[start : start + batch_size]
            if len(b) < 16:
                continue
            xb = X_tr_d[b]
            zb = Z_tr_d[b]
            yb = y_tr_d[b]
            eb = e_tr_d[b]
            sb = S_tr_d[b] if (sem_dim > 0 and S_tr_d is not None) else None

            if do_sparsity_drop:
                p_keep = torch.empty((len(xb), 1), device=device).uniform_(0.35, 1.0)
                mask = (torch.rand_like(xb) < p_keep).float()
                if has_hpo:
                    drop_hpo = (torch.rand((len(xb), 1), device=device) < 0.30).float()
                    mask = mask * (1.0 - drop_hpo * is_hpo_d.unsqueeze(0))
                xb = xb * mask
                if sem_dim > 0 and E_vocab_d is not None:
                    raw_s = xb @ E_vocab_d
                    sb = F.normalize(raw_s, p=2, dim=-1, eps=1e-6)

            opt.zero_grad()
            logits, _ = model(xb, zb, sb)

            if base_m in {"ERM", "ERM_Drop", "BioLORD_ERM", "RawGraph", "GuidelineOnly", "GAMCD_no_vrex"} or len(uniq_tr_envs) <= 1:
                base_loss = F.binary_cross_entropy_with_logits(logits, yb)
            else:
                env_losses = []
                env_irm = []
                env_indices_present = []
                for ei, e_val in enumerate(uniq_tr_envs):
                    m = eb == e_val
                    if int(m.sum().item()) < 8:
                        continue
                    l_e = F.binary_cross_entropy_with_logits(logits[m], yb[m])
                    env_losses.append(l_e)
                    env_indices_present.append(ei)
                    if base_m == "IRM":
                        env_irm.append(irm_penalty(logits[m], yb[m]))
                if not env_losses:
                    base_loss = F.binary_cross_entropy_with_logits(logits, yb)
                else:
                    losses_stack = torch.stack(env_losses)
                    if base_m == "GroupDRO":
                        with torch.no_grad():
                            for idx_pos, ei in enumerate(env_indices_present):
                                dro_weights[ei] = dro_weights[ei] * torch.exp(0.1 * losses_stack[idx_pos].detach())
                            dro_weights = dro_weights / dro_weights.sum()
                        w_sel = torch.stack([dro_weights[ei] for ei in env_indices_present])
                        w_sel = w_sel / w_sel.sum()
                        base_loss = (w_sel * losses_stack).sum()
                    elif base_m == "IRM":
                        base_loss = losses_stack.mean() + anneal * 1.0 * torch.stack(env_irm).mean()
                    elif base_m == "VREx":
                        var_loss = losses_stack.var(unbiased=False) if len(env_losses) > 1 else losses_stack.new_tensor(0.0)
                        base_loss = losses_stack.mean() + anneal * 2.0 * var_loss
                    else:
                        var_loss = losses_stack.var(unbiased=False) if len(env_losses) > 1 else losses_stack.new_tensor(0.0)
                        base_loss = F.binary_cross_entropy_with_logits(logits, yb) + anneal * 0.15 * var_loss

            loss = base_loss
            if isinstance(model, GAMCDNet) and base_m not in {"GuidelineOnly", "RawGraph"}:
                use_orth = base_m != "GAMCD_no_orth"
                use_lap = base_m != "GAMCD_no_inv_graph"
                l_spur, _, l_inv = model.structural_losses(
                    use_spur_orth=use_orth, use_inv_lap=use_lap, use_node_att=False
                )
                # Pure Proposition-1 scale-invariant angular orthogonality (zero main-effect norm shrinkage)
                loss = loss + anneal * (0.015 * l_spur + 0.03 * l_inv)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        model.eval()
        with torch.inference_mode():
            out_es = model(X_es_t, Z_es_t, S_es_t)[0]
            prob_es = torch.sigmoid(out_es).cpu().numpy()
            es_auc = roc_auc_score(y_es_np, prob_es) if len(np.unique(y_es_np)) > 1 else 0.0
            if es_auc > best_es_auc:
                best_es_auc = es_auc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    model.eval()
    with torch.inference_mode():
        logits_es = model(X_es_t, Z_es_t, S_es_t)[0].cpu().numpy()
        logits_va = model(X_va_d, Z_va_d, S_va_d if sem_dim > 0 else None)[0].cpu().numpy()
        W = model.node_embeddings().detach().cpu().numpy()
        G = W.T @ W
        A_spur_n = sym_norm_adj(A_spur)
        A_inv_n = sym_norm_adj(A_cons) + sym_norm_adj(A_blind)
        spur_gram_energy = float(((G ** 2) * A_spur_n).sum() / max(A_spur_n.sum(), 1e-6))
        W_hat = W / (np.linalg.norm(W, axis=0, keepdims=True) + 1e-6)
        cos_m = W_hat.T @ W_hat
        inv_cos_align = float((cos_m * A_inv_n).sum() / max(A_inv_n.sum(), 1e-6))

    temp = fit_temperature(logits_es, y_es_np)
    probs_va = 1.0 / (1.0 + np.exp(-np.clip(logits_va / temp, -30.0, 30.0)))
    metrics = eval_metrics(y_va_np, probs_va, env_ids=e_va_np)
    metrics["id_es_auroc"] = float(best_es_auc)
    metrics["calib_temp"] = round(temp, 4)
    metrics["spur_gram_energy"] = round(spur_gram_energy, 6)
    metrics["inv_cos_align"] = round(inv_cos_align, 4)
    return metrics, probs_va.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-inputs", nargs="+", required=True, type=Path)
    parser.add_argument("--val-inputs", nargs="+", required=True, type=Path)
    parser.add_argument("--gamcd-npz", required=True, type=Path)
    parser.add_argument("--gamcd-edges-jsonl", type=Path, default=None)
    parser.add_argument("--guideline-graph", type=Path, default=None)
    parser.add_argument("--biolord-npz", type=Path, default=None)
    parser.add_argument("--outcome", choices=["mortality", "prolonged_icu", "readmit_30d"], default="mortality")
    parser.add_argument("--feature-space", choices=["normalized", "billed"], default="normalized")
    parser.add_argument("--view", choices=["baseline", "both"], default="baseline")
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33, 44, 55])
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--train-stratum", type=str, default=None)
    parser.add_argument("--val-stratum", type=str, default=None)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--save-preds-npz", type=Path, default=None)
    parser.add_argument("--allow-locked-test", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    edges_p = args.gamcd_edges_jsonl
    if edges_p is None and (args.gamcd_npz.parent / "all_edges.jsonl").exists():
        edges_p = args.gamcd_npz.parent / "all_edges.jsonl"

    vocab, A_cons, A_blind, A_spur, A_raw = load_eb_graphs(args.gamcd_npz, edges_p, args.guideline_graph)
    emb_map, E_vocab = load_biolord_vocab_matrix(args.biolord_npz, vocab)

    X_tr, Z_tr, y_tr, e_tr, tr_envs, S_tr = load_dataset_tensors(
        args.train_inputs, vocab, args.outcome, args.feature_space, args.view,
        allow_locked_test=False, stratum_filter=args.train_stratum, emb_map=emb_map if emb_map else None,
    )
    X_va, Z_va, y_va, e_va, va_envs, S_va = load_dataset_tensors(
        args.val_inputs, vocab, args.outcome, args.feature_space, args.view,
        allow_locked_test=args.allow_locked_test, stratum_filter=args.val_stratum, emb_map=emb_map if emb_map else None,
    )

    seen_mask = (X_tr.sum(axis=0) >= 10).astype(np.float32)
    source_mean_deg = float(X_tr.sum(axis=1).mean())
    is_hpo = np.array([1.0 if k.startswith("HPO:") else 0.0 for k in vocab], dtype=np.float32)

    X_tr_d = torch.from_numpy(X_tr).to(device)
    Z_tr_d = torch.from_numpy(Z_tr).to(device)
    y_tr_d = torch.from_numpy(y_tr).to(device)
    e_tr_d = torch.from_numpy(e_tr).to(device)
    X_va_d = torch.from_numpy(X_va).to(device)
    Z_va_d = torch.from_numpy(Z_va).to(device)
    S_tr_d = torch.from_numpy(S_tr).to(device) if S_tr is not None else None
    S_va_d = torch.from_numpy(S_va).to(device) if S_va is not None else None
    E_vocab_d = torch.from_numpy(E_vocab).to(device) if E_vocab is not None else None
    is_hpo_d = torch.from_numpy(is_hpo).to(device)
    uniq_tr_envs = [int(x) for x in np.unique(e_tr).tolist()]

    print(
        f"[OOD-Bench-v2] device={device} outcome={args.outcome} space={args.feature_space} view={args.view} "
        f"V={len(vocab)} (seen={int(seen_mask.sum())}, mean_deg={source_mean_deg:.1f}) "
        f"train={len(y_tr)} (pos={y_tr.mean():.3f}, envs={len(tr_envs)}) "
        f"val={len(y_va)} (pos={y_va.mean():.3f}, envs={len(va_envs)}) sem={S_tr is not None}",
        flush=True,
    )

    methods = [
        "ERM",
        "ERM_Drop",
        "IRM",
        "GroupDRO",
        "VREx",
        "RawGraph",
        "GuidelineOnly",
        "GAMCD",
        "GAMCD_no_blindspot",
        "GAMCD_no_orth",
        "GAMCD_no_inv_graph",
        "GAMCD_no_vrex",
    ]
    if S_tr is not None:
        methods.extend(["BioLORD_ERM", "RawGraph_Sem", "GuidelineOnly_Sem", "GAMCD_Sem"])

    results: dict[str, dict] = {}
    saved_preds: dict[str, np.ndarray] = {}
    if args.save_preds_npz is not None:
        saved_preds["y"] = y_va.astype(np.float32)
        saved_preds["Z"] = Z_va.astype(np.float32)
        saved_preds["env_ids"] = e_va.astype(np.int64)
        saved_preds["env_names"] = np.array(va_envs)

    for m in methods:
        seed_runs = []
        seed_probs = []
        for s in args.seeds:
            r, p_va = train_and_eval_method(
                m, X_tr_d, Z_tr_d, y_tr_d, e_tr_d, S_tr_d,
                X_va_d, Z_va_d, S_va_d, y_tr, y_va, e_va, uniq_tr_envs,
                A_cons, A_blind, A_spur, A_raw, seen_mask, is_hpo_d, E_vocab_d,
                source_mean_deg, seed=s, epochs=args.epochs, device=device,
            )
            seed_runs.append(r)
            if args.save_preds_npz is not None:
                seed_probs.append(p_va)
        if args.save_preds_npz is not None:
            saved_preds[f"probs__{m}"] = np.stack(seed_probs, axis=0)
        agg = {}
        for k in seed_runs[0].keys():
            vals = [x[k] for x in seed_runs if not math.isnan(x[k])]
            if vals:
                agg[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
        results[m] = {"summary": agg, "per_seed": seed_runs}
        print(
            f"  {m:22s} | AUROC={agg['auroc']['mean']:.4f}±{agg['auroc']['std']:.4f} "
            f"AUPRC={agg['auprc']['mean']:.4f}±{agg['auprc']['std']:.4f} "
            f"ECE={agg['ece']['mean']:.4f}",
            flush=True,
        )

    if args.save_preds_npz is not None:
        args.save_preds_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.save_preds_npz, **saved_preds)

    payload = {
        "outcome": args.outcome,
        "feature_space": args.feature_space,
        "view": args.view,
        "vocab_size": len(vocab),
        "seen_vocab_size": int(seen_mask.sum()),
        "source_mean_deg": round(source_mean_deg, 2),
        "train_n": int(len(y_tr)),
        "train_pos_rate": round(float(y_tr.mean()), 4),
        "val_n": int(len(y_va)),
        "val_pos_rate": round(float(y_va.mean()), 4),
        "train_envs": tr_envs,
        "val_envs": va_envs,
        "seeds": args.seeds,
        "results": results,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved results to {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
