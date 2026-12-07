#!/usr/bin/env python3
"""Benchmark 8 published SOTA clinical tabular, OOD, and KG-fusion methods across all 14
GraphBrain development-validation and frozen locked-test benchmarks under identical splits,
5 fixed seeds (11, 22, 33, 44, 55), internal-only 15% early stopping, and internal-only
temperature scaling (zero target-domain peeking; zero overwriting of existing result files).

Supports separate clean processes to avoid macOS libomp conflicts between XGBoost/LightGBM and PyTorch:
  --mode tabular  -> LogReg, XGBoost (KDD'16), LightGBM (NeurIPS'17)
  --mode neural   -> DeepCORAL (ECCV'16/ICLR'21), AnchorReg (JRSSB'21/RSS'26),
                     GRAM (KDD'17), PLATO (NeurIPS'23), GraphCare (ICLR'24)
  --mode merge    -> Combine tabular + neural outputs into final JSON files
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from graphbrain.collinearity_decompose import assign_environment, extract_record_nodes  # noqa: E402

SEEDS = [11, 22, 33, 44, 55]
EPOCHS = 30
BATCH_SIZE = 512
LR = 1e-3

TRAIN_NORM_DIR = ROOT / "data/extracted/full_v1/normalized"
LT_NORM_DIR = ROOT / "data/extracted/full_v1/locked_test/normalized"
GUIDE_GRAPH = ROOT / "data/extracted/full_v1/guidelines/guideline_consensus_graph.json"
BIOLORD_NPZ = ROOT / "data/extracted/full_v1/experiments_v2_fixed/concept_biolord_embeddings_full.npz"

GRAPHS = {
    "mimic_base": ROOT / "data/extracted/full_v1/experiments/gamcd_text_baseline_mimic_only/gamcd_matrices.npz",
    "eicu_base": ROOT / "data/extracted/full_v1/experiments/gamcd_text_baseline_eicu_only/gamcd_matrices.npz",
    "consort_base": ROOT / "results/gamcd_local_text_baseline/gamcd_matrices.npz",
    "text_both": ROOT / "data/extracted/full_v1/experiments/gamcd_text_both/gamcd_matrices.npz",
    "billed_both": ROOT / "results/pilot_billed_gamcd/gamcd_matrices.npz",
}

BENCHMARKS = [
    {
        "dev_key": "ood_mimic_nsurg_to_other_text_mort.json",
        "lt_key": "ood_mimic_nsurg_to_other_text_mort.json",
        "train": [TRAIN_NORM_DIR / "mimic_train_norm.jsonl"],
        "val": [TRAIN_NORM_DIR / "mimic_val_norm.jsonl"],
        "lt": [LT_NORM_DIR / "mimic_locked_test_norm.jsonl"],
        "train_stratum": "NSURG_SERVICE",
        "val_stratum": "NEURO_DX_OTHER_SERVICE",
        "graph": "mimic_base",
        "outcome": "mortality",
        "feature_space": "normalized",
        "view": "baseline",
    },
    {
        "dev_key": "ood_mimic_other_to_nsurg_text_mort.json",
        "lt_key": "ood_mimic_other_to_nsurg_text_mort.json",
        "train": [TRAIN_NORM_DIR / "mimic_train_norm.jsonl"],
        "val": [TRAIN_NORM_DIR / "mimic_val_norm.jsonl"],
        "lt": [LT_NORM_DIR / "mimic_locked_test_norm.jsonl"],
        "train_stratum": "NEURO_DX_OTHER_SERVICE",
        "val_stratum": "NSURG_SERVICE",
        "graph": "mimic_base",
        "outcome": "mortality",
        "feature_space": "normalized",
        "view": "baseline",
    },
    {
        "dev_key": "ood_strict_mimic_to_eicu_text_mort.json",
        "lt_key": "ood_strict_mimic_to_eicu_text_mort.json",
        "train": [TRAIN_NORM_DIR / "mimic_train_norm.jsonl"],
        "val": [TRAIN_NORM_DIR / "eicu_val_norm.jsonl"],
        "lt": [LT_NORM_DIR / "eicu_locked_test_norm.jsonl"],
        "train_stratum": None,
        "val_stratum": None,
        "graph": "mimic_base",
        "outcome": "mortality",
        "feature_space": "normalized",
        "view": "baseline",
    },
    {
        "dev_key": "ood_consortium_mimic_to_eicu_text_mort.json",
        "lt_key": "ood_consortium_mimic_to_eicu_text_mort.json",
        "train": [TRAIN_NORM_DIR / "mimic_train_norm.jsonl"],
        "val": [TRAIN_NORM_DIR / "eicu_val_norm.jsonl"],
        "lt": [LT_NORM_DIR / "eicu_locked_test_norm.jsonl"],
        "train_stratum": None,
        "val_stratum": None,
        "graph": "consort_base",
        "outcome": "mortality",
        "feature_space": "normalized",
        "view": "baseline",
    },
    {
        "dev_key": "ood_mimic_to_eicu_text_both_mort.json",
        "lt_key": "ood_mimic_to_eicu_text_both_mort.json",
        "train": [TRAIN_NORM_DIR / "mimic_train_norm.jsonl"],
        "val": [TRAIN_NORM_DIR / "eicu_val_norm.jsonl"],
        "lt": [LT_NORM_DIR / "eicu_locked_test_norm.jsonl"],
        "train_stratum": None,
        "val_stratum": None,
        "graph": "text_both",
        "outcome": "mortality",
        "feature_space": "normalized",
        "view": "both",
    },
    {
        "dev_key": "ood_mimic_to_eicu_billed_both_mort.json",
        "lt_key": "ood_mimic_to_eicu_billed_both_mort.json",
        "train": [TRAIN_NORM_DIR / "mimic_train_norm.jsonl"],
        "val": [TRAIN_NORM_DIR / "eicu_val_norm.jsonl"],
        "lt": [LT_NORM_DIR / "eicu_locked_test_norm.jsonl"],
        "train_stratum": None,
        "val_stratum": None,
        "graph": "billed_both",
        "outcome": "mortality",
        "feature_space": "billed",
        "view": "both",
    },
    {
        "dev_key": "ood_strict_eicu_to_mimic_text_mort.json",
        "lt_key": "ood_strict_eicu_to_mimic_text_mort.json",
        "train": [TRAIN_NORM_DIR / "eicu_train_norm.jsonl"],
        "val": [TRAIN_NORM_DIR / "mimic_val_norm.jsonl"],
        "lt": [LT_NORM_DIR / "mimic_locked_test_norm.jsonl"],
        "train_stratum": None,
        "val_stratum": None,
        "graph": "eicu_base",
        "outcome": "mortality",
        "feature_space": "normalized",
        "view": "baseline",
    },
    {
        "dev_key": "ood_consortium_eicu_to_mimic_text_mort.json",
        "lt_key": "ood_consortium_eicu_to_mimic_text_mort.json",
        "train": [TRAIN_NORM_DIR / "eicu_train_norm.jsonl"],
        "val": [TRAIN_NORM_DIR / "mimic_val_norm.jsonl"],
        "lt": [LT_NORM_DIR / "mimic_locked_test_norm.jsonl"],
        "train_stratum": None,
        "val_stratum": None,
        "graph": "consort_base",
        "outcome": "mortality",
        "feature_space": "normalized",
        "view": "baseline",
    },
    {
        "dev_key": "ood_eicu_to_mimic_text_both_mort.json",
        "lt_key": "ood_eicu_to_mimic_text_both_mort.json",
        "train": [TRAIN_NORM_DIR / "eicu_train_norm.jsonl"],
        "val": [TRAIN_NORM_DIR / "mimic_val_norm.jsonl"],
        "lt": [LT_NORM_DIR / "mimic_locked_test_norm.jsonl"],
        "train_stratum": None,
        "val_stratum": None,
        "graph": "text_both",
        "outcome": "mortality",
        "feature_space": "normalized",
        "view": "both",
    },
    {
        "dev_key": "ood_eicu_to_mimic_billed_both_mort.json",
        "lt_key": "ood_eicu_to_mimic_billed_both_mort.json",
        "train": [TRAIN_NORM_DIR / "eicu_train_norm.jsonl"],
        "val": [TRAIN_NORM_DIR / "mimic_val_norm.jsonl"],
        "lt": [LT_NORM_DIR / "mimic_locked_test_norm.jsonl"],
        "train_stratum": None,
        "val_stratum": None,
        "graph": "billed_both",
        "outcome": "mortality",
        "feature_space": "billed",
        "view": "both",
    },
    {
        "dev_key": "ood_eicu_cross_hosp_text_mort.json",
        "lt_key": "ood_eicu_cross_hosp_text_mort.json",
        "train": [TRAIN_NORM_DIR / "eicu_train_norm.jsonl"],
        "val": [TRAIN_NORM_DIR / "eicu_val_norm.jsonl"],
        "lt": [LT_NORM_DIR / "eicu_locked_test_norm.jsonl"],
        "train_stratum": None,
        "val_stratum": None,
        "graph": "consort_base",
        "outcome": "mortality",
        "feature_space": "normalized",
        "view": "baseline",
    },
    {
        "dev_key": "ood_eicu_cross_hosp_text_los5d.json",
        "lt_key": "ood_eicu_cross_hosp_text_los5d.json",
        "train": [TRAIN_NORM_DIR / "eicu_train_norm.jsonl"],
        "val": [TRAIN_NORM_DIR / "eicu_val_norm.jsonl"],
        "lt": [LT_NORM_DIR / "eicu_locked_test_norm.jsonl"],
        "train_stratum": None,
        "val_stratum": None,
        "graph": "consort_base",
        "outcome": "prolonged_icu",
        "feature_space": "normalized",
        "view": "baseline",
    },
    {
        "dev_key": "ood_joint_to_eicu_val_text_mort.json",
        "lt_key": "ood_joint_to_eicu_ltest_text_mort.json",
        "train": [TRAIN_NORM_DIR / "mimic_train_norm.jsonl", TRAIN_NORM_DIR / "eicu_train_norm.jsonl"],
        "val": [TRAIN_NORM_DIR / "eicu_val_norm.jsonl"],
        "lt": [LT_NORM_DIR / "eicu_locked_test_norm.jsonl"],
        "train_stratum": None,
        "val_stratum": None,
        "graph": "consort_base",
        "outcome": "mortality",
        "feature_space": "normalized",
        "view": "baseline",
    },
    {
        "dev_key": "ood_mimic_text_readmit30d.json",
        "lt_key": "ood_mimic_text_readmit30d.json",
        "train": [TRAIN_NORM_DIR / "mimic_train_norm.jsonl"],
        "val": [TRAIN_NORM_DIR / "mimic_val_norm.jsonl"],
        "lt": [LT_NORM_DIR / "mimic_locked_test_norm.jsonl"],
        "train_stratum": None,
        "val_stratum": None,
        "graph": "mimic_base",
        "outcome": "readmit_30d",
        "feature_space": "normalized",
        "view": "baseline",
    },
]


# ---------------------------------------------------------------------------
# Pure-NumPy / SciPy metrics & data loaders (zero torch dependency)
# ---------------------------------------------------------------------------
def roc_auc_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted, y_sorted = s[order], y[order]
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


def average_precision_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_desc, s_desc = y[order], s[order]
    distinct = np.where(np.diff(s_desc))[0]
    thr = np.r_[distinct, y_desc.size - 1]
    tps = np.cumsum(y_desc)[thr]
    fps = (1 + thr) - tps
    prec = tps / (tps + fps)
    rec = tps / n_pos
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


def compute_ece_np(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if m.sum() == 0:
            continue
        ece += (m.sum() / n) * abs(float(y_true[m].mean()) - float(y_prob[m].mean()))
    return float(ece)


def eval_metrics_np(y_true: np.ndarray, y_prob: np.ndarray, env_ids: np.ndarray | None = None) -> dict:
    res = {
        "auroc": roc_auc_np(y_true, y_prob),
        "auprc": average_precision_np(y_true, y_prob),
        "brier": float(np.mean((y_true - y_prob) ** 2)),
        "ece": compute_ece_np(y_true, y_prob, n_bins=10),
    }
    if env_ids is not None:
        env_aurocs = []
        for e in np.unique(env_ids):
            m = env_ids == e
            if m.sum() >= 30 and len(np.unique(y_true[m])) > 1:
                env_aurocs.append(roc_auc_np(y_true[m], y_prob[m]))
        if env_aurocs:
            res["worst_env_auroc"] = min(env_aurocs)
            res["mean_env_auroc"] = float(np.mean(env_aurocs))
    return res


def fit_temperature_np(logits: np.ndarray, y_true: np.ndarray) -> float:
    lt = logits.astype(np.float64)
    yt = y_true.astype(np.float64)

    def nll(log_t: float) -> float:
        scaled = lt / np.exp(log_t)
        return float(np.mean(np.logaddexp(0.0, scaled) - yt * scaled))

    res = minimize_scalar(nll, bounds=(-2.5, 2.5), method="bounded")
    return float(np.clip(np.exp(res.x), 0.1, 10.0))


def _prob_to_logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip)).astype(np.float32)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))).astype(np.float64)


def _summarize(per_seed: list[dict]) -> dict:
    keys = ["auroc", "auprc", "brier", "ece"]
    if all("worst_env_auroc" in r for r in per_seed):
        keys.append("worst_env_auroc")
    return {
        k: {
            "mean": round(float(np.mean([r[k] for r in per_seed])), 4),
            "std": round(float(np.std([r[k] for r in per_seed], ddof=1)), 4),
        }
        for k in keys
    }


def sym_norm_adj_np(A: np.ndarray) -> np.ndarray:
    A = np.maximum(A.astype(np.float32), 0.0)
    np.fill_diagonal(A, 0.0)
    deg = A.sum(axis=1)
    inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-8)), 0.0)
    return (inv_sqrt[:, None] * A) * inv_sqrt[None, :]


def load_vocab_and_kg(gamcd_npz: Path) -> tuple[list[str], np.ndarray]:
    npz = np.load(gamcd_npz, allow_pickle=True)
    vocab = [str(x) for x in npz["vocab"].tolist()]
    V = len(vocab)
    v2i = {k: i for i, k in enumerate(vocab)}
    edges_jsonl = gamcd_npz.parent / "all_edges.jsonl"
    A_kg = np.zeros((V, V), dtype=np.float32)
    if edges_jsonl.exists():
        with edges_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                i, j = v2i.get(r["u"]), v2i.get(r["v"])
                if i is None or j is None:
                    continue
                if float(r["beta_meta"]) > 0.15 and float(r.get("p_fdr", 1.0)) < 0.05:
                    A_kg[i, j] = A_kg[j, i] = float(r["beta_meta"])
    else:
        A_kg = np.maximum(npz["A_cons"].astype(np.float32), 0.0) + np.maximum(npz["A_blind"].astype(np.float32), 0.0) + np.maximum(npz["A_spur"].astype(np.float32), 0.0)

    if GUIDE_GRAPH.exists():
        gg = json.load(GUIDE_GRAPH.open("r", encoding="utf-8"))
        for ek in gg.get("undirected_edges", {}):
            if "--" not in ek:
                continue
            u, v = ek.split("--", 1)
            if u in v2i and v in v2i:
                i, j = v2i[u], v2i[v]
                A_kg[i, j] = A_kg[j, i] = max(A_kg[i, j], 0.8)
    return vocab, A_kg


def load_biolord_matrix_np(vocab: list[str]) -> np.ndarray:
    d = np.load(BIOLORD_NPZ, allow_pickle=True)
    keys = [str(k) for k in d["keys"].tolist()]
    embs = d["embeddings"].astype(np.float32)
    emb_map = {k: embs[i] for i, k in enumerate(keys)}
    E = np.zeros((len(vocab), embs.shape[1]), dtype=np.float32)
    for i, k in enumerate(vocab):
        if k in emb_map:
            E[i] = emb_map[k]
    return E


def load_tensors_np(
    paths: list[Path], vocab: list[str], outcome: str, feature_space: str, view: str,
    allow_locked_test: bool, stratum_filter: str | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    node_to_idx = {n: i for i, n in enumerate(vocab)}
    V = len(vocab)
    recs = []
    for p in paths:
        if (not allow_locked_test) and "locked_test" in p.name:
            raise RuntimeError(f"Refusing locked_test: {p}")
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
                    raise ValueError(outcome)
                recs.append((r, y_val))

    N = len(recs)
    X = np.zeros((N, V), dtype=np.float32)
    Z = np.zeros((N, 3), dtype=np.float32)
    y = np.zeros(N, dtype=np.float32)
    envs: list[str] = []
    for i, (r, y_val) in enumerate(recs):
        y[i] = y_val
        envs.append(assign_environment(r))
        for n in extract_record_nodes(r, view=view, feature_space=feature_space):
            idx = node_to_idx.get(n)
            if idx is not None:
                X[i, idx] = 1.0
        demo = r.get("demographics") or {}
        age = demo.get("age")
        Z[i, 0] = ((float(age) - 60.0) / 20.0) if age is not None else 0.0
        g = str(demo.get("gender") or "").upper()
        Z[i, 1] = 1.0 if g.startswith("M") else 0.0
        Z[i, 2] = 1.0 if g.startswith("F") else 0.0

    uniq = sorted(set(envs))
    emap = {e: i for i, e in enumerate(uniq)}
    env_ids = np.array([emap[e] for e in envs], dtype=np.int64)
    return X, Z, y, env_ids


# ---------------------------------------------------------------------------
# Mode 1: Tabular SOTA (LogReg, XGBoost, LightGBM — NO torch import)
# ---------------------------------------------------------------------------
def run_tabular_mode() -> None:
    import lightgbm as lgb
    import xgboost as xgb
    from sklearn.linear_model import LogisticRegression

    dev_out = {"meta": {"seeds": SEEDS, "methods": ["LogReg", "XGBoost", "LightGBM"]}, "benchmarks": {}}
    lt_out = {"meta": {"seeds": SEEDS, "methods": ["LogReg", "XGBoost", "LightGBM"]}, "benchmarks": {}}
    t_all = time.perf_counter()

    for idx, b in enumerate(BENCHMARKS, 1):
        t0 = time.perf_counter()
        vocab, _ = load_vocab_and_kg(GRAPHS[b["graph"]])
        X_tr, Z_tr, y_tr, _ = load_tensors_np(b["train"], vocab, b["outcome"], b["feature_space"], b["view"], False, b["train_stratum"])
        X_va, Z_va, y_va, env_va = load_tensors_np(b["val"], vocab, b["outcome"], b["feature_space"], b["view"], False, b["val_stratum"])
        X_lt, Z_lt, y_lt, env_lt = load_tensors_np(b["lt"], vocab, b["outcome"], b["feature_space"], b["view"], True, b["val_stratum"])

        XZ_tr = np.hstack([X_tr, Z_tr]).astype(np.float32)
        XZ_va = np.hstack([X_va, Z_va]).astype(np.float32)
        XZ_lt = np.hstack([X_lt, Z_lt]).astype(np.float32)

        d_res = {m: [] for m in ["LogReg", "XGBoost", "LightGBM"]}
        l_res = {m: [] for m in ["LogReg", "XGBoost", "LightGBM"]}
        n_all = len(y_tr)
        n_es = max(int(0.15 * n_all), 200)

        for seed in SEEDS:
            perm = np.random.RandomState(seed).permutation(n_all)
            es_idx, fit_idx = perm[:n_es], perm[n_es:]
            X_fit, y_fit = XZ_tr[fit_idx], y_tr[fit_idx]
            X_es, y_es = XZ_tr[es_idx], y_tr[es_idx]

            # 1. L2 Logistic Regression
            lr = LogisticRegression(C=0.5, max_iter=500, solver="lbfgs")
            lr.fit(X_fit, y_fit)
            t_lr = fit_temperature_np(_prob_to_logit(lr.predict_proba(X_es)[:, 1]), y_es)
            d_res["LogReg"].append({"seed": seed, "temp": round(t_lr, 4), **eval_metrics_np(y_va, _sigmoid_np(_prob_to_logit(lr.predict_proba(XZ_va)[:, 1]) / t_lr), env_va)})
            l_res["LogReg"].append({"seed": seed, "temp": round(t_lr, 4), **eval_metrics_np(y_lt, _sigmoid_np(_prob_to_logit(lr.predict_proba(XZ_lt)[:, 1]) / t_lr), env_lt)})

            # 2. XGBoost (KDD 2016)
            xg = xgb.XGBClassifier(
                n_estimators=400, max_depth=5, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.7, reg_lambda=2.0,
                eval_metric="auc", early_stopping_rounds=30,
                tree_method="hist", n_jobs=8, random_state=seed, verbosity=0,
            )
            xg.fit(X_fit, y_fit, eval_set=[(X_es, y_es)], verbose=False)
            t_xg = fit_temperature_np(_prob_to_logit(xg.predict_proba(X_es)[:, 1]), y_es)
            d_res["XGBoost"].append({"seed": seed, "temp": round(t_xg, 4), **eval_metrics_np(y_va, _sigmoid_np(_prob_to_logit(xg.predict_proba(XZ_va)[:, 1]) / t_xg), env_va)})
            l_res["XGBoost"].append({"seed": seed, "temp": round(t_xg, 4), **eval_metrics_np(y_lt, _sigmoid_np(_prob_to_logit(xg.predict_proba(XZ_lt)[:, 1]) / t_xg), env_lt)})

            # 3. LightGBM (NeurIPS 2017)
            lg = lgb.LGBMClassifier(
                n_estimators=400, num_leaves=31, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.7, reg_lambda=2.0,
                n_jobs=8, random_state=seed, verbose=-1,
            )
            lg.fit(X_fit, y_fit, eval_set=[(X_es, y_es)], eval_metric="auc", callbacks=[lgb.early_stopping(30, verbose=False)])
            t_lg = fit_temperature_np(_prob_to_logit(lg.predict_proba(X_es)[:, 1]), y_es)
            d_res["LightGBM"].append({"seed": seed, "temp": round(t_lg, 4), **eval_metrics_np(y_va, _sigmoid_np(_prob_to_logit(lg.predict_proba(XZ_va)[:, 1]) / t_lg), env_va)})
            l_res["LightGBM"].append({"seed": seed, "temp": round(t_lg, 4), **eval_metrics_np(y_lt, _sigmoid_np(_prob_to_logit(lg.predict_proba(XZ_lt)[:, 1]) / t_lg), env_lt)})

        dev_out["benchmarks"][b["dev_key"]] = {"train_n": len(y_tr), "val_n": len(y_va), "vocab_size": len(vocab), "results": {m: {"summary": _summarize(v), "per_seed": v} for m, v in d_res.items()}}
        lt_out["benchmarks"][b["lt_key"]] = {"train_n": len(y_tr), "locked_test_n": len(y_lt), "vocab_size": len(vocab), "results": {m: {"summary": _summarize(v), "per_seed": v} for m, v in l_res.items()}}

        (ROOT / "results/published_sota_tabular_dev.json").write_text(json.dumps(dev_out, indent=2), encoding="utf-8")
        (ROOT / "results/published_sota_tabular_locked_test.json").write_text(json.dumps(lt_out, indent=2), encoding="utf-8")

        s_str = " | ".join(f"{m}={lt_out['benchmarks'][b['lt_key']]['results'][m]['summary']['auroc']['mean']:.3f}/{lt_out['benchmarks'][b['lt_key']]['results'][m]['summary']['auprc']['mean']:.3f}" for m in ["LogReg", "XGBoost", "LightGBM"])
        print(f"[TAB {idx:02d}/14] {b['lt_key']} ({time.perf_counter()-t0:.1f}s) | LT: {s_str}", flush=True)

    print(f"[TABULAR] ALL 14 DONE in {(time.perf_counter()-t_all)/60:.1f} min.", flush=True)


# ---------------------------------------------------------------------------
# Mode 2: Neural Published SOTA (DeepCORAL, AnchorReg, GRAM, PLATO, GraphCare)
# ---------------------------------------------------------------------------
def run_neural_mode() -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[NEURAL] Device={device}", flush=True)

    def seed_all(s: int) -> None:
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)

    def coral_penalty(h1: torch.Tensor, h2: torch.Tensor) -> torch.Tensor:
        m1, m2 = h1.mean(0, keepdim=True), h2.mean(0, keepdim=True)
        c1 = ((h1 - m1).t() @ (h1 - m1)) / max(len(h1) - 1, 1)
        c2 = ((h2 - m2).t() @ (h2 - m2)) / max(len(h2) - 1, 1)
        return F.mse_loss(m1, m2) + F.mse_loss(c1, c2)

    class BaseNet(nn.Module):
        def __init__(self, V: int, n_demo: int = 3, hidden: int = 128, dropout: float = 0.25):
            super().__init__()
            self.in_linear = nn.Linear(V + n_demo, hidden)
            self.in_norm = nn.LayerNorm(hidden)
            self.in_drop = nn.Dropout(dropout)
            self.block2 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
            self.head = nn.Linear(hidden, 1)

        def forward(self, x: torch.Tensor, z: torch.Tensor):
            h = self.in_drop(F.gelu(self.in_norm(self.in_linear(torch.cat([x, z], dim=-1)))))
            h = self.block2(h)
            return self.head(h).squeeze(-1), h

    class GRAMNet(nn.Module):
        """GRAM (Choi et al., KDD 2017): Graph-based Attention Model."""
        def __init__(self, E_vocab: np.ndarray, A_kg: np.ndarray, hidden: int = 128, top_k: int = 16, dropout: float = 0.25):
            super().__init__()
            V, d_in = E_vocab.shape
            A_sym = np.maximum(A_kg, 0.0).copy()
            np.fill_diagonal(A_sym, 1e6)
            nbr_idx = np.zeros((V, top_k), dtype=np.int64)
            nbr_mask = np.zeros((V, top_k), dtype=np.float32)
            for u in range(V):
                nz = np.where(A_sym[u] > 0)[0]
                sel = nz[np.argpartition(-A_sym[u, nz], top_k - 1)[:top_k]] if len(nz) > top_k else nz
                nbr_idx[u, : len(sel)] = sel
                nbr_mask[u, : len(sel)] = 1.0
            self.register_buffer("E_init", torch.from_numpy(E_vocab))
            self.register_buffer("nbr_idx", torch.from_numpy(nbr_idx))
            self.register_buffer("nbr_mask", torch.from_numpy(nbr_mask))
            self.emb_proj = nn.Linear(d_in, hidden)
            self.att_w = nn.Linear(hidden * 2, 64)
            self.att_u = nn.Linear(64, 1, bias=False)
            self.z_proj = nn.Linear(3, hidden)
            self.in_norm = nn.LayerNorm(hidden)
            self.in_drop = nn.Dropout(dropout)
            self.block2 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
            self.head = nn.Linear(hidden, 1)

        def forward(self, x: torch.Tensor, z: torch.Tensor):
            E = self.emb_proj(self.E_init)
            E_nbr = E[self.nbr_idx]
            E_self = E.unsqueeze(1).expand_as(E_nbr)
            scores = self.att_u(torch.tanh(self.att_w(torch.cat([E_self, E_nbr], dim=-1)))).squeeze(-1)
            scores = scores.masked_fill(self.nbr_mask == 0, -1e9)
            G = (F.softmax(scores, dim=-1).unsqueeze(-1) * E_nbr).sum(dim=1)
            denom = x.sum(dim=-1, keepdim=True).clamp(min=1.0)
            h = self.in_drop(F.gelu(self.in_norm((x @ G) / denom + self.z_proj(z))))
            h = self.block2(h)
            return self.head(h).squeeze(-1), h

    class PLATONet(nn.Module):
        """PLATO (Ruiz et al., NeurIPS 2023): Auxiliary KG hypernetwork tabular DL."""
        def __init__(self, E_vocab: np.ndarray, A_kg: np.ndarray, hidden: int = 128, dropout: float = 0.25):
            super().__init__()
            A_n = sym_norm_adj_np(A_kg)
            E_kg = 0.65 * E_vocab + 0.35 * (A_n @ E_vocab)
            E_kg = E_kg / np.maximum(np.linalg.norm(E_kg, axis=1, keepdims=True), 1e-6)
            self.register_buffer("E_kg", torch.from_numpy(E_kg.astype(np.float32)))
            self.hyper_w = nn.Sequential(nn.Linear(E_vocab.shape[1], 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, hidden))
            self.z_proj = nn.Linear(3, hidden)
            self.bias = nn.Parameter(torch.zeros(hidden))
            self.in_norm = nn.LayerNorm(hidden)
            self.in_drop = nn.Dropout(dropout)
            self.block2 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
            self.head = nn.Linear(hidden, 1)

        def forward(self, x: torch.Tensor, z: torch.Tensor):
            W_kg = self.hyper_w(self.E_kg)
            h = self.in_drop(F.gelu(self.in_norm(x @ W_kg + self.z_proj(z) + self.bias)))
            h = self.block2(h)
            return self.head(h).squeeze(-1), h

    class GraphCareNet(nn.Module):
        """GraphCare (Jiang et al., ICLR 2024): Personalized KG Bi-Attention GNN."""
        def __init__(self, E_vocab: np.ndarray, A_kg: np.ndarray, hidden: int = 128, dropout: float = 0.25):
            super().__init__()
            self.register_buffer("E_init", torch.from_numpy(E_vocab))
            self.register_buffer("A_n", torch.from_numpy(sym_norm_adj_np(A_kg)))
            self.node_enc = nn.Sequential(nn.Linear(E_vocab.shape[1], hidden), nn.LayerNorm(hidden), nn.GELU())
            self.node_att = nn.Linear(hidden, 1)
            self.msg_gate = nn.Parameter(torch.tensor(0.5))
            self.z_proj = nn.Linear(3, hidden)
            self.in_norm = nn.LayerNorm(hidden)
            self.in_drop = nn.Dropout(dropout)
            self.block2 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
            self.head = nn.Linear(hidden, 1)

        def forward(self, x: torch.Tensor, z: torch.Tensor):
            H_nodes = self.node_enc(self.E_init)
            alpha = torch.sigmoid(self.node_att(H_nodes)).squeeze(-1)
            x_att = x * alpha.unsqueeze(0)
            prop = x_att @ self.A_n
            prop = prop / (torch.norm(prop, p=2, dim=-1, keepdim=True) + 1.0)
            x_pers = x_att + torch.sigmoid(self.msg_gate) * prop
            denom = x.sum(dim=-1, keepdim=True).clamp(min=1.0)
            h = self.in_drop(F.gelu(self.in_norm((x_pers @ H_nodes) / denom + self.z_proj(z))))
            h = self.block2(h)
            return self.head(h).squeeze(-1), h

    methods = ["DeepCORAL", "AnchorReg", "GRAM", "PLATO", "GraphCare"]
    dev_out = {"meta": {"seeds": SEEDS, "methods": methods}, "benchmarks": {}}
    lt_out = {"meta": {"seeds": SEEDS, "methods": methods}, "benchmarks": {}}
    t_all = time.perf_counter()

    for idx, b in enumerate(BENCHMARKS, 1):
        t0 = time.perf_counter()
        vocab, A_kg = load_vocab_and_kg(GRAPHS[b["graph"]])
        E_vocab = load_biolord_matrix_np(vocab)
        X_tr, Z_tr, y_tr, env_tr = load_tensors_np(b["train"], vocab, b["outcome"], b["feature_space"], b["view"], False, b["train_stratum"])
        X_va, Z_va, y_va, env_va = load_tensors_np(b["val"], vocab, b["outcome"], b["feature_space"], b["view"], False, b["val_stratum"])
        X_lt, Z_lt, y_lt, env_lt = load_tensors_np(b["lt"], vocab, b["outcome"], b["feature_space"], b["view"], True, b["val_stratum"])

        X_tr_d, Z_tr_d = torch.from_numpy(X_tr).to(device), torch.from_numpy(Z_tr).to(device)
        y_tr_d, e_tr_d = torch.from_numpy(y_tr).to(device), torch.from_numpy(env_tr).to(device)
        X_va_d, Z_va_d = torch.from_numpy(X_va).to(device), torch.from_numpy(Z_va).to(device)
        X_lt_d, Z_lt_d = torch.from_numpy(X_lt).to(device), torch.from_numpy(Z_lt).to(device)
        uniq_envs = np.unique(env_tr)
        n_all = len(y_tr)
        n_es = max(int(0.15 * n_all), 200)

        d_bench, l_bench = {}, {}
        for m in methods:
            d_runs, l_runs = [], []
            for seed in SEEDS:
                seed_all(seed)
                if m in {"DeepCORAL", "AnchorReg"}:
                    model: nn.Module = BaseNet(len(vocab)).to(device)
                elif m == "GRAM":
                    model = GRAMNet(E_vocab, A_kg).to(device)
                elif m == "PLATO":
                    model = PLATONet(E_vocab, A_kg).to(device)
                else:
                    model = GraphCareNet(E_vocab, A_kg).to(device)

                opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=2e-3)
                perm = np.random.RandomState(seed).permutation(n_all)
                es_idx, fit_idx = perm[:n_es], perm[n_es:]
                es_t = torch.from_numpy(es_idx).to(device)
                fit_t = torch.from_numpy(fit_idx).to(device)
                y_es_np = y_tr[es_idx]
                X_es_t, Z_es_t = X_tr_d[es_t], Z_tr_d[es_t]

                best_auc, best_state = -1.0, None
                for epoch in range(EPOCHS):
                    model.train()
                    order = fit_t[torch.randperm(len(fit_t), device=device)]
                    anneal = min(1.0, (epoch + 1) / 6.0)
                    for start in range(0, len(order), BATCH_SIZE):
                        bi = order[start : start + BATCH_SIZE]
                        if len(bi) < 16:
                            continue
                        xb, zb, yb, eb = X_tr_d[bi], Z_tr_d[bi], y_tr_d[bi], e_tr_d[bi]
                        opt.zero_grad()
                        logits, h = model(xb, zb)
                        loss = F.binary_cross_entropy_with_logits(logits, yb)
                        if m == "DeepCORAL" and len(uniq_envs) > 1:
                            hs = [h[eb == ev] for ev in uniq_envs if int((eb == ev).sum().item()) >= 12]
                            if len(hs) >= 2:
                                pen = h.new_tensor(0.0)
                                pairs = 0
                                for i in range(len(hs)):
                                    for j in range(i + 1, len(hs)):
                                        pen = pen + coral_penalty(hs[i], hs[j])
                                        pairs += 1
                                loss = loss + anneal * 0.5 * (pen / pairs)
                        elif m == "AnchorReg" and len(uniq_envs) > 1:
                            resid = yb - torch.sigmoid(logits)
                            anc = logits.new_tensor(0.0)
                            for ev in uniq_envs:
                                mask_e = eb == ev
                                cnt = int(mask_e.sum().item())
                                if cnt >= 8:
                                    anc = anc + (cnt / len(yb)) * (resid[mask_e].mean() ** 2)
                            loss = loss + anneal * 4.0 * anc
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()

                    model.eval()
                    with torch.inference_mode():
                        prob_es = torch.sigmoid(model(X_es_t, Z_es_t)[0]).cpu().numpy()
                        auc_es = roc_auc_np(y_es_np, prob_es) if len(np.unique(y_es_np)) > 1 else 0.0
                        if auc_es > best_auc:
                            best_auc = auc_es
                            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

                if best_state is not None:
                    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
                model.eval()
                with torch.inference_mode():
                    lt_es = model(X_es_t, Z_es_t)[0].cpu().numpy()
                    lt_va = model(X_va_d, Z_va_d)[0].cpu().numpy()
                    lt_te = model(X_lt_d, Z_lt_d)[0].cpu().numpy()
                temp = fit_temperature_np(lt_es, y_es_np)
                d_runs.append({"seed": seed, "temp": round(temp, 4), **eval_metrics_np(y_va, _sigmoid_np(lt_va / temp), env_va)})
                l_runs.append({"seed": seed, "temp": round(temp, 4), **eval_metrics_np(y_lt, _sigmoid_np(lt_te / temp), env_lt)})

            d_bench[m] = {"summary": _summarize(d_runs), "per_seed": d_runs}
            l_bench[m] = {"summary": _summarize(l_runs), "per_seed": l_runs}

        dev_out["benchmarks"][b["dev_key"]] = {"train_n": len(y_tr), "val_n": len(y_va), "vocab_size": len(vocab), "results": d_bench}
        lt_out["benchmarks"][b["lt_key"]] = {"train_n": len(y_tr), "locked_test_n": len(y_lt), "vocab_size": len(vocab), "results": l_bench}

        (ROOT / "results/published_sota_neural_dev.json").write_text(json.dumps(dev_out, indent=2), encoding="utf-8")
        (ROOT / "results/published_sota_neural_locked_test.json").write_text(json.dumps(lt_out, indent=2), encoding="utf-8")

        s_str = " | ".join(f"{m}={l_bench[m]['summary']['auroc']['mean']:.3f}/{l_bench[m]['summary']['auprc']['mean']:.3f}" for m in methods)
        print(f"[NN  {idx:02d}/14] {b['lt_key']} ({time.perf_counter()-t0:.1f}s) | LT: {s_str}", flush=True)

    print(f"[NEURAL] ALL 14 DONE in {(time.perf_counter()-t_all)/60:.1f} min.", flush=True)


def run_merge_mode() -> None:
    for split in ["dev", "locked_test"]:
        tab = json.loads((ROOT / f"results/published_sota_tabular_{split}.json").read_text())
        nn = json.loads((ROOT / f"results/published_sota_neural_{split}.json").read_text())
        merged = {
            "meta": {
                "seeds": SEEDS,
                "methods": tab["meta"]["methods"] + nn["meta"]["methods"],
            },
            "benchmarks": {},
        }
        for k in tab["benchmarks"]:
            entry = dict(tab["benchmarks"][k])
            entry["results"] = {**tab["benchmarks"][k]["results"], **nn["benchmarks"][k]["results"]}
            merged["benchmarks"][k] = entry
        out_p = ROOT / f"results/published_sota_baselines_{split}.json"
        out_p.write_text(json.dumps(merged, indent=2), encoding="utf-8")
        print(f"Merged {len(merged['benchmarks'])} benchmarks x {len(merged['meta']['methods'])} methods -> {out_p}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["tabular", "neural", "merge"], required=True)
    args = ap.parse_args()
    if args.mode == "tabular":
        run_tabular_mode()
    elif args.mode == "neural":
        run_neural_mode()
    else:
        run_merge_mode()


if __name__ == "__main__":
    main()
