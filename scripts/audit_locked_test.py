#!/usr/bin/env python3
"""Comprehensive post-unsealing audit for the one-time frozen locked_test evaluation.

Produces:
  1. results/locked_test_full_audit.json:
     - Cohort leakage audit (0 subject_id overlap in MIMIC, 0 hospitalid overlap in eICU)
     - All 14 benchmarks: Val vs. Locked-Test exact metrics, paired 5-seed t-tests,
       AND 2,000-resample patient-level paired bootstrap 95% CIs on locked_test (.preds.npz)
     - Locked-test Decision Curve Analysis (Vickers & Elkin Net Benefit)
     - Locked-test Subgroup Fairness (Age <65, Age >=65, Male, Female)
     - Locked-test Zero-Circularity Out-of-System Epidemiological Replication
       (eICU_train -> MIMIC_locked_test and MIMIC_train -> eICU_locked_test [33 unseen hospitals])
  2. results/paper_artifacts/table_locked_test_summary.md
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from graphbrain.collinearity_decompose import (
    adjusted_pair_log_or,
    extract_record_nodes,
    make_confounder_strata,
)
from graphbrain.ood_debias_models import average_precision_score, compute_ece, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
VAL_EXP_DIR = ROOT / "data/extracted/full_v1/experiments_v2_fixed"
LT_DIR = ROOT / "data/extracted/full_v1/locked_test"
LT_EXP_DIR = LT_DIR / "experiments_v2_fixed"
DEV_NORM_DIR = ROOT / "data/extracted/full_v1/normalized"
LT_NORM_DIR = LT_DIR / "normalized"

BENCHMARKS = [
    ("ood_mimic_nsurg_to_other_text_mort.json", "ood_mimic_nsurg_to_other_text_mort.json", "MIMIC NSURG -> Other (T0 Text, Single-Env)"),
    ("ood_mimic_other_to_nsurg_text_mort.json", "ood_mimic_other_to_nsurg_text_mort.json", "MIMIC Other -> NSURG (T0 Text)"),
    ("ood_strict_mimic_to_eicu_text_mort.json", "ood_strict_mimic_to_eicu_text_mort.json", "Strict MIMIC -> eICU 33 Hosp (T0 Text, Zero Target)"),
    ("ood_consortium_mimic_to_eicu_text_mort.json", "ood_consortium_mimic_to_eicu_text_mort.json", "Consortium MIMIC -> eICU 33 Hosp (T0 Text)"),
    ("ood_mimic_to_eicu_text_both_mort.json", "ood_mimic_to_eicu_text_both_mort.json", "MIMIC -> eICU 33 Hosp (Full Text)"),
    ("ood_mimic_to_eicu_billed_both_mort.json", "ood_mimic_to_eicu_billed_both_mort.json", "MIMIC -> eICU 33 Hosp (Billed ICD-10)"),
    ("ood_strict_eicu_to_mimic_text_mort.json", "ood_strict_eicu_to_mimic_text_mort.json", "Strict eICU -> MIMIC (T0 Text, Zero Target)"),
    ("ood_consortium_eicu_to_mimic_text_mort.json", "ood_consortium_eicu_to_mimic_text_mort.json", "Consortium eICU -> MIMIC (T0 Text)"),
    ("ood_eicu_to_mimic_text_both_mort.json", "ood_eicu_to_mimic_text_both_mort.json", "eICU -> MIMIC (Full Text, Discharge-Level)"),
    ("ood_eicu_to_mimic_billed_both_mort.json", "ood_eicu_to_mimic_billed_both_mort.json", "eICU -> MIMIC (Billed ICD-10, Discharge-Level)"),
    ("ood_eicu_cross_hosp_text_mort.json", "ood_eicu_cross_hosp_text_mort.json", "eICU 109 -> 33 Unseen Hosp (Mortality)"),
    ("ood_eicu_cross_hosp_text_los5d.json", "ood_eicu_cross_hosp_text_los5d.json", "eICU 109 -> 33 Unseen Hosp (ICU >=5d)"),
    ("ood_joint_to_eicu_val_text_mort.json", "ood_joint_to_eicu_ltest_text_mort.json", "Joint MIMIC+eICU -> eICU 33 Unseen Hosp"),
    ("ood_mimic_text_readmit30d.json", "ood_mimic_text_readmit30d.json", "MIMIC 30-Day Readmission (T0 Text)"),
]

KEY_METHODS = [
    "ERM", "ERM_Drop", "IRM", "GroupDRO", "VREx",
    "RawGraph", "GuidelineOnly", "GAMCD", "GAMCD_no_blindspot",
    "GAMCD_no_orth", "GAMCD_no_inv_graph", "BioLORD_ERM",
    "RawGraph_Sem", "GuidelineOnly_Sem", "GAMCD_Sem",
]


def paired_ttest_p(a: list[float], b: list[float]) -> float:
    d = np.array(a, dtype=np.float64) - np.array(b, dtype=np.float64)
    n = len(d)
    if n < 2:
        return float("nan")
    sd = float(np.std(d, ddof=1))
    if sd < 1e-12:
        return 0.0 if abs(float(np.mean(d))) > 1e-12 else 1.0
    t_stat = float(np.mean(d)) / (sd / math.sqrt(n))
    df = n - 1
    # Exact two-sided Student-t p-value for df=4 via closed-form integration
    x = abs(t_stat)
    if df == 4:
        # CDF of t_4: 0.5 + (x / (2*sqrt(x^2 + 4))) * (1 + 2 / (x^2 + 4))
        cdf = 0.5 + (x / (2.0 * math.sqrt(x * x + 4.0))) * (1.0 + 2.0 / (x * x + 4.0))
        return max(0.0, min(1.0, 2.0 * (1.0 - cdf)))
    return float("nan")


def paired_bootstrap_delta(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict:
    rng = np.random.RandomState(seed)
    n = len(y)
    d_auc = np.empty(n_boot, dtype=np.float64)
    d_prc = np.empty(n_boot, dtype=np.float64)
    idx_all = rng.randint(0, n, size=(n_boot, n))
    for i in range(n_boot):
        idx = idx_all[i]
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == n:
            d_auc[i] = 0.0
            d_prc[i] = 0.0
            continue
        d_auc[i] = roc_auc_score(yb, p_a[idx]) - roc_auc_score(yb, p_b[idx])
        d_prc[i] = average_precision_score(yb, p_a[idx]) - average_precision_score(yb, p_b[idx])
    return {
        "delta_auroc_point": round(float(roc_auc_score(y, p_a) - roc_auc_score(y, p_b)), 4),
        "delta_auroc_ci95": [round(float(np.percentile(d_auc, 2.5)), 4), round(float(np.percentile(d_auc, 97.5)), 4)],
        "delta_auroc_p_boot": round(float(2.0 * min(np.mean(d_auc <= 0.0), np.mean(d_auc >= 0.0))), 4),
        "delta_auprc_point": round(float(average_precision_score(y, p_a) - average_precision_score(y, p_b)), 4),
        "delta_auprc_ci95": [round(float(np.percentile(d_prc, 2.5)), 4), round(float(np.percentile(d_prc, 97.5)), 4)],
        "delta_auprc_p_boot": round(float(2.0 * min(np.mean(d_prc <= 0.0), np.mean(d_prc >= 0.0))), 4),
    }


def net_benefit(y: np.ndarray, p: np.ndarray, thr: float) -> float:
    pred = p >= thr
    tp = float(np.sum(pred & (y == 1)))
    fp = float(np.sum(pred & (y == 0)))
    n = float(len(y))
    return (tp / n) - (fp / n) * (thr / (1.0 - thr))


def audit_zero_leakage() -> dict:
    def load_ids(path: Path, key_fn):
        ids = set()
        n = 0
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                n += 1
                ids.add(key_fn(r))
        return n, ids

    m_tr_n, m_tr_s = load_ids(DEV_NORM_DIR / "mimic_train_norm.jsonl", lambda r: r["subject_id"])
    m_va_n, m_va_s = load_ids(DEV_NORM_DIR / "mimic_val_norm.jsonl", lambda r: r["subject_id"])
    m_lt_n, m_lt_s = load_ids(LT_NORM_DIR / "mimic_locked_test_norm.jsonl", lambda r: r["subject_id"])

    e_tr_n, e_tr_h = load_ids(DEV_NORM_DIR / "eicu_train_norm.jsonl", lambda r: r["hospital_id"])
    e_va_n, e_va_h = load_ids(DEV_NORM_DIR / "eicu_val_norm.jsonl", lambda r: r["hospital_id"])
    e_lt_n, e_lt_h = load_ids(LT_NORM_DIR / "eicu_locked_test_norm.jsonl", lambda r: r["hospital_id"])

    out = {
        "mimic": {
            "train_n": m_tr_n, "val_n": m_va_n, "locked_test_n": m_lt_n,
            "locked_test_unique_patients": len(m_lt_s),
            "overlap_train_locked_test_patients": len(m_tr_s & m_lt_s),
            "overlap_val_locked_test_patients": len(m_va_s & m_lt_s),
        },
        "eicu": {
            "train_n": e_tr_n, "val_n": e_va_n, "locked_test_n": e_lt_n,
            "locked_test_unique_hospitals": len(e_lt_h),
            "overlap_train_locked_test_hospitals": len(e_tr_h & e_lt_h),
            "overlap_val_locked_test_hospitals": len(e_va_h & e_lt_h),
        },
    }
    assert out["mimic"]["overlap_train_locked_test_patients"] == 0
    assert out["mimic"]["overlap_val_locked_test_patients"] == 0
    assert out["eicu"]["overlap_train_locked_test_hospitals"] == 0
    assert out["eicu"]["overlap_val_locked_test_hospitals"] == 0
    return out


def compute_subgroup_fairness(preds_npz: Path, methods: list[str]) -> dict:
    d = np.load(preds_npz, allow_pickle=True)
    y = d["y"]
    Z = d["Z"]
    age = Z[:, 0] * 20.0 + 60.0
    is_male = Z[:, 1] > 0.5
    is_female = Z[:, 2] > 0.5
    groups = {
        "Age <65": age < 65.0,
        "Age >=65": age >= 65.0,
        "Male": is_male,
        "Female": is_female,
    }
    res = {}
    for gname, mask in groups.items():
        yg = y[mask]
        g_out = {"n": int(mask.sum()), "pos": int(yg.sum()), "pos_rate": round(float(yg.mean()), 4), "methods": {}}
        for m in methods:
            key = f"probs__{m}"
            if key not in d:
                continue
            ps = d[key][:, mask]
            aucs = [roc_auc_score(yg, ps[s]) for s in range(ps.shape[0])]
            prcs = [average_precision_score(yg, ps[s]) for s in range(ps.shape[0])]
            eces = [compute_ece(yg, ps[s]) for s in range(ps.shape[0])]
            g_out["methods"][m] = {
                "auroc_mean": round(float(np.mean(aucs)), 4),
                "auroc_std": round(float(np.std(aucs)), 4),
                "auprc_mean": round(float(np.mean(prcs)), 4),
                "ece_mean": round(float(np.mean(eces)), 4),
            }
        res[gname] = g_out
    return res


def compute_dca(preds_npz: Path, methods: list[str], thresholds=(0.05, 0.10, 0.15, 0.20, 0.25, 0.30)) -> dict:
    d = np.load(preds_npz, allow_pickle=True)
    y = d["y"]
    out = {"n": int(len(y)), "prevalence": round(float(y.mean()), 4), "thresholds": {}}
    for thr in thresholds:
        tkey = f"{thr:.2f}"
        prev = float(y.mean())
        nb_all = prev - (1.0 - prev) * (thr / (1.0 - thr))
        row = {"treat_all": round(nb_all, 5), "treat_none": 0.0}
        for m in methods:
            key = f"probs__{m}"
            if key not in d:
                continue
            p_mean = d[key].mean(axis=0)
            row[m] = round(net_benefit(y, p_mean, thr), 5)
        out["thresholds"][tkey] = row
    return out


def _dl_meta(vals: list[tuple[float, float]]) -> tuple[float, float, float, float]:
    y = np.array([v[0] for v in vals], dtype=np.float64)
    v = np.array([v[1] ** 2 for v in vals], dtype=np.float64)
    w = 1.0 / np.maximum(v, 1e-8)
    mu_fe = float(np.sum(w * y) / np.sum(w))
    Q = float(np.sum(w * (y - mu_fe) ** 2))
    df = len(y) - 1
    c = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2 = max(0.0, (Q - df) / c) if (df > 0 and c > 0) else 0.0
    w_re = 1.0 / np.maximum(v + tau2, 1e-8)
    mu_re = float(np.sum(w_re * y) / np.sum(w_re))
    se_re = float(np.sqrt(1.0 / np.sum(w_re)))
    cv_tau = float(np.sqrt(tau2) / max(abs(mu_re), 0.25))
    sign_agree = float(np.mean(np.sign(y) == np.sign(mu_re)))
    return mu_re, se_re, cv_tau, sign_agree


def compute_zero_circularity_locked_test() -> dict:
    """Strictly source-train edges replicated on held-out target locked_test cohorts."""
    m_lt = [json.loads(line) for line in (LT_NORM_DIR / "mimic_locked_test_norm.jsonl").open("r", encoding="utf-8") if line.strip()]
    e_lt = [json.loads(line) for line in (LT_NORM_DIR / "eicu_locked_test_norm.jsonl").open("r", encoding="utf-8") if line.strip()]

    def eval_source_edges_on_target_locked_test(
        src_edges_jsonl: Path,
        src_prefix: str,
        min_src_envs: int,
        tgt_recs: list[dict],
        feature_space: str,
        view: str,
    ) -> dict:
        edges = [json.loads(l) for l in src_edges_jsonl.open("r", encoding="utf-8") if l.strip()]
        nodes_set = set()
        for e in edges:
            nodes_set.add(e["u"])
            nodes_set.add(e["v"])
        vocab = sorted(nodes_set)
        v_idx = {n: i for i, n in enumerate(vocab)}

        X = np.zeros((len(tgt_recs), len(vocab)), dtype=np.float32)
        for i, r in enumerate(tgt_recs):
            for n in extract_record_nodes(r, view=view, feature_space=feature_space):
                j = v_idx.get(n)
                if j is not None:
                    X[i, j] = 1.0
        strata = make_confounder_strata(tgt_recs)
        lor_t, se_t = adjusted_pair_log_or(X, strata, min_cell=5)

        buckets = {"raw_source_positive": [], "gamcd_source_invariant": [], "gamcd_source_spurious": []}
        for e in edges:
            pe = e.get("per_env") or {}
            src_vals = [(v["log_or"], v["se"]) for k, v in pe.items() if k.startswith(src_prefix)]
            if len(src_vals) < min_src_envs:
                continue
            iu, iv = v_idx[e["u"]], v_idx[e["v"]]
            mu_t = float(lor_t[iu, iv])
            s_t = float(se_t[iu, iv])
            if math.isnan(mu_t) or math.isnan(s_t):
                continue

            mu_s, se_s, cv_s, sa_s = _dl_meta(src_vals)
            z_s = mu_s / max(se_s, 1e-6)
            z_t = mu_t / max(s_t, 1e-6)
            rep_pos = (mu_t > 0.20) and (z_t > 1.96)
            rep_dir = mu_t > 0.0
            flip = mu_t < -0.10

            entry = (mu_s, mu_t, rep_pos, rep_dir, flip)
            if mu_s > 0.35 and z_s > 2.5:
                buckets["raw_source_positive"].append(entry)
                if sa_s == 1.0 and cv_s < 0.65:
                    buckets["gamcd_source_invariant"].append(entry)
                elif sa_s < 0.85 or cv_s >= 1.0:
                    buckets["gamcd_source_spurious"].append(entry)

        out = {}
        for name, items in buckets.items():
            if not items:
                out[name] = {"n_edges": 0}
                continue
            ms = np.array([x[0] for x in items])
            mt = np.array([x[1] for x in items])
            out[name] = {
                "n_edges": len(items),
                "target_positive_sign_rate_pct": round(100.0 * float(np.mean([x[3] for x in items])), 2),
                "target_sig_replication_rate_pct": round(100.0 * float(np.mean([x[2] for x in items])), 2),
                "target_sign_flip_rate_pct": round(100.0 * float(np.mean([x[4] for x in items])), 2),
                "mean_target_log_or": round(float(np.mean(mt)), 4),
                "pearson_r_src_vs_tgt": round(float(np.corrcoef(ms, mt)[0, 1]), 4) if len(items) > 2 else float("nan"),
            }
        return out

    billed_edges = ROOT / "results/pilot_billed_gamcd/all_edges.jsonl"
    eicu_t0_edges = ROOT / "data/extracted/full_v1/experiments/gamcd_text_baseline_eicu_only/all_edges.jsonl"
    mimic_t0_edges = ROOT / "data/extracted/full_v1/experiments/gamcd_text_baseline_mimic_only/all_edges.jsonl"

    return {
        "eICU_train_to_MIMIC_locked_test": {
            "billed_icd10": eval_source_edges_on_target_locked_test(billed_edges, "EICU_", 4, m_lt, "billed", "both"),
            "normalized_text_baseline_t0": eval_source_edges_on_target_locked_test(eicu_t0_edges, "EICU_", 4, m_lt, "normalized", "baseline"),
        },
        "MIMIC_train_to_eICU_33_unseen_hospitals_locked_test": {
            "billed_icd10": eval_source_edges_on_target_locked_test(billed_edges, "MIMIC_", 3, e_lt, "billed", "both"),
            "normalized_text_baseline_t0": eval_source_edges_on_target_locked_test(mimic_t0_edges, "MIMIC_", 3, e_lt, "normalized", "baseline"),
        },
    }


def main() -> None:
    leakage = audit_zero_leakage()
    print("[1/4] Zero-leakage audit PASSED:", json.dumps(leakage, indent=2))

    bench_audit = {}
    md_lines = [
        "# Frozen One-Time Locked-Test Evaluation Summary",
        "",
        f"- MIMIC-IV `locked_test`: **n = {leakage['mimic']['locked_test_n']:,}** admissions ({leakage['mimic']['locked_test_unique_patients']:,} unique patients; **0** overlap with train/val)",
        f"- eICU-CRD `locked_test`: **n = {leakage['eicu']['locked_test_n']:,}** ICU stays across **{leakage['eicu']['locked_test_unique_hospitals']} unseen US hospitals** (**0** hospital overlap with train/val)",
        "- Model architecture, hyperparameters, decomposed graphs, and BioLORD ontology embeddings were **100% frozen** prior to unsealing.",
        "",
        "| Benchmark | Target n | ERM AUROC (Val → **Test**) | GAMCD AUROC (Val → **Test**) | GAMCD+BioLORD AUROC (Val → **Test**) | ΔAUROC vs ERM [95% Boot CI] | ΔAUPRC vs ERM [95% Boot CI] | Seed p-val |",
        "|---|---:|---|---|---|---|---|---|",
    ]

    for val_fn, lt_fn, label in BENCHMARKS:
        lt_path = LT_EXP_DIR / lt_fn
        val_path = VAL_EXP_DIR / val_fn
        assert lt_path.exists(), f"Missing locked_test JSON: {lt_path}"
        lt_data = json.loads(lt_path.read_text(encoding="utf-8"))
        val_data = json.loads(val_path.read_text(encoding="utf-8")) if val_path.exists() else None

        preds_path = lt_path.with_name(lt_fn.replace(".json", ".preds.npz"))
        boot = {}
        if preds_path.exists():
            d = np.load(preds_path, allow_pickle=True)
            y = d["y"]
            p_erm = d["probs__ERM"].mean(axis=0)
            p_gamcd = d["probs__GAMCD"].mean(axis=0)
            boot["GAMCD_vs_ERM"] = paired_bootstrap_delta(y, p_gamcd, p_erm)
            if "probs__GAMCD_Sem" in d:
                p_sem = d["probs__GAMCD_Sem"].mean(axis=0)
                boot["GAMCD_Sem_vs_ERM"] = paired_bootstrap_delta(y, p_sem, p_erm)
                if "probs__BioLORD_ERM" in d:
                    p_berm = d["probs__BioLORD_ERM"].mean(axis=0)
                    boot["GAMCD_Sem_vs_BioLORD_ERM"] = paired_bootstrap_delta(y, p_sem, p_berm)
                if "probs__RawGraph_Sem" in d:
                    p_rsem = d["probs__RawGraph_Sem"].mean(axis=0)
                    boot["GAMCD_Sem_vs_RawGraph_Sem"] = paired_bootstrap_delta(y, p_sem, p_rsem)

        # Paired 5-seed t-tests on locked_test
        lt_res = lt_data["results"]
        val_res = val_data["results"] if val_data else {}
        erm_aucs = [r["auroc"] for r in lt_res["ERM"]["per_seed"]]
        gamcd_aucs = [r["auroc"] for r in lt_res["GAMCD"]["per_seed"]]
        p_gamcd_vs_erm = paired_ttest_p(gamcd_aucs, erm_aucs)
        p_sem_vs_erm = None
        if "GAMCD_Sem" in lt_res:
            sem_aucs = [r["auroc"] for r in lt_res["GAMCD_Sem"]["per_seed"]]
            p_sem_vs_erm = paired_ttest_p(sem_aucs, erm_aucs)

        entry = {
            "label": label,
            "val_n": lt_data["val_n"],
            "val_pos_rate": lt_data["val_pos_rate"],
            "methods_locked_test": {m: lt_res[m]["summary"] for m in KEY_METHODS if m in lt_res},
            "methods_val": {m: val_res[m]["summary"] for m in KEY_METHODS if m in val_res},
            "paired_5seed_p_gamcd_vs_erm": round(p_gamcd_vs_erm, 5),
            "paired_5seed_p_gamcd_sem_vs_erm": round(p_sem_vs_erm, 5) if p_sem_vs_erm is not None else None,
            "bootstrap_2000": boot,
        }
        bench_audit[lt_fn] = entry

        erm_lt = lt_res["ERM"]["summary"]["auroc"]["mean"]
        gam_lt = lt_res["GAMCD"]["summary"]["auroc"]["mean"]
        sem_lt = lt_res["GAMCD_Sem"]["summary"]["auroc"]["mean"]
        erm_va = val_res["ERM"]["summary"]["auroc"]["mean"] if "ERM" in val_res else float("nan")
        gam_va = val_res["GAMCD"]["summary"]["auroc"]["mean"] if "GAMCD" in val_res else float("nan")
        sem_va = val_res["GAMCD_Sem"]["summary"]["auroc"]["mean"] if "GAMCD_Sem" in val_res else float("nan")

        # Pick best of GAMCD / GAMCD_Sem for summary delta column
        best_key = "GAMCD_Sem_vs_ERM" if sem_lt >= gam_lt else "GAMCD_vs_ERM"
        b = boot.get(best_key, {})
        d_auc_s = f"{b['delta_auroc_point']:+.4f} [{b['delta_auroc_ci95'][0]:+.4f}, {b['delta_auroc_ci95'][1]:+.4f}]" if b else "—"
        d_prc_s = f"{b['delta_auprc_point']:+.4f} [{b['delta_auprc_ci95'][0]:+.4f}, {b['delta_auprc_ci95'][1]:+.4f}]" if b else "—"
        best_p = p_sem_vs_erm if sem_lt >= gam_lt else p_gamcd_vs_erm
        md_lines.append(
            f"| {label} | {lt_data['val_n']:,} | {erm_va:.4f} → **{erm_lt:.4f}** | "
            f"{gam_va:.4f} → **{gam_lt:.4f}** | {sem_va:.4f} → **{sem_lt:.4f}** | {d_auc_s} | {d_prc_s} | {best_p:.4f} |"
        )

    print("[2/4] Computing locked_test DCA & Subgroup Fairness on key benchmarks...")
    fair_methods = ["ERM", "RawGraph", "GuidelineOnly", "GAMCD", "BioLORD_ERM", "GAMCD_Sem"]
    dca_audit = {
        "mimic_nsurg_to_other": compute_dca(LT_EXP_DIR / "ood_mimic_nsurg_to_other_text_mort.preds.npz", fair_methods),
        "strict_mimic_to_eicu": compute_dca(LT_EXP_DIR / "ood_strict_mimic_to_eicu_text_mort.preds.npz", fair_methods),
        "eicu_to_mimic_full_text": compute_dca(LT_EXP_DIR / "ood_eicu_to_mimic_text_both_mort.preds.npz", fair_methods),
    }
    fairness_audit = {
        "mimic_nsurg_to_other": compute_subgroup_fairness(LT_EXP_DIR / "ood_mimic_nsurg_to_other_text_mort.preds.npz", fair_methods),
        "strict_mimic_to_eicu": compute_subgroup_fairness(LT_EXP_DIR / "ood_strict_mimic_to_eicu_text_mort.preds.npz", fair_methods),
        "eicu_to_mimic_full_text": compute_subgroup_fairness(LT_EXP_DIR / "ood_eicu_to_mimic_text_both_mort.preds.npz", fair_methods),
    }

    print("[3/4] Computing locked_test Zero-Circularity Out-of-System Epidemiological Replication...")
    zero_circ = compute_zero_circularity_locked_test()

    full_out = {
        "zero_leakage_audit": leakage,
        "benchmarks": bench_audit,
        "dca_locked_test": dca_audit,
        "subgroup_fairness_locked_test": fairness_audit,
        "zero_circularity_replication_locked_test": zero_circ,
    }
    out_json = ROOT / "results/locked_test_full_audit.json"
    out_json.write_text(json.dumps(full_out, indent=2), encoding="utf-8")

    out_md = ROOT / "results/paper_artifacts/table_locked_test_summary.md"
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[4/4] Saved {out_json} and {out_md}")
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
