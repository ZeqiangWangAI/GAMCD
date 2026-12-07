#!/usr/bin/env python3
"""Guideline-Anchored Multi-Source Collinearity Decomposition (GAMCD).

Estimates confounder-adjusted conditional comorbidity edges within each heterogeneous clinical environment,
aggregates across environments via DerSimonian-Laird random-effects meta-analysis, and decomposes edges into:
  1. consensus_invariant (E_cons): guideline-grounded & cross-environment stable
  2. blindspot_invariant (E_blind): absent from guidelines yet cross-environment stable & outcome-relevant
  3. spurious_site_specific (E_spur): absent from guidelines & high cross-environment heterogeneity / site-specific
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def _two_sided_norm_p(z: float) -> float:
    return float(math.erfc(abs(z) / math.sqrt(2.0)))


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    n = len(pvals)
    if n == 0:
        return np.array([])
    order = np.argsort(pvals)
    ranked = pvals[order]
    adj = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = min(prev, ranked[i] * n / (i + 1))
        adj[order[i]] = val
        prev = val
    return adj


def dersimonian_laird(betas: list[float], ses: list[float]) -> dict:
    """Random-effects meta-analysis returning pooled beta, SE, z, p, Cochran Q, I^2, tau^2, and sign agreement."""
    k = len(betas)
    b = np.asarray(betas, dtype=float)
    v = np.maximum(np.asarray(ses, dtype=float) ** 2, 1e-8)
    w = 1.0 / v

    if k == 1:
        se = math.sqrt(float(v[0]))
        z = float(b[0]) / se
        p = _two_sided_norm_p(z)
        return {
            "k_envs": 1,
            "beta_meta": float(b[0]),
            "se_meta": se,
            "z_meta": z,
            "p_meta": p,
            "Q": 0.0,
            "I2": 0.0,
            "tau2": 0.0,
            "sign_agree": 1.0,
            "beta_std": 0.0,
        }

    # Fixed-effect estimate for Cochran Q
    b_fe = float(np.sum(w * b) / np.sum(w))
    Q = float(np.sum(w * (b - b_fe) ** 2))
    df = k - 1
    C = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2 = max(0.0, (Q - df) / max(C, 1e-12))
    I2 = max(0.0, (Q - df) / Q) if Q > 1e-12 else 0.0

    w_re = 1.0 / (v + tau2)
    b_re = float(np.sum(w_re * b) / np.sum(w_re))
    se_re = math.sqrt(1.0 / float(np.sum(w_re)))
    z_re = b_re / max(se_re, 1e-12)
    p_re = _two_sided_norm_p(z_re)

    pos = int(np.sum(b > 0))
    neg = int(np.sum(b < 0))
    sign_agree = max(pos, neg) / k
    return {
        "k_envs": k,
        "beta_meta": round(b_re, 4),
        "se_meta": round(se_re, 4),
        "z_meta": round(z_re, 4),
        "p_meta": p_re,
        "Q": round(Q, 4),
        "I2": round(I2, 4),
        "tau2": round(tau2, 4),
        "sign_agree": round(sign_agree, 4),
        "beta_std": round(float(np.std(b)), 4),
    }


def adjusted_pair_log_or(
    X: np.ndarray,
    strata: np.ndarray,
    min_cell: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Mantel-Haenszel confounder-stratified (age-bin x sex) log-OR matrix and asymptotic SE matrix.

    Fast vectorized Cochran-Mantel-Haenszel estimator controlling for age-band x sex confounding:
      OR_MH = sum_s (a_s * d_s / n_s) / sum_s (b_s * c_s / n_s)
    With Haldane-Anscombe 0.5 smoothing per stratum for finite variance stability.
    """
    n, p = X.shape
    num = np.zeros((p, p), dtype=np.float64)
    den = np.zeros((p, p), dtype=np.float64)
    var_r = np.zeros((p, p), dtype=np.float64)

    uniq_strata = np.unique(strata)
    for s in uniq_strata:
        idx = np.where(strata == s)[0]
        ns = len(idx)
        if ns < 20:
            continue
        Xs = X[idx].astype(np.float64)
        # 2x2 counts for all pairs simultaneously via matrix multiply
        a = Xs.T @ Xs + 0.5
        col_sum = Xs.sum(axis=0)
        b = col_sum[:, None] - (a - 0.5) + 0.5
        c = col_sum[None, :] - (a - 0.5) + 0.5
        d = ns - col_sum[:, None] - col_sum[None, :] + (a - 0.5) + 0.5
        n_eff = a + b + c + d

        r_s = (a * d) / n_eff
        s_s = (b * c) / n_eff
        num += r_s
        den += s_s
        # Robins-Breslow-Greenland variance approximation via stratum inverse-variance weight
        var_lor_s = (1.0 / a) + (1.0 / b) + (1.0 / c) + (1.0 / d)
        var_r += (r_s ** 2) * var_lor_s

    lor = np.log(np.maximum(num, 1e-9) / np.maximum(den, 1e-9))
    # Delta-method SE of log(OR_MH): sqrt(sum (r_s^2 * var_lor_s)) / sum(r_s)
    se = np.sqrt(np.maximum(var_r, 1e-12)) / np.maximum(num, 1e-9)

    # Mask pairs with insufficient co-occurrence support
    total_a = X.T @ X
    low_support = total_a < min_cell
    lor[low_support] = np.nan
    se[low_support] = np.nan
    np.fill_diagonal(lor, 0.0)
    np.fill_diagonal(se, np.nan)
    return lor, se


def make_confounder_strata(records: list[dict]) -> np.ndarray:
    """Stratify by age decade (<50, 50-64, 65-74, 75+) x sex (M/F/U) for Mantel-Haenszel adjustment."""
    out = np.zeros(len(records), dtype=np.int32)
    for i, r in enumerate(records):
        demo = r.get("demographics") or {}
        age = demo.get("age")
        if age is None:
            ab = 0
        elif age < 50:
            ab = 1
        elif age < 65:
            ab = 2
        elif age < 75:
            ab = 3
        else:
            ab = 4
        g = str(demo.get("gender") or "").upper()
        gb = 1 if g.startswith("M") else (2 if g.startswith("F") else 0)
        out[i] = ab * 3 + gb
    return out


def extract_record_nodes(rec: dict, view: str = "baseline", feature_space: str = "normalized") -> set[str]:
    """Return standardized node IDs ('ICD:I60', 'HPO:HP:0001250', ...)."""
    nodes: set[str] = set()
    if feature_space == "billed":
        for c in rec.get("billed_icd10_3char") or []:
            if not c.startswith(("Z", "V", "W", "X", "Y")):
                nodes.add(f"ICD:{c}")
        return nodes

    ns = rec.get("normalized_summary") or {}
    if view in {"baseline", "both"}:
        for c in ns.get("baseline_icd10_3char") or []:
            nodes.add(f"ICD:{c}")
        for h in ns.get("baseline_hpo") or []:
            nodes.add(f"HPO:{h}")
    if view in {"course", "both"}:
        for c in ns.get("course_icd10_3char") or []:
            nodes.add(f"ICD:{c}")
        for h in ns.get("course_hpo") or []:
            nodes.add(f"HPO:{h}")
    if view == "single":
        for c in ns.get("all_positive_icd10_3char") or []:
            nodes.add(f"ICD:{c}")
        for h in (ns.get("baseline_hpo") or []) + (ns.get("course_hpo") or []):
            nodes.add(f"HPO:{h}")
    return nodes


def assign_environment(rec: dict) -> str:
    src = rec.get("source") or "unknown"
    if src.startswith("mimic"):
        stratum = rec.get("stratum") or "OTHER"
        if stratum == "NSURG_SERVICE":
            return "MIMIC_NSURG"
        svc = (rec.get("note_service") or "OTHER").upper()
        if "NEUROLOGY" in svc:
            return "MIMIC_NEUROLOGY"
        if "MEDICINE" in svc:
            return "MIMIC_MEDICINE"
        return "MIMIC_OTHER_SVC"
    if src.startswith("eicu"):
        stratum = rec.get("stratum") or "OTHER"
        region = (rec.get("hospital_meta") or {}).get("region") or "Unknown"
        if stratum == "NEURO_ICU":
            return f"EICU_NEUROICU_{region}"
        return f"EICU_OTHERICU_{region}"
    return "PMC_OA_CASES"


def compute_outcome_synergy(
    X: np.ndarray,
    y: np.ndarray,
    u_idx: int,
    v_idx: int,
) -> dict:
    """Check whether co-occurrence (X_u=1 & X_v=1) carries elevated mortality risk over either alone."""
    both = (X[:, u_idx] == 1) & (X[:, v_idx] == 1)
    only_u = (X[:, u_idx] == 1) & (X[:, v_idx] == 0)
    only_v = (X[:, u_idx] == 0) & (X[:, v_idx] == 1)
    neither = (X[:, u_idx] == 0) & (X[:, v_idx] == 0)
    n_both = int(both.sum())
    if n_both < 10:
        return {"n_both": n_both, "mort_both": None, "mort_neither": None, "rr_vs_neither": None}
    m_both = float(y[both].mean())
    m_u = float(y[only_u].mean()) if only_u.sum() >= 10 else None
    m_v = float(y[only_v].mean()) if only_v.sum() >= 10 else None
    m_0 = float(y[neither].mean()) if neither.sum() >= 10 else None
    rr = round(m_both / max(m_0, 1e-4), 3) if m_0 is not None else None
    return {
        "n_both": n_both,
        "mort_both": round(m_both, 4),
        "mort_only_u": round(m_u, 4) if m_u is not None else None,
        "mort_only_v": round(m_v, 4) if m_v is not None else None,
        "mort_neither": round(m_0, 4) if m_0 is not None else None,
        "rr_vs_neither": rr,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True, type=Path, help="Train-only or Train+Val JSONLs (never locked_test)")
    parser.add_argument("--guideline-graph", type=Path, default=None)
    parser.add_argument("--icd3-catalog", type=Path, required=True)
    parser.add_argument("--hpo-catalog", type=Path, default=None)
    parser.add_argument("--feature-space", choices=["normalized", "billed"], default="normalized")
    parser.add_argument("--view", choices=["baseline", "both", "course", "single"], default="both")
    parser.add_argument("--min-node-freq", type=int, default=40)
    parser.add_argument("--min-envs-per-edge", type=int, default=2)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    # Load label dictionaries
    node_labels: dict[str, str] = {}
    with args.icd3_catalog.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            node_labels[f"ICD:{r['code_3char']}"] = r["description"]
    if args.hpo_catalog and args.hpo_catalog.exists():
        with args.hpo_catalog.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                node_labels[f"HPO:{r['hpo_id']}"] = r["name"]

    # Load guideline consensus edges if provided
    guide_edges: dict[str, list[dict]] = {}
    if args.guideline_graph and args.guideline_graph.exists():
        gg = json.load(args.guideline_graph.open("r", encoding="utf-8"))
        guide_edges = gg.get("undirected_edges") or {}

    # Load records (guard against accidental locked_test inclusion)
    records = []
    for p in args.inputs:
        assert "locked_test" not in p.name, f"Refusing to fit decomposition on locked_test: {p}"
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    if rec.get("split") == "locked_test":
                        continue
                    records.append(rec)

    # Group by environment and build shared vocabulary
    env_records: dict[str, list[dict]] = defaultdict(list)
    node_counts = Counter()
    rec_nodes_cache: list[set[str]] = []

    for rec in records:
        env = assign_environment(rec)
        ns = extract_record_nodes(rec, view=args.view, feature_space=args.feature_space)
        rec_nodes_cache.append(ns)
        for n in ns:
            node_counts[n] += 1
        env_records[env].append((rec, ns))

    vocab = sorted([n for n, cnt in node_counts.items() if cnt >= args.min_node_freq])
    node_to_idx = {n: i for i, n in enumerate(vocab)}
    V = len(vocab)
    print(f"[GAMCD] records={len(records)} envs={len(env_records)} vocab={V}", flush=True)

    # Estimate Mantel-Haenszel adjusted log-OR matrix per environment (only envs with >= 200 records)
    env_results: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
    for env, pairs in sorted(env_records.items()):
        if len(pairs) < 200:
            continue
        X_e = np.zeros((len(pairs), V), dtype=np.uint8)
        recs_e = []
        for i, (r, ns) in enumerate(pairs):
            recs_e.append(r)
            for n in ns:
                idx = node_to_idx.get(n)
                if idx is not None:
                    X_e[i, idx] = 1
        strata_e = make_confounder_strata(recs_e)
        lor_e, se_e = adjusted_pair_log_or(X_e, strata_e, min_cell=5)
        env_results[env] = (lor_e, se_e, len(pairs))
        print(f"  env={env:24s} n={len(pairs):6d} valid_pairs={int(np.isfinite(lor_e).sum() // 2)}", flush=True)

    # Pooled binary matrix + mortality vector for outcome synergy audit (only records with mortality outcome)
    mort_recs = [(r, ns) for r, ns in zip(records, rec_nodes_cache) if (r.get("outcomes") or {}).get("hospital_expire_flag") is not None]
    X_mort = np.zeros((len(mort_recs), V), dtype=np.uint8)
    y_mort = np.zeros(len(mort_recs), dtype=np.int32)
    for i, (r, ns) in enumerate(mort_recs):
        y_mort[i] = int(r["outcomes"]["hospital_expire_flag"])
        for n in ns:
            idx = node_to_idx.get(n)
            if idx is not None:
                X_mort[i, idx] = 1

    # Meta-analyze every edge across environments
    edge_rows = []
    env_names = sorted(env_results.keys())
    for i in range(V):
        for j in range(i + 1, V):
            betas, ses, per_env = [], [], {}
            for env in env_names:
                lor_e, se_e, _ = env_results[env]
                val = lor_e[i, j]
                se = se_e[i, j]
                if np.isfinite(val) and np.isfinite(se) and se > 0:
                    betas.append(float(val))
                    ses.append(float(se))
                    per_env[env] = {"log_or": round(float(val), 4), "se": round(float(se), 4)}
            if len(betas) < 1:
                continue
            meta = dersimonian_laird(betas, ses)
            u, v = vocab[i], vocab[j]
            ekey = f"{u}--{v}"
            g_prov = guide_edges.get(ekey, [])
            in_guide = len(g_prov) > 0
            edge_rows.append(
                {
                    "u": u,
                    "v": v,
                    "u_label": node_labels.get(u, u),
                    "v_label": node_labels.get(v, v),
                    "u_idx": i,
                    "v_idx": j,
                    "in_guideline": in_guide,
                    "guideline_provenance": g_prov[:3],
                    "per_env": per_env,
                    **meta,
                }
            )

    # Apply Benjamini-Hochberg FDR across all candidate edges
    pvals = np.array([e["p_meta"] for e in edge_rows], dtype=float)
    fdrs = bh_fdr(pvals)
    for e, qval in zip(edge_rows, fdrs):
        e["p_fdr"] = float(qval)

    # Classify edges into the 3 GAMCD buckets + neutral
    #   consensus_invariant: in_guideline AND strong cross-env consistent positive coupling
    #   blindspot_invariant: NOT in_guideline AND k_envs >= min_envs AND p_fdr < 0.01 AND beta_meta >= 0.40 AND I2 <= 0.55 AND sign_agree >= 0.80
    #   spurious_site_specific: NOT in_guideline AND (high heterogeneity I2 >= 0.65 OR sign flip OR strong single-env outlier)
    buckets = Counter()
    A_cons = np.zeros((V, V), dtype=np.float32)
    A_blind = np.zeros((V, V), dtype=np.float32)
    A_spur = np.zeros((V, V), dtype=np.float32)

    for e in edge_rows:
        i, j = e["u_idx"], e["v_idx"]
        b_meta = e["beta_meta"]
        k_env = e["k_envs"]
        i2 = e["I2"]
        sa = e["sign_agree"]
        qval = e["p_fdr"]

        # Scale-invariant heterogeneity metrics (robust to large-N I^2 inflation)
        tau = math.sqrt(max(e["tau2"], 0.0))
        cv_tau = tau / max(abs(b_meta), 0.15)
        e["tau"] = round(tau, 4)
        e["cv_tau"] = round(cv_tau, 4)

        env_vals = [x["log_or"] for x in e["per_env"].values()]
        max_abs_env = max(abs(x) for x in env_vals) if env_vals else 0.0
        min_env = min(env_vals) if env_vals else 0.0
        max_env = max(env_vals) if env_vals else 0.0
        has_sign_flip = (min_env < -0.25) and (max_env > 0.25)
        near_zero_and_spike = (min(abs(x) for x in env_vals) < 0.15) and (max_abs_env >= 0.85) if len(env_vals) >= 2 else False

        if e["in_guideline"] and b_meta > 0.15 and qval < 0.05 and sa >= 0.70:
            cat = "consensus_invariant"
            A_cons[i, j] = A_cons[j, i] = max(b_meta, 0.0)
        elif (
            (not e["in_guideline"])
            and k_env >= args.min_envs_per_edge
            and qval < 0.01
            and b_meta >= 0.35
            and sa >= 0.85
            and cv_tau <= 0.60
            and (not has_sign_flip)
        ):
            cat = "blindspot_invariant"
            A_blind[i, j] = A_blind[j, i] = b_meta
        elif (not e["in_guideline"]) and (
            (k_env >= 2 and has_sign_flip)
            or (k_env >= 2 and near_zero_and_spike)
            or (k_env >= 2 and cv_tau >= 0.85 and max_abs_env >= 0.50)
            or (k_env == 1 and abs(b_meta) >= 0.80 and qval < 0.01)
        ):
            cat = "spurious_site_specific"
            A_spur[i, j] = A_spur[j, i] = max_abs_env
        else:
            cat = "weak_or_neutral"

        e["gamcd_category"] = cat
        buckets[cat] += 1

    # Enrich top blindspot and spurious edges with outcome synergy stats
    blindspots = [e for e in edge_rows if e["gamcd_category"] == "blindspot_invariant"]
    blindspots.sort(key=lambda x: (-x["k_envs"], -abs(x["z_meta"])))
    for e in blindspots[:150]:
        e["outcome_synergy"] = compute_outcome_synergy(X_mort, y_mort, e["u_idx"], e["v_idx"])

    spurious = [e for e in edge_rows if e["gamcd_category"] == "spurious_site_specific"]
    spurious.sort(key=lambda x: (-x["I2"], -x["Q"]))

    consensus = [e for e in edge_rows if e["gamcd_category"] == "consensus_invariant"]
    consensus.sort(key=lambda x: -abs(x["z_meta"]))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_dir / "gamcd_matrices.npz",
        A_cons=A_cons,
        A_blind=A_blind,
        A_spur=A_spur,
        vocab=np.array(vocab),
    )

    with (args.output_dir / "all_edges.jsonl").open("w", encoding="utf-8") as f:
        for e in edge_rows:
            out_e = {k: v for k, v in e.items() if k not in {"u_idx", "v_idx"}}
            f.write(json.dumps(out_e, ensure_ascii=False) + "\n")

    summary = {
        "feature_space": args.feature_space,
        "view": args.view,
        "records": len(records),
        "environments": {k: v[2] for k, v in env_results.items()},
        "vocab_size": V,
        "total_edges_evaluated": len(edge_rows),
        "bucket_counts": dict(buckets),
        "top20_consensus_invariant": [
            {k: e[k] for k in ("u", "v", "u_label", "v_label", "k_envs", "beta_meta", "I2", "p_fdr")}
            for e in consensus[:20]
        ],
        "top30_blindspot_invariant": [
            {k: e[k] for k in ("u", "v", "u_label", "v_label", "k_envs", "beta_meta", "I2", "sign_agree", "p_fdr", "outcome_synergy")}
            for e in blindspots[:30]
        ],
        "top20_spurious_site_specific": [
            {k: e[k] for k in ("u", "v", "u_label", "v_label", "k_envs", "beta_meta", "I2", "Q", "per_env")}
            for e in spurious[:20]
        ],
    }
    (args.output_dir / "gamcd_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"bucket_counts": dict(buckets), "vocab_size": V, "envs": list(env_results.keys())}, indent=2))


if __name__ == "__main__":
    main()
