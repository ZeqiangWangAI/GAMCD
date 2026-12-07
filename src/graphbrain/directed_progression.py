#!/usr/bin/env python3
"""Directed Baseline (T0) -> Inpatient Complication (T1) cross-environment progression analysis.

Strictly distinguishes pre-admission / <=24h baseline diseases & HPO neuroimaging/symptom phenotypes (T0)
from new-onset inpatient course complications (T1 = course \\ baseline), estimating confounder-adjusted
Mantel-Haenszel directed log-ORs across clinical environments and aligning against guideline directed edges.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from graphbrain.collinearity_decompose import (
    assign_environment,
    bh_fdr,
    dersimonian_laird,
    extract_record_nodes,
    make_confounder_strata,
)


def adjusted_directed_log_or(
    X0: np.ndarray,
    X1: np.ndarray,
    strata: np.ndarray,
    min_cell: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Mantel-Haenszel log-OR from baseline matrix X0 (N x P0) to new-onset matrix X1 (N x P1)."""
    n, p0 = X0.shape
    p1 = X1.shape[1]
    num = np.zeros((p0, p1), dtype=np.float64)
    den = np.zeros((p0, p1), dtype=np.float64)
    var_r = np.zeros((p0, p1), dtype=np.float64)

    for s in np.unique(strata):
        idx = np.where(strata == s)[0]
        ns = len(idx)
        if ns < 20:
            continue
        A0 = X0[idx].astype(np.float64)
        A1 = X1[idx].astype(np.float64)
        a = A0.T @ A1 + 0.5
        s0 = A0.sum(axis=0)[:, None]
        s1 = A1.sum(axis=0)[None, :]
        b = s0 - (a - 0.5) + 0.5
        c = s1 - (a - 0.5) + 0.5
        d = ns - s0 - s1 + (a - 0.5) + 0.5
        n_eff = a + b + c + d

        r_s = (a * d) / n_eff
        s_s = (b * c) / n_eff
        num += r_s
        den += s_s
        var_lor_s = (1.0 / a) + (1.0 / b) + (1.0 / c) + (1.0 / d)
        var_r += (r_s ** 2) * var_lor_s

    lor = np.log(np.maximum(num, 1e-9) / np.maximum(den, 1e-9))
    se = np.sqrt(np.maximum(var_r, 1e-12)) / np.maximum(num, 1e-9)
    low = (X0.T @ X1) < min_cell
    lor[low] = np.nan
    se[low] = np.nan
    return lor, se


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True, type=Path)
    parser.add_argument("--guideline-graph", type=Path, default=None)
    parser.add_argument("--icd3-catalog", type=Path, required=True)
    parser.add_argument("--hpo-catalog", type=Path, required=True)
    parser.add_argument("--min-node-freq", type=int, default=40)
    parser.add_argument("--output-json", required=True, type=Path)
    args = parser.parse_args()

    labels: dict[str, str] = {}
    for line in args.icd3_catalog.open("r", encoding="utf-8"):
        r = json.loads(line)
        labels[f"ICD:{r['code_3char']}"] = r["description"]
    for line in args.hpo_catalog.open("r", encoding="utf-8"):
        r = json.loads(line)
        labels[f"HPO:{r['hpo_id']}"] = r["name"]

    guide_dir: dict[str, list] = {}
    guide_undir: dict[str, list] = {}
    if args.guideline_graph and args.guideline_graph.exists():
        gg = json.load(args.guideline_graph.open("r", encoding="utf-8"))
        guide_dir = gg.get("directed_edges") or {}
        guide_undir = gg.get("undirected_edges") or {}

    env_recs: dict[str, list[tuple[dict, set[str], set[str]]]] = defaultdict(list)
    c0, c1 = Counter(), Counter()
    for p in args.inputs:
        assert "locked_test" not in p.name
        for line in p.open("r", encoding="utf-8"):
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("split") == "locked_test":
                continue
            b_nodes = extract_record_nodes(rec, view="baseline", feature_space="normalized")
            c_nodes = extract_record_nodes(rec, view="course", feature_space="normalized") - b_nodes
            if not b_nodes or not c_nodes:
                continue
            for n in b_nodes:
                c0[n] += 1
            for n in c_nodes:
                c1[n] += 1
            env_recs[assign_environment(rec)].append((rec, b_nodes, c_nodes))

    v0 = sorted([n for n, k in c0.items() if k >= args.min_node_freq])
    v1 = sorted([n for n, k in c1.items() if k >= args.min_node_freq])
    i0 = {n: idx for idx, n in enumerate(v0)}
    i1 = {n: idx for idx, n in enumerate(v1)}

    env_mats = {}
    for env, items in sorted(env_recs.items()):
        if len(items) < 200:
            continue
        X0 = np.zeros((len(items), len(v0)), dtype=np.uint8)
        X1 = np.zeros((len(items), len(v1)), dtype=np.uint8)
        recs_e = []
        for idx, (r, b, c) in enumerate(items):
            recs_e.append(r)
            for n in b:
                if n in i0:
                    X0[idx, i0[n]] = 1
            for n in c:
                if n in i1:
                    X1[idx, i1[n]] = 1
        lor, se = adjusted_directed_log_or(X0, X1, make_confounder_strata(recs_e), min_cell=5)
        env_mats[env] = (lor, se, len(items))

    edges = []
    envs = sorted(env_mats.keys())
    for a, u in enumerate(v0):
        for b, v in enumerate(v1):
            if u == v:
                continue
            betas, ses, per_env = [], [], {}
            for env in envs:
                lor, se, _ = env_mats[env]
                val, s = lor[a, b], se[a, b]
                if np.isfinite(val) and np.isfinite(s) and s > 0:
                    betas.append(float(val))
                    ses.append(float(s))
                    per_env[env] = {"log_or": round(float(val), 4), "se": round(float(s), 4)}
            if len(betas) < 2:
                continue
            meta = dersimonian_laird(betas, ses)
            u_s, v_s = sorted([u, v])
            in_g = (f"{u}->{v}" in guide_dir) or (f"{u_s}--{v_s}" in guide_undir)
            edges.append(
                {
                    "baseline_node": u,
                    "complication_node": v,
                    "baseline_label": labels.get(u, u),
                    "complication_label": labels.get(v, v),
                    "in_guideline": in_g,
                    "per_env": per_env,
                    **meta,
                }
            )

    fdrs = bh_fdr(np.array([e["p_meta"] for e in edges], dtype=float))
    for e, q in zip(edges, fdrs):
        e["p_fdr"] = float(q)

    sig_blind = [
        e for e in edges
        if (not e["in_guideline"]) and e["k_envs"] >= 3 and e["p_fdr"] < 0.01 and e["beta_meta"] >= 0.45 and e["sign_agree"] >= 0.85
    ]
    sig_blind.sort(key=lambda x: (-x["k_envs"], -x["z_meta"]))
    sig_cons = [e for e in edges if e["in_guideline"] and e["p_fdr"] < 0.05 and e["beta_meta"] > 0.20]
    sig_cons.sort(key=lambda x: -x["z_meta"])

    out = {
        "environments": {k: v[2] for k, v in env_mats.items()},
        "baseline_vocab": len(v0),
        "complication_vocab": len(v1),
        "total_directed_edges": len(edges),
        "consensus_directed_count": len(sig_cons),
        "blindspot_directed_count": len(sig_blind),
        "top25_consensus_directed": sig_cons[:25],
        "top30_blindspot_directed": sig_blind[:30],
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("baseline_vocab", "complication_vocab", "total_directed_edges", "consensus_directed_count", "blindspot_directed_count")}, indent=2))


if __name__ == "__main__":
    main()
