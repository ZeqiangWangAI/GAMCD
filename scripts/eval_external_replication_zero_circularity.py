#!/usr/bin/env python3
"""Zero-circularity external replication test addressing Ferris et al. (Nature Communications, 2025):
Selects candidate comorbidity edges STRICTLY within Source System A (zero System B data),
then measures out-of-system directional replication and effect-size preservation in Held-out System B:
  Direction 1: eICU-CRD (8 envs, 109 hospitals) -> Held-out MIMIC-IV (4 envs)
  Direction 2: MIMIC-IV (4 envs) -> Held-out eICU-CRD (8 envs, 109 hospitals)
Compares:
  (a) Raw Single-System Co-Occurrence (positive log-OR, ignoring cross-environment variance)
  (b) Billed ICD-10 Single-System Co-Occurrence
  (c) GAMCD Source-Only Invariant Decomposition (requiring cross-env invariance strictly within Source System A)
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np


def dl_meta(vals: list[tuple[float, float]]) -> tuple[float, float, float, float]:
    """DerSimonian-Laird random-effects meta-analysis on [(log_or, se), ...]."""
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


def eval_direction(edges: list[dict], src_prefix: str, tgt_prefix: str, min_src_envs: int) -> dict:
    # Categorize strictly using src_prefix environments ONLY (zero peeking at tgt_prefix!)
    buckets = {"raw_source_positive": [], "gamcd_source_invariant": [], "gamcd_source_spurious": []}

    for r in edges:
        pe = r["per_env"]
        src_vals = [(v["log_or"], v["se"]) for k, v in pe.items() if k.startswith(src_prefix)]
        tgt_vals = [(v["log_or"], v["se"]) for k, v in pe.items() if k.startswith(tgt_prefix)]
        if len(src_vals) < min_src_envs or not tgt_vals:
            continue

        mu_s, se_s, cv_s, sa_s = dl_meta(src_vals)
        mu_t, se_t, _, sa_t = dl_meta(tgt_vals)
        z_s = mu_s / max(se_s, 1e-6)
        z_t = mu_t / max(se_t, 1e-6)
        replicated_pos = (mu_t > 0.20) and (z_t > 1.96)
        replicated_dir = (mu_t > 0.0)
        sign_flip = (mu_t < -0.10)

        entry = (mu_s, mu_t, replicated_pos, replicated_dir, sign_flip)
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


def main() -> None:
    billed = [json.loads(l) for l in Path("results/pilot_billed_gamcd/all_edges.jsonl").open()]
    text_both = [json.loads(l) for l in Path("data/extracted/full_v1/experiments/gamcd_text_both/all_edges.jsonl").open()]
    text_base = [json.loads(l) for l in Path("results/gamcd_local_text_baseline/all_edges.jsonl").open()]

    res = {
        "eICU_8envs_to_HeldOut_MIMIC_4envs": {
            "billed_icd10": eval_direction(billed, "EICU_", "MIMIC_", min_src_envs=4),
            "normalized_text_full": eval_direction(text_both, "EICU_", "MIMIC_", min_src_envs=4),
            "normalized_text_baseline_t0": eval_direction(text_base, "EICU_", "MIMIC_", min_src_envs=4),
        },
        "MIMIC_4envs_to_HeldOut_eICU_8envs": {
            "billed_icd10": eval_direction(billed, "MIMIC_", "EICU_", min_src_envs=3),
            "normalized_text_full": eval_direction(text_both, "MIMIC_", "EICU_", min_src_envs=3),
            "normalized_text_baseline_t0": eval_direction(text_base, "MIMIC_", "EICU_", min_src_envs=3),
        },
    }
    out_p = Path("results/external_replication_zero_circularity.json")
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
