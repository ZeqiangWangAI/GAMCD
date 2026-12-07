#!/usr/bin/env python3
"""Cross-model extraction audit (Qwen3.8-27B vs Gemma-4-31B-it) and billed-ICD alignment audit."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def load_by_id(path: Path) -> dict[str, dict]:
    out = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[str(r["record_id"])] = r
    return out


def set_metrics(a: set[str], b: set[str]) -> tuple[float, float]:
    if not a and not b:
        return 1.0, 1.0
    inter = len(a & b)
    union = len(a | b)
    jacc = inter / union if union else 0.0
    f1 = (2 * inter) / (len(a) + len(b)) if (len(a) + len(b)) else 0.0
    return jacc, f1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--primary-jsonl", required=True, type=Path)
    parser.add_argument("--secondary-jsonl", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    args = parser.parse_args()

    p_map = load_by_id(args.primary_jsonl)
    s_map = load_by_id(args.secondary_jsonl)
    common_ids = sorted(set(p_map) & set(s_map))

    icd_all_jacc, icd_all_f1 = [], []
    icd_base_jacc, icd_base_f1 = [], []
    hpo_all_jacc, hpo_all_f1 = [], []

    p_billed_cov, s_billed_cov, billed_tot = 0, 0, 0
    p_entity_cnt, s_entity_cnt = Counter(), Counter()

    for rid in common_ids:
        pr = p_map[rid]
        sr = s_map[rid]
        p_sum = pr.get("normalized_summary") or {}
        s_sum = sr.get("normalized_summary") or {}

        pa = set(p_sum.get("all_positive_icd10_3char") or [])
        sa = set(s_sum.get("all_positive_icd10_3char") or [])
        j, f = set_metrics(pa, sa)
        icd_all_jacc.append(j)
        icd_all_f1.append(f)

        pb = set(p_sum.get("baseline_icd10_3char") or [])
        sb = set(s_sum.get("baseline_icd10_3char") or [])
        jb, fb = set_metrics(pb, sb)
        icd_base_jacc.append(jb)
        icd_base_f1.append(fb)

        ph = set(p_sum.get("baseline_hpo") or []) | set(p_sum.get("course_hpo") or [])
        sh = set(s_sum.get("baseline_hpo") or []) | set(s_sum.get("course_hpo") or [])
        jh, fh = set_metrics(ph, sh)
        hpo_all_jacc.append(jh)
        hpo_all_f1.append(fh)

        billed = {c for c in (pr.get("billed_icd10_3char") or []) if not c.startswith(("Z", "V", "W", "X", "Y"))}
        billed_tot += len(billed)
        p_billed_cov += len(billed & pa)
        s_billed_cov += len(billed & sa)

        for v in (pr.get("extractions") or {}).values():
            for e in v.get("entities", []):
                p_entity_cnt[e.get("assertion", "unknown")] += 1
        for v in (sr.get("extractions") or {}).values():
            for e in v.get("entities", []):
                s_entity_cnt[e.get("assertion", "unknown")] += 1

    mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else 0.0
    report = {
        "common_records": len(common_ids),
        "primary_model": next(iter(p_map.values())).get("model") if p_map else None,
        "secondary_model": next(iter(s_map.values())).get("model") if s_map else None,
        "inter_model_icd10_3char_all": {"mean_jaccard": mean(icd_all_jacc), "mean_f1": mean(icd_all_f1)},
        "inter_model_icd10_3char_baseline": {"mean_jaccard": mean(icd_base_jacc), "mean_f1": mean(icd_base_f1)},
        "inter_model_hpo_all": {"mean_jaccard": mean(hpo_all_jacc), "mean_f1": mean(hpo_all_f1)},
        "billed_clinical_icd3_recall": {
            "primary": round(p_billed_cov / billed_tot, 4) if billed_tot else None,
            "secondary": round(s_billed_cov / billed_tot, 4) if billed_tot else None,
            "total_clinical_billed_codes": billed_tot,
        },
        "assertion_counts": {
            "primary": dict(p_entity_cnt),
            "secondary": dict(s_entity_cnt),
        },
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
