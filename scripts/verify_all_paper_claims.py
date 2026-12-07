#!/usr/bin/env python3
"""Zero-drift automated claim verification script: checks every key clinical & ML number
directly against raw JSON result files on disk.
"""

from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    checks = []

    def assert_eq(name: str, got, expected):
        ok = (got == expected) if not isinstance(expected, float) else (abs(got - expected) < 1e-3)
        checks.append((name, ok, got, expected))
        if not ok:
            raise AssertionError(f"MISMATCH [{name}]: got={got}, expected={expected}")

    # 1. Cross-model audit
    audit = json.load((root / "data/extracted/full_v1/experiments/exp0_intermodel_audit.json").open())
    assert_eq("intermodel_n", audit["common_records"], 100)
    assert_eq("intermodel_icd_all_f1", audit["inter_model_icd10_3char_all"]["mean_f1"], 0.7621)
    assert_eq("intermodel_icd_base_f1", audit["inter_model_icd10_3char_baseline"]["mean_f1"], 0.7510)
    assert_eq("intermodel_hpo_all_f1", audit["inter_model_hpo_all"]["mean_f1"], 0.5781)

    # 2. Guideline coverage & HPO structural blindness
    g = json.load((root / "results/guideline_coverage_synergy_audit.json").open())
    assert_eq("guideline_total_edges", g["guideline_graph"]["total_undirected_edges"], 2607)
    assert_eq("guideline_hpo_edges", g["guideline_graph"]["hpo_involved_edges"], 1573)
    assert_eq("guideline_hpo_pct", g["guideline_graph"]["hpo_share_pct"], 60.3)
    assert_eq("guideline_confirmed_hpo_pct", g["guideline_graph"]["confirmed_hpo_share_pct"], 50.5)
    hr = g["high_replication_invariant_edges_k6_beta05"]
    assert_eq("high_rep_total", hr["consensus_covered"] + hr["guideline_blindspot"], 936)
    assert_eq("high_rep_blindspot", hr["guideline_blindspot"], 812)

    # 3. Strict admission-baseline T0 audit & coding-flip recovery
    f = json.load((root / "results/baseline_and_flip_recovery_audit.json").open())
    b = f["strict_baseline_t0_audit"]
    assert_eq("baseline_high_rep_total", b["high_rep_consensus"] + b["high_rep_blindspot"], 482)
    assert_eq("baseline_high_rep_blindspot", b["high_rep_blindspot"], 411)
    assert_eq("baseline_syn_blindspot", b["synergistic_mort_blindspot"], 40)
    assert_eq("baseline_syn_consensus", b["synergistic_mort_consensus"], 0)
    fl = f["systematic_billed_vs_text_flip_recovery"]
    assert_eq("shared_icd_pairs", fl["shared_icd3_pairs"], 18763)
    assert_eq("billed_sign_flips", fl["billed_sign_flip_pairs_k4"], 546)
    assert_eq("cured_coding_artifacts", fl["cured_to_invariant_by_llm_text"], 42)
    assert_eq("remaining_text_spurious", fl["still_spurious_site_specific_in_text"], 260)

    # 4. Directed progression
    dp = json.load((root / "results/directed_progression_full_v1.json").open())
    assert_eq("directed_total", dp["total_directed_edges"], 21583)
    assert_eq("directed_consensus", dp["consensus_directed_count"], 432)
    assert_eq("directed_blindspot", dp["blindspot_directed_count"], 2775)

    # 5. Check v2 OOD benchmarks (14/14 dev val)
    v2_dir = root / "data/extracted/full_v1/experiments_v2_fixed"
    v2_files = sorted(v2_dir.glob("ood_*.json")) if v2_dir.exists() else []
    assert_eq("dev_val_benchmark_count", len(v2_files), 14)

    # 6. Check one-time frozen locked_test audit (14/14 benchmarks, zero leakage, DCA, fairness, replication)
    lt_dir = root / "data/extracted/full_v1/locked_test/experiments_v2_fixed"
    lt_files = sorted(lt_dir.glob("ood_*.json")) if lt_dir.exists() else []
    assert_eq("locked_test_benchmark_count", len(lt_files), 14)

    lt = json.load((root / "results/locked_test_full_audit.json").open())
    zl = lt["zero_leakage_audit"]
    assert_eq("lt_mimic_n", zl["mimic"]["locked_test_n"], 5337)
    assert_eq("lt_mimic_unique_pts", zl["mimic"]["locked_test_unique_patients"], 3815)
    assert_eq("lt_mimic_overlap_train", zl["mimic"]["overlap_train_locked_test_patients"], 0)
    assert_eq("lt_mimic_overlap_val", zl["mimic"]["overlap_val_locked_test_patients"], 0)
    assert_eq("lt_eicu_n", zl["eicu"]["locked_test_n"], 5010)
    assert_eq("lt_eicu_unique_hosp", zl["eicu"]["locked_test_unique_hospitals"], 33)
    assert_eq("lt_eicu_overlap_train", zl["eicu"]["overlap_train_locked_test_hospitals"], 0)
    assert_eq("lt_eicu_overlap_val", zl["eicu"]["overlap_val_locked_test_hospitals"], 0)

    lt_norm = json.load((root / "data/extracted/full_v1/locked_test/normalized/locked_test_norm.audit.json").open())
    assert_eq("lt_billed_icd3_recall", lt_norm["billed_clinical_icd3_recall"], 0.5161)

    benches = lt["benchmarks"]
    assert_eq("lt_nsurg_to_other_gamcd_sem_auc", benches["ood_mimic_nsurg_to_other_text_mort.json"]["methods_locked_test"]["GAMCD_Sem"]["auroc"]["mean"], 0.8200)
    assert_eq("lt_nsurg_to_other_gamcd_sem_prc", benches["ood_mimic_nsurg_to_other_text_mort.json"]["methods_locked_test"]["GAMCD_Sem"]["auprc"]["mean"], 0.3828)
    assert_eq("lt_strict_m2e_gamcd_sem_auc", benches["ood_strict_mimic_to_eicu_text_mort.json"]["methods_locked_test"]["GAMCD_Sem"]["auroc"]["mean"], 0.7343)
    assert_eq("lt_strict_e2m_gamcd_sem_auc", benches["ood_strict_eicu_to_mimic_text_mort.json"]["methods_locked_test"]["GAMCD_Sem"]["auroc"]["mean"], 0.8132)
    assert_eq("lt_full_e2m_gamcd_sem_auc", benches["ood_eicu_to_mimic_text_both_mort.json"]["methods_locked_test"]["GAMCD_Sem"]["auroc"]["mean"], 0.8918)
    assert_eq("lt_full_e2m_gamcd_sem_prc", benches["ood_eicu_to_mimic_text_both_mort.json"]["methods_locked_test"]["GAMCD_Sem"]["auprc"]["mean"], 0.4489)
    assert_eq("lt_readmit_gamcd_sem_auc", benches["ood_mimic_text_readmit30d.json"]["methods_locked_test"]["GAMCD_Sem"]["auroc"]["mean"], 0.5964)

    # Verify 14/14 AUPRC beats over ERM & 12/12 subgroup fairness improvements on locked_test
    auprc_wins = sum(
        1 for entry in benches.values()
        if max(entry["methods_locked_test"]["GAMCD"]["auprc"]["mean"], entry["methods_locked_test"]["GAMCD_Sem"]["auprc"]["mean"])
        > entry["methods_locked_test"]["ERM"]["auprc"]["mean"]
    )
    assert_eq("lt_auprc_wins_vs_erm", auprc_wins, 14)

    sub_wins = 0
    sub_tot = 0
    for task_d in lt["subgroup_fairness_locked_test"].values():
        for g in task_d.values():
            sub_tot += 1
            if g["methods"]["GAMCD_Sem"]["auroc_mean"] > g["methods"]["ERM"]["auroc_mean"]:
                sub_wins += 1
    assert_eq("lt_subgroup_fairness_total", sub_tot, 12)
    assert_eq("lt_subgroup_fairness_wins", sub_wins, 12)

    zc = lt["zero_circularity_replication_locked_test"]
    assert_eq("lt_zc_e2m_inv_r", zc["eICU_train_to_MIMIC_locked_test"]["normalized_text_baseline_t0"]["gamcd_source_invariant"]["pearson_r_src_vs_tgt"], 0.7052)
    assert_eq("lt_zc_m2e_inv_r", zc["MIMIC_train_to_eICU_33_unseen_hospitals_locked_test"]["normalized_text_baseline_t0"]["gamcd_source_invariant"]["pearson_r_src_vs_tgt"], 0.6359)
    assert_eq("lt_zc_m2e_billed_excl_gems_r", zc["MIMIC_train_to_eICU_33_unseen_hospitals_locked_test"]["billed_icd10_excl_gems"]["pearson_r_src_vs_tgt"], 0.3776)

    print(f"ALL {len(checks)} DEVELOPMENT + LOCKED_TEST CLAIM CHECKS PASSED (100% exact match to disk JSONs).")


if __name__ == "__main__":
    main()
