# TRIPOD+AI Reporting Checklist — GAMCD-Net Manuscript

Aligned to Collins et al., *BMJ* 2024; 385:e078378 (`doi:10.1136/bmj-2023-078378`) for *Information Fusion* submission.

| Item | Domain | Reporting Requirement | Location in Manuscript / Repository |
|---|---|---|---|
| 1 | Title | Identify study as developing/evaluating a clinical prediction model, target population, and outcome | Title & Abstract (`paper/main.tex`) |
| 2 | Abstract | Standalone ≤250-word summary of objectives, data sources, participants, outcomes, methods, and external OOD metrics | Abstract (`paper/main.tex`) |
| 3 | Background | Clinical/scientific rationale (Ferris et al. 2025 network instability; Pretorius et al. 2026 guideline gaps; CMS coding bias) | Section 1 (`paper/main.tex`) |
| 4 | Objectives | Specify three-tier fusion discovery + OOD prediction objectives across departments, health systems, and endpoints | Section 1 (`paper/main.tex`) |
| 5 | Data sources | MIMIC-IV v2.2 + MIMIC-IV-Note v2.2 (PhysioNet), eICU-CRD v2.0 (167 US hospitals), PMC Open Access, 53 international guidelines | Section 4.1 & Table 2 (`data/raw/origin.json`) |
| 6 | Eligibility criteria | Primary neurosurgery service or neurosurgical index diagnoses (`NSURG_SERVICE`, `NEURO_DX_OTHER_SERVICE`, `NEURO_ICU`, `NEURO_DX_OTHER_ICU`) | Section 4.1 (`scripts/build_mimic_neuro_cohort.py`, `scripts/build_eicu_neuro_cohort.py`) |
| 7 | Outcomes | In-hospital mortality (primary), ICU length of stay $\ge 5$ days, 30-day hospital readmission | Section 4.2, Table 5, Table 7, Table 8 |
| 8 | Predictors & leakage control | Strict $T_0 \le 24\text{ h}$ admission baseline separated from $T_1 > 24\text{ h}$ course; radiology aligned by chart timestamp; zero outcome leakage | Sections 3.1–3.2, 4.1 & Fig. 1 (`scripts/attach_mimic_radiology.py`) |
| 9 | Sample size | 58,385 processed encounters across 168 US hospitals + PMC-OA (48,038 dev/val + 10,347 one-time frozen `locked_test` with 0 patient/hospital overlap) | Table 2 & Section 4.1 (`results/locked_test_full_audit.json`) |
| 10 | Missing data / documentation shift | Quantified 18.5$\times$ HPO density shift (`MIMIC 14.45` vs `eICU 3.97` nodes); handled via seen-subspace invariant graph propagation & adaptive sparsity dropout | Sections 3.5, 5.4, 5.5 (`src/graphbrain/ood_debias_models.py`) |
| 11 | Model specification & training | Exact `BaseClinicalNet` backbone parity (+3 scalars for `GAMCD`), Empirical-Bayes weights $w_{uv}^{\text{EB}}$, Proposition 1 angular orthogonality, 13 published SOTA baselines (`XGBoost`, `LightGBM`, `DeepCORAL`, `AnchorReg`, `GRAM`, `PLATO`, `GraphCare`, etc.), 5 fixed seeds, internal-only early stopping, complexity & CPU latency audit | Sections 2.3, 3.3–3.6, 4.2, 5.7, Fig. 2, Table 1, Table 8 (`scripts/run_published_sota_baselines.py`) |
| 12 | Calibration | Strictly internal held-out temperature scaling (zero OOD peeking); reported ECE (10 bins), Brier score, reliability diagram, and SOTA Pareto comparison | Sections 5.6–5.7, Fig. 5b, Fig. 7b, Table 8 (`results/locked_test_full_audit.json`, `results/published_sota_baselines_locked_test.json`) |
| 13 | Clinical utility | Vickers & Elkin decision curve analysis on frozen `locked_test` (+16.3%–80.6% relative Net Benefit over ERM across 10%–30% risk thresholds) | Section 5.6, Fig. 7a (`results/locked_test_full_audit.json`) |
| 14 | Fairness & subgroup evaluation | Age ($<65$ vs $\ge 65$) and Sex (Male vs Female) OOD AUROC across all 12/12 frozen `locked_test` subgroups | Section 5.6, Fig. 7c (`results/locked_test_full_audit.json`) |
| 15 | Extraction quality audit | Independent cross-model audit (`google/gemma-4-31B-it` vs `Qwen/Qwen3.8-27B`, $n=100$): ICD-3 F1=0.7621, HPO F1=0.5781; frozen `locked_test` billed ICD-3 recall 0.5161 | Section 5.1 (`data/extracted/full_v1/locked_test/normalized/locked_test_norm.audit.json`) |
| 16 | External validation | Patient-disjoint cross-department, hospital-disjoint (`109 -> 25` val and `109 -> 33` frozen `locked_test` unseen hospitals), strict zero-target cross-system (`MIMIC <-> eICU`) with 2,000-resample bootstrap 95% CIs & Wilcoxon tests across all 14/14 tasks | Sections 5.4–5.7, Figs. 5–6, Tables 5–8 |
| 17 | Limitations | Retrospective US cohorts, neurosurgery proving ground, multi-physician gold-standard audit pending (50-case package prepared), static feature representation | Section 6 (`paper/main.tex`) |
| 18 | Code & data availability | Credentialed PhysioNet sources, public ontologies/guidelines, full reproducible code & automated 45-check verification script publicly released at `https://github.com/ZeqiangWangAI/GAMCD` | Introduction, Data and Code Availability (`https://github.com/ZeqiangWangAI/GAMCD`) |
