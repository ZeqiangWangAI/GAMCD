# GAMCD: Guideline-Anchored Multi-Source Collinearity Debiasing for Clinical Free-Text Health Records

Official reference implementation for:

> **Guideline-Anchored Multi-Source Collinearity Debiasing for Clinical Free-Text Health Records**  
> Zeqiang Wang (University of Surrey)  
> *Submitted to Information Fusion (Elsevier)*

<p align="center">
  <img src="assets/graphical_abstract.png" width="96%" alt="GAMCD Three-Tier Multi-Source Clinical Information Fusion Overview">
</p>

## Overview

Clinical risk predictors and comorbidity networks built from electronic health records (EHRs) degrade across hospital systems because administrative billing codes encode reimbursement rules (e.g., CMS Excludes1 combination-coding sign reversals) while single-disease practice guidelines omit most real-world multimorbidity. **GAMCD** resolves these cross-source semantic and statistical conflicts across three tiers:

1. **Tier I — Representation-Level Dual-Ontology Fusion (`src/graphbrain/extract_ner_vllm.py`, `normalize_entities.py`, `normalize_guidelines.py`):** Projects unstructured clinical notes, neuro-radiology reports, multi-center ICU charts, open-access case narratives, and 53 international clinical practice guidelines into a unified zero-hallucination **ICD-10 + Human Phenotype Ontology (HPO)** concept space under a strict admission-baseline ($T_0 \le 24\text{ h}$) vs. inpatient-complication ($T_1 > 24\text{ h}$) temporal firewall.
2. **Tier II — Knowledge-Level Empirical-Bayes Conflict Decomposition (`src/graphbrain/collinearity_decompose.py`, `directed_progression.py`):** Uses age $\times$ sex Mantel–Haenszel and DerSimonian–Laird random-effects meta-analysis across 13 training environments to decompose comorbidity graphs into guideline-confirmed invariant couplings ($A_{\mathrm{cons}}$), replicated guideline blind spots ($A_{\mathrm{blind}}$), and excluded site-specific spurious shortcuts ($A_{\mathrm{spur}}$), alongside a 21,583-edge directed $T_0 \to T_1$ complication atlas.
3. **Tier III — Intermediate Neural & Public Ontology Fusion (`src/graphbrain/ood_debias_models.py`):** **GAMCD-Net** adds only **+3 learnable scalar parameters** ($\gamma_c, \gamma_b, \alpha$) over `BaseClinicalNet` for seen-subspace invariant propagation and adaptive sparsity dropout, with optional frozen zero-patient-data **BioLORD-2023-M** ontology semantics (`GAMCD+BioLORD`) and strictly internal temperature scaling.

## Summary of Frozen Locked-Test Results (10,347 Unseen Encounters Across 33 Unseen Hospitals)

| Metric / Benchmark | Result |
|---|---|
| Administrative Coding Forensics | 42 CMS coding-rule sign inversions cured (including 310-fold `I10--N18` Excludes1 flip); 86 synthetic 1-to-many CMS GEMs cliques exposed |
| International Guideline Coverage (53 Guidelines) | 60.3% HPO dependency; 85.3% (411/482) baseline blind spots; 40/40 synergistic lethal baseline dyads omitted; 2,775 replicated $T_0 \to T_1$ blind-spot cascades |
| Zero-Circularity Locked-Test Network Replication | $r = 0.7052$ (`eICU -> MIMIC`) and $r = 0.6359$ (`MIMIC -> 33 unseen eICU hosp.`) vs. $r = 0.4772, 0.3776$ genuine billed ICD-10 and $r = -0.3219, -0.3378$ flagged spurious |
| Frozen Locked-Test OOD Prediction (14 Benchmarks) | Pure `GAMCD` (+3 scalars) beats ERM on AUPRC in **14/14** tasks; `GuidelineOnly` wins **0/14** |
| Head-to-Head vs. 13 Published SOTA Baselines | `GAMCD+BioLORD` ranks **#1** in 14-task Mean AUROC (**0.7705**) and Mean AUPRC (**0.3247**, Rank 3.50); sweeps **6/6** severe cross-system/dept shifts over `XGBoost`, `LightGBM`, `GraphCare`, `DeepCORAL`, and `AnchorReg` ($P=0.0156$); cuts calibration error **26.3%** below `PLATO` (ECE 0.0311 vs. 0.0422, $P=0.0080$) |
| Clinical Utility, Fairness & Latency | Cross-dept Net Benefit **+16.3% to +80.6%** over ERM; **12/12** Age $\times$ Sex subgroups improved; **7.8 ms** CPU batch inference ($n=3,526$) |

## Repository Structure

```text
GAMCD/
├── src/graphbrain/
│   ├── extract_ner_vllm.py            # Tier I: Schema-constrained 4-slot NER + T0/T1 firewall
│   ├── normalize_entities.py          # Tier I: BioLORD top-15 + valid-ID zero-hallucination normalizer
│   ├── normalize_guidelines.py        # Tier I: Multi-society guideline KG normalization
│   ├── audit_extraction.py            # Cross-model (Gemma-4-31B vs Qwen3.8-27B) & recall audit
│   ├── collinearity_decompose.py      # Tier II: Confounder-stratified Empirical-Bayes tri-factor split
│   ├── directed_progression.py        # Tier II: Asymmetric T0 -> T1 complication cascade meta-analysis
│   ├── export_concept_embeddings.py   # Offline frozen BioLORD-2023-M public ontology encoder (21,054 terms)
│   └── ood_debias_models.py           # Tier III: GAMCD-Net (+3 scalars) & 16-variant OOD suite
├── scripts/
│   ├── build_ontology_tables.py       # WHO ICD-10 + HPO (hp.obo) + CMS GEMs crosswalk tables
│   ├── build_mimic_neuro_cohort.py    # Patient-disjoint MIMIC-IV neurosurgical cohort builder
│   ├── build_eicu_neuro_cohort.py     # Hospital-disjoint eICU-CRD cohort builder (109/25/33 hospitals)
│   ├── attach_mimic_radiology.py      # Timestamp-aligned T0/T1 neuro-radiology linker
│   ├── fetch_international_neuro_guidelines.py
│   ├── fetch_pmc_neuro_openaccess.py
│   ├── run_published_sota_baselines.py # 8 published SOTA baselines (LogReg, XGBoost, LightGBM, DeepCORAL, AnchorReg, GRAM, PLATO, GraphCare)
│   ├── audit_locked_test.py           # One-time locked-test audit, 2,000-boot CIs, DCA, fairness, replication
│   ├── eval_external_replication_zero_circularity.py
│   ├── eval_subgroup_fairness_local.py
│   ├── verify_all_paper_claims.py     # Automated 45-check paper claim verification
│   ├── make_infusion_figures.py       # Quantitative Figures 3-7 (scienceplots)
│   └── make_infusion_pptx_figures.py  # Editable PPTX Graphical Abstract & Figures 1-2
├── docs/
│   ├── METHODS_AND_THEORY.md          # Complete formal specification & Proposition 1 proof
│   └── TRIPOD_AI_CHECKLIST.md         # TRIPOD+AI reporting compliance checklist
└── pyproject.toml
```

## Installation

Python $\ge 3.12$ is required. Using [`uv`](https://docs.astral.sh/uv/) (recommended):

```bash
git clone https://github.com/ZeqiangWangAI/GAMCD.git
cd GAMCD
uv sync
```

Or with `pip`:

```bash
pip install -e .
```

## Data Governance & Access

In strict compliance with PhysioNet Data Use Agreements (DUA), **no patient-level EHR records, clinical notes, or derived encounter files are distributed in this repository**. Credentialed researchers can obtain the source datasets directly from PhysioNet and place them under `data/raw/`:

- **MIMIC-IV v2.2** & **MIMIC-IV-Note v2.2**: https://physionet.org/content/mimiciv/2.2/ and https://physionet.org/content/mimic-iv-note/2.2/
- **eICU-CRD v2.0**: https://physionet.org/content/eicu-crd/2.0/
- **Public Ontologies**: WHO ICD-10 catalog, Human Phenotype Ontology (`hp.obo`, https://hpo.jax.org/), and CMS GEMs ICD-9-to-ICD-10 crosswalks under `data/raw/ontologies/`.
- **Open-Access Literature & Guidelines**: Fetched directly via `scripts/fetch_pmc_neuro_openaccess.py` and `scripts/fetch_international_neuro_guidelines.py`.

## Reproduction Workflow

```bash
# 1. Build public dual-ontology index and leakage-controlled cohorts
python scripts/build_ontology_tables.py
python scripts/build_mimic_neuro_cohort.py
python scripts/attach_mimic_radiology.py
python scripts/build_eicu_neuro_cohort.py
python scripts/fetch_pmc_neuro_openaccess.py
python scripts/fetch_international_neuro_guidelines.py

# 2. Tier I: Schema-constrained extraction & two-stage zero-hallucination normalization
python -m graphbrain.extract_ner_vllm --help
python -m graphbrain.normalize_entities --help
python -m graphbrain.normalize_guidelines --help

# 3. Tier II: Empirical-Bayes tri-factor decomposition & T0 -> T1 cascade atlas
python -m graphbrain.collinearity_decompose --help
python -m graphbrain.directed_progression --help

# 4. Tier III: Export frozen public BioLORD embeddings & run GAMCD-Net + 13 SOTA baselines
python -m graphbrain.export_concept_embeddings --help
python -m graphbrain.ood_debias_models --help
python scripts/run_published_sota_baselines.py --mode tabular
python scripts/run_published_sota_baselines.py --mode neural
python scripts/run_published_sota_baselines.py --mode merge

# 5. Locked-test audit, automated 45-claim check, and publication figures
python scripts/audit_locked_test.py
python scripts/verify_all_paper_claims.py
python scripts/make_infusion_figures.py
python scripts/make_infusion_pptx_figures.py
```

## Citation

```bibtex
@article{wang2026gamcd,
  title   = {Guideline-Anchored Multi-Source Collinearity Debiasing for Clinical Free-Text Health Records},
  author  = {Wang, Zeqiang},
  journal = {Information Fusion},
  year    = {2026},
  note    = {Submitted manuscript. Code: https://github.com/ZeqiangWangAI/GAMCD}
}
```

## License

Released under the [MIT License](LICENSE).
