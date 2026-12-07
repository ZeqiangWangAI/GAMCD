# Formal Methodology and Theoretical Foundation: Guideline-Anchored Multi-Source Collinearity Decomposition (GAMCD)

## 1. Problem Setup and Multi-Environment Clinical Representation

Let $\mathcal{E} = \{e_1, \dots, e_E\}$ denote $E$ heterogeneous clinical environments spanning distinct hospital systems, geographic regions, and admitting clinical departments (in our neurosurgery study, $E=13$: 4 MIMIC-IV service strata, 8 eICU-CRD ICU-type $\times$ US region strata across 109 training hospitals, and 1 external PMC Open Access global case-report corpus).

For each clinical encounter $i$ in environment $e$, unstructured clinical notes (strictly separated into admission-baseline text $T_0 \le 24\text{h}$ and subsequent inpatient hospital course $T_1 > 24\text{h}$) are normalized into a shared dual-ontology concept space
$$\mathcal{V} = \mathcal{V}_{\text{ICD}} \cup \mathcal{V}_{\text{HPO}},$$
where $\mathcal{V}_{\text{ICD}}$ comprises 1,910 WHO ICD-10 three-character disease categories and $\mathcal{V}_{\text{HPO}}$ comprises 19,144 Human Phenotype Ontology clinical signs, neurological deficits, and neuroimaging findings. Each patient's admission-baseline state is represented by a binary concept vector $x_i \in \{0,1\}^{|\mathcal{V}|}$ paired with demographic covariates $z_i \in \mathbb{R}^3$ (standardized age, sex indicators) and downstream clinical outcome $y_i \in \{0,1\}$.

---

## 2. Two-Layer Clinical Collinearity Artifacts

Observed pairwise disease-phenotype collinearity in multi-center clinical records arises from three fundamentally distinct mechanisms:

1. **Billing-Rule & Coding-Schema Artifacts** (Layer 1): Administrative coding conventions such as CMS ICD-10-CM `Excludes1` mutually exclusive combination-code rules forcibly delete constituent diagnoses whenever a compound code is billed (e.g., deleting Essential Hypertension `I10` in 99.22% of MIMIC-IV patients billed under Hypertensive CKD `I12/I13`), causing extreme cross-system sign reversals (e.g., `I10–N18` log-OR $-4.24$ in MIMIC-IV vs. $+1.28$ in eICU-CRD, $I^2 = 98.9\%$).
2. **Site-Specific Practice, Triage, and Documentation Shortcuts** (Layer 2): Even after zero-hallucination free-text normalization resolves billing-rule inversions, hospital referral patterns, department triage protocols (e.g., spinal stenosis `M48` vs. disc disorder `M51`, $I^2 = 98.2\%$), and documentation density disparities (MIMIC-IV mean 14.45 baseline nodes/case vs. eICU-CRD 3.97 nodes/case; 18.5$\times$ HPO density shift) induce non-invariant correlations that vary or reverse across clinical environments.
3. **Invariant Pathophysiological Comorbidity** (Signal): True biological disease-disease and disease-phenotype couplings remain directionally invariant across independent health systems after stratification for age and sex—yet authoritative single-disease guidelines cover only a minority of these invariant couplings.

---

## 3. Empirical-Bayes Tri-Factor Collinearity Decomposition

### 3.1 Confounder-Stratified Multi-Environment Meta-Analysis
Within each environment $e \in \mathcal{E}$ and for every candidate concept pair $(u, v) \in \mathcal{V} \times \mathcal{V}$, we estimate the age-band $\times$ sex Mantel-Haenszel stratified log-odds ratio $\hat{\theta}_{uv}^{(e)}$ and its within-environment sampling variance $v_{uv}^{(e)}$ (with Haldane-Anscombe 0.5 continuity correction when any stratum cell is zero). Across all environments $e \in \mathcal{E}_{uv}$ where both concepts meet minimum support ($k_{uv} = |\mathcal{E}_{uv}| \ge 3$), we fit a DerSimonian-Laird random-effects meta-analysis yielding:
- Pooled invariant log-odds ratio $\hat{\beta}_{uv}$ and standard error $\text{SE}(\hat{\beta}_{uv})$,
- Between-environment heterogeneity variance $\hat{\tau}_{uv}^2$ and inconsistency index $I_{uv}^2$,
- Scale-normalized cross-environment coefficient of variation $\text{cv}_{\tau,uv} = \hat{\tau}_{uv} / \max(|\hat{\beta}_{uv}|, 0.15)$ (which avoids large-$N$ $I^2$ saturation),
- Directional sign-agreement fraction $s_{uv} = \frac{1}{k_{uv}} \sum_{e \in \mathcal{E}_{uv}} \mathbb{I}[\text{sign}(\hat{\theta}_{uv}^{(e)}) = \text{sign}(\hat{\beta}_{uv})]$, and
- Benjamini-Hochberg FDR-adjusted two-sided $p$-value $p^{\text{FDR}}_{uv}$.

### 3.2 Authoritative Multi-Society Guideline Graph $\mathcal{G}_{\text{guide}}$
We normalize 1,387 clinical recommendation clauses extracted from 53 authoritative international neurosurgery and neurocritical care guidelines across 8 societies (UK NICE, AHA/ASA aSAH & ICH, NCS Neurocritical Care, Brain Trauma Foundation, CNS Spine/Hydrocephalus, and EANO Glioma & Meningioma) into the identical $\mathcal{V}_{\text{ICD}} \cup \mathcal{V}_{\text{HPO}}$ concept space using the same BioLORD-2023-M + constrained LLM disambiguation pipeline, yielding an undirected clinical consensus edge set $\mathcal{E}_{\text{guide}}$ (2,607 edges; 60.3% involving HPO phenotypes) and directed causal/progression edge set $\mathcal{E}_{\text{guide}}^{\to}$ (639 edges).

### 3.3 Empirical-Bayes Tri-Factor Adjacency Matrices
Rather than applying brittle hard $I^2$ cutoffs, we construct three continuous, variance-attenuated symmetric adjacency matrices over $\mathcal{V}$:

1. **Spurious / Site-Specific Collinearity ($A_{\text{spur}}$)**: Isolates pairs exhibiting true cross-environment sign reversal ($\min_e \hat{\theta}_{uv}^{(e)} < -0.15$ and $\max_e \hat{\theta}_{uv}^{(e)} > 0.15$), directional disagreement ($s_{uv} < 0.85$), or severe relative dispersion ($\text{cv}_{\tau,uv} \ge 1.0$):
   $$(A_{\text{spur}})_{uv} = \max(0.2, \text{cv}_{\tau,uv}).$$
2. **Guideline-Confirmed Invariant Collinearity ($A_{\text{cons}}$)** and **Guideline-Blindspot Invariant Collinearity ($A_{\text{blind}}$)**: For empirically significant, directionally invariant pairs ($\hat{\beta}_{uv} > 0.25$, $p^{\text{FDR}}_{uv} < 0.05$, $s_{uv} \ge 0.85$), we compute the Empirical-Bayes variance-attenuated weight
   $$w_{uv}^{\text{EB}} = \frac{\hat{\beta}_{uv}}{1 + \text{cv}_{\tau,uv}^2},$$
   which smoothly downweights moderately heterogeneous edges without discarding high-signal cross-hospital structure, and partition $w_{uv}^{\text{EB}}$ by authoritative guideline coverage:
   $$(A_{\text{cons}})_{uv} = \begin{cases} \max(w_{uv}^{\text{EB}},\, 0.8\,\mathbb{I}[(u,v)\in \mathcal{E}_{\text{guide}}]) & \text{if } (u,v)\in \mathcal{E}_{\text{guide}}, \\ 0 & \text{otherwise}, \end{cases}$$
   $$(A_{\text{blind}})_{uv} = w_{uv}^{\text{EB}} \cdot \mathbb{I}[(u,v) \notin \mathcal{E}_{\text{guide}}].$$

The exact same Mantel-Haenszel + DerSimonian-Laird procedure applied strictly from admission-baseline concepts $u \in T_0 \le 24\text{h}$ to newly emerging inpatient complications $v \in T_1 \setminus T_0$ yields the directed temporal progression atlas (21,583 temporal edges; 432 guideline-confirmed, 2,775 replicated blind spots).

---

## 4. Theoretical Motivation and GAMCD-Net Architecture

### Proposition 1 (Representation Variance Shift under Environment Collinearity Shift)
Consider a linear clinical encoder $h(x) = W x \in \mathbb{R}^H$ with concept embedding columns $W = [w_1, \dots, w_V] \in \mathbb{R}^{H \times V}$. Across two clinical environments $e_1, e_2$ with concept covariance matrices $\Sigma^{(e_1)}, \Sigma^{(e_2)}$ and shift $\Delta \Sigma = \Sigma^{(e_2)} - \Sigma^{(e_1)}$, the trace variance shift of the learned patient representation decomposes exactly as:
$$\operatorname{tr}\!\big(\operatorname{Cov}_{e_2}(h) - \operatorname{Cov}_{e_1}(h)\big) = \sum_{u=1}^{V} \|w_u\|_2^2 \, \Delta \Sigma_{uu} + \sum_{u \neq v} \langle w_u, w_v \rangle \, \Delta \Sigma_{uv}.$$

**Proof.** $\operatorname{tr}(\operatorname{Cov}_{e}(Wx)) = \operatorname{tr}(W \Sigma^{(e)} W^\top) = \operatorname{tr}(W^\top W \Sigma^{(e)}) = \sum_{u,v} \langle w_u, w_v \rangle \Sigma^{(e)}_{uv}$. Subtracting $e_1$ from $e_2$ separates the diagonal prevalence-shift term ($u=v$) from the off-diagonal collinearity-shift term ($u \neq v$). $\square$

**Implication for Debiasing Design.**
- Any pair $(u, v)$ with large cross-environment covariance shift $|\Delta \Sigma_{uv}|$ (precisely the edges captured by $A_{\text{spur}}$) induces OOD representation drift proportional to $\langle w_u, w_v \rangle \Delta \Sigma_{uv}$.
- Penalizing $\|w_u\|_2^2$ directly shrinks genuine main-effect risk weights and degrades discrimination. Instead, imposing **scale-invariant angular orthogonality** on $A_{\text{spur}}$,
  $$\mathcal{L}_{\text{orth}}(W) = \frac{\sum_{u,v} (\tilde{A}_{\text{spur}})_{uv} \cos^2(w_u, w_v)}{\sum_{u,v} (\tilde{A}_{\text{spur}})_{uv} + \epsilon},$$
  drives $\langle w_u, w_v \rangle \to 0$ on spurious pairs while keeping each concept's main-effect norm $\|w_u\|_2$ unconstrained.
- Conversely, for directionally invariant biological pairs in $\tilde{A}_{\text{inv}} = \tilde{A}_{\text{cons}} + \sigma(\alpha)\tilde{A}_{\text{blind}}$, minimizing cosine Laplacian misalignment
  $$\mathcal{L}_{\text{inv}}(W) = \frac{\sum_{u,v} (\tilde{A}_{\text{inv}})_{uv} (1 - \cos(w_u, w_v))}{\sum_{u,v} (\tilde{A}_{\text{inv}})_{uv} + \epsilon}$$
  aligns co-occurring clinical syndromes so sparse target-hospital documentation recovers missing clinical context.

### Zero-Noise Seen-Subspace Propagation & Adaptive Documentation Sparsity Denoising
Under bidirectional hospital transfer (`MIMIC-IV` $\leftrightarrow$ `eICU-CRD`), target hospitals contain either (i) massive feature dropout (18.5$\times$ lower HPO documentation in community ICUs) or (ii) target-only concepts unseen in source training (55.1% of MIMIC baseline concepts absent in eICU). GAMCD-Net resolves both regimes without target labels:
1. **Zero-Noise Seen-Subspace Projection**: Let $m_{\text{seen}} \in \{0,1\}^V$ indicate source-supported concepts ($\sum_{i \in \text{train}} x_{i,u} \ge 10$). Given symmetrically normalized $\tilde{A}_{\text{cons}}, \tilde{A}_{\text{blind}}$, the augmented representation is
   $$x_{\text{aug}} = \big(x + \operatorname{softplus}(\gamma_c)\,\phi(x \tilde{A}_{\text{cons}}) + \operatorname{softplus}(\gamma_b)\,\phi(x \tilde{A}_{\text{blind}})\big) \odot m_{\text{seen}}, \quad \phi(r) = \frac{r}{\|r\|_2 + 1}.$$
   Multiplying by $m_{\text{seen}}$ eliminates untrained random weights on target-only columns while allowing **every observed target concept** (including unseen head-CT HPO phenotypes) to project cleanly into the learned source subspace through invariant paths in $\tilde{A}_{\text{cons}} + \tilde{A}_{\text{blind}}$.
2. **Adaptive Sparsity-Aware Denoising**: When training on dense academic notes (source mean concepts/patient $> 8.0$), per-patient random feature thinning ($p_{\text{keep}} \sim \mathcal{U}(0.35, 1.0)$) with 30% modality-level HPO dropout teaches the invariant propagation head to reconstruct full clinical risk from sparse community-hospital records.
3. **Optional Public Ontology Semantic Grounding (`GAMCD_Sem`)**: Encodes all 21,054 public ICD-10 and HPO definitions once via frozen `BioLORD-2023-M` (zero patient data), fusing the L2-normalized mean patient ontology vector into the second layer for zero-shot semantic transfer across unseen concepts.
4. **Objective & Honest Internal Calibration**: Sample-weighted binary cross-entropy plus gentle cross-environment loss variance regularization ($0.15\,\text{Var}_e(\mathcal{L}_e)$) and structural penalties ($\lambda_{\text{orth}}=0.015$, $\lambda_{\text{inv}}=0.03$), followed by post-hoc temperature scaling fitted strictly on an internal 15% source validation split (zero target-domain peeking).
