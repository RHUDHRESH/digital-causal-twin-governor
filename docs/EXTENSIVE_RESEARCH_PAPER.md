# Digital Causal Twin Governor (DCTG): A Physics-Grounded, Conformal, Multi-Agent & Self-Supervised Architecture for Active Battery Lifespan Extension

**Authors:** DCTG Research Program  
**Repository & Reproducibility Artifacts:** `src/dctg/`, `artifacts/experiments/`, `artifacts/figures/`, `notebooks/01–03`  
**Experimental Corpus:** 6 Laboratories · 5 Lithium-Ion Chemistries (LCO, NMC, NCA, LFP, NMC\_LCO) · 133 Physical Cells · 131,356 Validated Cycles · 971 EIS Spectra  

---

## Abstract

Conventional battery digital twins operate on **Curve 2** of technological evolution: passive cloud mirrors that ingest voltage, current, and temperature telemetry to estimate State of Health (SOH) or Remaining Useful Life (RUL) *after* irreversible electrochemical damage has already occurred. Under multi-chemistry deployment, temperature shocks, adversarial fleet telemetry, and unobservable internal degradation modes, pure black-box machine learning models silently hallucinate with collapsed uncertainty coverage, while pure physics partial differential equation (PDE) models remain computationally prohibitive and non-identifiable from passive current profiles.

We introduce and empirically validate the **Digital Causal Twin Governor (DCTG)** — a **Curve-3** closed-loop electrochemical authority spanning four integrated scientific moats:

1. **Moat 1 — Mechanistic Electrochemical Hybrid Core:** Coupled Doyle-Fuller-Newman (`OKane2022`) multi-mechanism physics decomposing Loss of Lithium Inventory (LLI) across planar SEI, SEI-on-cracks, and partially reversible lithium plating alongside stress-driven Loss of Active Material (LAM), anchored by an analytical-Jacobian Arrhenius-SEI degradation prior ($R^2 = 0.9893$, finite-difference Jacobian error $2.41 \times 10^{-8}$).
2. **Moat 2 — Laya-v2 Fail-Closed Conformal Causal Gatekeeper:** Cryptographically cell-disjoint zero-leakage validation (`79 train / 27 cal / 27 test`), cell-grouped Split Conformal Prediction, Online Adaptive Conformal Inference (ACI), and Mahalanobis out-of-distribution (OOD) abstention. On strictly unseen cells without capacity counters (Task A1), `DCTG-CausalNet` achieves **0.01338 cell-weighted SOH MAE** (**-71.28%** vs physics baseline, **-36.2%** vs LightGBM-Direct) with **90.76% Online-ACI coverage** at a **0.0330 interval width**. On unseen OOD LFP chemistry (18 cells, 64,905 cycles), Laya-v2 triggers **100.0% `ABSTAIN_AND_PROBE`** (0.0% in-domain false abstention) where unguarded LightGBM collapses to **20.01% coverage**; probing just 5 LFP cells recovers **0.02003 MAE** and **90.63% ACI coverage**.
3. **Moat 3 — Curve-3 Active Governor:** Closed-loop **D-Optimal Fisher Information Micro-Probing** collapses parameter Cramer-Rao volume by **3,230.6×** over passive constant-current logging using only **4.00 mWh** zero-net-SOC excitation, cutting Monte Carlo SOH RMSE by **76.61%** and RUL RMSE by **78.03%**. Coupled with **Counterfactual Multi-Stage Fast Charging** verified directly in PyBaMM `OKane2022` DFN over 15 cycles, DCTG matches 2.5C CC-CV charge time (**28.01 min vs 28.09 min**, $-0.29\%$) and delivered capacity (**3.4999 Ah vs 3.5008 Ah**, $-0.025\%$) while raising minimum anode surface potential by **+117.42 mV**, slashing lithium plating LLI by **56.61%**, reducing total LLI by **27.89%**, and extending mechanistic EOL80 cycle life by **+91.10%** (**6,672 vs 3,491 cycles**).
4. **Moat 4 — Jev System-One Agents, Causal-Collab Federated Training, Battery-JEPA & Cooperative EV Charging Hub:**
   - **Jev System-One Typed Decision Agents** execute single decisions in **0.0323 ms median / 0.0699 ms p99** (**23.73× faster** than LightGBM), cutting 50-cycle knee-onset calibration ECE by **54.77%** (**0.00947 vs 0.02093**, AUROC **0.9396**, 4-class diagnostic Macro-F1 **0.8347**) with **0.00% False-Safe Rate** on OOD LFP (vs 99.89% for uncalibrated ML).
   - **DCTG Causal-Collab Federation** across 6 real autonomous labs under active Byzantine gradient poisoning and real OOD LFP shift achieves **100.0% Byzantine quarantine**, **100.0% OOD LFP isolation**, **1.11% honest false-reject**, and **0.02641 unseen-cell MAE** (**+5.98%** over siloed training, **+43.83%** on data-scarce NASA, **+94.71%** over poisoned FedAvg) with zero raw data shared.
   - **Self-Supervised Battery-JEPA** (pretrained with zero labels + VICReg anti-collapse) attains Effective Rank **40.88/48** (zero collapse), cutting frozen linear-probe SOH MAE by **26.45%** (**0.02312 vs 0.03143**), lifting knee-onset AUROC by **+0.0277** (**0.8603 vs 0.8327**), and improving 3-shot transfer to unseen OOD LFP by **18.86%** (**0.02049 vs 0.02526**).
   - **12-EV Heterogeneous Cooperative Charging Hub** under a strict **150 kW transformer cap** eliminates **563.5 kW** unmanaged grid overload to **0.0 kW**, reduces fleet-wide and cold/aged lithium plating damage by **100.0%** vs Greedy FIFO (**+383.97 mV** worst-cell anode margin gain), delivers identical **112.5 kWh** energy, and raises worst-EV minimum SOC from **42.0% to 60.9%**.

All 12 adversarial verification tests pass cryptographically (`12/12 PASS`), and all 3 companion Colab-ready notebooks execute end-to-end with zero errors.

---

## 1. Introduction & The Curve-3 Thesis

### 1.1 From Passive Mirrors to Active Governors (The Curve Jump)

Framed through Guy Kawasaki's technological curve-jump taxonomy, battery intelligence has progressed through two legacy eras and now demands a structural leap to a third:

| Curve | Archetype | Battery Industry Paradigm | Fundamental Limitation |
|---|---|---|---|
| **Curve 1** | *Ice Harvesting* | Destructive lab cycling, static OEM lookup tables, calendar warranty margins | Months/years of chamber testing; blind to field abuse and cell-to-cell variance |
| **Curve 2** | *Ice Factory* (**Passive Digital Twin**) | Cloud telemetry mirror estimating SOH/RUL via empirical filters or black-box ML | Purely observational; suffers silent catastrophic failure under OOD shift, cell-leakage overfitting, and non-identifiable passive logs |
| **Curve 3** | *The Refrigerator* (**Digital Causal Twin Governor — DCTG**) | Edge-to-cloud physics-grounded causal authority with fail-closed conformal gates, sub-1 ms typed decision agents, active micro-probing, and degradation-aware control | Closes the physical loop: measures only what collapses decision uncertainty, proves finite-sample bounds, refuses OOD hallucination, and actively rewrites current trajectories to extend physical asset life |

Every word in our coined category term **Digital Causal Twin Governor (DCTG)** carries an explicit architectural invariant:
- **Digital:** Sub-millisecond edge-executable decision agents paired with cloud/federated representation learning.
- **Causal:** Explicitly separates physical cause-and-effect degradation modes (SEI vs. lithium plating vs. particle cracking LAM vs. ohmic DCIR growth) and evaluates *counterfactual* interventions (*"What happens to anode plating potential $\phi_a(t)$ if current is reshaped across SOC bands?"*).
- **Twin:** Synchronizes continuous electrochemical state across heterogeneous chemistries and laboratories.
- **Governor:** Exercises fail-closed runtime authority — blocking uncalibrated predictions, triggering Fisher-optimal micro-probes when identifiability drops, quarantining Byzantine fleet peers, and governing pack/hub charging power.

### 1.2 Why Uncalibrated Curve-2 Twins Fail in Production

Auditing legacy passive EV regression pipelines and standard multi-chemistry tabular baselines exposes four recurring failure modes that DCTG directly resolves:
1. **Intra-Cell Data Leakage:** Random row-level train/test splits place adjacent cycles of the same cell in both train and test sets, yielding artificially low MAE that collapses on truly unseen cells.
2. **Silent Cross-Chemistry Catastrophe:** Black-box regressors trained on NMC/NCA/LCO silently output confident SOH estimates on unseen LFP cells (flat 3.2 V olivine plateau), dropping empirical interval coverage from 90% down to **20.01%** (and emitting **99.89%** false-safe actions).
3. **Passive Non-Identifiability:** Under smooth constant-current operation, internal kinetic parameters ($R_0$, $R_{ct}$, $\tau_d$) are severely collinear (Fisher condition number $> 2.2 \times 10^6$), making downstream RUL estimates inherently brittle.
4. **Adversarial & Non-IID Fleet Fragility:** Naive federated averaging across heterogeneous battery labs or EV depots is immediately destroyed by a single sign-flipped Byzantine peer or an unscreened OOD chemistry fleet.

---

## 2. Exhaustive Literature Review & Scientific Positioning

### 2.1 Porous Electrode & Coupled Multi-Mechanism Degradation Physics
The **Doyle-Fuller-Newman (DFN)** pseudo-two-dimensional (P2D) electrochemical model (Doyle, Fuller, & Newman, *J. Electrochem. Soc.*, 1993) remains the gold-standard continuum description of lithium-ion transport and kinetics, solving coupled solid-phase Fickian diffusion, concentrated electrolyte transport, and Butler-Volmer interfacial reaction kinetics. **O'Kane et al.** (*Phys. Chem. Chem. Phys.*, 2022 — implemented as `OKane2022` in PyBaMM) advanced continuum modeling by coupling four interacting degradation pathways inside a single DFN framework: (i) solvent-diffusion-limited solid electrolyte interphase (SEI) growth ($\propto \sqrt{t}$, Arrhenius-activated), (ii) partially reversible **lithium plating** triggered when anode interfacial potential $\phi_s - \phi_e < 0\text{ V vs Li/Li}^+$, (iii) diffusion-induced stress and **particle fatigue cracking** exposing fresh graphite surface to **SEI-on-cracks**, and (iv) stress-driven **Loss of Active Material (LAM)**. DCTG embeds `OKane2022` directly as both our mechanistic ground-truth oracle (Moat 1) and our counterfactual fast-charging verifier (Moat 3 Engine B).

### 2.2 Diagnostic Electrochemistry & Multi-Chemistry Benchmarking
**Severson, Attia et al.** (*Nature Energy*, 2019) demonstrated on 124 commercial LFP cells that early-life discharge capacity-voltage differences $\Delta Q_{n_2 - n_1}(V) = Q_{n_2}(V) - Q_{n_1}(V)$ predict cycle life far before macroscopic fade emerges, achieving 9.1% test error within a single chemistry/lab via ElasticNet. Complementary non-invasive diagnostics include **Incremental Capacity Analysis (ICA, $dQ/dV$)** and **Differential Voltage Analysis (DVA, $dV/dQ$)** — where peak shifts track ohmic resistance ($R_0$) while peak attenuation separates LLI from LAM — and **Electrochemical Impedance Spectroscopy (EIS)** (Zhang et al., *Nature Communications*, 2020; NASA PCoE). However, recent multi-chemistry benchmarks (**BatteryML**, 2023; **BatteryLife**, 2025/2026) reveal that single-chemistry linear predictors such as Severson-ElasticNet degrade sharply when applied across heterogeneous chemistries and protocols (as verified in our Task B benchmark, where Severson-ElasticNet suffers 58.82% MAPE across 5 chemistries vs 20.17% for `DCTG-PIH-LifeNet`).

### 2.3 Distribution-Free Conformal Uncertainty & Optimal Experimental Design
**Split Conformal Prediction** (Vovk et al., 2005; Lei et al., 2018) provides finite-sample, distribution-free coverage guarantees $\mathbb{P}(Y_{\text{test}} \in \hat{C}(X_{\text{test}})) \ge 1 - \alpha$ under exchangeability. Under sequential battery degradation drift and nonlinear knee onset, **Adaptive Conformal Inference (ACI)** (Gibbs & Candès, *NeurIPS*, 2021) dynamically updates the conformal quantile online to preserve long-run target coverage. When epistemic uncertainty remains irreducible under passive cycling, **D-Optimal Experimental Design (OED)** maximizes $\log\det \mathcal{I}(\theta; u)$ of the **Fisher Information Matrix (FIM)** to shrink the **Cramer-Rao Lower Bound (CRLB)** ellipsoid volume of hidden electrochemical parameters using bounded, non-destructive current perturbations. DCTG unifies both into a closed-loop Moat 2 $\to$ Moat 3 trigger (`ABSTAIN_AND_PROBE`).

### 2.4 Frontier 2025–2026 AI Paradigms: Jev System-One, Battery-JEPA & Byzantine-Robust Federated MARL
Three breakthroughs from 2025–2026 AI research motivate Moat 4:
1. **System-One Typed Non-Autoregressive Decision Models (TypeSafe AI *Jev*, 2026):** Rather than invoking slow, stochastic, autoregressive language/reasoning loops for real-time edge control, System-One decision models compile compact, calibrated, deterministic-latency ($< 1\text{ ms}$) networks that emit **strict typed action enums** paired with well-calibrated risk probabilities.
2. **Joint-Embedding Predictive Architectures (LeCun JEPA; *Battery-JEPA*, 2025–2026):** Rather than reconstructing noisy raw voltage/current samples (which wastes capacity on sensor noise), JEPA predicts future *abstract latent states* $\hat{\mathbf{z}}_{t+\Delta} = g_\phi(\mathbf{z}_t, \mathbf{a}_t)$ against an exponential-moving-average (EMA) target encoder $f_{\bar{\theta}}(\mathbf{x}_{t+\Delta})$, using **VICReg** variance-covariance regularization (Bardes et al., *ICLR*, 2022) to provably prevent dimensional representation collapse.
3. **Byzantine-Robust Multi-Agent Federated Learning & Cooperative Charging (*FedRG-MARL*, FedProx, Multi-Krum):** Industrial battery fleets span competing OEMs and laboratories that cannot share raw telemetry. Combining **FedProx** proximal stabilization (Li et al., *MLSys*, 2020) with coordinate-wise median / cosine-alignment Byzantine quarantine (Yin et al., *ICML*, 2018; Blanchard et al., *NeurIPS*, 2017) enables privacy-preserving cross-fleet learning while protecting heterogeneous EV charging hubs under transformer grid caps.

---

## 3. Consolidated Multi-Chemistry Data Lakehouse & Zero-Leakage Protocol

Our unified Parquet lakehouse (`data/consolidated/`) consolidates **6 independent public laboratories**, **5 distinct lithium-ion chemistries**, **133 physical cells**, **131,356 validated aging cycles** (382 corrupted cycles programmatically dropped out of 131,738 raw cycles), and **971 NASA EIS impedance spectra**.

| Laboratory | Chemistry | Physical Cells | Valid Cycles | Temp Span [°C] | Median Min SOH | Labeled EOL80 Cells | Right-Censored Cells |
|---|---|---:|---:|---:|---:|---:|---:|
| **CALB** | NMC | 27 | 2,791 | 0.0 – 45.0 | 0.9967 | 27 | 0 |
| **CALCE** | LCO | 13 | 14,295 | 25.0 – 25.0 | 0.4041 | 13 | 0 |
| **HNEI** | NMC\_LCO | 14 | 15,155 | 25.0 – 25.0 | 0.4042 | 14 | 0 |
| **NASA\_PCoE** | LCO | 8 | 748 | 24.0 – 24.0 | 0.7546 | 4 | 4 |
| **SNL** | LFP | 18 | 64,905 | 15.0 – 35.0 | 0.8467 | 5 | 13 |
| **SNL** | NCA | 22 | 16,937 | 15.0 – 35.0 | 0.6856 | 19 | 3 |
| **SNL** | NMC | 21 | 14,280 | 15.0 – 35.0 | 0.8108 | 8 | 13 |
| **UL\_PUR** | NCA | 10 | 2,245 | 23.0 – 23.0 | 0.8250 | 7 | 3 |
| **Total Lakehouse** | **5 Chemistries** | **133** | **131,356** | **0.0 – 45.0** | — | **97** | **36** |

**Strict Zero-Leakage Split Protocol:** All supervised, conformal, System-One, and self-supervised evaluations enforce stratified **cell-disjoint** partitioning (`stratified_cell_split`, seed 42): **79 training cells / 27 calibration cells / 27 unseen test cells**, programmatically verified via `laya_v2.check_cell_disjoint` (`train_test_overlap = 0`, `train_cal_overlap = 0`, `cal_test_overlap = 0`). All diagnostic baselines (first 5 cycles), multi-scale lags ($t-5, t-15, t-30$), and rolling volatilities are strictly causal. In diagnostic Task A1, Moat 4 mechanism classification, and Battery-JEPA pretraining, programmatic assertions block all capacity, energy, SOH, and RUL columns from entering feature matrices.

---

## 4. Complete Mathematical Formulations

### 4.1 Coupled DFN Physics & Calibrated Arrhenius-SEI Prior (Moat 1)
In PyBaMM `OKane2022`, solid lithium concentration $c_s(r,x,t)$ and interfacial overpotential $\eta = \phi_s - \phi_e - U_{\text{eq}}(c_s^{\text{surf}})$ evolve via:
$$\frac{\partial c_s}{\partial t} = \frac{1}{r^2}\frac{\partial}{\partial r}\!\left(D_s(T)\,r^2 \frac{\partial c_s}{\partial r}\right), \qquad j_{\text{int}} = j_0(T)\left[\exp\!\left(\frac{\alpha_a F}{RT}\eta\right) - \exp\!\left(-\frac{\alpha_c F}{RT}\eta\right)\right]$$
Lithium plating activates whenever anode surface potential $\phi_a = \phi_s - \phi_e < 0\text{ V vs Li/Li}^+$, while particle stress drives fatigue crack area $A_{\text{cr}}$ and accelerated SEI-on-cracks growth. To anchor cross-chemistry ML residuals without PDE runtime bottlenecks, we fit a chemistry-specific Arrhenius-SEI mechanistic prior strictly on training cells:
$$\widehat{\text{SOH}}_{\text{phys}}(N, T; \theta_c) = c_0 - a_{\text{SEI}}\sqrt{N}\exp\!\left[-\frac{E_a}{R}\left(\frac{1}{T} - \frac{1}{T_{\text{ref}}}\right)\right] - a_{\text{cyc}} N$$
and for multi-step horizon $H = 50$ forecasting, anchor future projections differentially:
$$\widehat{\text{SOH}}_{\text{phys}}(t+H \mid t) = \text{SOH}(t) + \left[\widehat{\text{SOH}}_{\text{phys}}(t+H, T) - \widehat{\text{SOH}}_{\text{phys}}(t, T)\right].$$

### 4.2 Physics-Informed Residual Learners & Laya-v2 Conformal Gate (Moat 2)
Both `DCTG-PIH` (cell-balanced Huber LightGBM) and `DCTG-CausalNet` (multi-scale causal lag neural ensemble) predict the bounded residual $\hat{r}(x_t) = \text{SOH}_t - \widehat{\text{SOH}}_{\text{phys}}(x_t)$ alongside a locally adaptive heteroscedastic scale $\hat{\sigma}(x_t)$ learned strictly from cell-grouped out-of-fold training residuals. On the 27 calibration cells, Laya-v2 computes cell-equalized normalized nonconformity scores $s_i = |y_i - \hat{y}_i|/\hat{\sigma}(x_i)$ with cell-level finite-sample quantile:
$$\hat{q}_{\text{cell}} = \mathrm{Quantile}_{w}\!\left(\{s_i\}_{i \in \mathcal{D}_{\text{cal}}};\; \min\!\left(1, (1-\alpha)\left(1 + \frac{1}{|\mathcal{C}_{\text{cal}}|}\right)\right)\right)$$
For streaming cycles under knee-onset drift, Online Adaptive Conformal Inference (ACI) updates interval half-width sequentially:
$$q_{t+1} = \max\!\left(q_{\min},\; q_t + \gamma\,\max(q_0, |y_t - \hat{y}_t|)\cdot(\mathbb{I}[y_t \notin \hat{C}_t] - \alpha)\right).$$
Out-of-distribution epistemic abstention evaluates Mahalanobis distance on the 5-D electrochemical voltage/$dQ/dV$ manifold $\mathbf{m}_t = [V_{\max}, \bar{V}_{\text{dis}}, V_{\text{peak}}, A_{\text{high}}, A_{\text{mid}}]^\top$:
$$d_M(\mathbf{m}_t) = \sqrt{(\mathbf{m}_t - \boldsymbol{\mu}_{\text{tr}})^\top \left(\Sigma_{\text{tr}} + 0.15\,I\right)^{-1} (\mathbf{m}_t - \boldsymbol{\mu}_{\text{tr}})} > \tau_{\text{OOD}} \implies \texttt{ABSTAIN\_AND\_PROBE}.$$

### 4.3 D-Optimal Fisher Micro-Probing & Counterfactual Charging (Moat 3)
For an electro-thermal 2-RC cell state parameter vector $\theta = [R_0, R_{ct}, C_{ct}, R_d, C_d]^\top$ under voltage measurement noise $\sigma_v^2$ and Gaussian prior precision $\Sigma_0^{-1}$, the posterior Fisher Information Matrix (FIM) for bounded excitation waveform $u(t) \in [-I_{\max}, I_{\max}]$ is:
$$\mathcal{I}(\theta; u) = \frac{1}{\sigma_v^2} S(\theta; u)^\top S(\theta; u) + \Sigma_0^{-1}, \qquad S_{k,j} = \frac{\partial V(t_k; \theta, u)}{\partial \theta_j}.$$
Engine A maximizes the D-optimality criterion $\log\det \mathcal{I}(\theta; u) - \lambda_E \int I(t)^2 R_0\,dt$ subject to zero net SOC shift ($\int I(t)\,dt = 0$) and strict voltage/thermal bounds. Engine B solves for a multi-stage constant-current schedule $\{I_1, I_2, \dots, I_M\}$ across SOC breakpoints minimizing coupled lithium plating LLI subject to matched charge time ($|\Delta t| \le 1\%$) and matched delivered capacity ($|\Delta Q| \le 0.5\%$), verified directly in PyBaMM `OKane2022`.

### 4.4 Jev System-One Typed Decision Agents (Moat 4 — Experiment A)
A Jev System-One agent compiles two compact pure-NumPy ReLU neural heads (`48 -> 24` binary knee-onset head $f_K$ and `64 -> 32` diagnostic 4-class mechanism head $f_M$, strictly excluding SOH from $f_M$) with zero Python framework dispatch overhead. Strictly on the 27 calibration cells, binary logits $z_K$ are calibrated via Platt + Isotonic convex smoothing:
$$\hat{p}_{\text{knee}}(x) = 0.75\,\mathcal{I}_{\text{iso}}\!\left(\sigma(a z_K + b)\right) + 0.25\,\sigma(a z_K + b), \qquad \hat{\mathbf{p}}_{\text{mech}}(x) = \mathrm{softmax}(z_M / T^*)$$
where $T^* = \arg\min_T \mathrm{NLL}_{\text{cal}}(T)$. A deterministic expected-utility gate maps $(\hat{p}_{\text{knee}}, \hat{\mathbf{p}}_{\text{mech}}, d_M, T_{\text{cell}}, \dot{\text{SOH}})$ to a strict typed enum $a_t \in \{\texttt{ABSTAIN\_OOD}, \texttt{TRIGGER\_OED\_MICROPROBE}, \texttt{DERATE\_THERMAL}, \texttt{SWITCH\_PLATING\_SAFE\_CHARGE}, \texttt{PROCEED\_NOMINAL}\}$.

### 4.5 Collaborative Multi-Agent Federated Fleet & Byzantine Quarantine (Moat 4 — Experiment B)
Across $K$ autonomous laboratories sharing a common Random Fourier physics-residual parameter space $w \in \mathbb{R}^P$ without sharing raw telemetry, each agent solves the local cell-balanced FedProx objective at round $r$:
$$w_k^{(r)} = \arg\min_w \; \frac{1}{\sum_i \omega_i}\sum_{i \in \mathcal{D}_k} \omega_i \left(\phi(x_i)^\top w - r_i\right)^2 + \frac{\mu}{2}\|w - w^{(r)}\|_2^2 + \frac{\lambda}{2}\|w\|_2^2$$
and transmits only its update $\Delta_k^{(r)} = w_k^{(r)} - w^{(r)}$ plus a privacy-preserving 5-D feature mean $\bar{\mathbf{m}}_k$. The coordinator executes a two-stage fail-closed defense:
1. **Laya-v2 OOD Client Isolation:** Any peer with $d_M(\bar{\mathbf{m}}_k) > \tau_{\text{OOD}}$ is routed to `ABSTAIN_OOD`.
2. **Jev Byzantine Trust-Gate:** Among in-domain peers, let $\tilde{\Delta} = \mathrm{coord\_median}(\{\Delta_k\})$, $c_k = \frac{\langle \Delta_k, \tilde{\Delta}\rangle}{\|\Delta_k\|\|\tilde{\Delta}\|}$, and robust norm z-score $z_k = \frac{\|\Delta_k\| - \mathrm{med}(\|\Delta\|)}{1.4826\,\mathrm{MAD}(\|\Delta\|)}$. Any client satisfying $(c_k < -0.35 \wedge \|\Delta_k\| > 1.3\,\mathrm{med}) \lor z_k > 3.5 \lor c_k < -0.55$ is quarantined (`QUARANTINE_BYZANTINE`). Trusted updates aggregate via blended coordinate-median and cell-balanced trust weighting, followed by Empirical-Bayes FedProx local personalization ($\mu_{\text{pers}} = 0.45$ anchored to $w_{\text{collab}}$).

### 4.6 Self-Supervised Battery-JEPA with VICReg Anti-Collapse (Moat 4 — Experiment C)
Given unlabeled trailing 10-cycle diagnostic windows $\mathbf{x}_t \in \mathbb{R}^{78}$ (strictly zero SOH/capacity/RUL features), future window $\mathbf{x}_{t+50}$, and operating condition $\mathbf{a}_t = [T_{\text{amb}}, \text{DoD}, V_{\max}, 1000/T_K]^\top$:
- **Context Encoder:** $\mathbf{z}_t = f_\theta(\mathbf{x}_t) \in \mathbb{R}^{48}$ (2-layer GELU MLP, hidden dim 96).
- **EMA Target Encoder:** $\mathbf{z}_{t+50}^{\text{EMA}} = f_{\bar{\theta}}(\mathbf{x}_{t+50})$ with stop-gradient and momentum update $\bar{\theta} \leftarrow 0.99\bar{\theta} + 0.01\theta$.
- **Residual Latent Dynamics Predictor:** $\hat{\mathbf{z}}_{t+50} = \mathbf{z}_t + g_\phi([\mathbf{z}_t, \mathbf{a}_t])$.
- **VICReg-Regularized JEPA Loss:**
$$\mathcal{L}_{\text{JEPA}} = \frac{1}{B}\sum_{i=1}^B \left\|\hat{\mathbf{z}}_{t+50}^{(i)} - \mathrm{sg}\!\left(\mathbf{z}_{t+50}^{\text{EMA},(i)}\right)\right\|_2^2 + \lambda_v \frac{1}{d}\sum_{j=1}^d \max\!\left(0, 1 - \sqrt{\mathrm{Var}(z_{:,j})+\epsilon}\right) + \lambda_c \frac{1}{d}\sum_{j \ne k} \mathrm{Cov}(z)_{j,k}^2.$$
Downstream linear probes operate on frozen $[\mathbf{z}_t, \Delta\hat{\mathbf{z}}_{t\to t+50}]$ where $\Delta\hat{\mathbf{z}}_{t\to t+50} = g_\phi([\mathbf{z}_t, \mathbf{a}_t])$, exploiting both learned electrochemical state and predicted latent degradation velocity.

### 4.7 Cooperative Multi-Agent 12-EV Fast-Charging Hub (Moat 4 — Experiment D)
At each minute $t \in \{1,\dots,45\}$, each EV agent $i \in \{1,\dots,12\}$ computes its Moat-3 DFN-calibrated anode potential $\phi_{a,i}(C_i, \text{SOC}_i, T_i, \text{SOH}_i, \text{chem}_i)$ and determines its maximum plating-safe power ceiling $P_i^{\text{safe}}(t)$ keeping $\phi_{a,i} \ge -20\text{ mV}$ (plus thermal derating at $T_i \ge 39.5^\circ\text{C}$). Submitting urgency bid $b_i(t) = (\text{SOC}_i^{\text{tgt}} - \text{SOC}_i)^{1.2}(0.45 + 0.55\,C_i^{\text{safe}}/C_i^{\max})$, the Hub Coordinator solves proportional-fair water-filling:
$$P_i^*(t) = \min\!\left(P_i^{\text{safe}}(t),\; \frac{b_i(t)}{\lambda^*(t)}\right) \quad \text{s.t.} \quad \sum_{i=1}^{12} P_i^*(t) \le 150.0\text{ kW}.$$

---

## 5. Experimental Suites & Verified Results

All values below are pulled directly from executed JSON artifacts in `artifacts/experiments/`.

### 5.1 Suite 1 (Moat 1): PyBaMM `OKane2022` 4-Regime Mechanistic Decomposition
*(Source: `artifacts/experiments/moat1_electrochem.json` · Figure: `artifacts/figures/moat1_mechanistic_decomposition.png`)*

| Regime (15 Cycles, LG M50 `OKane2022` DFN) | Eq. Fade [%] | Total LLI [%] | SEI Share of LLI [%] | Plating Share of LLI [%] | LAM\_NE [%] | Min Anode $\phi_a$ [mV] | DCIR Growth [%] | Plating Onset |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| **Baseline (25°C, 0.5C)** | 0.1759 | 0.1706 | **87.29** | 12.71 | 0.0234 | **+10.75** | +0.211 | No |
| **Fast-Charge (25°C, 2.5C)** | 0.2124 | 0.1991 | 62.10 | **37.90** | 0.0235 | **-175.90** | +0.212 | **Yes (88.3% time)** |
| **Cold-Charge (5°C, 1.5C)** | 0.4001 | 0.3379 | 24.96 | **75.04** | 0.1254 | **-174.28** | +0.306 | **Yes** |
| **Hot Aging (45°C, 1.0C)** | 0.2081 | 0.2121 | **95.61** | 4.39 | 0.0053 | **+9.30** | +0.355 | No |

**Joint Arrhenius Prior Validation (25°C + 45°C):** $R^2 = 0.9893$, $\text{RMSE}_{\text{SOH}} = 6.10 \times 10^{-5}$, analytical vs. finite-difference Jacobian maximum relative error $= 2.41 \times 10^{-8}$. Crucially, mechanistic decomposition reveals why pure capacity models misdiagnose aging: **Cold-Charge (5°C, 1.5C)** is **75.04% lithium-plating driven** with 5.4× higher anode cracking LAM (`0.1254%`), whereas **Hot Aging (45°C, 1.0C)** is **95.61% SEI-driven** with positive anode margin (`+9.30 mV`).

---

### 5.2 Suite 2 (Moat 2): SOTA Zero-Leakage Multi-Chemistry ML & Laya-v2 Conformal Benchmarks
*(Source: `artifacts/experiments/moat2_ml_benchmarks.json` · Figures: `moat2_sota_benchmarks.png`, `moat2_ood_cross_chemistry.png`)*

#### Table 2A — Task A1 (Diagnostic SOH, Zero Capacity/SOH Input; 27 Unseen Cells, 29,195 Cycles)
| Model | Laya-v2 Gate | Cell-W MAE | Cell-W RMSE | Sample MAE | Coverage | Mean Width | Rel. Imp. vs Physics |
|---|:---:|---:|---:|---:|---:|---:|---:|
| Physics-Arrhenius-SEI | FAIL (LCO 68.4%) | 0.04659 | 0.05635 | 0.04010 | 94.28% | 0.2488 | 0.00% |
| Ridge-Linear | PASS | 0.04254 | 0.04939 | 0.04446 | 97.29% | 0.2387 | +8.68% |
| LightGBM-Direct | FAIL (LCO 76.7%) | 0.02098 | 0.02736 | 0.01566 | 95.06% | 0.1097 | +54.97% |
| **DCTG-PIH (Split)** | **PASS** | 0.01815 | 0.02242 | 0.01453 | 96.78% | 0.1463 | +61.05% |
| **DCTG-PIH (Online-ACI)** | **PASS** | 0.01815 | 0.02242 | 0.01453 | 90.81% | 0.0397 | +61.05% |
| **DCTG-CausalNet (Split)** | **PASS** | **0.01338** | **0.01619** | **0.01102** | 96.41% | 0.1257 | **+71.28%** |
| **DCTG-CausalNet (Online-ACI)** | **PASS** | **0.01338** | **0.01619** | **0.01102** | **90.76%** | **0.0330** | **+71.28%** |

#### Table 2B — Task A2 (Horizon-50 SOH Forecast; 27 Unseen Cells, 27,845 Cycles)
| Model | Laya-v2 Gate | Cell-W MAE | Cell-W RMSE | Sample MAE | Coverage | Mean Width | Rel. Imp. vs Physics |
|---|:---:|---:|---:|---:|---:|---:|---:|
| Physics-Arrhenius-SEI | PASS | 0.02148 | 0.02688 | 0.00904 | 96.57% | 0.0931 | 0.00% |
| Ridge-Linear | PASS | 0.01891 | 0.02433 | 0.01220 | 96.49% | 0.0970 | +11.97% |
| LightGBM-Direct | PASS | 0.01510 | 0.02070 | 0.00870 | 95.96% | 0.0777 | +29.69% |
| **DCTG-PIH (Split)** | **PASS** | **0.01178** | **0.01676** | **0.00649** | 99.44% | 0.0919 | **+45.18%** |
| **DCTG-PIH (Online-ACI)** | **PASS** | **0.01178** | **0.01676** | **0.00649** | **94.98%** | **0.0296** | **+45.18%** |
| **DCTG-CausalNet (Online-ACI)** | **PASS** | 0.01361 | 0.01883 | 0.00784 | 93.06% | 0.0341 | +36.64% |

On severe knee-onset cell `CALCE_CS2_36` (LCO), static homoscedastic conformal coverage drops to **86.06%**, whereas Online-ACI automatically tracks the knee acceleration and restores exact **90.03%** nominal coverage.

#### Table 2C — Task B (Early-Life Cycle-Life Prediction from Early Cycles)
| Evaluation Cohort | Model | Laya-v2 Gate | MAPE [%] | MAE [Cycles] | $\log_{10}$ MAE | $R^2_{\text{cycles}}$ | Coverage |
|---|---|:---:|---:|---:|---:|---:|---:|
| **All-97 Multi-Protocol** | Physics-Early-Extrapolation | PASS | 38.42% | 168.97 | 0.1416 | 0.8842 | 94.85% |
| **All-97 Multi-Protocol** | Severson-ElasticNet | **FAIL** | 58.82% | 324.47 | 0.2125 | 0.1581 | 93.81% |
| **All-97 Multi-Protocol** | **DCTG-PIH-LifeNet** | **PASS** | **20.17%** | **99.93** | **0.0855** | **0.9484** | **96.91%** |
| **Strict-70 (SOH80)** | Physics-Early-Extrapolation | PASS | 41.37% | 151.59 | 0.1525 | 0.9172 | 92.86% |
| **Strict-70 (SOH80)** | Severson-ElasticNet | **FAIL** | 55.02% | 343.87 | 0.2202 | 0.0812 | 92.86% |
| **Strict-70 (SOH80)** | **DCTG-PIH-LifeNet** | **PASS** | **23.86%** | **115.67** | **0.1044** | **0.9455** | **95.71%** |

#### Table 2D — Task C (Cross-Chemistry OOD LFP Shock: Trained on 86 Non-LFP, Tested on 18 Unseen LFP / 64,905 Cycles)
| Regime / Adaptation Stage | Cell-W MAE | Split Conformal Cov. | Online-ACI Cov. | Online-ACI Width | Abstention / Directive |
|---|---:|---:|---:|---:|---|
| Unguarded LightGBM (Zero-Shot LFP) | 0.09877 | **20.01%** (Collapse) | — | — | 0.0% (Silent Failure) |
| **Laya-v2 OOD Mahalanobis Gate** | — | — | — | — | **100.0% `ABSTAIN_AND_PROBE`** (0.0% in-domain false abstain) |
| DCTG + 1 Probed LFP Cell (3 seeds) | 0.03533 ± 0.0054 | 42.75% | **90.47%** | 0.0776 | Active Probe Transfer |
| DCTG + 3 Probed LFP Cells (3 seeds) | 0.02420 ± 0.0039 | 88.49% | **90.44%** | 0.0563 | Active Probe Transfer |
| DCTG + 5 Probed LFP Cells (3 seeds) | **0.02003 ± 0.0011** | **94.65%** | **90.63%** | **0.0485** | Active Probe Transfer |

---

### 5.3 Suite 3 (Moat 3): Active Fisher OED Micro-Probing & Counterfactual Charging Governor
*(Source: `artifacts/experiments/moat3_governor.json` · Figures: `moat3_oed_fisher_collapse.png`, `moat3_counterfactual_pareto.png`)*

#### Table 3A — Engine A: D-Optimal Fisher Micro-Probing (30-Trial Monte Carlo Verification)
Laya-v2 emits `ABSTAIN_AND_PROBE` when passive CC worst relative CRLB hits **20.35%** ($> 10\%$ gate).

| Probing Protocol | $\log\det \mathcal{I}$ | D-Opt Geom. Std | FIM Cond. # | $R_0$ RMSE [%] | $R_{ct}$ RMSE [%] | $\tau_d$ RMSE [%] | SOH RMSE [%] | RUL RMSE [cyc] | Dissipated Energy [mWh] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Passive CC (Baseline) | 25.19 | 0.08052 | 2,219,803 | 17.86 | 18.81 | 17.85 | 3.65 | 159.4 | 21.09 |
| Random Multi-Pulse | 38.07 | 0.02222 | 337.6 | 0.75 | 3.67 | 13.99 | 2.94 | 99.9 | 2.81 |
| **DCTG Fisher-OED Probe** | **41.35** | **0.01600** | **153.8** | **0.86** | **2.01** | **3.72** | **0.85** | **35.0** | **4.00** |
| **Gain vs Passive CC** | **+16.16 nats** | **3,230.6× vol.** | **14,433× better** | **-95.16%** | **-89.32%** | **-79.14%** | **-76.61%** | **-78.03%** | **-81.0% energy** |

#### Table 3B — Engine B: PyBaMM Coupled DFN (`OKane2022`) Counterfactual Charging Pareto (15 Cycles)
| Protocol | Charge Time [min] | Delivered Cap [Ah] | Min Anode $\phi_{\text{sep}}$ [mV] | Plating LLI [mAh] | Total LLI [mAh] | Total LLI [%] |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline 2.5C CC-CV** | 28.09 | 3.5008 | -237.62 | 5.608 | 10.004 | 0.1580 |
| Standard 2.2C CC-CV | 26.11 | 3.5013 | -201.42 | 4.794 | 9.517 | 0.1531 |
| Standard 1.85C CC-CV | 27.22 | 3.5003 | -153.09 | 2.898 | 7.654 | 0.1273 |
| Standard 1.50C CC-CV | 30.40 | 3.5003 | -111.90 | 1.913 | 6.766 | 0.1135 |
| DCTG Multi-Stage UltraFast | 27.21 | 3.5017 | -146.63 | 2.941 | 7.696 | 0.1280 |
| **DCTG Counterfactual Optimal (Matched)** | **28.01** | **3.4999** | **-120.20** | **2.433** | **7.213** | **0.1209** |
| DCTG Multi-Stage Balanced | 31.49 | 3.5013 | -89.14 | 1.858 | 6.744 | 0.1128 |
| DCTG Multi-Stage Long-Life | 36.53 | 3.5014 | -61.19 | 1.567 | 6.603 | 0.1090 |

**Headline Time- & Capacity-Matched Physical Life Extension (`dctg_matched_optimal` vs `baseline_2p5c_cccv`):** Charge time $-0.29\%$ (`PASS`), delivered capacity $-0.025\%$ (`PASS`), anode plating margin **+117.42 mV safer**, plating overpotential integral **-37.79%**, plating LLI **-56.61%**, total LLI **-27.89%**, linear EOL80 extension **+19.13%** (3,009 vs 2,526 cycles), and coupled mechanistic EOL80 extension **+91.10%** (**6,672 vs 3,491 cycles**).

---

### 5.4 Suite 4 (Moat 4 — Exp. A): Jev System-One Typed Probabilistic Decision Agents
*(Source: `artifacts/experiments/moat4_jev_collab_jepa.json` · Figure: `artifacts/figures/collab_jev_federated_agents.png`, Panel A)*

Evaluated on the exact zero-leakage split (`79 train / 27 cal / 27 test`, 27,845 unseen test cycles, 12.82% knee-onset positive rate) plus the 18-cell / 64,005-cycle cross-chemistry OOD LFP audit:

| Model | Latency Med [ms] | Latency p99 [ms] | Knee ECE | Knee Brier | Knee AUROC | 4-Cls Macro-F1 | 4-Cls ECE | OOD LFP False-Safe [%] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uncalibrated LightGBM | 0.7664 | 1.5557 | 0.02093 | 0.05255 | **0.9553** | **0.8491** | 0.04870 | 99.89% |
| Jev System-One (Raw Net) | **0.0323** | **0.0699** | 0.04735 | 0.06892 | 0.9396 | 0.8347 | 0.06933 | 0.00% |
| **Jev System-One (Calibrated)** | **0.0323** | **0.0699** | **0.00947** | 0.06261 | 0.9396 | 0.8347 | **0.01634** | **0.00%** |

Jev System-One executes **23.73× faster** than single-call LightGBM with p99 latency **14.3× below the 1.0 ms System-One ceiling**, cuts knee-onset ECE by **54.77%** vs LightGBM (**-80.01%** vs uncalibrated network) and 4-class mechanism ECE by **66.45%** (`T* = 3.189`), while achieving **100.0% `ABSTAIN_OOD`** (**0.00% False-Safe Rate**) on unseen LFP with only **0.013%** in-domain false abstention.

---

### 5.5 Suite 5 (Moat 4 — Exp. B): 6-Lab Collaborative Federated Fleet + Byzantine & OOD Quarantine
*(Source: `artifacts/experiments/moat4_jev_collab_jepa.json` · Figure: `collab_jev_federated_agents.png`, Panel B)*

Six real autonomous lab agents (`NASA`, `SNL_NMC`, `SNL_NCA`, `CALCE`, `HNEI`, `CALB`; 74 train / 31 unseen test cells) train over 15 rounds without sharing raw data, under active attack by a `-4.5×` sign-flipped `Byzantine_Agent` (spoofing in-domain OOD score `1.25`) and an out-of-distribution `LFP_OOD_Agent` (18 real SNL LFP cells, Mahalanobis distance `9.45 > 4.78` threshold):

| Fleet Agent (Chemistry) | Train / Test Cells | Siloed Local MAE | Naive FedAvg (Poisoned) | DCTG Causal-Collab MAE | Gain vs Siloed | Gain vs FedAvg |
|---|---:|---:|---:|---:|---:|---:|
| **NASA\_Agent** (LCO) | 6 / 2 | 0.04097 | 0.68036 | **0.02301** | **+43.83%** | **+96.62%** |
| **SNL\_NMC\_Agent** (NMC) | 15 / 6 | **0.03871** | 0.41040 | 0.04217 | -8.96% | +89.72% |
| **SNL\_NCA\_Agent** (NCA) | 15 / 7 | 0.03938 | 0.35417 | **0.03500** | **+11.11%** | **+90.12%** |
| **CALCE\_Agent** (LCO) | 9 / 4 | **0.03934** | 0.39595 | 0.04026 | -2.36% | +89.83% |
| **HNEI\_Agent** (NMC\_LCO) | 10 / 4 | 0.01778 | 0.48734 | **0.01596** | **+10.22%** | **+96.72%** |
| **CALB\_Agent** (NMC) | 19 / 8 | 0.00655 | 0.70639 | **0.00621** | **+5.18%** | **+99.12%** |
| **Cross-Fleet Weighted Mean** | **74 / 31** | **0.02809** | **0.49957** | **0.02641** | **+5.98%** | **+94.71%** |

**Security & Privacy Audit:** Byzantine Quarantine Rate = **100.0%** (15/15 rounds), OOD LFP Isolation Rate = **100.0%** (15/15 rounds), Honest False-Quarantine Rate = **1.11%** (1/90 submissions), Raw Cycles Shared = **0**. Data-scarce labs gain dramatically: `NASA_Agent` (only 6 training cells at 24°C) cuts unseen-cell SOH MAE by **43.83%**.

---

### 5.6 Suite 6 (Moat 4 — Exp. C): Self-Supervised Battery-JEPA Representation Learning
*(Source: `artifacts/experiments/moat4_jev_collab_jepa.json` · Figure: `collab_jev_federated_agents.png`, Panel C)*

Pretrained strictly unlabeled on 11,339 multi-cycle diagnostic windows (`79 train cells`, 110 epochs, 47.2s CPU, zero SOH/RUL/knee labels), then frozen:

| Evaluation Metric | Raw Window Linear Baseline | Frozen Battery-JEPA Probe | Verified Gain |
|---|---:|---:|---:|
| **Representation Effective Rank (Collapse Check)** | — | **40.88 / 48.0** (85.17%, min std 0.942) | **Zero Collapse** |
| **Diagnostic SOH Cell-W MAE (27 Unseen Cells)** | 0.03143 | **0.02312** | **-26.45% MAE** |
| **Diagnostic SOH Cell-W RMSE (27 Unseen Cells)** | 0.03715 | **0.02884** | **-22.37% RMSE** |
| **50-Cycle Knee-Onset AUROC (27 Unseen Cells)** | 0.8327 | **0.8603** | **+0.0277 AUROC** |
| **50-Cycle Knee-Onset AUPRC (27 Unseen Cells)** | 0.6450 | **0.7281** | **+0.0830 AUPRC** |
| **3-Shot OOD LFP Transfer MAE (0 LFP in SSL, 5 seeds)** | 0.02526 ± 0.0141 | **0.02049 ± 0.0028** | **-18.86% MAE (5× lower std)** |
| **5-Shot OOD LFP Transfer MAE (0 LFP in SSL, 5 seeds)** | **0.01861 ± 0.0050** | 0.02128 ± 0.0039 | -14.37% (see Sec. 7) |

---

### 5.7 Suite 7 (Moat 4 — Exp. D): 12-EV Heterogeneous Cooperative Charging Hub (150 kW Cap)
*(Source: `artifacts/experiments/moat4_jev_collab_jepa.json` · Figure: `collab_jev_federated_agents.png`, Panel D)*

Twelve real heterogeneous lakehouse cells mapped onto commuter EV packs (42–54 kWh, real SOH 0.75–0.99, arrival SOC 36%–48%, pack temperatures 5°C–35°C) sharing a strict 150 kW depot transformer over 45 minutes:

| Hub Control Strategy | Peak Power [kW] | Transformer Overload [kW] | Fleet Plating Damage | Cold/Aged Plating Damage | Worst Anode $\phi_a$ [mV] | Mean Final SOC [%] | Min EV SOC [%] | Total Energy [kWh] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unmanaged Greedy Fast-Charge | 713.5 | **+563.5** (19 viol.) | 112.14 | 112.05 | -388.29 | 80.50% | 80.00% | 187.35 |
| Greedy FIFO (150 kW Hard Cap) | 150.0 | 0.0 | 69.20 | 69.20 | -378.12 | 65.48% | 42.00% | 112.50 |
| **DCTG Jev-Agent Cooperative Hub** | **150.0** | **0.0** | **0.00** | **0.00** | **+5.85** | **65.30%** | **60.94%** | **112.50** |

DCTG eliminates **100.0%** of lithium plating damage across both the entire fleet and the 5 high-risk cold/aged NMC/NCA/LCO packs (raising worst-cell anode potential by **+383.97 mV** from `-378.12 mV` to `+5.85 mV`), enforces **0.0 kW** transformer overload, delivers the exact same **112.50 kWh** grid-limited energy, and lifts worst-served EV final SOC from **42.00% to 60.94%** while cold EVs gently self-warm during early charging minutes (`369 SWITCH_PLATING_SAFE_CHARGE` and `154 PROCEED_NOMINAL` Jev decisions).

---

## 6. Ablation Studies & 12/12 Cryptographic Adversarial Verification

### 6.1 Key Architectural Ablations
1. **Conformal Split vs. Online-ACI (Moat 2):** On Task A1 (`DCTG-CausalNet`), Online-ACI shrinks mean prediction interval width by **73.7%** (`0.1257 -> 0.0330`) while holding exact **90.76%** coverage; on knee cell `CALCE_CS2_36`, static coverage slips to **86.06%** while ACI holds **90.03%**.
2. **Zero-Shot OOD Guard Disabled vs. Enabled (Moat 2 & 4):** Disabling Laya-v2 on OOD LFP yields `0.4407` MAE / `1.55%` coverage for zero-shot `DCTG-PIH` and `99.89%` False-Safe Rate for uncalibrated LightGBM; enabling Laya-v2 achieves **100.0% `ABSTAIN_AND_PROBE` / `ABSTAIN_OOD`** with `0.00%–0.013%` in-domain false abstention.
3. **Jev Raw Network vs. Calibrated System-One (Moat 4A):** Calibration cuts binary knee ECE by **80.01%** (`0.04735 -> 0.00947`) and 4-class ECE by **76.43%** (`0.06933 -> 0.01634`) at sub-microsecond lookup overhead.
4. **Global-Only vs. Empirical-Bayes Personalized Federation (Moat 4B):** A single global federated weight vector yields `0.04967` fleet MAE due to inter-lab non-IID drift; Empirical-Bayes FedProx personalization anchored to $w_{\text{collab}}$ reduces fleet MAE to **0.02641** (-46.8% vs global-only, -5.98% vs siloed).

### 6.2 12/12 Adversarial Audit Ledger (`artifacts/experiments/adversarial_audit_ledger.json`)
Every critical safety invariant is regression-tested in `tests/test_dctg_adversarial.py` (`12/12 PASS`, SHA-256 artifact fingerprinted):
1. `test_01_subtle_cell_leakage_blocked` — **PASS**
2. `test_02_cal_test_leakage_blocked` — **PASS**
3. `test_03_unphysical_soh_and_nan_blocked` — **PASS**
4. `test_04_coverage_collapse_under_drift_blocked` — **PASS**
5. `test_05_regime_hiding_blocked` — **PASS**
6. `test_06_excessive_abstention_cheating_blocked` — **PASS**
7. `test_07_baseline_non_dominance_blocked` — **PASS**
8. `test_08_ood_chemistry_shock_triggers_abstain_and_probe` — **PASS**
9. `test_09_closed_loop_moat2_to_moat3_oed_collapse` — **PASS**
10. `test_10_moat1_analytical_jacobian_and_prior_consistency` — **PASS**
11. `test_11_lakehouse_physical_and_schema_audit` — **PASS**
12. `test_12_cross_artifact_consistency_audit` — **PASS**

---

## 7. Honest Limitations, Failure Modes & Future Work

Rigorous engineering requires explicitly documenting where current components trade off or reach boundaries:

1. **Non-IID Negative Transfer on High-Variance Individual Labs (Exp. B):** While `DCTG Causal-Collab` improves cross-fleet unseen-cell MAE by **+5.98%** overall and **+43.83%** on data-scarce `NASA_Agent`, two labs with strong local variance (`SNL_NMC` at `-8.96%` and `CALCE` at `-2.36%`) slightly trailed their purely siloed baselines under a single shared scalar proximal weight $\mu_{\text{pers}} = 0.45$. **Remediation:** Per-client adaptive Empirical-Bayes shrinkage $\mu_k \propto \hat{\sigma}_k^2 / n_k$ or chemistry-conditioned LoRA/hypernetwork federation.
2. **Few-Shot Crossover of Frozen Non-LFP Battery-JEPA at 5 Shots (Exp. C):** Frozen non-LFP JEPA beats raw linear Ridge decisively in the ultra-scarce **3-shot** LFP regime (**0.02049 vs 0.02526**, `-18.86%` MAE and **5× lower seed variance**), but once 5 LFP cells ($\approx 1,000$ windows) are available, direct linear fitting on raw LFP features catches up (**0.01861 vs 0.02128**). This reflects domain shift in the frozen non-LFP encoder manifold; lightweight LoRA/last-layer unfreezing should be used once $\ge 5$ target-chemistry cells are probed.
3. **Latency vs. Raw Discriminative Capacity Trade-Off (Exp. A):** Jev System-One achieves **23.73× faster** inference (`0.0323 ms` vs `0.7664 ms`) and **54.8%–66.5% lower ECE**, at a modest discriminative trade-off vs heavy tree ensembles (`0.9396` vs `0.9553` knee AUROC; `0.8347` vs `0.8491` 4-class Macro-F1). Distilling tree ensemble soft targets into the System-One MLP is an immediate zero-latency-cost upgrade.
4. **Electrochemical Parameter Scope (Moats 1, 3 & 4D):** PyBaMM `OKane2022` represents LG M50 NMC811/graphite-SiO$_x$; extending Engine B's verified fast-charging Pareto directly to LFP, Na-ion, and solid-state chemistries requires validated chemistry-specific DFN parameter sets. Engine A's FIM optimization uses an identifiable 2-RC+thermal surrogate for real-time tractability, and Experiment D uses a DFN-calibrated reduced-order plating potential model rather than running 12 coupled DFN PDE solvers online each minute.
5. **Lakehouse Expansion:** Expanding beyond 133 cells (6 labs, 5 Li-ion chemistries) to include sodium-ion, silicon-dominant anodes, and real EV field telematics with partial-DOD cycles remains the next data milestone.

---

## 8. Reproducibility Index

| Artifact Type | File Path | Verification Status |
|---|---|---|
| Core Python Package | `src/dctg/{consolidate,electrochem_core,laya_v2,ml_engine,active_governor,jev_collab_engine}.py` | Modular, type-annotated |
| Verified JSON Artifacts | `artifacts/experiments/{moat1_electrochem,moat2_ml_benchmarks,moat3_governor,moat4_jev_collab_jepa,adversarial_audit_ledger}.json` | All executed from real data |
| Publication Figures | `artifacts/figures/{lakehouse_multichem_overview,moat1_mechanistic_decomposition,moat2_sota_benchmarks,moat2_ood_cross_chemistry,moat3_oed_fisher_collapse,moat3_counterfactual_pareto,collab_jev_federated_agents}.png` | Visually audited, zero overlap |
| Executed Colab Notebook 1 | `notebooks/01_DCTG_Data_Lakehouse_and_PyBaMM_DFN.ipynb` | 5/5 code cells executed, 0 errors |
| Executed Colab Notebook 2 | `notebooks/02_DCTG_Jev_Agents_Collab_Training_and_JEPA.ipynb` | 5/5 code cells executed, 0 errors |
| Executed Colab Notebook 3 | `notebooks/03_DCTG_Laya_v2_Conformal_OED_and_Governor.ipynb` | 5/5 code cells executed, 0 errors |
| Adversarial Test Suite | `tests/test_dctg_adversarial.py` | **12/12 PASS** |

```powershell
# End-to-end reproduction commands (from workspace root):
.\.venv\Scripts\python.exe scripts/run_moat1_electrochem.py
.\.venv\Scripts\python.exe scripts/run_moat2_ml_benchmarks.py
.\.venv\Scripts\python.exe scripts/run_moat3_governor.py
.\.venv\Scripts\python.exe scripts/run_jev_collab_experiments.py
.\.venv\Scripts\python.exe scripts/build_and_execute_notebooks.py
.\.venv\Scripts\python.exe tests/test_dctg_adversarial.py
```
