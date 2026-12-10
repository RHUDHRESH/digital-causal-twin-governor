# Battery Science & Next-Gen Digital Twin Literature Canon

Consolidated technical reference for the **Digital Causal Twin Governor (DCTG)** research program.

## 1. Governing Electrochemical Physics (PyBaMM / DFN / SPMe)
- **Doyle-Fuller-Newman (DFN, 1993)** porous electrode model solves coupled PDEs for:
  1. Solid-phase Fickian diffusion: $\frac{\partial c_s}{\partial t} = \frac{1}{r^2}\frac{\partial}{\partial r}\left(D_s r^2 \frac{\partial c_s}{\partial r}\right)$
  2. Electrolyte concentration & potential transport (concentrated solution theory)
  3. Butler-Volmer interfacial reaction kinetics: $j = j_0 \left[\exp\left(\frac{\alpha_a F}{RT}\eta\right) - \exp\left(-\frac{\alpha_c F}{RT}\eta\right)\right]$
  4. Lumped / 1D thermal energy balance (ohmic + irreversible + entropic reversible heating)
- **Coupled Multi-Mechanism Degradation (O'Kane et al., *PCCP* 2022 — `OKane2022` in PyBaMM):**
  1. **Solvent-diffusion-limited SEI growth** ($\propto \sqrt{t}$, Arrhenius temperature activation) $\rightarrow$ **Loss of Lithium Inventory (LLI)** + pore clogging.
  2. **Partially reversible Lithium Plating** (triggered when anode overpotential $\phi_s - \phi_e < 0$ V vs Li/Li$^+$, especially at high C-rate + low $T$ + high SOC) $\rightarrow$ rapid knee-point LLI + internal short-circuit hazard.
  3. **Diffusion-induced Particle Stress & Fatigue Cracking** $\rightarrow$ exposes fresh graphite surface $\rightarrow$ **SEI-on-cracks** positive feedback loop + **Loss of Active Material (LAM)**.

## 2. Diagnostic Electrochemistry & Early-Life Predictors
- **Severson, Attia et al. (*Nature Energy*, 2019):**
  - On 124 commercial LFP/graphite cells under 72 fast-charging protocols, the **discharge capacity-voltage difference curve** $\Delta Q_{n_2 - n_1}(V) = Q_{n_2}(V) - Q_{n_1}(V)$ (e.g. cycles 100 vs 10, or 50 vs 5) captures subtle polarization and stoichiometry shifts BEFORE macroscopic capacity fade appears.
  - $\log(\mathrm{Var}(\Delta Q(V)))$ alone achieves strong correlation with $\log(\text{Cycle Life})$; full ElasticNet achieves **9.1% test error** on cycle life from early cycles.
- **Incremental Capacity Analysis (ICA: $dQ/dV$) & Differential Voltage Analysis (DVA: $dV/dQ$):**
  - Peaks in $dQ/dV$ correspond to two-phase graphite staging and cathode phase transitions.
  - Peak **voltage shift** tracks ohmic resistance growth ($R_0$) & polarization.
  - Peak **height attenuation & area loss** separates **LLI** (horizontal stoichiometric slippage between anode/cathode windows) from **LAM** (peak shrinkage across voltage bands).
- **Electrochemical Impedance Spectroscopy (EIS — NASA PCoE & Zhang et al., *Nature Communications* 2020):**
  - High-frequency intercept $R_e$ (electrolyte/ohmic resistance), mid-frequency semicircle $R_{ct}$ (charge-transfer / SEI interfacial resistance), low-frequency Warburg tail (solid-state diffusion).

## 3. Uncertainty Quantification & Fail-Closed Validation
- **Split & Adaptive Conformal Prediction (Vovk et al.; Gibbs & Candès 2021, *NeurIPS*):**
  - Distribution-free finite-sample marginal coverage guarantee: $\mathbb{P}(Y_{\text{test}} \in \hat{C}(X_{\text{test}})) \ge 1 - \alpha$ on exchangeable calibration/test cells, and online adaptation under distribution shift.
- **Fisher Information Matrix (FIM) Identifiability & Optimal Experimental Design (OED):**
  - Given observation sensitivity $S = \frac{\partial y(\theta, u)}{\partial \theta}$ with noise covariance $\Sigma$, the Fisher Information Matrix is $\mathcal{I}(\theta; u) = S^\top \Sigma^{-1} S$.
  - **D-optimal probing** chooses safe, bounded micro-excitations $u^*(t)$ maximizing $\log\det(\mathcal{I}(\theta; u) + \Sigma_0^{-1})$, collapsing epistemic uncertainty in unobservable parameters ($R_0, D_s, k_{\text{SEI}}$) without needing lab teardowns.
- **Zero-Leakage Benchmarking Standards (BatteryML 2023; BatteryLife 2025):**
  - Strict **cell-disjoint** (group-disjoint) and **out-of-domain chemistry/temperature** splits. Random row splits across cycles of the same cell constitute severe data leakage and are strictly rejected by **Laya-v2**.

## 4. Curve-3 Shift (Guy Kawasaki Curve Jump)
- **Curve 1 (Ice Harvesting):** Destructive lab torture testing + static datasheet curves.
- **Curve 2 (Ice Factory — Classical Digital Twin):** Passive cloud telemetry mirror that estimates SOH/RUL after damage already occurred.
- **Curve 3 (The Refrigerator — Digital Causal Twin Governor):** Closed-loop, locally/edge-executable causal electrochemical governor that (1) separates mechanistic degradation modes, (2) actively probes only when Fisher uncertainty demands it, (3) enforces fail-closed conformal safety bounds, and (4) actively rewrites charging/dispatch trajectories to extend physical battery lifespan.
