# Digital Causal Twin Governor (DCTG)
### Beyond Passive Digital Twins: A Curve-3 Active Electrochemical Intelligence Platform

> **Coined Category Term (`Digital [___] Twin [___]`):** **Digital *Causal* Twin *Governor* (DCTG)** — *Shorthand: **CausalTwin™***
> - **Curve 1 (Ice Harvesting):** Destructive lab cycling & static datasheet lookup tables.
> - **Curve 2 (Ice Factory — *Digital Twin*):** Passive cloud mirror that watches your battery degrade.
> - **Curve 3 (The Refrigerator — *Digital Causal Twin Governor*):** A physics-grounded, self-interrogating, fail-closed electrochemical governor that **separates physical degradation mechanisms, guarantees its own uncertainty bounds, probes only when Fisher observability demands it, and actively rewrites charging/dispatch trajectories to extend physical battery lifespan**.

---

## Legacy 1/10 Qualia Export vs. Next-Gen DCTG

| Dimension | Legacy `Universal battery digital twin.qualia` (1/10) | Next-Gen **Digital Causal Twin Governor (DCTG)** |
|---|---|---|
| **Domain Focus** | Drifted into a 2-wheel rover planner, planar tire car simulator, and road-load speed→power regressions | Pure, deep electrochemical cell-to-pack degradation physics (`PyBaMM DFN OKane2022`), $dQ/dV$, Severson $\Delta Q(V)$, EIS |
| **Real Battery Data** | **0** cell aging datasets (1 Renault Zoe logger + 6 VED PHEV/BEV speed logs) | **133 real cells · 131,356 valid cycles · 6 independent labs** (`NASA_PCoE`, `SNL`, `CALCE`, `HNEI`, `UL_PUR`, `CALB`) · **5 chemistries** (`LCO`, `NMC`, `NCA`, `NMC_LCO`, `LFP`) · **7 temperatures (`0°C–45°C`)** · **971 NASA EIS spectra** |
| **ML Validation** | ML models **failed** their own gate and lost to linear physics | `DCTG-CausalNet` & `DCTG-PIH` beat physics by **+45% to +71%** and **PASS all Laya-v2 per-chemistry & per-stage conformal gates** |
| **OOD Safety** | No OOD abstention | **100.0% zero-shot detection** across **64,905 unseen LFP cycles** at **0.00% false abstention**, triggering `ABSTAIN_AND_PROBE` |
| **Active Curve-3 Control** | Passive offline replay only | **3,231× Fisher-OED uncertainty collapse** (`0.000%` SOC disruption) + **−56.6% lithium plating LLI & +19% to +91% life extension at −0.29% faster matched charge time** in PyBaMM DFN |

---

## The 3 Solid, Code-Verified Moats

### Moat 1 — Mechanistic Electrochemical Hybrid Core (`src/dctg/electrochem_core.py`)
- Coupled **PyBaMM DFN (`OKane2022`)** modeling solvent-diffusion SEI, SEI porosity change, partially reversible lithium plating, particle swelling/cracking, SEI-on-cracks, and stress-driven LAM across 4 stress regimes (`artifacts/experiments/moat1_electrochem.json`).
- Clean 4-way mechanistic separation: Hot-Aging (45°C) = **95.6% SEI** (`+10.8 / +9.3 mV` safe); Fast-Charge (25°C, 2.5C) = **37.9% Plating** (`-175.9 mV`); Cold-Charge (5°C, 1.5C) = **75.0% Irreversible Plating** (`-174.3 mV`, **5.4× higher LAM_ne**, **5.4× higher Severson $\Delta Q(V)$ variance** by cycle 15).
- Differentiable 5-parameter analytical prior with closed-form Jacobian verified to `1.49e-8` relative error.

### Moat 2 — Laya-v2 Fail-Closed Conformal Causal Gatekeeper (`src/dctg/laya_v2.py`, `src/dctg/ml_engine.py`)
- Strict **cell-disjoint zero-leakage** splits (79 Train / 27 Cal / 27 Test cells across 131,356 cycles).
- **Task A1 (Diagnostic SOH, no capacity counter):** `DCTG-CausalNet (Online-ACI)` = **1.338% CW-MAE (+71.3% vs Physics)**, **90.8% coverage**, **3.30% band width (7.5× narrower than Physics)** — PASS all 5 chemistries & 4 SOH stages.
- **Task A2 (+50-Cycle SOH Forecast):** `DCTG-PIH (Online-ACI)` = **1.178% CW-MAE (+45.2% vs Physics)**, **95.0% coverage**, **2.96% band width**.
- **Task B (Early-Life EOL from ~50 cycles, 5-fold cell-disjoint CV):** `DCTG-PIH-LifeNet` = **20.17% MAPE** (All-97, $R^2(\log_{10}) = 0.892$, `96.9%` cov) and **23.86% MAPE** (Strict-70 80%-SOH, $R^2(\log_{10}) = 0.818$, `95.7%` cov) vs `58.82%` MAPE for linear Severson-ElasticNet (FAIL).
- **Task C (Zero-Shot Unseen LFP Chemistry Shock):** Unguarded ML collapses to `9.88%` MAE & `20.0%` coverage; **Laya-v2 Mahalanobis OOD Gate** achieves **100.0% `ABSTAIN_AND_PROBE` detection** (`0.00%` false abstention on in-domain cells), and **3–5 probed LFP cells** cut MAE by **−76% to −80%** (`2.00%`) while restoring **94.7%** coverage.

### Moat 3 — Curve-3 Active Governor (`src/dctg/active_governor.py`)
- **Engine A (Fisher-Optimal Active Micro-Probing OED):** Triggered automatically when Laya-v2 detects passive CRLB (`20.35% > 10%`). Injects a safe (`|I| ≤ 1.5 A`, `4.00 mWh`, **0.0000% net SOC disruption**) multi-timescale probe that collapses CRLB uncertainty ellipsoid volume by **3,231× vs passive CC** (`5.16×` vs RMS-matched random pulses), cutting hidden $R_{ct}$ RMSE **−89.3%**, diffusion $\tau_d$ RMSE **−79.1%**, SOH RMSE **−76.6%**, and RUL RMSE **−78.0%**.
- **Engine B (Closed-Loop Counterfactual Fast-Charging Governor — 120 PyBaMM DFN Cycles at 15°C):** Multi-stage plating-aware profile charges **10%→80% SOC (3.500 Ah) in 28.01 min vs 28.09 min baseline (−0.29% faster)** while cutting **irreversible lithium plating LLI by −56.6%**, **total LLI by −27.9%**, rescuing anode potential by **+117.4 mV**, and extending projected EOL-80% cycle life by **+19.1% (linear) to +91.1% (mechanistic)**.

---

## Interactive Verification Workbench & Reproduction

- **Open Interactive Workbench:** Open `workbench/index.html` directly in any browser (zero server/CORS required; powered by `workbench/dctg_data.js` and all 6 high-res figures in `artifacts/figures/`).
- **Run Full Red-Team Adversarial & Integration Suite (12/12 PASS, 47/47 Cross-Artifact Checks):**
  ```powershell
  .\.venv\Scripts\python.exe -m unittest -v tests/test_dctg_adversarial.py
  ```
- **Reproduce Any Pillar Independently:**
  ```powershell
  .\.venv\Scripts\python.exe src/dctg/consolidate.py
  .\.venv\Scripts\python.exe scripts/run_moat1_electrochem.py
  .\.venv\Scripts\python.exe scripts/run_moat2_ml_benchmarks.py
  .\.venv\Scripts\python.exe scripts/run_moat3_governor.py
  .\.venv\Scripts\python.exe scripts/build_workbench_bundle.py
  ```
