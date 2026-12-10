"""
Canonical Unit-Checked Multi-Chemistry Battery Schema & Physical Invariants.
Every dataset ingested into the DCTG Lakehouse MUST conform to these units and physical bounds.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# Mandatory canonical columns for cycle-level consolidated table
CYCLE_REQUIRED_COLUMNS: List[str] = [
    "cell_id",               # Globally unique cell identifier: "{source}__{raw_cell_id}"
    "source_dataset",        # e.g., NASA_PCoE, CALCE, SNL, HNEI, UL_PUR, OX, PYBAMM_DFN
    "chemistry",             # Normalized chemistry: LCO, NMC, NCA, LFP, NMC_LCO, NA_ION, ZN_ION
    "form_factor",           # 18650, pouch, prismatic, coin, 21700
    "nominal_capacity_ah",   # Nominal rated capacity [Ah]
    "ambient_temp_c",        # Ambient test temperature [deg C]
    "cycle_index",           # 1-based monotonic cycle counter [int]
    "discharge_capacity_ah", # Measured discharge capacity at cycle n [Ah]
    "charge_capacity_ah",    # Measured charge capacity at cycle n [Ah] (NaN if absent)
    "soh",                   # State of Health = discharge_capacity_ah / initial_capacity_ah [0..1.15]
    "coulombic_efficiency",  # discharge_capacity / charge_capacity (clipped physical sanity check)
    "internal_resistance_ohm", # Measured or estimated ohmic/DCIR resistance [Ohm] (NaN if absent)
    "v_min_v",               # Minimum discharge voltage [V]
    "v_max_v",               # Maximum charge/discharge voltage [V]
    "v_mean_discharge_v",    # Mean discharge voltage [V]
    "temp_mean_c",           # Mean cell surface temperature during discharge [deg C]
    "temp_max_c",            # Peak cell temperature during discharge [deg C]
    "dqdv_peak_v",           # Voltage of primary incremental capacity (dQ/dV) peak [V]
    "dqdv_peak_height",      # Magnitude of primary dQ/dV peak [Ah/V]
    "dqdv_area_high_v",      # Capacity integrated in upper-voltage plateau [Ah]
    "dqdv_area_mid_v",       # Capacity integrated in mid-voltage plateau [Ah]
    "discharge_energy_wh",   # Integrated discharge energy [Wh]
    "cycle_life_eol80",      # Ground-truth cycle index when SOH first drops <= 0.80 (NaN if right-censored)
    "rul_cycles",            # Remaining useful life = max(0, cycle_life_eol80 - cycle_index)
    "is_censored",           # True if cell never reached 80% SOH in test
]

# Physical sanity bounds (Laya-v2 Data Integrity Layer)
PHYSICAL_BOUNDS: Dict[str, Tuple[float, float]] = {
    "nominal_capacity_ah": (0.01, 500.0),
    "ambient_temp_c": (-40.0, 85.0),
    "discharge_capacity_ah": (0.0, 600.0),
    "soh": (0.10, 1.25),
    "v_min_v": (0.5, 5.0),
    "v_max_v": (1.0, 5.5),
    "internal_resistance_ohm": (1e-4, 5.0),
}


@dataclass
class GateVerdict:
    model_name: str
    passed: bool
    checks: Dict[str, bool] = field(default_factory=dict)
    metrics: Dict[str, float] = field(default_factory=dict)
    refusal_reasons: List[str] = field(default_factory=list)
    coverage_guaranteed: Optional[float] = None
    abstention_rate: float = 0.0
