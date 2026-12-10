"""
Strict Pydantic v2 Request / Response Contracts & Physical Unit Validators for DCTG API.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class JevActionEnum(str, Enum):
    """Typed System-One governance decisions emitted by the Jev decision agent."""

    PROCEED_NOMINAL = "PROCEED_NOMINAL"
    DERATE_THERMAL = "DERATE_THERMAL"
    SWITCH_PLATING_SAFE_CHARGE = "SWITCH_PLATING_SAFE_CHARGE"
    TRIGGER_OED_MICROPROBE = "TRIGGER_OED_MICROPROBE"
    QUARANTINE_BYZANTINE = "QUARANTINE_BYZANTINE"
    ABSTAIN_OOD = "ABSTAIN_OOD"


class LayaDirectiveEnum(str, Enum):
    """Fail-closed Laya-v2 conformal & OOD gatekeeper directive."""

    ACCEPT = "ACCEPT"
    ABSTAIN_AND_PROBE = "ABSTAIN_AND_PROBE"


class JobStatusEnum(str, Enum):
    queued = "queued"
    running = "running"
    completed = "completed"
    failed = "failed"


# ---------------------------------------------------------------------------
# Cells & Telemetry Schemas
# ---------------------------------------------------------------------------

class CellSummary(BaseModel):
    cell_id: str
    raw_cell_id: str
    source_dataset: str
    chemistry: str
    form_factor: str
    nominal_capacity_ah: float
    initial_capacity_ah: Optional[float] = None
    ambient_temp_c: float
    dod: Optional[float] = None
    n_raw_cycles: int
    n_valid_cycles: int
    n_dropped_cycles: int = 0
    soh_initial: Optional[float] = None
    soh_min: Optional[float] = None
    soh_final: Optional[float] = None
    observed_eol80_cycle: Optional[float] = None
    official_life_label: Optional[float] = None
    cycle_life_eol80: Optional[float] = None
    is_censored: bool = False
    eol_source: Optional[str] = None
    temp_is_measured: bool = False
    temp_mean_overall_c: Optional[float] = None
    temp_max_overall_c: Optional[float] = None
    ir_coverage_pct: Optional[float] = None
    ir_early_ohm: Optional[float] = None
    ir_late_ohm: Optional[float] = None
    dqdv_peak_v_early: Optional[float] = None
    dqdv_peak_v_late: Optional[float] = None
    dqdv_peak_height_early: Optional[float] = None
    dqdv_peak_height_late: Optional[float] = None
    ce_median: Optional[float] = None
    updated_at: Optional[str] = None


class CellListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: List[CellSummary]


class TelemetryRecord(BaseModel):
    id: int
    request_id: str
    cell_id: str
    cycle_index: int
    voltage_v: float
    temp_c: float
    internal_resistance_ohm: Optional[float] = None
    c_rate: Optional[float] = None
    predicted_soh: float
    soh_lower: float
    soh_upper: float
    ood_distance: float
    abstained: bool
    directive: LayaDirectiveEnum
    jev_action: JevActionEnum
    jev_confidence: float
    created_at: str


class CellDetailResponse(BaseModel):
    cell: CellSummary
    recent_telemetry: List[TelemetryRecord] = Field(default_factory=list)
    eis_points_count: int = 0


class CyclePoint(BaseModel):
    cycle_index: int
    soh: float
    discharge_capacity_ah: Optional[float] = None
    v_min_v: Optional[float] = None
    v_max_v: Optional[float] = None
    v_mean_discharge_v: Optional[float] = None
    temp_mean_c: Optional[float] = None
    temp_max_c: Optional[float] = None
    internal_resistance_ohm: Optional[float] = None
    dqdv_peak_v: Optional[float] = None
    dqdv_peak_height: Optional[float] = None
    dqdv_area_high_v: Optional[float] = None
    dqdv_area_mid_v: Optional[float] = None
    coulombic_efficiency: Optional[float] = None
    rul_cycles: Optional[float] = None


class CellCyclesResponse(BaseModel):
    cell_id: str
    chemistry: str
    source_dataset: str
    total_cycles: int
    returned_points: int
    downsampled: bool
    cycles: List[CyclePoint]


class TelemetryIngestRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "cycle_index": 240,
                "voltage_v": 3.68,
                "v_min_v": 2.50,
                "v_max_v": 4.20,
                "temp_c": 26.4,
                "internal_resistance_ohm": 0.042,
                "c_rate": 1.2,
                "dqdv_peak_v": 3.64,
                "dqdv_peak_height": 3.85,
                "dqdv_area_high_v": 0.42,
                "dqdv_area_mid_v": 1.65,
                "coulombic_efficiency": 0.9985,
                "phi_sep_mv": -42.0,
            }
        }
    )

    cycle_index: int = Field(ge=1, le=50000, description="1-based monotonic cycle index")
    voltage_v: float = Field(ge=0.5, le=5.5, description="Mean discharge or terminal voltage [V]")
    v_min_v: Optional[float] = Field(default=None, ge=0.5, le=5.0, description="Cycle min voltage [V]")
    v_max_v: Optional[float] = Field(default=None, ge=1.0, le=5.5, description="Cycle max voltage [V]")
    temp_c: float = Field(ge=-40.0, le=85.0, description="Cell surface temperature [deg C]")
    internal_resistance_ohm: float = Field(ge=1e-4, le=5.0, description="DCIR / Ohmic resistance [Ohm]")
    c_rate: float = Field(default=1.0, ge=0.0, le=10.0, description="Operating C-rate [1/h]")
    dqdv_peak_v: Optional[float] = Field(default=None, ge=0.5, le=5.5, description="Primary dQ/dV peak voltage [V]")
    dqdv_peak_height: Optional[float] = Field(default=None, ge=0.0, le=500.0, description="Primary dQ/dV peak height [Ah/V]")
    dqdv_area_high_v: Optional[float] = Field(default=None, ge=0.0, le=500.0, description="Upper-plateau dQ/dV area [Ah]")
    dqdv_area_mid_v: Optional[float] = Field(default=None, ge=0.0, le=500.0, description="Mid-plateau dQ/dV area [Ah]")
    coulombic_efficiency: float = Field(default=0.998, ge=0.5, le=1.10)
    phi_sep_mv: Optional[float] = Field(default=None, ge=-600.0, le=500.0, description="Anode-separator potential [mV]")
    byzantine_z_score: float = Field(default=0.0, ge=0.0, le=50.0)
    fisher_crlb_pct: Optional[float] = Field(default=None, ge=0.0, le=200.0)

    @model_validator(mode="after")
    def _validate_voltage_ordering(self) -> "TelemetryIngestRequest":
        if self.v_min_v is not None and self.v_max_v is not None and self.v_max_v <= self.v_min_v:
            raise ValueError("v_max_v must be strictly greater than v_min_v")
        return self


class TelemetryIngestResponse(BaseModel):
    ingest_id: int
    audit_id: int
    request_id: str
    cell_id: str
    cycle_index: int
    predicted_soh: float
    soh_lower: float
    soh_upper: float
    ood_distance: float
    ood_threshold: float
    abstained: bool
    directive: LayaDirectiveEnum
    jev_action: JevActionEnum
    jev_confidence: float
    jev_rationale: str
    latency_ms: float
    created_at: str


# ---------------------------------------------------------------------------
# Inference & Jev System-One Schemas
# ---------------------------------------------------------------------------

class SOHPredictRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "cell_id": "SNL__SNL_18650_NMC_25C_0-100_0.5-1C_d",
                "chemistry": "NMC",
                "cycle_index": 350,
                "ambient_temp_c": 25.0,
                "temp_mean_c": 26.2,
                "temp_max_c": 28.1,
                "v_min_v": 2.00,
                "v_max_v": 4.20,
                "v_mean_discharge_v": 3.63,
                "dqdv_peak_v": 3.66,
                "dqdv_peak_height": 4.40,
                "dqdv_area_high_v": 0.45,
                "dqdv_area_mid_v": 1.85,
                "nominal_capacity_ah": 3.0,
                "internal_resistance_ohm": 0.045,
                "coulombic_efficiency": 0.9985,
                "dod": 1.0,
            }
        }
    )

    cell_id: Optional[str] = None
    chemistry: str = Field(default="NMC", min_length=2, max_length=20)
    cycle_index: int = Field(ge=1, le=50000)
    ambient_temp_c: float = Field(ge=-40.0, le=85.0)
    temp_mean_c: Optional[float] = Field(default=None, ge=-40.0, le=95.0)
    temp_max_c: Optional[float] = Field(default=None, ge=-40.0, le=105.0)
    v_min_v: float = Field(ge=0.5, le=5.0)
    v_max_v: float = Field(ge=1.0, le=5.5)
    v_mean_discharge_v: float = Field(ge=0.5, le=5.5)
    dqdv_peak_v: float = Field(ge=0.5, le=5.5)
    dqdv_peak_height: float = Field(ge=0.0, le=500.0)
    dqdv_area_high_v: float = Field(default=0.35, ge=0.0, le=500.0)
    dqdv_area_mid_v: float = Field(default=1.40, ge=0.0, le=500.0)
    nominal_capacity_ah: float = Field(default=2.5, ge=0.05, le=500.0)
    internal_resistance_ohm: float = Field(ge=1e-4, le=5.0)
    coulombic_efficiency: float = Field(default=0.998, ge=0.5, le=1.10)
    dod: float = Field(default=1.0, ge=0.05, le=1.0)

    @model_validator(mode="after")
    def _validate_physical_bounds(self) -> "SOHPredictRequest":
        if self.v_max_v <= self.v_min_v:
            raise ValueError("v_max_v must be strictly greater than v_min_v")
        if not (self.v_min_v <= self.v_mean_discharge_v <= self.v_max_v):
            raise ValueError("v_mean_discharge_v must lie within [v_min_v, v_max_v]")
        if self.temp_mean_c is not None and self.temp_max_c is not None and self.temp_max_c < self.temp_mean_c - 1.0:
            raise ValueError("temp_max_c cannot be significantly below temp_mean_c")
        return self


class SOHPredictResponse(BaseModel):
    request_id: str
    audit_id: int
    cell_id: Optional[str] = None
    chemistry: str
    predicted_soh: float
    soh_lower: float
    soh_upper: float
    interval_width: float
    confidence_level: float
    physics_prior_soh: float
    ood_distance: float
    ood_threshold: float
    abstained: bool
    directive: LayaDirectiveEnum
    recommended_action: JevActionEnum
    model_version: str
    latency_ms: float


class EOLPredictRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "chemistry": "NMC",
                "ambient_temp_c": 25.0,
                "nominal_capacity_ah": 3.0,
                "dod": 1.0,
                "soh_c5": 0.996,
                "soh_c25": 0.988,
                "soh_c50": 0.979,
                "soh_c100": 0.961,
                "cap_fade_slope_5_50": -0.00038,
                "dq_50_5_norm_log10_var": -3.85,
                "dq_100_10_norm_log10_var": -3.40,
                "dqdv_peak_v_early": 3.66,
                "dqdv_peak_height_ratio_50_5": 0.95,
                "r0_early_ohm": 0.038,
                "r0_growth_50_5_pct": 2.4,
            }
        }
    )

    cell_id: Optional[str] = Field(
        default=None,
        description="Optional existing lakehouse cell_id; if provided, missing early-life features auto-fill from lakehouse.",
    )
    chemistry: str = Field(default="NMC", min_length=2, max_length=20)
    ambient_temp_c: float = Field(default=25.0, ge=-40.0, le=85.0)
    nominal_capacity_ah: float = Field(default=2.5, ge=0.05, le=500.0)
    dod: float = Field(default=1.0, ge=0.05, le=1.0)
    soh_c5: float = Field(default=0.995, ge=0.5, le=1.15)
    soh_c25: float = Field(default=0.988, ge=0.5, le=1.15)
    soh_c50: float = Field(default=0.978, ge=0.5, le=1.15)
    soh_c100: Optional[float] = Field(default=None, ge=0.4, le=1.15)
    cap_fade_slope_5_50: float = Field(default=-0.00035, ge=-0.05, le=0.01)
    dq_50_5_norm_log10_var: float = Field(default=-3.9, ge=-10.0, le=2.0)
    dq_100_10_norm_log10_var: Optional[float] = Field(default=None, ge=-10.0, le=2.0)
    dqdv_peak_v_early: float = Field(default=3.65, ge=0.5, le=5.5)
    dqdv_peak_height_ratio_50_5: float = Field(default=0.95, ge=0.1, le=2.0)
    r0_early_ohm: float = Field(default=0.040, ge=1e-4, le=5.0)
    r0_growth_50_5_pct: float = Field(default=2.5, ge=-50.0, le=500.0)


class EOLPredictResponse(BaseModel):
    request_id: str
    audit_id: int
    cell_id: Optional[str] = None
    chemistry: str
    predicted_eol80_cycles: float
    eol_lower_cycles: float
    eol_upper_cycles: float
    confidence_level: float
    observed_eol80_cycles: Optional[float] = None
    model_version: str
    latency_ms: float


class JevDecideRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "cell_id": "SNL__SNL_18650_NMC_25C_0-100_0.5-1C_d",
                "chemistry": "NMC",
                "cycle_index": 310,
                "soh": 0.89,
                "temp_c": 26.5,
                "c_rate": 1.2,
                "voltage_v": 3.65,
                "v_max_v": 4.20,
                "dqdv_peak_v": 3.66,
                "dqdv_ah_norm": 0.15,
                "dqdv_am_norm": 0.62,
                "internal_resistance_ohm": 0.044,
                "phi_sep_mv": -35.0,
                "fisher_crlb_pct": 3.8,
                "byzantine_z_score": 0.4,
            }
        }
    )

    cell_id: Optional[str] = None
    chemistry: str = Field(default="NMC", min_length=2, max_length=20)
    cycle_index: int = Field(default=100, ge=1, le=50000)
    soh: float = Field(ge=0.10, le=1.25, description="Current estimated SOH [0.10..1.25]")
    temp_c: float = Field(ge=-40.0, le=85.0, description="Cell temperature [deg C]")
    c_rate: float = Field(default=1.0, ge=0.0, le=10.0, description="Current C-rate")
    voltage_v: float = Field(default=3.65, ge=0.5, le=5.5, description="Mean / terminal voltage [V]")
    v_max_v: float = Field(default=4.20, ge=1.0, le=5.5, description="Cycle peak voltage [V]")
    dqdv_peak_v: float = Field(default=3.66, ge=0.5, le=5.5, description="Primary dQ/dV peak voltage [V]")
    dqdv_ah_norm: float = Field(default=0.16, ge=0.0, le=5.0, description="Normalized high-V dQ/dV area")
    dqdv_am_norm: float = Field(default=0.60, ge=0.0, le=5.0, description="Normalized mid-V dQ/dV area")
    internal_resistance_ohm: float = Field(default=0.045, ge=1e-4, le=5.0, description="DCIR [Ohm]")
    phi_sep_mv: float = Field(default=-25.0, ge=-600.0, le=500.0, description="Anode-separator potential [mV]")
    ood_distance: Optional[float] = Field(default=None, ge=0.0, le=200.0)
    fisher_crlb_pct: float = Field(default=4.0, ge=0.0, le=200.0, description="Worst-case parameter CRLB [%]")
    byzantine_z_score: float = Field(default=0.0, ge=0.0, le=50.0, description="Federated update divergence z-score")


class JevDecideResponse(BaseModel):
    request_id: str
    audit_id: int
    cell_id: Optional[str] = None
    action: JevActionEnum
    confidence: float
    action_probabilities: Dict[JevActionEnum, float]
    expected_utility: float
    risk_score: float
    ood_distance: float
    ood_threshold: float
    abstained_ood: bool
    directive: LayaDirectiveEnum
    safety_interlocks: List[str]
    rationale: str
    latency_ms: float


class AuditLogEntry(BaseModel):
    id: int
    request_id: str
    endpoint: str
    cell_id: Optional[str] = None
    chemistry: Optional[str] = None
    latency_ms: float
    predicted_soh: Optional[float] = None
    lower_bound: Optional[float] = None
    upper_bound: Optional[float] = None
    ood_distance: Optional[float] = None
    ood_threshold: Optional[float] = None
    abstained: bool
    directive: Optional[str] = None
    jev_action: Optional[str] = None
    jev_confidence: Optional[float] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: str


# ---------------------------------------------------------------------------
# Governor (Moat 3 & Fleet) Schemas
# ---------------------------------------------------------------------------

class OEDProbeRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "cell_id": "LG_M50_21700_DEMO",
                "soc_init": 0.50,
                "ambient_temp_c": 25.0,
                "i_max_a": 1.5,
                "sigma_v_mv": 2.0,
                "r0_ohm": 0.018,
                "r_ct_ohm": 0.022,
                "c_ct_f": 275.0,
                "r_d_ohm": 0.028,
                "c_d_f": 2320.0,
                "optimize_live": False,
            }
        }
    )

    cell_id: Optional[str] = None
    soc_init: float = Field(default=0.50, ge=0.10, le=0.90)
    ambient_temp_c: float = Field(default=25.0, ge=-20.0, le=60.0)
    i_max_a: float = Field(default=1.5, ge=0.2, le=5.0)
    sigma_v_mv: float = Field(default=2.0, ge=0.1, le=20.0)
    r0_ohm: float = Field(default=0.018, ge=1e-3, le=1.0)
    r_ct_ohm: float = Field(default=0.022, ge=1e-3, le=1.0)
    c_ct_f: float = Field(default=275.0, ge=10.0, le=5000.0)
    r_d_ohm: float = Field(default=0.028, ge=1e-3, le=1.0)
    c_d_f: float = Field(default=2320.0, ge=50.0, le=20000.0)
    optimize_live: bool = Field(
        default=False,
        description="If true, runs live L-BFGS-B D-optimal waveform synthesis; otherwise evaluates exact FIM on the cached optimal multi-scale waveform.",
    )


class OEDProbeResponse(BaseModel):
    plan_id: str
    request_id: str
    directive: str
    triggered: bool
    passive_worst_rel_crlb_pct: float
    oed_worst_rel_crlb_pct: float
    crlb_det_volume_collapse_factor: float
    crlb_trace_reduction_pct: float
    info_gain_nats_passive: float
    info_gain_nats_oed: float
    dissipated_energy_mwh: float
    net_soc_change_pct: float
    zero_net_soc_verified: bool
    max_temp_rise_k: float
    rel_crlb_std_pct_passive: Dict[str, float]
    rel_crlb_std_pct_oed: Dict[str, float]
    waveform_preview: Dict[str, List[float]]
    latency_ms: float
    created_at: str


class ChargePlanRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "cell_id": "LG_M50_PACK_01",
                "chemistry": "NMC",
                "target_charge_time_min": 28.0,
                "ambient_temp_c": 15.0,
                "current_soh": 0.94,
                "soc_start": 0.10,
                "soc_target": 0.80,
                "prioritize_life": True,
            }
        }
    )

    cell_id: Optional[str] = None
    chemistry: str = Field(default="NMC", min_length=2, max_length=20)
    target_charge_time_min: float = Field(default=28.0, ge=15.0, le=60.0)
    ambient_temp_c: float = Field(default=15.0, ge=-20.0, le=60.0)
    current_soh: float = Field(default=0.95, ge=0.50, le=1.10)
    soc_start: float = Field(default=0.10, ge=0.0, le=0.70)
    soc_target: float = Field(default=0.80, ge=0.30, le=1.00)
    prioritize_life: bool = Field(default=True)

    @model_validator(mode="after")
    def _validate_soc_window(self) -> "ChargePlanRequest":
        if self.soc_target <= self.soc_start + 0.05:
            raise ValueError("soc_target must exceed soc_start by at least 0.05")
        return self


class ChargeStage(BaseModel):
    stage_index: int
    c_rate: float
    duration_min: float
    cutoff_voltage_v: float
    description: str


class ChargePlanResponse(BaseModel):
    plan_id: str
    request_id: str
    selected_protocol_id: str
    protocol_label: str
    thermal_derating_factor: float
    estimated_charge_time_min: float
    delivered_soc_delta_pct: float
    stages: List[ChargeStage]
    cv_cutoff_c_rate: float
    phi_sep_min_mv: float
    phi_sep_safety_margin_gain_mv: float
    plating_lli_reduction_pct: float
    total_lli_reduction_pct: float
    projected_eol80_cycles_dctg: float
    projected_eol80_cycles_cccv_baseline: float
    projected_eol_extension_pct: float
    safety_notes: List[str]
    latency_ms: float
    created_at: str


class FleetVehicleSpec(BaseModel):
    ev_id: str = Field(min_length=1, max_length=64)
    chemistry: str = Field(default="NMC", min_length=2, max_length=20)
    battery_kwh: float = Field(default=75.0, ge=5.0, le=1000.0)
    soc_current: float = Field(ge=0.05, le=0.95)
    soc_target: float = Field(default=0.80, ge=0.20, le=1.0)
    soh: float = Field(default=0.92, ge=0.50, le=1.10)
    temp_c: float = Field(default=20.0, ge=-20.0, le=65.0)
    departure_min: float = Field(default=45.0, ge=10.0, le=720.0)
    max_charge_kw: float = Field(default=150.0, ge=3.0, le=500.0)

    @model_validator(mode="after")
    def _check_soc(self) -> "FleetVehicleSpec":
        if self.soc_target <= self.soc_current:
            raise ValueError("soc_target must be strictly greater than soc_current")
        return self


class FleetNegotiateRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "hub_id": "DEPOT_NORTH_01",
                "transformer_cap_kw": 250.0,
                "vehicles": [
                    {"ev_id": "EV-101", "soc_current": 0.15, "soc_target": 0.80, "soh": 0.96, "temp_c": 24.0, "departure_min": 35.0, "max_charge_kw": 150.0},
                    {"ev_id": "EV-102", "soc_current": 0.22, "soc_target": 0.80, "soh": 0.84, "temp_c": 10.0, "departure_min": 50.0, "max_charge_kw": 120.0},
                    {"ev_id": "EV-103", "soc_current": 0.30, "soc_target": 0.85, "soh": 0.91, "temp_c": 18.0, "departure_min": 40.0, "max_charge_kw": 150.0},
                    {"ev_id": "EV-104", "soc_current": 0.12, "soc_target": 0.80, "soh": 0.78, "temp_c": 46.0, "departure_min": 60.0, "max_charge_kw": 130.0},
                ],
            }
        }
    )

    hub_id: str = Field(default="DCTG_DEPOT_01", min_length=1, max_length=64)
    transformer_cap_kw: float = Field(ge=10.0, le=10000.0)
    vehicles: List[FleetVehicleSpec] = Field(min_length=1, max_length=100)


class FleetAllocationItem(BaseModel):
    ev_id: str
    allocated_kw_dctg: float
    allocated_kw_greedy_fifo: float
    c_rate_dctg: float
    jev_action: JevActionEnum
    plating_risk_index: float
    thermal_derate_applied: bool
    estimated_time_to_target_min: float
    meets_deadline: bool


class FleetNegotiateResponse(BaseModel):
    plan_id: str
    request_id: str
    hub_id: str
    transformer_cap_kw: float
    total_allocated_kw_dctg: float
    total_requested_kw_greedy: float
    grid_overload_kw_dctg: float
    grid_overload_kw_greedy: float
    zero_overload_verified: bool
    fleet_plating_risk_reduction_pct: float
    deadlines_met_dctg: int
    deadlines_met_greedy: int
    allocations: List[FleetAllocationItem]
    latency_ms: float
    created_at: str


# ---------------------------------------------------------------------------
# Jobs & System Schemas
# ---------------------------------------------------------------------------

class VerifyJobRequest(BaseModel):
    mode: str = Field(
        default="quick",
        pattern="^(quick|full_adversarial)$",
        description="'quick' validates artifact SHA256 hashes, lakehouse invariants & live OOD gate (<1s); 'full_adversarial' runs unittest suite.",
    )


class JobResponse(BaseModel):
    job_id: str
    job_type: str
    status: JobStatusEnum
    progress_pct: float
    params: Dict[str, Any] = Field(default_factory=dict)
    summary: Optional[Dict[str, Any]] = None
    error_message: Optional[str] = None
    created_at: str
    started_at: Optional[str] = None
    completed_at: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    uptime_seconds: float
    timestamp_utc: str


class ReadyResponse(BaseModel):
    ready: bool
    model_loaded: bool
    cells_seeded: int
    lakehouse_cycles_loaded: int
    db_journal_mode: str
    ood_threshold: float
    moat4_available: bool


class SystemMetricsResponse(BaseModel):
    uptime_seconds: float
    total_http_requests: int
    avg_http_latency_ms: float
    p95_http_latency_ms: float
    active_ws_connections: int
    model_cache_loaded_in_ms: float
    database: Dict[str, Any]
    lakehouse: Dict[str, Any]
