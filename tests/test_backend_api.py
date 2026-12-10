"""
Comprehensive End-to-End Integration Test Suite for the DCTG Production Backend.

Tests every REST endpoint, Pydantic physical-bound 422 rejection, Laya-v2 OOD LFP
abstention, Jev System-One typed governance & <25ms latency, Moat 3 Fisher-OED &
counterfactual fast-charging, multi-EV fleet negotiation, SQLite WAL persistence,
async verification jobs, static workbench serving, and WebSocket live twin streaming.
"""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.main import create_app
from backend.app.schemas import JevActionEnum


class TestDCTGBackendAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="dctg_api_test_")
        cls.test_db_path = Path(cls._tmpdir.name) / "test_dctg.db"
        # Share the real model cache in backend/model_cache.joblib so it gets created & verified
        cls.settings = Settings(db_path=cls.test_db_path)
        cls.app = create_app(cls.settings)
        cls._client_cm = TestClient(cls.app)
        cls.client = cls._client_cm.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._client_cm.__exit__(None, None, None)
        cls._tmpdir.cleanup()

    # ------------------------------------------------------------------
    # 1. Health, Readiness, OpenAPI, Metrics, Static Mounts
    # ------------------------------------------------------------------

    def test_01_health_ready_metrics_and_openapi(self) -> None:
        r_h = self.client.get("/health")
        self.assertEqual(r_h.status_code, 200)
        self.assertIn("X-Request-ID", r_h.headers)
        self.assertIn("X-Process-Time-Ms", r_h.headers)
        dh = r_h.json()
        self.assertEqual(dh["status"], "ok")
        self.assertEqual(dh["version"], "1.0.0")

        r_r = self.client.get("/ready")
        self.assertEqual(r_r.status_code, 200)
        dr = r_r.json()
        self.assertTrue(dr["ready"])
        self.assertTrue(dr["model_loaded"])
        self.assertEqual(dr["cells_seeded"], 133)
        self.assertEqual(dr["lakehouse_cycles_loaded"], 131356)
        self.assertEqual(dr["db_journal_mode"].lower(), "wal")
        self.assertGreater(dr["ood_threshold"], 3.0)

        r_m = self.client.get("/api/v1/system/metrics")
        self.assertEqual(r_m.status_code, 200)
        dm = r_m.json()
        self.assertEqual(dm["database"]["table_counts"]["cells"], 133)
        self.assertGreaterEqual(dm["total_http_requests"], 2)

        r_oa = self.client.get("/openapi.json")
        self.assertEqual(r_oa.status_code, 200)
        oa = r_oa.json()
        self.assertIn("/api/v1/predict/soh", oa["paths"])
        self.assertIn("/api/v1/jev/decide", oa["paths"])
        self.assertIn("/api/v1/governor/oed-probe", oa["paths"])

        # Static workbench serving
        r_wb = self.client.get("/workbench/")
        self.assertEqual(r_wb.status_code, 200)
        self.assertIn("text/html", r_wb.headers.get("content-type", ""))

    # ------------------------------------------------------------------
    # 2. Cells Catalog, Filtering, Trajectories & 404 Handling
    # ------------------------------------------------------------------

    def test_02_cells_listing_filtering_and_cycles(self) -> None:
        r_all = self.client.get("/api/v1/cells?limit=10&offset=0")
        self.assertEqual(r_all.status_code, 200)
        d_all = r_all.json()
        self.assertEqual(d_all["total"], 133)
        self.assertEqual(len(d_all["items"]), 10)

        r_nmc = self.client.get("/api/v1/cells?chemistry=NMC&source_dataset=SNL&min_temp_c=20&max_temp_c=30")
        self.assertEqual(r_nmc.status_code, 200)
        d_nmc = r_nmc.json()
        self.assertGreater(d_nmc["total"], 0)
        for item in d_nmc["items"]:
            self.assertEqual(item["chemistry"], "NMC")
            self.assertEqual(item["source_dataset"], "SNL")
            self.assertGreaterEqual(item["ambient_temp_c"], 20.0)
            self.assertLessEqual(item["ambient_temp_c"], 30.0)

        sample_cell = d_nmc["items"][0]["cell_id"]
        r_det = self.client.get(f"/api/v1/cells/{sample_cell}")
        self.assertEqual(r_det.status_code, 200)
        self.assertEqual(r_det.json()["cell"]["cell_id"], sample_cell)

        r_cyc = self.client.get(f"/api/v1/cells/{sample_cell}/cycles?max_points=60")
        self.assertEqual(r_cyc.status_code, 200)
        d_cyc = r_cyc.json()
        self.assertEqual(d_cyc["cell_id"], sample_cell)
        self.assertLessEqual(d_cyc["returned_points"], 60)
        self.assertGreater(d_cyc["total_cycles"], 0)
        first_pt = d_cyc["cycles"][0]
        self.assertIn("soh", first_pt)
        self.assertIn("dqdv_peak_v", first_pt)
        self.assertIn("internal_resistance_ohm", first_pt)

        # Clean 404 on missing cell
        self.assertEqual(self.client.get("/api/v1/cells/DOES_NOT_EXIST_999").status_code, 404)
        self.assertEqual(self.client.get("/api/v1/cells/DOES_NOT_EXIST_999/cycles").status_code, 404)

    # ------------------------------------------------------------------
    # 3. Live SOH Inference: In-Domain NMC vs OOD LFP ABSTAIN_AND_PROBE
    # ------------------------------------------------------------------

    def test_03_predict_soh_indomain_vs_ood_lfp(self) -> None:
        nmc_payload = {
            "cell_id": "SNL__SNL_18650_NMC_25C_0-100_0.5-1C_d",
            "chemistry": "NMC",
            "cycle_index": 320,
            "ambient_temp_c": 25.0,
            "temp_mean_c": 26.2,
            "temp_max_c": 27.9,
            "v_min_v": 2.00,
            "v_max_v": 4.20,
            "v_mean_discharge_v": 3.63,
            "dqdv_peak_v": 3.66,
            "dqdv_peak_height": 4.20,
            "dqdv_area_high_v": 0.45,
            "dqdv_area_mid_v": 1.85,
            "nominal_capacity_ah": 3.0,
            "internal_resistance_ohm": 0.044,
            "coulombic_efficiency": 0.9985,
            "dod": 1.0,
        }
        r_nmc = self.client.post("/api/v1/predict/soh", json=nmc_payload)
        self.assertEqual(r_nmc.status_code, 200)
        d_nmc = r_nmc.json()
        self.assertFalse(d_nmc["abstained"])
        self.assertEqual(d_nmc["directive"], "ACCEPT")
        self.assertLess(d_nmc["ood_distance"], d_nmc["ood_threshold"])
        self.assertLessEqual(d_nmc["soh_lower"], d_nmc["predicted_soh"])
        self.assertLessEqual(d_nmc["predicted_soh"], d_nmc["soh_upper"])
        self.assertGreater(d_nmc["predicted_soh"], 0.4)
        self.assertLess(d_nmc["predicted_soh"], 1.15)
        self.assertGreater(d_nmc["audit_id"], 0)

        # Live OOD 3.2V LFP telemetry must trigger Laya-v2 ABSTAIN_AND_PROBE!
        lfp_payload = {
            "cell_id": "OOD_FIELD_LFP_PACK_01",
            "chemistry": "LFP",
            "cycle_index": 850,
            "ambient_temp_c": 25.0,
            "v_min_v": 2.00,
            "v_max_v": 3.60,
            "v_mean_discharge_v": 3.21,
            "dqdv_peak_v": 3.24,
            "dqdv_peak_height": 6.50,
            "dqdv_area_high_v": 0.0,
            "dqdv_area_mid_v": 0.04,
            "nominal_capacity_ah": 1.1,
            "internal_resistance_ohm": 0.032,
        }
        r_lfp = self.client.post("/api/v1/predict/soh", json=lfp_payload)
        self.assertEqual(r_lfp.status_code, 200)
        d_lfp = r_lfp.json()
        self.assertTrue(d_lfp["abstained"])
        self.assertEqual(d_lfp["directive"], "ABSTAIN_AND_PROBE")
        self.assertEqual(d_lfp["recommended_action"], JevActionEnum.ABSTAIN_OOD.value)
        self.assertGreater(d_lfp["ood_distance"], d_lfp["ood_threshold"])

    # ------------------------------------------------------------------
    # 4. Early-Life EOL Prediction & Pydantic 422 Physical Validation
    # ------------------------------------------------------------------

    def test_04_predict_eol_and_pydantic_physical_validation(self) -> None:
        r_eol = self.client.post(
            "/api/v1/predict/eol",
            json={"cell_id": "NASA_PCoE__B0005", "chemistry": "LCO"},
        )
        self.assertEqual(r_eol.status_code, 200)
        d_eol = r_eol.json()
        self.assertGreater(d_eol["predicted_eol80_cycles"], 30.0)
        self.assertLessEqual(d_eol["eol_lower_cycles"], d_eol["predicted_eol80_cycles"])
        self.assertLessEqual(d_eol["predicted_eol80_cycles"], d_eol["eol_upper_cycles"])
        self.assertIsNotNone(d_eol["observed_eol80_cycles"])

        # Reject unphysical inputs with 422
        bad_payloads = [
            # Impossible voltage 9.5V
            {
                "chemistry": "NMC",
                "cycle_index": 50,
                "ambient_temp_c": 25.0,
                "v_min_v": 2.5,
                "v_max_v": 9.5,
                "v_mean_discharge_v": 3.7,
                "dqdv_peak_v": 3.65,
                "dqdv_peak_height": 3.0,
                "internal_resistance_ohm": 0.04,
            },
            # v_max_v <= v_min_v
            {
                "chemistry": "NMC",
                "cycle_index": 50,
                "ambient_temp_c": 25.0,
                "v_min_v": 4.2,
                "v_max_v": 3.2,
                "v_mean_discharge_v": 3.7,
                "dqdv_peak_v": 3.65,
                "dqdv_peak_height": 3.0,
                "internal_resistance_ohm": 0.04,
            },
            # Negative resistance
            {
                "chemistry": "NMC",
                "cycle_index": 50,
                "ambient_temp_c": 25.0,
                "v_min_v": 2.5,
                "v_max_v": 4.2,
                "v_mean_discharge_v": 3.7,
                "dqdv_peak_v": 3.65,
                "dqdv_peak_height": 3.0,
                "internal_resistance_ohm": -0.02,
            },
            # Impossible ambient temperature 160C
            {
                "chemistry": "NMC",
                "cycle_index": 50,
                "ambient_temp_c": 160.0,
                "v_min_v": 2.5,
                "v_max_v": 4.2,
                "v_mean_discharge_v": 3.7,
                "dqdv_peak_v": 3.65,
                "dqdv_peak_height": 3.0,
                "internal_resistance_ohm": 0.04,
            },
        ]
        for bp in bad_payloads:
            resp = self.client.post("/api/v1/predict/soh", json=bp)
            self.assertEqual(resp.status_code, 422)
            self.assertEqual(resp.json()["error"], "physical_or_schema_validation_failed")

        # Reject impossible charge time (<15 min)
        r_bad_chg = self.client.post(
            "/api/v1/governor/charge-plan",
            json={"target_charge_time_min": 5.0, "ambient_temp_c": 20.0},
        )
        self.assertEqual(r_bad_chg.status_code, 422)

    # ------------------------------------------------------------------
    # 5. Jev System-One Typed Decisions (<25ms latency + all 6 actions)
    # ------------------------------------------------------------------

    def test_05_jev_system_one_all_actions_and_latency(self) -> None:
        scenarios = [
            (
                "PROCEED_NOMINAL",
                {
                    "cell_id": "NMC_NOMINAL",
                    "soh": 0.93,
                    "temp_c": 25.0,
                    "c_rate": 1.0,
                    "voltage_v": 3.65,
                    "v_max_v": 4.20,
                    "dqdv_peak_v": 3.66,
                    "dqdv_ah_norm": 0.16,
                    "dqdv_am_norm": 0.60,
                    "phi_sep_mv": -25.0,
                    "fisher_crlb_pct": 3.5,
                    "byzantine_z_score": 0.2,
                },
            ),
            (
                "DERATE_THERMAL",
                {"soh": 0.88, "temp_c": 56.0, "c_rate": 1.5, "phi_sep_mv": -20.0},
            ),
            (
                "SWITCH_PLATING_SAFE_CHARGE",
                {"soh": 0.90, "temp_c": 10.0, "c_rate": 2.4, "phi_sep_mv": -175.0},
            ),
            (
                "TRIGGER_OED_MICROPROBE",
                {"soh": 0.89, "temp_c": 24.0, "c_rate": 0.5, "fisher_crlb_pct": 22.5},
            ),
            (
                "QUARANTINE_BYZANTINE",
                {"soh": 0.91, "temp_c": 25.0, "c_rate": 1.0, "byzantine_z_score": 7.2},
            ),
            (
                "ABSTAIN_OOD",
                {
                    "chemistry": "LFP",
                    "soh": 0.92,
                    "temp_c": 25.0,
                    "voltage_v": 3.21,
                    "v_max_v": 3.60,
                    "dqdv_peak_v": 3.24,
                    "dqdv_ah_norm": 0.0,
                    "dqdv_am_norm": 0.04,
                },
            ),
        ]

        valid_enums = {a.value for a in JevActionEnum}
        for expected_action, payload in scenarios:
            t0 = time.perf_counter()
            r = self.client.post("/api/v1/jev/decide", json=payload)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            self.assertEqual(r.status_code, 200)
            d = r.json()
            self.assertEqual(d["action"], expected_action)
            self.assertIn(d["action"], valid_enums)
            self.assertAlmostEqual(sum(d["action_probabilities"].values()), 1.0, places=3)
            self.assertLess(d["latency_ms"], 25.0)
            self.assertLess(wall_ms, 150.0)
            self.assertGreater(d["audit_id"], 0)

    # ------------------------------------------------------------------
    # 6. Moat 3 Active Governor: Fisher-OED, Charge Plan & Fleet Negotiate
    # ------------------------------------------------------------------

    def test_06_governor_oed_charge_plan_and_fleet_negotiate(self) -> None:
        # Engine A: Live Fisher-OED Micro-Probe
        r_oed = self.client.post(
            "/api/v1/governor/oed-probe",
            json={"cell_id": "LG_M50_TEST", "soc_init": 0.50, "ambient_temp_c": 25.0, "i_max_a": 1.5},
        )
        self.assertEqual(r_oed.status_code, 200)
        d_oed = r_oed.json()
        self.assertTrue(d_oed["triggered"])
        self.assertEqual(d_oed["directive"], "ABSTAIN_AND_PROBE")
        self.assertTrue(d_oed["zero_net_soc_verified"])
        self.assertGreater(d_oed["crlb_det_volume_collapse_factor"], 10.0)
        self.assertLess(d_oed["oed_worst_rel_crlb_pct"], d_oed["passive_worst_rel_crlb_pct"])
        self.assertGreater(len(d_oed["waveform_preview"]["current_a"]), 10)

        # Engine B: Counterfactual Fast-Charge Plan
        r_chg = self.client.post(
            "/api/v1/governor/charge-plan",
            json={
                "cell_id": "EV_PACK_07",
                "target_charge_time_min": 28.0,
                "ambient_temp_c": 15.0,
                "current_soh": 0.94,
            },
        )
        self.assertEqual(r_chg.status_code, 200)
        d_chg = r_chg.json()
        self.assertEqual(d_chg["selected_protocol_id"], "dctg_matched_optimal")
        self.assertGreater(d_chg["plating_lli_reduction_pct"], 50.0)
        self.assertGreater(d_chg["projected_eol_extension_pct"], 50.0)
        self.assertGreaterEqual(len(d_chg["stages"]), 4)

        # Cooperative Multi-EV Depot Negotiator (strict zero grid overload!)
        r_flt = self.client.post(
            "/api/v1/governor/fleet-negotiate",
            json={
                "hub_id": "HUB_TEST_01",
                "transformer_cap_kw": 220.0,
                "vehicles": [
                    {"ev_id": "EV-1", "soc_current": 0.15, "soc_target": 0.80, "soh": 0.95, "temp_c": 24.0, "departure_min": 35.0, "max_charge_kw": 150.0},
                    {"ev_id": "EV-2", "soc_current": 0.20, "soc_target": 0.80, "soh": 0.83, "temp_c": 9.0, "departure_min": 50.0, "max_charge_kw": 130.0},
                    {"ev_id": "EV-3", "soc_current": 0.25, "soc_target": 0.85, "soh": 0.90, "temp_c": 47.0, "departure_min": 55.0, "max_charge_kw": 140.0},
                    {"ev_id": "EV-4", "soc_current": 0.18, "soc_target": 0.80, "soh": 0.92, "temp_c": 20.0, "departure_min": 40.0, "max_charge_kw": 150.0},
                ],
            },
        )
        self.assertEqual(r_flt.status_code, 200)
        d_flt = r_flt.json()
        self.assertTrue(d_flt["zero_overload_verified"])
        self.assertLessEqual(d_flt["total_allocated_kw_dctg"], 220.001)
        self.assertGreater(d_flt["grid_overload_kw_greedy"], 0.0)
        self.assertGreater(d_flt["fleet_plating_risk_reduction_pct"], 0.0)
        self.assertEqual(len(d_flt["allocations"]), 4)

    # ------------------------------------------------------------------
    # 7. Telemetry Persistence, Audits, Moats & Collab Endpoints
    # ------------------------------------------------------------------

    def test_07_telemetry_sqlite_persistence_audits_and_collab(self) -> None:
        cell_id = "SNL__SNL_18650_NMC_25C_0-100_0.5-1C_d"
        r_tel = self.client.post(
            f"/api/v1/cells/{cell_id}/telemetry",
            json={
                "cycle_index": 412,
                "voltage_v": 3.62,
                "v_min_v": 2.00,
                "v_max_v": 4.20,
                "temp_c": 26.8,
                "internal_resistance_ohm": 0.047,
                "c_rate": 1.0,
                "phi_sep_mv": -32.0,
            },
        )
        self.assertEqual(r_tel.status_code, 201)
        d_tel = r_tel.json()
        self.assertGreater(d_tel["ingest_id"], 0)
        self.assertEqual(d_tel["jev_action"], "PROCEED_NOMINAL")

        # Verify SQLite persistence via cell detail & recent audits
        r_det = self.client.get(f"/api/v1/cells/{cell_id}")
        self.assertEqual(r_det.status_code, 200)
        recent = r_det.json()["recent_telemetry"]
        self.assertTrue(any(t["id"] == d_tel["ingest_id"] for t in recent))

        r_aud = self.client.get("/api/v1/audits/recent?limit=25")
        self.assertEqual(r_aud.status_code, 200)
        audits = r_aud.json()
        self.assertGreaterEqual(len(audits), 5)
        self.assertTrue(any(a["id"] == d_tel["audit_id"] for a in audits))

        # Moats & Collab endpoints
        r_moats = self.client.get("/api/v1/moats/summary")
        self.assertEqual(r_moats.status_code, 200)
        self.assertEqual(r_moats.json()["lakehouse"]["total_cells"], 133)

        for path in ("/api/v1/collab/summary", "/api/v1/collab/overview", "/api/v1/collab/agents", "/api/v1/collab/jepa"):
            rc = self.client.get(path)
            self.assertEqual(rc.status_code, 200, f"Failed on {path}")
        self.assertEqual(self.client.get("/api/v1/collab/agents").json()["n_agents"], 6)

    # ------------------------------------------------------------------
    # 8. Async Background Verification Jobs
    # ------------------------------------------------------------------

    def test_08_async_verify_job(self) -> None:
        r_post = self.client.post("/api/v1/jobs/verify", json={"mode": "quick"})
        self.assertEqual(r_post.status_code, 202)
        job_id = r_post.json()["job_id"]

        # TestClient executes Starlette BackgroundTasks synchronously before returning,
        # so the job should be completed in SQLite immediately.
        r_get = self.client.get(f"/api/v1/jobs/{job_id}")
        self.assertEqual(r_get.status_code, 200)
        dj = r_get.json()
        self.assertEqual(dj["status"], "completed")
        self.assertTrue(dj["summary"]["all_passed"])
        self.assertTrue(dj["summary"]["live_ood_lfp_abstained"])

        r_list = self.client.get("/api/v1/jobs")
        self.assertEqual(r_list.status_code, 200)
        self.assertTrue(any(j["job_id"] == job_id for j in r_list.json()))

    # ------------------------------------------------------------------
    # 9. WebSocket Live Digital Twin Streaming (WS /ws/v1/twin/{cell_id})
    # ------------------------------------------------------------------

    def test_09_websocket_live_digital_twin_stream(self) -> None:
        cell_id = "NASA_PCoE__B0005"
        valid_enums = {a.value for a in JevActionEnum}
        frames = []
        with self.client.websocket_connect(f"/ws/v1/twin/{cell_id}?max_frames=12&delay_ms=0") as ws:
            start_msg = ws.receive_json()
            self.assertEqual(start_msg["type"], "stream_start")
            self.assertEqual(start_msg["cell_id"], cell_id)
            self.assertEqual(start_msg["total_frames"], 12)

            while True:
                msg = ws.receive_json()
                if msg["type"] == "stream_complete":
                    self.assertEqual(msg["frames_sent"], 12)
                    break
                self.assertEqual(msg["type"], "telemetry_frame")
                self.assertIn("soh_true", msg)
                self.assertIn("soh_pred", msg)
                self.assertIn("aci_lower", msg)
                self.assertIn("aci_upper", msg)
                self.assertLessEqual(msg["aci_lower"], msg["aci_upper"])
                self.assertIn(msg["jev_action"], valid_enums)
                frames.append(msg)

        self.assertEqual(len(frames), 12)

        # Verify clean error message on unknown cell_id
        with self.client.websocket_connect("/ws/v1/twin/UNKNOWN_CELL_XYZ") as ws_bad:
            err = ws_bad.receive_json()
            self.assertEqual(err["type"], "error")

    # ------------------------------------------------------------------
    # 10. Cold-Cache Reload Speed (< 0.5s for model_cache.joblib)
    # ------------------------------------------------------------------

    def test_10_model_cache_exists_and_fast_reload(self) -> None:
        import joblib

        cache_path = self.settings.model_cache_path
        self.assertTrue(cache_path.exists(), f"Missing model cache at {cache_path}")
        t0 = time.perf_counter()
        bundle = joblib.load(cache_path)
        elapsed_s = time.perf_counter() - t0
        self.assertIn("laya_ood_gate", bundle)
        self.assertIn("soh_model", bundle)
        self.assertLess(elapsed_s, 0.5, f"Model cache reload took {elapsed_s:.3f}s (> 0.5s)")


if __name__ == "__main__":
    unittest.main(verbosity=2)
