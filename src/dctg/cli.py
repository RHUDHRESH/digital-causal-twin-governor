"""
Unified CLI for the Digital Causal Twin Governor (DCTG) platform.
Usage:
  python -m dctg status
  python -m dctg verify
  python -m dctg workbench
  python -m dctg run-all
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


def _run(cmd: list[str]) -> int:
    print(f"[DCTG] Running: {' '.join(cmd)}", flush=True)
    return subprocess.call(cmd, cwd=str(ROOT))


def cmd_status() -> int:
    exp = ROOT / "artifacts" / "experiments"
    lake = ROOT / "data" / "consolidated" / "consolidation_report.json"
    print("=== Digital Causal Twin Governor (DCTG) Status ===")
    if lake.exists():
        d = json.loads(lake.read_text(encoding="utf-8"))["summary"]
        print(
            f"  Lakehouse : {d['total_cells']} cells | {d['total_valid_cycles']:,} cycles | "
            f"{d['total_labs']} labs | {d['total_chemistries']} chemistries | "
            f"{d['total_nasa_eis_measurements']} NASA EIS spectra"
        )
    ledger = exp / "adversarial_audit_ledger.json"
    if ledger.exists():
        ld = json.loads(ledger.read_text(encoding="utf-8"))
        print(f"  Audit     : all_passed={ld.get('all_passed')} | tests={ld.get('passed_tests')}/{ld.get('total_tests')}")
    wb = ROOT / "workbench" / "index.html"
    print(f"  Workbench : {wb} ({'READY' if wb.exists() else 'MISSING'})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dctg", description="Digital Causal Twin Governor (DCTG) CLI")
    parser.add_argument(
        "command",
        choices=["status", "verify", "consolidate", "moat1", "moat2", "moat3", "workbench", "run-all"],
        help="Subcommand to execute",
    )
    args = parser.parse_args(argv)
    py = sys.executable

    if args.command == "status":
        return cmd_status()
    if args.command == "verify":
        return _run([py, "-m", "unittest", "-v", "tests/test_dctg_adversarial.py"])
    if args.command == "consolidate":
        return _run([py, "src/dctg/consolidate.py"])
    if args.command == "moat1":
        return _run([py, "scripts/run_moat1_electrochem.py"])
    if args.command == "moat2":
        return _run([py, "scripts/run_moat2_ml_benchmarks.py"])
    if args.command == "moat3":
        return _run([py, "scripts/run_moat3_governor.py"])
    if args.command == "workbench":
        return _run([py, "scripts/build_workbench_bundle.py"])
    if args.command == "run-all":
        for step in [
            [py, "scripts/run_moat1_electrochem.py"],
            [py, "scripts/run_moat2_ml_benchmarks.py"],
            [py, "scripts/run_moat3_governor.py"],
            [py, "scripts/build_workbench_bundle.py"],
            [py, "-m", "unittest", "-v", "tests/test_dctg_adversarial.py"],
        ]:
            rc = _run(step)
            if rc != 0:
                return rc
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
