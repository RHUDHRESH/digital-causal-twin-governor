"""
Multi-Lab, Multi-Chemistry Open Battery Dataset Acquisition Script (Pure Stdlib).
Downloads verified, publicly released laboratory battery cycling & EIS datasets:
1. NASA PCoE Lithium-Ion Battery Aging Dataset (B0005, B0006, B0007, B0018 - 18650 NCA/LCO, includes EIS!)
2. Zenodo BatteryLife_Processed multi-lab datasets (record 14931320: multi-chemistry lab data —
   CALCE [LCO], SNL [NMC/NCA/LFP], HNEI [NMC-LCO], UL_PUR [NCA], OX [LCO], NA-ion, ZN-ion, etc.)

Every downloaded file is SHA-256 hashed and logged to data/manifest.json.
"""

import hashlib
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_PATH = ROOT / "data" / "manifest.json"
UA = "NextGenBatteryTwin-Research/1.0"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, max_mb: float = 250.0) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 500:
        return {
            "path": str(dest.relative_to(ROOT)),
            "url": url,
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "status": "cached",
        }
    print(f"Downloading {url} -> {dest.name} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=90) as resp:
        cl = resp.headers.get("Content-Length")
        if cl and int(cl) > max_mb * 1024 * 1024:
            return {
                "path": str(dest.relative_to(ROOT)),
                "url": url,
                "bytes": int(cl),
                "status": f"skipped_too_large_>{max_mb}MB",
            }
        total = 0
        with dest.open("wb") as f:
            while True:
                chunk = resp.read(1 << 18)
                if not chunk:
                    break
                f.write(chunk)
                total += len(chunk)
                if total > max_mb * 1024 * 1024:
                    f.close()
                    dest.unlink(missing_ok=True)
                    return {
                        "path": str(dest.relative_to(ROOT)),
                        "url": url,
                        "bytes": total,
                        "status": f"aborted_too_large_>{max_mb}MB",
                    }
    return {
        "path": str(dest.relative_to(ROOT)),
        "url": url,
        "bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
        "status": "downloaded",
    }


def download_nasa() -> list:
    records = []
    base = "https://raw.githubusercontent.com/changyeon99/Battery-Data-Set/main"
    for cell in ["B0005", "B0006", "B0007", "B0018"]:
        url = f"{base}/{cell}.mat"
        dest = RAW_DIR / "nasa" / f"{cell}.mat"
        try:
            rec = download_file(url, dest, max_mb=50.0)
            rec["dataset"] = "NASA_PCoE"
            rec["chemistry"] = "NCA/LCO (18650 2Ah)"
            records.append(rec)
        except Exception as e:
            records.append({"dataset": "NASA_PCoE", "url": url, "status": f"error: {e}"})
    return records


def download_zenodo_batterylife() -> list:
    records = []
    api_url = "https://zenodo.org/api/records/14931320"
    print(f"Querying Zenodo BatteryLife_Processed metadata: {api_url}", flush=True)
    try:
        req = urllib.request.Request(api_url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=45) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
        files = meta.get("files", [])
        print(f"Found {len(files)} files in Zenodo record 14931320:", flush=True)
        for f in files:
            print(f"  - {f['key']} ({f['size']/1e6:.2f} MB)", flush=True)
        (RAW_DIR / "batterylife_zenodo_files.json").write_text(
            json.dumps([{"key": f["key"], "size": f["size"], "url": f["links"]["self"]} for f in files], indent=2),
            encoding="utf-8",
        )
        # First download all label JSONs / CSVs (small metadata)
        for f in files:
            key = f["key"]
            if key.endswith(".json") or key.endswith(".csv"):
                dest = RAW_DIR / "batterylife" / key
                try:
                    rec = download_file(f["links"]["self"], dest, max_mb=20.0)
                    rec["dataset"] = "BatteryLife_Zenodo"
                    records.append(rec)
                except Exception as e:
                    records.append({"dataset": "BatteryLife_Zenodo", "key": key, "status": f"error: {e}"})

        # Download diverse multi-chemistry zips under 120 MB each (budget ~320 MB)
        zip_files = [f for f in files if f["key"].endswith(".zip")]
        zip_files.sort(key=lambda x: x["size"])
        priority_names = ["CALCE", "SNL", "HNEI", "UL_PUR", "OX", "NA-ion", "ZN-ion", "XJTU", "MICH", "HUST", "MATR"]
        chosen = []
        for pname in priority_names:
            for f in zip_files:
                if pname.upper() in f["key"].upper() and f["size"] < 120 * 1024 * 1024:
                    if f not in chosen:
                        chosen.append(f)
        for f in zip_files:
            if len(chosen) >= 8:
                break
            if f not in chosen and f["size"] < 100 * 1024 * 1024:
                chosen.append(f)

        downloaded_mb = 0.0
        target_sets = []
        for f in chosen:
            mb = f["size"] / 1e6
            if downloaded_mb + mb > 320.0 and len(target_sets) >= 4:
                continue
            dest = RAW_DIR / "batterylife" / f["key"]
            try:
                rec = download_file(f["links"]["self"], dest, max_mb=120.0)
                rec["dataset"] = "BatteryLife_Zenodo"
                records.append(rec)
                if rec["status"] in ("downloaded", "cached"):
                    downloaded_mb += mb
                    target_sets.append(f["key"])
            except Exception as e:
                records.append({"dataset": "BatteryLife_Zenodo", "key": f["key"], "status": f"error: {e}"})
        print(f"Downloaded BatteryLife zips ({downloaded_mb:.1f} MB): {target_sets}", flush=True)
    except Exception as e:
        records.append({"dataset": "BatteryLife_Zenodo", "url": api_url, "status": f"error: {e}"})
    return records


def main():
    t0 = time.time()
    all_records = []
    all_records.extend(download_nasa())
    all_records.extend(download_zenodo_batterylife())
    manifest = {
        "acquired_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - t0, 2),
        "files": all_records,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    ok = [r for r in all_records if r.get("status") in ("downloaded", "cached")]
    print(f"\nDONE: {len(ok)}/{len(all_records)} files ready in {manifest['elapsed_s']}s. Manifest -> {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
