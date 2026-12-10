"""
Direct Zenodo BatteryLife_Processed Downloader (Record 14972580 — Open Access, No Auth).
Downloads multi-chemistry, multi-lab processed cycling archives + official life labels.
"""

import hashlib
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "batterylife_zenodo"
RAW_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_PATH = ROOT / "data" / "manifest.json"
UA = "NextGenBatteryTwin-Research/1.0"
RECORD_ID = "14972580"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, max_mb: float = 160.0) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 500:
        return {
            "path": str(dest.relative_to(ROOT)),
            "url": url,
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "status": "cached",
        }
    print(f"Downloading {dest.name} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=180) as resp:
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
                    return {"path": str(dest.relative_to(ROOT)), "url": url, "status": f"aborted_>{max_mb}MB"}
    return {
        "path": str(dest.relative_to(ROOT)),
        "url": url,
        "bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
        "status": "downloaded",
    }


def main():
    t0 = time.time()
    api_url = f"https://zenodo.org/api/records/{RECORD_ID}"
    print(f"Querying {api_url} ...", flush=True)
    req = urllib.request.Request(api_url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=45) as resp:
        meta = json.loads(resp.read().decode("utf-8"))
    files = meta.get("files", [])
    print(f"Found {len(files)} files in Zenodo record {RECORD_ID}:", flush=True)
    for f in sorted(files, key=lambda x: x["size"]):
        print(f"  - {f['key']} ({f['size']/1e6:.2f} MB)", flush=True)
    (RAW_DIR / "zenodo_files_index.json").write_text(
        json.dumps([{"key": f["key"], "size": f["size"], "url": f["links"]["self"]} for f in files], indent=2),
        encoding="utf-8",
    )

    records = []
    # 1. Always download ALL tiny metadata/label/readme files (<20 MB)
    for f in files:
        key = f["key"]
        if key.endswith((".json", ".csv", ".md")) or "label" in key.lower() or "readme" in key.lower():
            if f["size"] < 25 * 1024 * 1024:
                dest = RAW_DIR / key
                try:
                    rec = download_file(f["links"]["self"], dest, max_mb=25.0)
                    rec["dataset"] = "BatteryLife_Zenodo"
                    records.append(rec)
                except Exception as e:
                    records.append({"dataset": "BatteryLife_Zenodo", "key": key, "status": f"error: {e}"})

    # 2. Download diverse multi-chemistry zips under 150 MB each (total budget ~380 MB)
    zips = [f for f in files if f["key"].endswith(".zip") and "label" not in f["key"].lower() and "readme" not in f["key"].lower()]
    # Prioritize maximum chemistry diversity:
    # SNL (NMC+NCA+LFP), CALCE (LCO), HNEI (NMC-LCO), UL_PUR (NCA), NA-ion (Na-ion), ZN-coin (Zn-ion), CALB (industrial), XJTU (NMC), Tongji (NMC/NCA), Stanford/HUST (LFP)
    priority = ["CALCE", "HNEI", "UL_PUR", "UL-PUR", "SNL", "NA-ion", "ZN-coin", "CALB", "XJTU", "Tongji", "Stanford", "HUST", "MATR", "RWTH"]
    ordered = []
    for p in priority:
        for z in sorted(zips, key=lambda x: x["size"]):
            if p.lower() in z["key"].lower() and z not in ordered:
                ordered.append(z)
    for z in sorted(zips, key=lambda x: x["size"]):
        if z not in ordered:
            ordered.append(z)

    budget_mb = 380.0
    used_mb = 0.0
    got = []
    for z in ordered:
        mb = z["size"] / 1e6
        if mb > 160.0:
            continue
        if used_mb + mb > budget_mb and len(got) >= 5:
            continue
        dest = RAW_DIR / z["key"]
        try:
            rec = download_file(z["links"]["self"], dest, max_mb=165.0)
            rec["dataset"] = "BatteryLife_Zenodo"
            records.append(rec)
            if rec["status"] in ("downloaded", "cached"):
                used_mb += mb
                got.append(f"{z['key']} ({mb:.1f} MB)")
        except Exception as e:
            records.append({"dataset": "BatteryLife_Zenodo", "key": z["key"], "status": f"error: {e}"})

    # Merge into manifest.json cleanly
    existing = []
    if MANIFEST_PATH.exists():
        try:
            existing = [x for x in json.loads(MANIFEST_PATH.read_text(encoding="utf-8")).get("files", []) if x.get("status") in ("downloaded", "cached")]
        except Exception:
            existing = []
    seen = {}
    for r in existing + records:
        k = r.get("path") or r.get("key") or r.get("url")
        seen[k] = r
    manifest = {
        "acquired_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - t0, 2),
        "files": list(seen.values()),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nDownloaded {len(got)} multi-chemistry archives ({used_mb:.1f} MB): {got}", flush=True)


if __name__ == "__main__":
    main()
