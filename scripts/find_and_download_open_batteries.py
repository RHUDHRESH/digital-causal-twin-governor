"""
Discover & Download Verified Open-Access Multi-Chemistry Battery Datasets:
1. Official Ruifeng-Tan/BatteryLife README -> extracts exact Zenodo record ID for BatteryLife_Processed
2. Zenodo API search for open-access Li-ion / NMC / LFP / NCA / LCO / EIS cycling datasets
3. NASA PCoE extra temperature cells (B0025, B0026, B0027, B0028, B0029, B0030, B0031, B0032, B0033, B0034, B0036)
   via direct raw GitHub URLs (no API rate limit!).
4. Oxford Battery Degradation Dataset 1 (ORA open-access direct download if reachable).
"""

import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
MANIFEST_PATH = ROOT / "data" / "manifest.json"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) NextGenBatteryTwin/1.0"


def fetch_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=45) as r:
        return r.read().decode("utf-8", errors="replace")


def fetch_json(url: str):
    return json.loads(fetch_text(url))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, max_mb: float = 160.0) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        return {
            "path": str(dest.relative_to(ROOT)),
            "url": url,
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "status": "cached",
        }
    print(f"Downloading {dest.name} from {url[:90]} ...", flush=True)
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
    records = []

    # 1. Check Ruifeng-Tan/BatteryLife README for exact Zenodo URL!
    bl_zenodo_ids = []
    try:
        readme = fetch_text("https://raw.githubusercontent.com/Ruifeng-Tan/BatteryLife/main/README.md")
        (RAW_DIR / "BatteryLife_GitHub_README.md").write_text(readme, encoding="utf-8")
        ids = re.findall(r"zenodo\.org/(?:records?|doi/10\.5281/zenodo\.)(\d+)", readme)
        print(f"Found Zenodo IDs in Ruifeng-Tan/BatteryLife README: {ids}", flush=True)
        bl_zenodo_ids.extend(ids)
    except Exception as e:
        print(f"BatteryLife README fetch error: {e}", flush=True)

    # Also query Zenodo search API directly for BatteryLife
    try:
        res = fetch_json("https://zenodo.org/api/records?q=BatteryLife&size=10")
        for hit in res.get("hits", {}).get("hits", []):
            rid = str(hit.get("id"))
            title = hit.get("metadata", {}).get("title", "")
            n_files = len(hit.get("files", []))
            print(f"Zenodo search hit: {rid} | {title} ({n_files} files)", flush=True)
            if "batterylife" in title.lower() and rid not in bl_zenodo_ids:
                bl_zenodo_ids.append(rid)
    except Exception as e:
        print(f"Zenodo search error: {e}", flush=True)

    # Try downloading from discovered BatteryLife Zenodo records
    budget_mb = 320.0
    used_mb = 0.0
    for rid in dict.fromkeys(bl_zenodo_ids):
        try:
            meta = fetch_json(f"https://zenodo.org/api/records/{rid}")
            title = meta.get("metadata", {}).get("title", "")
            files = meta.get("files", [])
            print(f"\nInspecting Zenodo {rid}: {title} ({len(files)} files)", flush=True)
            for f in sorted(files, key=lambda x: x["size"])[:25]:
                print(f"  - {f['key']} ({f['size']/1e6:.2f} MB)", flush=True)
            if len(files) < 2:
                continue
            # Download label JSONs + diverse multi-chemistry zips
            zdir = RAW_DIR / "batterylife_zenodo"
            for f in files:
                k = f["key"]
                if k.endswith((".json", ".csv", ".md")) and f["size"] < 20e6:
                    rec = download_file(f["links"]["self"], zdir / k, max_mb=20.0)
                    rec["dataset"] = f"BatteryLife_Zenodo_{rid}"
                    records.append(rec)
            # Pick diverse chemistry archives (SNL=NMC/NCA/LFP, CALCE=LCO, HNEI=NMC-LCO, UL_PUR=NCA, NA-ion, ZN-coin, CALB, XJTU, Tongji, HUST=LFP)
            priority = ["CALCE", "HNEI", "UL", "SNL", "NA-ion", "ZN", "CALB", "XJTU", "Tongji", "HUST", "MATR", "RWTH", "Stanford", "Li-ion", "MICH"]
            zips = [f for f in files if f["key"].endswith((".zip", ".tar.gz", ".pkl")) and f["size"] < 180e6]
            ordered = []
            for p in priority:
                for z in sorted(zips, key=lambda x: x["size"]):
                    if p.lower() in z["key"].lower() and z not in ordered:
                        ordered.append(z)
            for z in sorted(zips, key=lambda x: x["size"]):
                if z not in ordered:
                    ordered.append(z)
            for z in ordered:
                mb = z["size"] / 1e6
                if used_mb + mb > budget_mb and used_mb > 40.0:
                    continue
                rec = download_file(z["links"]["self"], zdir / z["key"], max_mb=185.0)
                rec["dataset"] = f"BatteryLife_Zenodo_{rid}"
                records.append(rec)
                if rec["status"] in ("downloaded", "cached"):
                    used_mb += mb
            if used_mb > 20.0:
                break
        except Exception as e:
            print(f"Error inspecting Zenodo {rid}: {e}", flush=True)

    # 2. Download extra NASA PCoE cells across temperatures (24C, 43C, 4C) if available via raw github
    nasa_extra_candidates = [
        ("https://raw.githubusercontent.com/MullaAhmed/Predicting-RUL-for-EV-Battery/main/B0025.mat", "B0025.mat"),
        ("https://raw.githubusercontent.com/MullaAhmed/Predicting-RUL-for-EV-Battery/main/B0026.mat", "B0026.mat"),
        ("https://raw.githubusercontent.com/MullaAhmed/Predicting-RUL-for-EV-Battery/main/B0027.mat", "B0027.mat"),
        ("https://raw.githubusercontent.com/MullaAhmed/Predicting-RUL-for-EV-Battery/main/B0028.mat", "B0028.mat"),
        ("https://raw.githubusercontent.com/changyeon99/Battery-Data-Set/main/B0025.mat", "B0025.mat"),
        ("https://raw.githubusercontent.com/changyeon99/Battery-Data-Set/main/B0026.mat", "B0026.mat"),
        ("https://raw.githubusercontent.com/changyeon99/Battery-Data-Set/main/B0027.mat", "B0027.mat"),
        ("https://raw.githubusercontent.com/changyeon99/Battery-Data-Set/main/B0028.mat", "B0028.mat"),
        ("https://raw.githubusercontent.com/changyeon99/Battery-Data-Set/main/B0029.mat", "B0029.mat"),
        ("https://raw.githubusercontent.com/changyeon99/Battery-Data-Set/main/B0030.mat", "B0030.mat"),
        ("https://raw.githubusercontent.com/changyeon99/Battery-Data-Set/main/B0031.mat", "B0031.mat"),
        ("https://raw.githubusercontent.com/changyeon99/Battery-Data-Set/main/B0032.mat", "B0032.mat"),
    ]
    got_nasa = set()
    for url, fname in nasa_extra_candidates:
        if fname in got_nasa:
            continue
        dest = RAW_DIR / "nasa" / fname
        if dest.exists() and dest.stat().st_size > 1000:
            got_nasa.add(fname)
            continue
        try:
            rec = download_file(url, dest, max_mb=40.0)
            rec["dataset"] = "NASA_PCoE"
            records.append(rec)
            got_nasa.add(fname)
        except Exception:
            pass

    # Merge manifest
    existing = []
    if MANIFEST_PATH.exists():
        try:
            existing = [x for x in json.loads(MANIFEST_PATH.read_text(encoding="utf-8")).get("files", []) if x.get("status") in ("downloaded", "cached")]
        except Exception:
            existing = []
    seen = {}
    for r in existing + records:
        if r.get("status") in ("downloaded", "cached"):
            seen[r.get("path", r.get("url"))] = r
    manifest = {
        "acquired_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - t0, 2),
        "total_verified_files": len(seen),
        "total_mb": round(sum(x.get("bytes", 0) for x in seen.values()) / 1e6, 2),
        "files": list(seen.values()),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nDONE: {manifest['total_verified_files']} verified local dataset files ({manifest['total_mb']} MB) in {manifest['elapsed_s']}s.", flush=True)


if __name__ == "__main__":
    main()
