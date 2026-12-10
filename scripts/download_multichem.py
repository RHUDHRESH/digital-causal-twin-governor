"""
Multi-Chemistry Battery Dataset Downloader (HuggingFace BatteryLife_Processed + NASA GitHub).
Downloads REAL laboratory cycling data across multiple chemistries (LFP, NMC, NCA, LCO, Na-ion/Zn-ion)
and multiple labs (NASA, CALCE, SNL, HNEI, UL_PUR, OX, MATR, RWTH, HUST).
"""

import hashlib
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
MANIFEST_PATH = ROOT / "data" / "manifest.json"
UA = "NextGenBatteryTwin-Research/1.0"


def get_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=45) as r:
        return json.loads(r.read().decode("utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, max_mb: float = 150.0) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 200:
        return {
            "path": str(dest.relative_to(ROOT)),
            "url": url,
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "status": "cached",
        }
    print(f"Downloading {dest.name} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as resp:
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


def fetch_nasa_extra() -> list:
    records = []
    try:
        items = get_json("https://api.github.com/repos/changyeon99/Battery-Data-Set/contents")
        mat_files = [x for x in items if x["name"].endswith(".mat")]
        print(f"NASA GitHub mirror has {len(mat_files)} .mat files: {[x['name'] for x in mat_files]}", flush=True)
        for x in mat_files[:12]:
            dest = RAW_DIR / "nasa" / x["name"]
            if dest.exists():
                continue
            rec = download_file(x["download_url"], dest, max_mb=40.0)
            rec["dataset"] = "NASA_PCoE"
            records.append(rec)
    except Exception as e:
        records.append({"dataset": "NASA_PCoE_extra", "status": f"error: {e}"})
    return records


def fetch_hf_batterylife() -> list:
    records = []
    repo = "Battery-Life/BatteryLife_Processed"
    api_url = f"https://huggingface.co/api/datasets/{repo}/tree/main"
    print(f"Listing HuggingFace {repo} ...", flush=True)
    try:
        items = get_json(api_url)
        (RAW_DIR / "hf_batterylife_tree.json").write_text(json.dumps(items, indent=2), encoding="utf-8")
        print(f"Found {len(items)} top-level entries on HF:", flush=True)
        for it in items:
            sz = it.get("size", 0)
            print(f"  - [{it.get('type')}] {it.get('path')} ({sz/1e6:.2f} MB)", flush=True)

        # Also inspect subdirectories if any exist (e.g., Li-ion, Na-ion, Zn-ion, CALB)
        all_files = []
        for it in items:
            if it.get("type") == "file":
                all_files.append(it)
            elif it.get("type") == "directory":
                sub_url = f"https://huggingface.co/api/datasets/{repo}/tree/main/{urllib.parse.quote(it['path'])}"
                try:
                    sub_items = get_json(sub_url)
                    for si in sub_items:
                        if si.get("type") == "file":
                            all_files.append(si)
                        elif si.get("type") == "directory":
                            sub2_url = f"https://huggingface.co/api/datasets/{repo}/tree/main/{urllib.parse.quote(si['path'])}"
                            try:
                                for s2 in get_json(sub2_url):
                                    if s2.get("type") == "file":
                                        all_files.append(s2)
                            except Exception:
                                pass
                except Exception as e:
                    print(f"  Subdir error {it['path']}: {e}", flush=True)

        (RAW_DIR / "hf_batterylife_all_files.json").write_text(json.dumps(all_files, indent=2), encoding="utf-8")
        print(f"Total discoverable files in HF BatteryLife_Processed: {len(all_files)}", flush=True)

        # Download ALL small metadata/label files (.json, .csv, .md)
        for f in all_files:
            p = f["path"]
            sz = f.get("size", 0)
            if p.endswith((".json", ".csv", ".md")) and sz < 15 * 1024 * 1024:
                url = f"https://huggingface.co/datasets/{repo}/resolve/main/{urllib.parse.quote(p)}"
                dest = RAW_DIR / "batterylife" / p
                try:
                    rec = download_file(url, dest, max_mb=15.0)
                    rec["dataset"] = "BatteryLife_HF"
                    records.append(rec)
                except Exception as e:
                    records.append({"dataset": "BatteryLife_HF", "path": p, "status": f"error: {e}"})

        # Now download diverse chemistry datasets!
        # Case A: archives (.zip / .tar.gz) OR Case B: per-cell .pkl files
        zips = [f for f in all_files if f["path"].endswith(".zip")]
        pkls = [f for f in all_files if f["path"].endswith(".pkl")]
        print(f"Found {len(zips)} zips and {len(pkls)} pkls", flush=True)

        budget_mb = 220.0
        used_mb = 0.0

        if zips:
            # Prefer diverse chemistries: SNL (NMC/NCA/LFP), CALCE (LCO), HNEI (NMC-LCO), OX (LCO), UL_PUR (NCA), NA-ion, ZN-ion, HUST (LFP)
            priority = ["SNL", "CALCE", "HNEI", "OX", "UL_PUR", "NA", "ZN", "HUST", "MATR", "RWTH", "XJTU"]
            ordered = []
            for key in priority:
                for z in sorted(zips, key=lambda x: x.get("size", 0)):
                    if key.upper() in z["path"].upper() and z not in ordered:
                        ordered.append(z)
            for z in sorted(zips, key=lambda x: x.get("size", 0)):
                if z not in ordered:
                    ordered.append(z)
            for z in ordered:
                mb = z.get("size", 0) / 1e6
                if mb > 110.0 or (used_mb + mb > budget_mb and used_mb > 30.0):
                    continue
                url = f"https://huggingface.co/datasets/{repo}/resolve/main/{urllib.parse.quote(z['path'])}"
                dest = RAW_DIR / "batterylife" / z["path"]
                try:
                    rec = download_file(url, dest, max_mb=115.0)
                    rec["dataset"] = "BatteryLife_HF"
                    records.append(rec)
                    if rec["status"] in ("downloaded", "cached"):
                        used_mb += mb
                except Exception as e:
                    records.append({"dataset": "BatteryLife_HF", "path": z["path"], "status": f"error: {e}"})

        elif pkls:
            # Group pkls by parent directory (dataset) and pull up to 20 cells per dataset!
            by_dir = {}
            for f in pkls:
                parent = str(Path(f["path"]).parent)
                by_dir.setdefault(parent, []).append(f)
            for parent, flist in sorted(by_dir.items()):
                flist.sort(key=lambda x: x["path"])
                for f in flist[:25]:
                    mb = f.get("size", 0) / 1e6
                    if used_mb + mb > budget_mb:
                        break
                    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{urllib.parse.quote(f['path'])}"
                    dest = RAW_DIR / "batterylife" / f["path"]
                    try:
                        rec = download_file(url, dest, max_mb=40.0)
                        rec["dataset"] = f"BatteryLife_HF/{parent}"
                        records.append(rec)
                        if rec["status"] in ("downloaded", "cached"):
                            used_mb += mb
                    except Exception as e:
                        records.append({"dataset": "BatteryLife_HF", "path": f["path"], "status": f"error: {e}"})
        print(f"Total HF BatteryLife downloaded: {used_mb:.1f} MB", flush=True)
    except Exception as e:
        records.append({"dataset": "BatteryLife_HF", "url": api_url, "status": f"error: {e}"})
    return records


def main():
    t0 = time.time()
    existing = []
    if MANIFEST_PATH.exists():
        try:
            existing = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")).get("files", [])
        except Exception:
            existing = []
    existing = [r for r in existing if r.get("status") in ("downloaded", "cached")]

    new_recs = []
    new_recs.extend(fetch_nasa_extra())
    new_recs.extend(fetch_hf_batterylife())

    # Deduplicate by path
    seen = {}
    for r in existing + new_recs:
        k = r.get("path") or r.get("url") or str(r)
        seen[k] = r
    manifest = {
        "acquired_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - t0, 2),
        "files": list(seen.values()),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    ok = [r for r in manifest["files"] if r.get("status") in ("downloaded", "cached")]
    print(f"\nDONE: {len(ok)} total verified local files in {manifest['elapsed_s']}s.")


if __name__ == "__main__":
    main()
