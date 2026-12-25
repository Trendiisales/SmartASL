"""Fetch NZSL example sentence videos + English translations from nzsl.nz.

Uses sign IDs from nzsl-dict/data/*.json (Bluebie/NZSL-Dictionary) to discover
live example_video mp4 URLs on nzsl.nz and downloads them with metadata.json.

Usage:
  python3 tools/fetch_nzsl.py --limit 600 --workers 6
"""
import argparse, concurrent.futures, json, re, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "nzsl-dict" / "data"
OUT_DIR = ROOT / "nzsl-sentences"
VID_DIR = OUT_DIR / "videos"
META_PATH = OUT_DIR / "metadata.json"

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; NZSL-Research/1.0)"}


def fetch_url(url: str, timeout: int = 20) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def process_sign(sign_file: Path):
    d = json.loads(sign_file.read_text())
    usages = [u for u in d.get("usage", []) if u.get("translation") and u.get("video")]
    if not usages:
        return []
    nzsl_id = d["nzsl_id"]
    try:
        html = fetch_url(f"https://www.nzsl.nz/signs/{nzsl_id}").decode("utf-8", "ignore")
    except Exception:
        return []
    mp4s = sorted(set(re.findall(r'https://dictionary\.nzsl\.nz/[^"\']*finalexample[^"\']*\.mp4', html)))
    if not mp4s:
        return []
    rows = []
    for idx, (u, url) in enumerate(zip(usages, mp4s)):
        fname = f"nzsl_{nzsl_id}_ex{idx}.mp4"
        dest = VID_DIR / fname
        if not dest.exists() or dest.stat().st_size < 1000:
            try:
                dest.write_bytes(fetch_url(url, timeout=30))
            except Exception:
                continue
        rows.append({
            "example_id": f"nzsl_{nzsl_id}_ex{idx}",
            "nzsl_id": nzsl_id,
            "video_name": fname,
            "eng": u["translation"].strip(),
            "gloss": d.get("gloss", {}).get("english", []),
            "source_url": url,
        })
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=600, help="Target number of NZSL example sentences")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    VID_DIR.mkdir(parents=True, exist_ok=True)

    existing = json.loads(META_PATH.read_text()) if META_PATH.exists() else []
    seen_ids = {r["example_id"] for r in existing}
    seen_signs = {r["nzsl_id"] for r in existing}
    rows = list(existing)

    sign_files = sorted(DATA_DIR.glob("*.json"))
    candidates = []
    for f in sign_files:
        try:
            sid = int(f.stem)
        except ValueError:
            continue
        if sid not in seen_signs:
            candidates.append(f)

    t0 = time.time()
    print(f"Starting with {len(rows)} existing NZSL sentences; target={a.limit}", flush=True)
    if len(rows) < a.limit:
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as ex:
            batch_size = a.workers * 4
            for i in range(0, len(candidates), batch_size):
                if len(rows) >= a.limit:
                    break
                batch = candidates[i : i + batch_size]
                for res in ex.map(process_sign, batch):
                    for r in res:
                        if r["example_id"] not in seen_ids:
                            seen_ids.add(r["example_id"])
                            rows.append(r)
                META_PATH.write_text(json.dumps(rows, indent=1))
                if len(rows) % 50 < batch_size:
                    print(f"  fetched {len(rows)}/{a.limit} sentences ({time.time()-t0:.0f}s)", flush=True)

    META_PATH.write_text(json.dumps(rows, indent=1))
    print(f"DONE: {len(rows)} NZSL sentences saved to {META_PATH}", flush=True)


if __name__ == "__main__":
    main()
