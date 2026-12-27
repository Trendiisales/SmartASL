"""Fetch every NZSL example-sentence video and sign (citation) video from nzsl.nz.

Sign IDs and English translations come from nzsl-dict/data/*.json
(Bluebie/NZSL-Dictionary). Each sign page on nzsl.nz lists its live mp4 URLs:
  <id>-<word><id>_main_<n>.mp4            the sign on its own
  <id>-<word><id>_finalexample<K>_<n>.mp4  usage example K (1-based)
Examples are matched to usage entries by K, not by list position.

Writes:
  <out>/videos/nzsl_<id>_ex<K-1>.mp4   + <out>/metadata.json       (sentences)
  <out>/signs/nzsl_<id>_main.mp4       + <out>/signs.json          (single signs)

Resumable: files already on disk are kept. Research use only.

Usage:
  python3 tools/fetch_nzsl.py --root /Users/jo/work-staging/sign-language --workers 8
"""
import argparse, concurrent.futures, json, re, time, urllib.request
from pathlib import Path

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; NZSL-Research/1.0)"}
EXAMPLE_RE = re.compile(r'https://dictionary\.nzsl\.nz/[^"\' ]*_finalexample(\d+)_[^"\' ]*\.mp4')
MAIN_RE = re.compile(r'https://dictionary\.nzsl\.nz/[^"\' ]*_main_[^"\' ]*\.mp4')
MIN_BYTES = 1000


def fetch_url(url: str, timeout: int = 30, tries: int = 3) -> bytes:
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("unreachable")


def download(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size >= MIN_BYTES:
        return True
    try:
        data = fetch_url(url)
    except Exception:
        return False
    if len(data) < MIN_BYTES:
        return False
    dest.write_bytes(data)
    return True


def process_sign(sign_file: Path, vid_dir: Path, sign_dir: Path):
    d = json.loads(sign_file.read_text())
    nzsl_id = d["nzsl_id"]
    gloss = d.get("gloss", {})
    try:
        html = fetch_url(f"https://www.nzsl.nz/signs/{nzsl_id}").decode("utf-8", "ignore")
    except Exception as e:
        return [], None, f"{nzsl_id}: page {e}"

    usages = d.get("usage", [])
    by_k = {}
    for m in EXAMPLE_RE.finditer(html):
        by_k.setdefault(int(m.group(1)), m.group(0))
    rows = []
    for k, url in sorted(by_k.items()):
        if k - 1 >= len(usages):
            continue
        u = usages[k - 1]
        eng = (u.get("translation") or "").strip()
        if not eng:
            continue
        fname = f"nzsl_{nzsl_id}_ex{k - 1}.mp4"
        if not download(url, vid_dir / fname):
            continue
        rows.append({
            "example_id": f"nzsl_{nzsl_id}_ex{k - 1}",
            "nzsl_id": nzsl_id,
            "video_name": fname,
            "eng": eng,
            "gloss": gloss.get("english", []),
            "sign_ids": u.get("signs", []),
            "source_url": url,
        })

    sign_row = None
    mains = MAIN_RE.findall(html)
    if mains:
        fname = f"nzsl_{nzsl_id}_main.mp4"
        if download(mains[0], sign_dir / fname):
            sign_row = {
                "nzsl_id": nzsl_id,
                "video_name": fname,
                "english": gloss.get("english", []),
                "english_secondary": gloss.get("english_secondary", []),
                "maori": gloss.get("maori", []),
                "source_url": mains[0],
            }
    return rows, sign_row, None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit-signs", type=int, default=0, help="0 = every sign")
    a = p.parse_args()

    data_dir = a.root / "nzsl-dict" / "data"
    out_dir = a.root / "nzsl-sentences"
    vid_dir, sign_dir = out_dir / "videos", out_dir / "signs"
    vid_dir.mkdir(parents=True, exist_ok=True)
    sign_dir.mkdir(parents=True, exist_ok=True)

    sign_files = sorted(data_dir.glob("*.json"), key=lambda f: int(f.stem) if f.stem.isdigit() else 0)
    sign_files = [f for f in sign_files if f.stem.isdigit()]
    if a.limit_signs:
        sign_files = sign_files[: a.limit_signs]

    rows, signs, errors = [], [], []
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(process_sign, f, vid_dir, sign_dir) for f in sign_files]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            r, s, err = fut.result()
            rows.extend(r)
            if s:
                signs.append(s)
            if err:
                errors.append(err)
            if i % 200 == 0:
                print(f"  {i}/{len(sign_files)} signs, {len(rows)} sentences, {len(signs)} sign videos, "
                      f"{len(errors)} errors ({time.time() - t0:.0f}s)", flush=True)

    rows.sort(key=lambda r: r["example_id"])
    signs.sort(key=lambda s: s["nzsl_id"])
    (out_dir / "metadata.json").write_text(json.dumps(rows, indent=1))
    (out_dir / "signs.json").write_text(json.dumps(signs, indent=1))
    (out_dir / "fetch_errors.json").write_text(json.dumps(errors, indent=1))
    print(f"DONE: {len(rows)} sentences, {len(signs)} sign videos, {len(errors)} errors "
          f"in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
