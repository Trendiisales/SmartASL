"""Extract SHuBERT features for every FLEURS-ASL clip, with parallel workers.

Safe to stop and start again: finished clips are skipped. Each worker process is
restarted every --batch-max clips, because MediaPipe slowly uses more memory.

Usage:
  .venv/bin/python tools/extract_all.py --workers 3
"""
import argparse, json, os, subprocess, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "features" / "asl"
META = ROOT / "fleurs-asl" / "fleurs-asl-v1" / "metadata.json"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--batch-max", type=int, default=30)
    a = p.parse_args()

    ids = [r["example_id"] for r in json.loads(META.read_text())]
    env = dict(os.environ, TORCH_HOME=str(ROOT / ".torch"), PYTORCH_ENABLE_MPS_FALLBACK="1")

    def left(subset):
        return [i for i in subset if not (OUT / f"{i}.npz").exists() and not (OUT / f"{i}.failed").exists()]

    def work(k):
        mine = ids[k::a.workers]
        while True:
            before = len(left(mine))
            if not before:
                return
            code = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "extract_features.py"), "--dataset", "asl",
                 "--shard", f"{k}/{a.workers}", "--batch-max", str(a.batch_max)],
                env=env, stdin=subprocess.DEVNULL).returncode
            if len(left(mine)) == before:
                print(f"[worker {k}] stopped: no progress (exit code {code})", flush=True)
                return

    start, t0 = len(left(ids)), time.time()
    print(f"{len(ids)} clips, {start} to do, {a.workers} workers", flush=True)
    threads = [threading.Thread(target=work, args=(k,), daemon=True) for k in range(a.workers)]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        time.sleep(60)
        n = len(left(ids))
        done = start - n
        if done:
            eta = (time.time() - t0) / done * n / 3600
            print(f"PROGRESS {len(ids) - n}/{len(ids)} done, about {eta:.1f} h left", flush=True)

    n, failed = len(left(ids)), len(list(OUT.glob("*.failed")))
    print(f"FINISHED: {n} not processed, {failed} failed", flush=True)
    sys.exit(1 if n else 0)


if __name__ == "__main__":
    main()
