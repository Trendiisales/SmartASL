"""Build app/nzsl_signs.json (sign glosses + video URL) from fetch_nzsl.py's signs.json.

Usage: python3 tools/build_sign_index.py ~/work-staging/sign-language/nzsl-sentences/signs.json
"""
import json, sys
from pathlib import Path

src = Path(sys.argv[1])
out = Path(__file__).resolve().parent.parent / "app" / "nzsl_signs.json"
rows = [{"nzsl_id": s["nzsl_id"], "english": s.get("english", []),
         "english_secondary": s.get("english_secondary", []), "video": s["source_url"]}
        for s in json.loads(src.read_text()) if s.get("source_url")]
out.write_text(json.dumps(rows, separators=(",", ":")))
print(f"{len(rows)} signs -> {out} ({out.stat().st_size // 1024} KB)")
