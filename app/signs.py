"""English text -> NZSL dictionary sign videos, for showing the speaker's words as signs.

The index (app/nzsl_signs.json) is built from the NZSL Dictionary sign list by
tools/build_sign_index.py: one entry per sign with its English glosses and video URL.
Matching is greedy longest-phrase (up to 3 words) over the glosses. Words NZSL usually
leaves out (articles, forms of "be") are skipped. This shows dictionary signs word by
word, which is not NZSL grammar: the page says so.
"""
import json, re
from pathlib import Path

INDEX_PATH = Path(__file__).parent / "nzsl_signs.json"
SKIP = {"a", "an", "the", "is", "are", "am", "was", "were", "be", "been", "being", "to", "of"}
MAX_PHRASE = 3
MAX_SIGNS = 20


def gloss_keys(gloss: str) -> list[str]:
    """'(be) born' -> ['be born', 'born']; 'thank you' -> ['thank you']."""
    full = " ".join(re.sub(r"[()]", " ", gloss.lower()).split())
    bare = " ".join(re.sub(r"\([^)]*\)", " ", gloss.lower()).split())
    keys = [k for k in (full, bare) if k]
    return [re.sub(r"[^\w\s']", "", k).strip() for k in dict.fromkeys(keys)]


def build_lookup(entries: list[dict]) -> dict[str, dict]:
    """Phrase -> entry. Primary glosses win over secondary ones, then the lower nzsl_id."""
    lookup: dict[str, tuple] = {}
    for e in entries:
        for rank, field in ((0, "english"), (1, "english_secondary")):
            for g in e.get(field, []):
                for k in gloss_keys(g):
                    if not k:
                        continue
                    cand = (rank, e["nzsl_id"], e)
                    if k not in lookup or cand[:2] < lookup[k][:2]:
                        lookup[k] = cand
    return {k: v[2] for k, v in lookup.items()}


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def match_signs(text: str, lookup: dict[str, dict], limit: int = MAX_SIGNS) -> list[dict]:
    toks, out, i = words(text), [], 0
    while i < len(toks) and len(out) < limit:
        for n in range(min(MAX_PHRASE, len(toks) - i), 0, -1):
            phrase = " ".join(toks[i:i + n])
            if n == 1 and phrase in SKIP:
                continue
            e = lookup.get(phrase)
            if e:
                out.append({"word": phrase, "nzsl_id": e["nzsl_id"], "video": e["video"],
                            "gloss": (e.get("english") or [phrase])[0]})
                i += n
                break
        else:
            i += 1
    return out


_lookup = None


def get_lookup() -> dict[str, dict]:
    global _lookup
    if _lookup is None:
        _lookup = build_lookup(json.loads(INDEX_PATH.read_text()) if INDEX_PATH.exists() else [])
    return _lookup
