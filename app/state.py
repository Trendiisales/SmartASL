"""Small persistent JSON store for call-alert subscriptions and name claims.

On Cloud Run, STATE_DIR is a Cloud Storage bucket mounted as a volume, so data
survives scale-to-zero and redeploys. Locally it defaults to app/.state.
"""
import hashlib, json, os, threading
from pathlib import Path

STATE_DIR = Path(os.environ.get("STATE_DIR") or Path(__file__).parent / ".state")
_lock = threading.Lock()


class JsonStore:
    def __init__(self, name: str):
        self.path = STATE_DIR / f"{name}.json"

    def _read(self) -> dict:
        try:
            return json.loads(self.path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def get(self, key: str):
        with _lock:
            return self._read().get(key)

    def set(self, key: str, value) -> None:
        with _lock:
            data = {**self._read(), key: value}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data))
            tmp.replace(self.path)


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


_claims = JsonStore("claims")
MIN_TOKEN_LEN = 16


def claim_name(username: str, token: str) -> bool:
    """True if this device token owns the name (claiming it when free)."""
    if not username or not token or len(token) < MIN_TOKEN_LEN:
        return False
    h = token_hash(token)
    with _lock:
        data = _claims._read()
        owner = data.get(username)
        if owner is None:
            _claims.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = _claims.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({**data, username: h}))
            tmp.replace(_claims.path)
            return True
        return owner == h
