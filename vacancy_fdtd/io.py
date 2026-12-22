"""JSON records and checks."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

BASE = Path(__file__).resolve().parents[1]


class Stop(Exception):
    """Raised when a check fails."""


def require(ok, reason):
    if not ok:
        raise Stop(reason)


def dump(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":"))


def digest(x):
    return hashlib.sha256(dump(x).encode()).hexdigest()


def read(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    dump(value)  # JSON parser can otherwise accept NaN.
    return value


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
    atomic_text(path, data + "\n")


def atomic_text(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)
