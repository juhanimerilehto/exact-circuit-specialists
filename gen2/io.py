"""Shared file checks. Model downloads and inference are separate commands."""
import hashlib
import json
from pathlib import Path
import re

from model.specialist_normalizer import exact_object

HERE = Path(__file__).resolve().parent
DEFAULT = HERE.parent / "checkpoints" / "gen2"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(files, check=lambda: None):
    for path, want in files.items():
        check()
        require(digest(path) == want, f"Unexpected bytes in {path}")


def load(path):
    with Path(path).open(encoding="utf-8-sig") as file:
        return json.load(file, object_pairs_hook=exact_object)


def model_lock(folder):
    data = load(HERE / "release.json")
    for name, entry in data["specialists"].items():
        entry["checkpoint"] = str(folder / name)
    return data


def inputs(path):
    rows = []
    with Path(path).open(encoding="utf-8-sig") as f:
        for line in f:
            require(len(rows) < 32 and len(line) <= 32768, "Use at most 32 bounded JSON lines")
            x = json.loads(line, object_pairs_hook=exact_object)
            require(type(x) is dict and set(x) == {"id", "prompt"}, "Expected only id and prompt")
            require(isinstance(x["id"], str) and re.fullmatch(r"[a-zA-Z0-9._-]{1,64}", x["id"]), "Invalid id")
            require(isinstance(x["prompt"], str) and 1 <= len(x["prompt"]) <= 4096, "Invalid prompt")
            x["prompt"].encode("utf-8")
            rows.append(x)
    require(rows and len({x["id"] for x in rows}) == len(rows), "Use nonempty, unique requests")
    return rows
