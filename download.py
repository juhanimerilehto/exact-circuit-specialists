"""Fetch release assets pinned to immutable Hugging Face commits."""

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(repo, revision, kind, files, local_dir):
    for name, expected in files.items():
        file = Path(hf_hub_download(repo, name, revision=revision, repo_type=kind,
                                    local_dir=local_dir, token=False))
        if sha256(file) != expected:
            raise SystemExit(f"SHA-256 mismatch for {repo}/{name}")
        print(f"Verified {repo}/{name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true", help="Also download the public evaluation")
    parser.add_argument("--benchmark-only", action="store_true", help="Skip checkpoint downloads")
    args = parser.parse_args()
    release = json.loads((ROOT / "release.json").read_text(encoding="utf-8"))
    if not args.benchmark_only:
        for route, model in release["specialists"].items():
            fetch(model["repo"], model["revision"], "model", model["files"],
                  ROOT / "checkpoints" / route)
    if args.benchmark or args.benchmark_only:
        benchmark = release["public_benchmark"]
        fetch(benchmark["repo"], benchmark["revision"], "dataset", benchmark["files"],
              ROOT / "public-evaluation")


if __name__ == "__main__":
    main()
