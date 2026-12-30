"""Fetch only the assets named in the immutable release manifests."""
import argparse
from pathlib import Path
from huggingface_hub import hf_hub_download

from gen2.io import DEFAULT, HERE, load, model_lock, require, verify


def fetch(target, repo, revision, files):
    for name, checksum in files.items():
        dest = target / name
        if not dest.exists():
            hf_hub_download(repo_id=repo, revision=revision, filename=name, local_dir=target)
        verify({dest: checksum})
    print(f"Verified {repo}@{revision}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", help="Family keys from release.json. Defaults to all ten.")
    parser.add_argument("--normalizer-only", action="store_true", help="Only the optional Qwen tokenizer")
    parser.add_argument("--weights", type=Path, default=DEFAULT)
    args = parser.parse_args()
    if args.normalizer_only:
        require(not args.models, "Select either specialists or the optional tokenizer")
        q = load(HERE / "normalizer.json")
        fetch(args.weights / "normalizer", q["tokenizer_repo"], q["tokenizer_revision"],
              {"tokenizer.json": q["tokenizer_sha256"]})
        return
    models = model_lock(args.weights)["specialists"]
    names = args.models or list(models)
    require(set(names) <= set(models), "Unknown specialist key")
    for name in names:
        spec = models[name]
        fetch(Path(spec["checkpoint"]), spec["repo"], spec["revision"], spec["files"])


if __name__ == "__main__":
    main()
