"""Rescore the public packaging fixtures on CPU. No downloads or model calls."""
import argparse
import json
from pathlib import Path

from model.specialist_normalizer import exact_object
from gen2.generation import NAMES
from gen2.io import HERE, inputs, require
from gen2.router import dispatch, route


def replay(file):
    rows = inputs(HERE / "examples.jsonl")
    names = [route(x["prompt"]) for x in rows]
    require([p[0] if p else None for p in names] == [*NAMES, None, None], "Routing drift")
    answers = {}
    with Path(file).open(encoding="utf-8-sig") as src:
        for line in src:
            raw = json.loads(line, object_pairs_hook=exact_object)
            require(raw["id"] not in answers, "Duplicate answer")
            answers[raw["id"]] = raw
    require(set(answers) == {x["id"] for x in rows[:-2]}, "Missing or extraneous answer")
    results = []
    for req, pick in zip(rows, names):
        def answer(family, prompt):
            item = answers[req["id"]]
            require(item["family"] == family and (family, prompt) == pick, "Wrong model")
            return item

        result = dispatch(req["prompt"], answer, allow_candidates=True)
        if pick:
            require(result["status"] == "verified" and result["circuit"] == answers[req["id"]]["circuit"],
                    "First answer failed for " + req["id"])
        else:
            require(result["status"] == "request_outside_verified_contract" and "circuit" not in result,
                    "Unexpected dispatch")
        results.append((req["id"], result["status"]))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=HERE / "first-answers.jsonl")
    for key, status in replay(parser.parse_args().predictions):
        print(f"{key:32} {status}")
    print("Public regression only. Three published examples and seven training inputs, plus two controls.")


if __name__ == "__main__":
    main()
