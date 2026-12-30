"""Run one untouched first circuit per accepted exact input or explicitly confirmed proposal."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

from model.baseline import gpu_locks
from model.run_io import save
from gen2.fields import shadow_verified
from gen2.generation import generation
from gen2.io import DEFAULT, HERE, digest, inputs, load, model_lock, require
from gen2.propose import confirmed
from gen2.router import dispatch, route


def assess_answer(text, selected, response, approved=None):
    """The reviewed path can establish correctness only against the approved specification."""
    name, prompt = selected
    require(response["family"] == name, "Wrong specialist")
    if approved is not None:
        require(approved["decision"] == name and approved["prompt"] == prompt, "Wrong review")
        if shadow_verified(approved, response):
            return dict(family=name, status="verified_for_confirmed_proposal", circuit=response["circuit"])
        return dict(family=name, status="first_circuit_failed_verification")

    def only_answer(family, actual):
        require((family, actual) == selected, "Dispatch changed")
        return response

    return dispatch(text, only_answer, allow_candidates=True)


def evaluate(rows, args, approved=None):
    if approved is not None:
        require(len(rows) == 1, "Confirm one request at a time")
    picks = {r["id"]: route(r["prompt"]) for r in rows}
    if approved is not None:
        picks[rows[0]["id"]] = approved["decision"], approved["prompt"]
    dispatches = [dict(id=i, family=pair[0], prompt=pair[1]) for i, pair in picks.items() if pair]
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    state = dict(model_calls=0, completed=0, transport_errors=0, status="running",
                 requests=len(rows), eligible=len(dispatches), release_sha256=digest(HERE / "release.json"))
    start = time.monotonic()

    def check(force=False):
        if (output / "STOP").exists() or time.monotonic() - start > args.max_seconds:
            raise TimeoutError("Stop marker or execution limit")

    try:
        by_id = {}
        if dispatches:
            raw = output / "diagnostics"
            raw.mkdir()
            args.gpu_lock_dir.mkdir(parents=True, exist_ok=True)
            with ExitStack() as stack:
                gpu_locks(args.gpu_lock_dir, stack)
                generation(raw, {"max_calls":len(dispatches)}, state, check, model_lock(args.weights), dispatches)
            with (raw / "predictions.jsonl").open(encoding="utf-8") as file:
                for line in file:
                    row = json.loads(line)
                    require(row["id"] not in by_id, "Repeated prediction")
                    by_id[row["id"]] = row
            require(set(by_id) == {x["id"] for x in dispatches}, "Missing or unexpected predictions")
        results = []
        for request in rows:
            check()
            i = request["id"]
            if picks[i] is None:
                verdict = dict(status="request_outside_verified_contract")
            else:
                verdict = assess_answer(request["prompt"], picks[i], by_id[i], approved)
            results.append(dict(id=i, **verdict))
        save(output / "results.json", results, new=True)
        state.update(status="completed", verified=sum("circuit" in x for x in results))
        return state
    except BaseException as exc:
        state.update(status="failed", failure=type(exc).__name__)
        raise
    finally:
        state["elapsed_seconds"] = time.monotonic() - start
        save(output / "run.json", state, new=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--requests", type=Path, help="1–32 exact requests in JSONL")
    source.add_argument("--review", type=Path, help="One reviewed file from gen2.propose")
    parser.add_argument("--confirm", help="Digest copied after inspecting a proposal")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=DEFAULT)
    parser.add_argument("--gpu-lock-dir", type=Path, default=Path("gpu-locks"))
    parser.add_argument("--max-seconds", type=int, default=600)
    args = parser.parse_args()
    require(1 <= args.max_seconds <= 3600, "Invalid wall time")
    if args.review:
        packet = load(args.review)
        approved = confirmed(packet, args.confirm)
        rows = [packet["request"]]
    else:
        require(args.confirm is None, "Confirmation only applies to a reviewed file")
        rows, approved = inputs(args.requests), None
    state = evaluate(rows, args, approved)
    print(f'{state["verified"]}/{len(rows)} verified. {state["model_calls"]} first circuits attempted.')


if __name__ == "__main__":
    main()
