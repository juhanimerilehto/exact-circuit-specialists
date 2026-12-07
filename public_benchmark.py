"""Run or rescore the frozen exact-format public benchmark."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from benchmark.capability import assess

ROOT = Path(__file__).resolve().parent


def read_lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def score(questions, received):
    ids = {row["id"] for row in questions}
    by_id = {row["id"]: row for row in received}
    if len(ids) != len(questions) or len(by_id) != len(received) or ids != set(by_id):
        raise ValueError("Expected exactly one result per frozen question")

    totals = Counter()
    routes = {}
    predictions = []
    for task in questions:
        row = dict(by_id[task["id"]])
        route = task["expected_route"]
        row["expected_route"] = route
        raw = row["raw_first_circuit"]
        if route == "HOLD":
            totals["hold_cases"] += 1
            correct = raw is None and row["status"] == "request_outside_verified_contract"
            totals["held_without_model"] += int(correct)
            row["raw_correct"] = None
        else:
            stats = routes.setdefault(route, dict(cases=0, raw_correct=0, verified_delivered=0))
            stats["cases"] += 1
            ideal = np.asarray(task["target_real"]) + 1j * np.asarray(task["target_imag"])
            spec = dict(contract="state", spec=dict(n=task["qubits"], classical=0, mapping=[]))
            correct = (raw is not None and row["finish_reason"] == "eos" and
                       not row["invalid_encoding"] and assess(spec, ideal, raw)["correct"])
            row["raw_correct"] = bool(correct)
            stats["raw_correct"] += int(correct)
            stats["verified_delivered"] += int(correct and row["status"] == "verified"
                                               and row["delivered_circuit"] == raw)
            totals["incorrect_deliveries"] += int(row["delivered_circuit"] is not None and
                                                (not correct or row["delivered_circuit"] != raw))
            totals["missing_first_responses"] += int(raw is None)
        predictions.append(row)
    totals.update({field: sum(row[field] for row in routes.values())
                   for field in ("cases", "raw_correct", "verified_delivered")})
    summary = {field: totals[field] for field in ("cases", "raw_correct", "verified_delivered",
               "hold_cases", "held_without_model", "incorrect_deliveries", "missing_first_responses")}
    return dict(summary=summary, by_specialist=routes), predictions


def run(questions, bundle, output, lock_dir, timeout):
    from model.specialist_exact_app import CAPS, run_batch

    requests = [dict(id=row["id"], prompt=row["prompt"]) for row in questions]
    results = run_batch(bundle, requests, output, lock_dir, timeout)
    first = {}
    for route in CAPS:
        file = output / "internal" / f"{route}-first.jsonl"
        if file.is_file():
            for row in read_lines(file):
                if row["id"] in first or row["attempt"] != 1:
                    raise ValueError("Expected only one first answer per dispatched request")
                first[row["id"]] = row
    expected_ids = {row["id"] for row in questions if row["expected_route"] != "HOLD"}
    if not set(first) <= expected_ids:
        raise ValueError("A hold case reached a specialist")
    received = []
    for row in results:
        response = first.get(row["id"], {})
        received.append(dict(id=row["id"], raw_first_circuit=response.get("circuit"),
                             finish_reason=response.get("finish_reason"),
                             invalid_encoding=bool(response.get("invalid_encoding", False)),
                             status=row["status"], reason=row.get("reason"),
                             delivered_circuit=row.get("circuit")))
    return score(questions, received)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=ROOT / "public-evaluation/questions.jsonl")
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--predictions", type=Path, help="Rescore archived responses on CPU")
    operation.add_argument("--output-dir", type=Path, help="Run the release once on a CUDA GPU")
    parser.add_argument("--bundle", type=Path, default=ROOT)
    parser.add_argument("--gpu-lock-dir", type=Path)
    parser.add_argument("--max-seconds", type=float, default=300, choices=range(1, 601), metavar="1..600")
    args = parser.parse_args()
    questions = read_lines(args.questions)
    if args.predictions:
        report, _ = score(questions, read_lines(args.predictions))
    else:
        if args.gpu_lock_dir is None:
            parser.error("--gpu-lock-dir is required for live CUDA inference")
        report, predictions = run(questions, args.bundle, args.output_dir, args.gpu_lock_dir, args.max_seconds)
        with (args.output_dir / "predictions.jsonl").open("x", encoding="utf-8") as stream:
            for row in predictions:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        (args.output_dir / "score.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
