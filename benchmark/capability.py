"""Model-neutral capability release verification, scoring and paired comparison.

No model/API import, prompt compiler, candidate rewriting or answer extraction.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
from importlib.metadata import version as package_version
import json
import math
from pathlib import Path
import re

import numpy as np
from qiskit import qasm2
from qiskit.quantum_info import Operator, Statevector

from . import capability_math as oracle

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "benchmark/releases/capability-v1"
TOLERANCE = 1e-8
GATES = set("u u1 u2 u3 id x y z h s sdg t tdg rx ry rz cx cy cz ch ccx crz cu1 cu3 barrier measure".split())
CONTRACTS = {"unitary", "state", "measurement", "probabilities"}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        rows = []
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                raise ValueError(f"Blank JSONL line {line_no}")
            rows.append(json.loads(line))
        return rows


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def forbid_training_overlap(rows):
    """Reject this release's IDs/groups/exact normalized prompts, not all basic
    functions a model is expected to learn. Does not load benchmark solutions.
    """
    exclusions = json.loads((RELEASE/'training-exclusion.json').read_text(encoding='utf-8'))
    ids={e['id'] for e in exclusions}; groups={e['group'] for e in exclusions}
    prompts={e['normalized_prompt_sha256'] for e in exclusions}
    for row in rows:
        prompt_sha=hashlib.sha256(' '.join(row['prompt'].split()).casefold().encode()).hexdigest()
        if row.get('id') in ids or row.get('group') in groups or prompt_sha in prompts:
            raise ValueError('Capability benchmark must not enter training: '+str(row.get('id')))


def parse_raw(raw):
    if not isinstance(raw, str) or len(raw.encode("utf-8")) > 65536:
        raise ValueError("Response must be text within 65536 UTF-8 bytes")
    text = re.sub(r"//[^\n]*", "", raw)
    if not re.match(r"\s*OPENQASM\s+2\.0\s*;", text):
        raise ValueError("Missing raw OpenQASM 2.0 header")
    if re.search(r"\b(gate|opaque|if|reset)\b", text):
        raise ValueError("Custom gates, opaque, reset and classical conditions are outside v1")
    if re.findall(r'\binclude\s+"([^"]+)"', text) != ['qelib1.inc']:
        raise ValueError("Exactly one qelib1.inc include is required; external includes refused")
    for name in ("qreg", "creg"):
        regs = re.findall(r"\b" + name + r"\s+[a-zA-Z_]\w*\s*\[\s*(\d+)\s*\]", text)
        if sum(map(int, regs)) > 5:
            raise ValueError("Register resource limit exceeded")
    c = qasm2.loads(raw, include_path=(), strict=True)
    if not 1 <= c.num_qubits <= 5 or c.num_clbits > 5 or len(c.data) > 512:
        raise ValueError("Circuit resource limit exceeded")
    pure = c.copy_empty_like()
    mapping, measured = [], False
    for inst in c.data:
        op = inst.operation
        if op.name not in GATES or getattr(op, "condition", None) is not None:
            raise ValueError("Instruction outside portable profile: " + op.name)
        if any(not np.isfinite(float(p)) for p in op.params):
            raise ValueError("Non-finite gate parameter")
        if op.name == "measure":
            measured = True
            mapping.append((c.find_bit(inst.qubits[0]).index, c.find_bit(inst.clbits[0]).index))
        elif op.name != "barrier":
            if measured:
                raise ValueError("Only terminal measurement is supported")
            pure.append(op, inst.qubits, inst.clbits)
    if len(set(q for q, _ in mapping)) != len(mapping) or len(set(b for _, b in mapping)) != len(mapping):
        raise ValueError("Repeated measurement or classical overwrite outside v1")
    return c, pure, sorted(mapping)


def assess(task, expected, raw):
    result = dict(syntax_valid=False, constraints_valid=False, behavior_correct=False, correct=False)
    try:
        c, pure, mapping = parse_raw(raw)
        result["syntax_valid"] = True
        s, contract = task["spec"], task["contract"]
        wanted_mapping = sorted(map(tuple, s.get("mapping", [])))
        if c.num_qubits != s["n"] or c.num_clbits != s.get("classical", 0) or mapping != wanted_mapping:
            return {**result, "reason": "Requested widths or terminal wire-to-bit mapping differ"}
        result["constraints_valid"] = True
        if contract == "unitary":
            actual = Operator(pure).data
        elif contract == "state":
            actual = Statevector.from_instruction(pure).data
        elif contract == "measurement":
            actual = oracle.readout_effects(Operator(pure).data, mapping, c.num_clbits)
        elif contract == "probabilities":
            actual = oracle.readout_probabilities(Statevector.from_instruction(pure).data, mapping, c.num_clbits)
        else:
            raise ValueError("Unknown frozen contract")
        error = oracle.distance(expected, actual, phase=contract in ("unitary", "state"))
        result.update(distance=error if np.isfinite(error) else None, behavior_correct=bool(error <= TOLERANCE), correct=bool(error <= TOLERANCE), operations=len(c.data), reason="Complete contract passed" if error <= TOLERANCE else "Numerical behavior differs")
    except Exception as exc:
        result["reason"] = type(exc).__name__ + ": " + str(exc)
    return result


def load_release(directory=RELEASE, frozen=True):
    directory = Path(directory).resolve()
    manifest = None
    if frozen:
        path = directory / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest["version"] != "circuit-capability-v1":
            raise ValueError("Unexpected release")
        for name,wanted in manifest['scoring_runtime'].items():
            if package_version(name)!=wanted:
                raise ValueError('Scoring runtime differs: '+name)
        for rel, wanted in manifest["files"].items():
            candidate = (ROOT / rel).resolve()
            if not candidate.is_relative_to(ROOT) or sha(candidate) != wanted:
                raise ValueError("Frozen artifact differs: " + rel)
    tasks = jsonl(directory / "tasks.jsonl")
    prompts = jsonl(directory / "prompts.jsonl")
    if len(tasks) != 384 or len({r['id'] for r in tasks}) != 384 or len({r['group'] for r in tasks}) != 384:
        raise ValueError("Expected 384 distinct problem instances")
    cells = Counter((t['family'], t['subskill']) for t in tasks)
    if len(cells) != 48 or set(cells.values()) != {8} or any(t['contract'] not in CONTRACTS for t in tasks):
        raise ValueError("Coverage or contracts differ")
    if prompts != [dict(id=t['id'], prompt=t['prompt']) for t in tasks]:
        raise ValueError("Inference prompt export differs")
    with np.load(directory / "targets.npz", allow_pickle=False) as z:
        if set(z.files) != {t['id'] for t in tasks}:
            raise ValueError("Oracle IDs differ")
        targets = {k: z[k] for k in z.files}
    return tasks, targets, sha(directory / "manifest.json") if manifest else None


def summarize(tasks, results, key):
    groups = defaultdict(list)
    for task, result in zip(tasks, results):
        value = task['spec']['n'] if key == 'width' else task[key]
        groups[str(value)].append(result['correct'])
    return {name: dict(correct=sum(xs), total=len(xs), pass_at_1=float(np.mean(xs))) for name, xs in sorted(groups.items())}


def bootstrap(tasks, values, samples=10000):
    """Stratified problem resampling, fixed 48 cells; never count paraphrases."""
    cells = defaultdict(list)
    for t, v in zip(tasks, values):
        cells[(t['family'], t['subskill'])].append(v)
    rng = np.random.default_rng(20261102)
    means = np.zeros(samples)
    for cell in sorted(cells):
        a = np.asarray(cells[cell], dtype=float)
        means += a[rng.integers(0, len(a), size=(samples, len(a)))].mean(axis=1) / len(cells)
    return [float(x) for x in np.quantile(means, [.025, .975])]


def score(tasks, targets, predictions):
    predictions = list(predictions)
    ids, byid = {t['id'] for t in tasks}, {}
    for p in predictions:
        if not isinstance(p, dict) or not isinstance(p.get('id'), str) or not isinstance(p.get('circuit'), str):
            raise ValueError("Each prediction needs string id and raw circuit")
        if p['id'] not in ids or p['id'] in byid:
            raise ValueError("Unknown or duplicate prediction ID: " + p['id'])
        if p.get('attempt', 1) != 1:
            raise ValueError("Core requires the first and only attempt")
        if p.get('error') and p['circuit']:
            raise ValueError("Operational error must not carry a selected replacement answer")
        byid[p['id']] = p
    cases = []
    for task in tasks:
        p = byid.get(task['id'])
        raw = p['circuit'] if p else ''
        verdict = assess(task, targets[task['id']], raw)
        if p and p.get('error'):
            verdict.update(correct=False, behavior_correct=False, reason='Operational error: '+str(p['error']))
        cases.append(dict(id=task['id'], group=task['group'], family=task['family'], subskill=task['subskill'], missing=p is None, raw_circuit=raw, prediction_record=p, **verdict))
    area = summarize(tasks, cases, 'family')
    correct = sum(r['correct'] for r in cases)
    return dict(schema='circuit-capability-score-v1', total=len(tasks), correct=correct,
                balanced_pass_at_1=sum(x['pass_at_1'] for x in area.values())/len(area),
                micro_pass_at_1=correct/len(tasks), by_area=area,
                by_subskill=summarize(tasks, cases, 'subskill'), by_contract=summarize(tasks, cases, 'contract'), by_width=summarize(tasks, cases, 'width'),
                syntax_valid=sum(r['syntax_valid'] for r in cases), constraints_valid=sum(r['constraints_valid'] for r in cases),
                missing=sum(r['missing'] for r in cases), operational_errors=sum(bool(p.get('error')) for p in predictions),
                stratified_problem_resampling_95=bootstrap(tasks, [r['correct'] for r in cases]),
                uncertainty_caveat='Purposive synthetic coverage, not an IID sample of real users. Interval is within-cell problem-resampling sensitivity, not pretraining, template, run-seed or real-world uncertainty. Degenerate intervals do not imply certainty.', cases=cases)


def validate_run(meta, release_sha):
    if meta.get('benchmark_manifest_sha256') != release_sha:
        raise ValueError('Run is not bound to this frozen release')
    if meta.get('status') not in ('completed', 'incomplete'):
        raise ValueError('Record completed or incomplete run status')
    for key in ('model_id', 'model_revision', 'training_data_disclosure', 'transport_template', 'runtime'):
        if not meta.get(key) or 'REPLACE_WITH_' in json.dumps(meta[key]):
            raise ValueError('Missing run disclosure: '+key)
    required = dict(attempts_per_task=1, do_sample=False, temperature=0, max_new_tokens=4096, tools=False, grammar=False, repair=False, few_shot_examples=0)
    if meta.get('generation') != required:
        raise ValueError('Core-v1 generation settings differ; use a separately named condition')
    if meta.get('reasoning_mode')!='disabled':
        raise ValueError('Core-v1 requires disabled hidden reasoning')
    if meta.get('input_policy') != 'exact prompts.jsonl text; native transport only; no extra task instructions':
        raise ValueError('Uncontrolled prompt adaptation')
    return hashlib.sha256(json.dumps(required, sort_keys=True).encode()).hexdigest()


def paired(tasks, left, right):
    for report in (left, right):
        if not report.get('eligible_for_core_comparison') or report['total'] != len(tasks):
            raise ValueError('Only complete, matching core runs may be compared')
    if left['benchmark_manifest_sha256'] != right['benchmark_manifest_sha256'] or left['condition_sha256'] != right['condition_sha256']:
        raise ValueError('Release or inference conditions differ')
    def values(r):
        cases = r['cases']
        if len(cases) != len(tasks) or {c['id'] for c in cases} != {t['id'] for t in tasks}:
            raise ValueError('Paired case IDs differ')
        if any(type(c['correct']) is not bool for c in cases):
            raise ValueError('Correctness must be boolean')
        return {c['id']: c['correct'] for c in cases}
    a, b = values(left), values(right)
    gains = [t['id'] for t in tasks if b[t['id']] and not a[t['id']]]
    losses = [t['id'] for t in tasks if a[t['id']] and not b[t['id']]]
    discordant = len(gains) + len(losses)
    p = min(1.0, 2 * sum(math.comb(discordant, k) for k in range(min(len(gains), len(losses))+1)) / (2**discordant)) if discordant else 1.0
    delta = [int(b[t['id']])-int(a[t['id']]) for t in tasks]
    return dict(right_minus_left=float(np.mean(delta)), gains=len(gains), losses=len(losses), gained_ids=gains, lost_ids=losses, paired_stratified_resampling_95=bootstrap(tasks, delta), exact_two_sided_discordant_sign_p=p, caveat='Same fixed synthetic tasks; p-value assumes independent exchangeable paired problems. Shared templates and repeated model comparisons limit interpretation. No automatic significance or breakthrough claim.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('verify')
    s = sub.add_parser('score')
    s.add_argument('--predictions', type=Path, required=True)
    s.add_argument('--run', type=Path, required=True)
    s.add_argument('--output', type=Path, required=True)
    c = sub.add_parser('compare')
    c.add_argument('--left', type=Path, required=True)
    c.add_argument('--right', type=Path, required=True)
    c.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    tasks, targets, release_sha = load_release()
    if a.command == 'verify':
        failures = []
        for t in tasks:
            if oracle.distance(oracle.target(t['spec']), targets[t['id']], phase=t['contract'] in ('state','unitary')) > 1e-12 or not assess(t, targets[t['id']], t['circuit'])['correct']:
                failures.append(t['id'])
        if failures:
            raise ValueError('Reference/oracle failures: '+repr(failures))
        print(json.dumps(dict(version='circuit-capability-v1', problems=len(tasks), verified_references=len(tasks), manifest_sha256=release_sha, model_calls=0)))
    elif a.command == 'score':
        meta = json.loads(a.run.read_text(encoding='utf-8'))
        condition_sha = validate_run(meta, release_sha)
        result = score(tasks, targets, jsonl(a.predictions))
        result.update(benchmark_manifest_sha256=release_sha, condition_sha256=condition_sha, run_metadata=meta, run_metadata_sha256=sha(a.run), predictions_sha256=sha(a.predictions))
        result['eligible_for_core_comparison'] = meta['status']=='completed' and not result['missing'] and not result['operational_errors']
        write_new(a.output, result)
        print(json.dumps({k: result[k] for k in ('correct','total','balanced_pass_at_1','missing','eligible_for_core_comparison')}))
    else:
        left, right = (json.loads(x.read_text(encoding='utf-8')) for x in (a.left, a.right))
        if left['benchmark_manifest_sha256'] != release_sha:
            raise ValueError('Reports use another frozen release')
        result = paired(tasks, left, right)
        result.update(benchmark_manifest_sha256=release_sha, left_sha256=sha(a.left), right_sha256=sha(a.right))
        write_new(a.output, result)
        print(json.dumps({k: result[k] for k in ('right_minus_left','gains','losses')}))


if __name__ == '__main__':
    main()
