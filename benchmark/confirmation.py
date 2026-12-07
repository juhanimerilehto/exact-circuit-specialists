"""Verify and score a private prospective confirmation release using the core scorer."""
import argparse
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from qiskit import qasm2

from benchmark import capability as core, capability_math as math
from benchmark.capability_build import CELLS

RELEASE = 'circuit-confirmation-v1'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load(directory, *, frozen=True, reviewed=False):
    directory = directory.resolve()
    identity = None
    if frozen:
        manifest = read(directory/'manifest.json')
        identity = core.sha(directory/'manifest.json')
        if manifest['version'] != RELEASE or manifest['problems'] != 96:
            raise ValueError('Unexpected confirmation release')
        for name, digest in manifest['files'].items():
            path = (directory/name).resolve()
            if not path.is_relative_to(directory) or core.sha(path) != digest:
                raise ValueError(f'Frozen confirmation file differs: {name}')
        for name, digest in manifest['scorer_files'].items():
            if core.sha(core.ROOT/name) != digest:
                raise ValueError(f'Frozen scorer differs: {name}')
        for package, pinned in manifest['scoring_runtime'].items():
            if version(package) != pinned:
                raise ValueError(f'Scoring runtime differs: {package}')
    tasks = core.jsonl(directory/'tasks.jsonl')
    prompts = core.jsonl(directory/'prompts.jsonl')
    ids = {task['id'] for task in tasks}
    cells = Counter((task['family'], task['subskill']) for task in tasks)
    families = Counter(task['family'] for task in tasks)
    if (len(tasks) != len(ids) or len(ids) != 96 or len({t['group'] for t in tasks}) != 96
            or len(cells) != 24 or set(cells.values()) != {4} or families != {family: 8 for family in CELLS}
            or any(task['contract'] not in core.CONTRACTS for task in tasks)):
        raise ValueError('Expected 96 unique cases, 8 per area and 4 per subskill')
    if prompts != [dict(id=t['id'],prompt=t['prompt']) for t in tasks]:
        raise ValueError('Inference export must contain only ordered IDs and prompts')
    if reviewed:
        path = directory/'REVIEW.json'
        if not frozen or not path.is_file():
            raise ValueError('Independent, pre-result review of this exact release is required')
        review = read(path)
        if (review['release_sha256'] != identity or review['status'] != 'accepted'
                or review['reviewer'] == manifest['author'] or not review['reviewer'].strip()
                or review['saw_model_results'] is not False or not review['reviewed_at']
                or review['case_reviews'] != {case_id:'accepted' for case_id in ids}):
            raise ValueError('Independent, pre-result review of this exact release is required')
    with np.load(directory/'targets.npz',allow_pickle=False) as archive:
        if set(archive.files) != ids:
            raise ValueError('Target IDs differ')
        targets = {case_id: archive[case_id] for case_id in ids}
    return tasks, targets, identity


def verify(directory, frozen=True):
    tasks, targets, identity = load(directory,frozen=frozen)
    dev, dev_targets, _ = core.load_release()
    comparisons, controls = 0, Counter()
    max_ops = 0
    for index, task in enumerate(tasks):
        spec, target, raw = task['spec'], targets[task['id']], task['circuit']
        phase = task['contract'] in ('unitary','state')
        for other in dev + tasks[:index]:
            if other['contract'] != task['contract'] or other['spec']['n'] != spec['n']:
                continue
            comparisons += 1
            actual = dev_targets[other['id']] if other['id'] in dev_targets else targets[other['id']]
            if math.distance(target,actual,phase=phase) <= core.TOLERANCE:
                raise ValueError(f"Duplicate target behavior {task['id']} and {other['id']}")
        circuit, pure, mapping = core.parse_raw(raw)
        max_ops = max(max_ops,len(circuit.data))
        alternatives = (raw, '// Equivalent register names\n'+raw.replace('q[','data[').replace('c[','bits['))
        for kind, alternative in zip(('reference','register_rename'),alternatives):
            if not core.assess(task,target,alternative)['correct']:
                raise ValueError(f"Positive control {kind} failed for {task['id']}")
            controls[kind] += 1
        # Find an actual semantic error that keeps the requested widths and map.
        for gate in ('x','z'):
            for wire in range(circuit.num_qubits):
                wrong = pure.copy()
                getattr(wrong,gate)(wire)
                for q,b in mapping:
                    wrong.measure(q,b)
                verdict = core.assess(task,target,qasm2.dumps(wrong))
                if verdict['constraints_valid'] and not verdict['behavior_correct']:
                    break
            else:
                continue
            break
        else:
            raise ValueError(f"No structurally valid wrong-behavior control for {task['id']}")
        controls['wrong_behavior_rejected'] += 1
        if core.assess(task,target,'```qasm\n'+raw+'```')['correct']:
            raise ValueError('Fenced output was accepted')
        controls['raw_format_rejected'] += 1
    return dict(status='passed', release_sha256=identity, cases=len(tasks), controls=dict(controls),
                target_comparisons=comparisons, maximum_reference_operations=max_ops,
                contract_counts=dict(Counter(t['contract'] for t in tasks)),
                widths=dict(Counter(t['spec']['n'] for t in tasks)), model_calls=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('verify','score','compare'))
    parser.add_argument('--release',type=Path,required=True)
    parser.add_argument('--draft',action='store_true')
    parser.add_argument('--predictions',type=Path)
    parser.add_argument('--run',type=Path)
    parser.add_argument('--left',type=Path)
    parser.add_argument('--right',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.mode=='verify':
        result=verify(args.release,frozen=not args.draft)
    else:
        if args.draft or args.output is None:
            parser.error('Scoring and comparison require a reviewed release and new output path')
        tasks,targets,identity=load(args.release,reviewed=True)
        if args.mode=='score':
            if not args.run or not args.predictions:
                parser.error('Score requires --run and --predictions')
            meta=read(args.run)
            condition=core.validate_run(meta,identity)
            result=core.score(tasks,targets,core.jsonl(args.predictions))
            result.update(schema='circuit-confirmation-score-v1',benchmark_manifest_sha256=identity,
                          condition_sha256=condition,run_metadata=meta,
                          predictions_sha256=core.sha(args.predictions),run_metadata_sha256=core.sha(args.run),
                          eligible_for_core_comparison=meta['status']=='completed' and not result['missing'] and not result['operational_errors'])
        else:
            if not args.left or not args.right:
                parser.error('Compare requires --left and --right')
            left,right=read(args.left),read(args.right)
            if any(r['schema']!='circuit-confirmation-score-v1' or r['benchmark_manifest_sha256']!=identity for r in (left,right)):
                raise ValueError('Only this reviewed confirmation release may be compared')
            result=core.paired(tasks,left,right)
            result.update(version=RELEASE,benchmark_manifest_sha256=identity,left_sha256=core.sha(args.left),right_sha256=core.sha(args.right))
    if args.output:
        core.write_new(args.output,result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('cases','gained_ids','lost_ids','run_metadata')}))


if __name__=='__main__':
    main()
