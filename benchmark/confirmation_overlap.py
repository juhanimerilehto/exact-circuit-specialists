"""Audit named corpora against a private confirmation release before fitting."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from qiskit.quantum_info import Operator

from benchmark import capability as core, capability_math as math
from benchmark.semantics import parse


def records(path):
    with path.open(encoding='utf-8-sig') as stream:
        if path.suffix == '.jsonl':
            for line in stream:
                yield json.loads(line)
        else:
            value = json.load(stream)
            if not isinstance(value,list):
                raise ValueError(f'Expected JSON array in {path}')
            yield from value


def normalize(prompt):
    return ' '.join(prompt.casefold().split())


def first(row, names):
    return next((row[name] for name in names if isinstance(row.get(name),str)),None)


class BehaviorIndex:
    def __init__(self,tasks,targets):
        keys = defaultdict(list)
        for task in tasks:
            spec = task['spec']
            mapping = tuple(sorted(map(tuple,spec.get('mapping',[]))))
            keys[(spec['n'],task['contract'],spec.get('classical',0),mapping)].append(task['id'])
        self.by_width = defaultdict(list)
        for (n,contract,classical,mapping), ids in keys.items():
            bank = np.stack([targets[case_id].ravel() for case_id in ids])
            # A cheap necessary condition on entries before full equivalence.
            probes = np.unique(np.linspace(0,bank.shape[1]-1,min(16,bank.shape[1]),dtype=int))
            pivots = np.argmax(np.abs(bank),axis=1)
            self.by_width[n].append((contract,classical,mapping,ids,bank,pivots,probes))

    def matches(self, raw):
        no_comments = re.sub(r'//[^\n]*','',raw)
        regs = re.findall(r'\bqreg\s+\w+\s*\[\s*(\d+)\s*\]',no_comments)
        if regs and sum(map(int,regs)) not in self.by_width:
            return 'width_outside_holdout', ()
        try:
            circ,pure,layout = parse(raw,max_qubits=5)
            unitary = Operator(pure).data
        except Exception as exc:
            return 'unsupported_static_reference:'+str(exc).split('\n',1)[0][:120], ()
        mapping = layout[0]
        hits = []
        for contract, classical, required, ids, bank, pivots, probes in self.by_width[circ.num_qubits]:
            phase = contract in ('unitary','state')
            if contract == 'unitary':
                value = unitary
            elif contract == 'state':
                value = unitary[:,0]
            elif mapping != required or circ.num_clbits != classical:
                continue
            elif contract == 'measurement':
                value = math.readout_effects(unitary,mapping,classical)
            else:
                value = math.readout_probabilities(unitary[:,0],mapping,classical)
            obs = value.ravel()
            if not np.isfinite(obs).all():
                return 'unsupported_static_reference:nonfinite', ()
            scale = np.ones(len(ids),dtype=complex)
            if phase:
                ratios = obs[pivots]/bank[np.arange(len(ids)),pivots]
                np.divide(ratios,np.abs(ratios),out=scale,where=np.abs(ratios)>1e-15)
            close = np.max(np.abs(obs[probes]-scale[:,None]*bank[:,probes]),axis=1) <= core.TOLERANCE
            for k in np.flatnonzero(close):
                if np.max(np.abs(obs-scale[k]*bank[k])) <= core.TOLERANCE:
                    hits.append(ids[k])
        return 'checked_static_reference', tuple(hits)


def audit(release,sources):
    tasks=core.jsonl(release/'tasks.jsonl')
    with np.load(release/'targets.npz',allow_pickle=False) as archive:
        index=BehaviorIndex(tasks,{case_id:archive[case_id] for case_id in archive.files})
    by_id={t['id']:t['id'] for t in tasks}
    by_group={t['group']:t['id'] for t in tasks}
    by_prompt={normalize(t['prompt']):t['id'] for t in tasks}
    cache={}
    results=[]
    for source in sources:
        path=Path(source['path'])
        before=core.sha(path)
        if source.get('sha256') and before!=source['sha256']:
            raise ValueError(f'Source hash differs: {path}')
        hits=Counter()
        reasons=Counter()
        unique=set()
        samples=[]
        total=0
        for row in records(path):
            total+=1
            prompt=first(row,('prompt','description'))
            group=first(row,('group','semantic_cluster_id','core_id'))
            row_id=first(row,('id','record_id','hash')) or str(total)
            matches={x for x in (by_id.get(row_id),by_group.get(group),by_prompt.get(normalize(prompt)) if prompt else None) if x}
            raw=first(row,('circuit','reference','circuit_qasm','qasm'))
            if raw is None:
                reasons['missing_reference']+=1
            else:
                key=hashlib.sha256(raw.encode()).digest()
                unique.add(key)
                if key not in cache:
                    cache[key]=index.matches(raw)
                reason,behavior=cache[key]
                reasons[reason]+=1
                matches.update(behavior)
            for case_id in sorted(matches):
                hits[case_id]+=1
                if len(samples)<24:
                    samples.append(dict(confirmation_case_id=case_id,source_id=row_id,source_group=group))
        if total==0 or core.sha(path)!=before:
            raise ValueError(f'Corpus was empty or changed during scan: {path}')
        result=dict(name=source['name'],path=str(path),sha256=before,rows=total,
                    unique_circuit_texts=len(unique),rows_by_check=dict(reasons),
                    matching_cases=dict(hits),example_collisions=samples)
        results.append(result)
        print(json.dumps(dict(source=source['name'],rows=total,unique_circuits=len(unique),matches=len(hits),
                              checked_static_rows=reasons['checked_static_reference'])),flush=True)
    return dict(schema='confirmation-overlap-audit-v1',
                tasks_sha256=core.sha(release/'tasks.jsonl'),targets_sha256=core.sha(release/'targets.npz'),
                sources=results,all_matching_cases=sorted({key for source in results for key in source['matching_cases']}),
                limits=['Exact normalized full prompt, declared ID/group, and checked exact behavior only.',
                        'Unitary and state checks project away terminal readout conservatively. Readout comparisons use the same measured wires and classical map.',
                        'Unsupported dynamic/custom circuits, wider circuits, approximate equivalents, paraphrases and unknown pretraining are outside this audit.'],model_calls=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release',type=Path,required=True)
    parser.add_argument('--sources',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--admit-training',action='store_true',help='Require a clean audit of every proposed training row')
    args=parser.parse_args()
    sources=json.loads(args.sources.read_text(encoding='utf-8'))
    if args.admit_training:
        from benchmark.confirmation import load
        load(args.release,reviewed=True)
        if not sources or any(not source.get('sha256') for source in sources):
            parser.error('Training admission requires all source hashes to be declared')
    result=audit(args.release,sources)
    core.write_new(args.output,result)
    if args.admit_training and (result['all_matching_cases'] or any(
            count for source in result['sources'] for reason,count in source['rows_by_check'].items()
            if reason not in ('checked_static_reference','width_outside_holdout'))):
        raise SystemExit('Training admission failed. Resolve collisions and unverified references before fitting.')


if __name__=='__main__':
    main()
