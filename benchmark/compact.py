"""Compact requests for the unchanged capability-v1 tasks. CPU-only benchmark tools."""
import argparse
from collections import Counter
from copy import deepcopy
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import shutil

import numpy as np
from qiskit import qasm2, transpile
from tokenizers import Tokenizer

from . import capability as core
from . import capability_build as source
from .compact_reference import construct_reference

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / 'benchmark/releases/compact-v1'
VERSION = 'circuit-capability-compact-v1'
# The gate catalogue remains the published evaluator contract. Repeating that
# catalogue and mathematical conventions in every request caused the mismatch.
PREFIX = 'OpenQASM 2.0 only, qelib1.inc; zero-based wires in declaration order, radians. '
SUFFIX = ' No extra wires, custom gates, reset or if.'
INVENTORY = Path(r'F:\quantum-circuit-model-artifacts\runs\qc-20261105-historical-001\inventory.json')


def number(x):
    """Round-trip float, or a provably close short pi fraction for description."""
    x = float(x)
    f = Fraction(x / np.pi).limit_denominator(1024)
    candidate = ('' if f.numerator == 1 else '-' if f.numerator == -1 else str(f.numerator)+'*')+'pi'
    if f.denominator != 1:
        candidate += '/'+str(f.denominator)
    literal = repr(x)
    if x == 0:
        return '0'
    return candidate if abs(float(f)*np.pi-x) < 1e-14 and len(candidate) < len(literal) else literal


def array(x):
    if isinstance(x, (list, tuple)):
        return '['+','.join(array(v) for v in x)+']'
    return str(x)


def operations(ops):
    words = []
    for gate, wires, theta in ops:
        name = {'cx': 'CNOT', 'cz': 'CZ', 'p': 'phase'}.get(gate, gate.upper())
        param = '('+number(theta)+')' if gate in ('rx','ry','rz','p') else ''
        words.append(name+param+' on '+array(wires))
    return '; '.join(words)


def description(task):
    """Deterministic English rendering of every existing specification kind.

    No reference circuit or target array is read to form a model request.
    Original coherent/state/readout contracts, parameters and wire order remain.
    """
    s = task['spec']; k = s['kind']; n = s['n']; w = s.get('wires', [])
    a = number(s.get('angle', 0)); ws = array(w)
    if k in ('sequence', 'inverse'):
        text = ('Invert this entire ordered block: ' if k == 'inverse' else 'In order: ')+operations(s['ops'])+'.'
    elif k == 'controlled':
        gate = 'X' if s['gate']=='x' else s['gate']+'('+a+')'
        text = f'{gate} on qubit {w[-1]} iff controls {array(w[:-1])} equal {array(s["values"])}; identity otherwise.'
    elif k == 'product':
        angles = '['+','.join('('+number(t)+','+number(p)+')' for t,p in s['angles'])+']'
        text = 'From zero, prepare each qubit j as cos(t/2)|0>+exp(i*p)sin(t/2)|1>; (t,p) for j=0 upward: '+angles+'.'
    elif k == 'bell':
        x = sum(bit<<q for q,bit in enumerate(s['bits'])); y = x ^ sum(1<<q for q in w)
        text = f'From zero prepare (|{x:0{n}b}>+exp(i*({number(s["phase"])}))|{y:0{n}b}>)/sqrt(2); ket bits n-1 to 0.'
    elif k == 'graph':
        text = f'From zero prepare the graph state with edges {array(s["edges"])}: |+> on each qubit, then CZ on every edge.'
    elif k == 'w':
        text = f'From zero prepare a single excitation over wires {ws}; amplitude on the j-th listed wire is exp(i*j*({number(s["phase"])}))/sqrt({len(w)}), j=0 upward; other wires stay zero.'
    elif k == 'fourier':
        sign = '-' if s['inverse'] else '+'
        text = f'On wires {ws}, first least significant, map |x> to sum_y exp({sign}2*pi*i*x*y/{1<<len(w)})|y>/sqrt({1<<len(w)}), including output bit reversal.'
    elif k == 'mark':
        text = f'Phase oracle: negate only |{s["marked"]:0{n}b}>; fix other kets. Ket bits n-1 to 0. No preparation.'
    elif k == 'parity':
        text = f'Multiply each basis ket by (-1)^parity on wires {ws}; preserve bits.'
    elif k == 'xor':
        text = f'XOR f(x) into qubit {w[-1]}, inputs {array(w[:-1])} least-significant-first. Truth table in increasing x: {array(s["truth"])}. Preserve inputs.'
    elif k == 'addition':
        text = f'On wires {ws}, first least significant, coherently map |x> to |(x+({s["amount"]})) mod {1<<len(w)}>.'
        if 'control' in s:
            text += f' Only if qubit {s["control"]}=1; identity otherwise; preserve control.'
    elif k == 'grover':
        text = f'One coherent Grover iteration (2|s><s|-I)O; |s> uniform, O negates only |{s["marked"]:0{n}b}> (bits n-1 to 0). No initial preparation.'
    elif k in ('bv','dj'):
        initial = f'X on {w[-1]}; ' if k == 'bv' else ''
        text = f'{initial}H on wires {ws}; XOR f(x) into {w[-1]} from inputs {array(w[:-1])} least-significant-first, truth table {array(s["truth"])} in increasing x; H on inputs only. No initialization.'
    elif k == 'qpe':
        text = f'Coherent QPE: H on count wires {array(w[:-1])}, least-significant-first; controlled U^(2^j) from their j-th wire to {w[-1]}, U=diag(1,exp(i*({a}))); inverse mathematical QFT on counts including bit reversal. No initialization.'
    elif k == 'qaoa':
        text = f'Apply exp(-i*({number(s["beta"])} )*sum_j X_j) exp(-i*({number(s["gamma"])} )*sum_edges Z_a Z_b), edges {array(s["edges"])}; cost first, mixer on all qubits; no preparation.'
    elif k == 'pauli':
        text = f'Apply exp(-i*({a})*P/2), P={s["letters"]} on ordered wires {ws}, identity elsewhere.'
    elif k == 'encoder':
        block = f'CNOT from {w[0]} to each of {array(w[1:])}'
        text = {'bit':block, 'phase':block+f'; H on {ws}', 'decode':f'H on {ws}; '+block}[s['variant']]+'.'
    elif k == 'syndrome':
        text = '; '.join(f'XOR parity of data {array(pair)} into qubit {q}' for pair,q in zip(s['pairs'],w))+'. Preserve data and XOR with original ancilla values.'
    elif k == 'conjugate':
        block = f'mathematical QFT on {ws}, least-significant-first, including output bit reversal' if s['basis']=='fourier' else 'ordered block '+operations(s['ops'])
        text = f'Apply {block}; RZ({a}) on {s["target"]}; inverse of that same block.'
    elif k == 'readout':
        text = ('For arbitrary quantum input, implement this terminal classical readout channel: ' if task['contract']=='measurement' else 'From zero, match the classical distribution: ')
        text += (operations(s['ops'])+'; ' if s['ops'] else '')+f'measure (qubit,bit) pairs {array(s["mapping"])}. Exactly {s["classical"]} classical bits, initially zero; unused slots stay zero. Post-measurement quantum state unspecified.'
    else:
        raise ValueError('Unreviewed specification kind: '+k)
    contract = {'unitary':' Full unitary up to global phase; idle wires unchanged; no classical bits/measurement.',
                'state':' Pure state up to global phase; no classical bits/measurement.',
                'measurement':'', 'probabilities':''}[task['contract']]
    return PREFIX+f'Exactly {n} qubits. '+text+contract+SUFFIX


def compact_reference(task):
    """Evaluator-only short witness, never given to the model or used for repair.

    Lower the frozen source's circuit construction as an arbitrary-input operation.
    Shorten floating literals only after the entire raw witness passes the
    original unchanged evaluator. The original reference stays in tasks.jsonl.
    """
    qc = construct_reference(task['spec'])
    basis = sorted(core.GATES - {'u','barrier','measure'})
    # Level3 can elide output SWAPs into layout metadata that QASM export loses.
    # Level0 only lowers to the allowed basis, preserving literal wire ordering.
    qc = transpile(qc, basis_gates=basis, optimization_level=0, seed_transpiler=0, qubits_initially_zero=False)
    raw = qasm2.dumps(qc)
    def shorten(match):
        value = float(match.group())
        literal = format(value, '.13g')
        pi = number(value)
        return min((match.group(),literal,pi), key=lambda x:(len(x),x))
    # Only parameter fields; never touch widths, wire indices, header or names.
    raw = re.sub(r'\([^()]*\)', lambda m: re.sub(r'(?<![A-Za-z_])[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?',shorten,m.group()),raw)
    return re.sub(r'\s+', ' ', raw).replace('; ', ';')+'\n'


def dump(path, obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8',newline='\n')


def jsonlines(path, values):
    path.write_text(''.join(json.dumps(v,ensure_ascii=False,allow_nan=False)+'\n' for v in values),encoding='utf-8',newline='\n')


def context_inventory(tasks, witnesses, inventory):
    """Fit is sufficient for one verified answer, not a proof of minimal length."""
    models=[]; packets={}
    for model in inventory['models']:
        path = Path(model['path'])/'tokenizer.json'
        if core.sha(path)!=model['files']['tokenizer.json']['sha256']:
            raise ValueError('Pinned tokenizer changed')
        tok=Tokenizer.from_file(str(path)); records=[]
        encode=lambda text: tok.encode(text,add_special_tokens=False).ids
        end=len(encode('<|end|>'))
        for task in tasks:
            inp=encode('<|user|>'+task['prompt']+'<|end|>\n<|assistant|>')
            # Use unchanged or optimized reference, whichever actually tokenizes
            # shorter. Neither is assumed to be an optimal circuit.
            choices=[(len(encode(raw+'<|end|>')),raw) for raw in (task['circuit'],witnesses[task['id']])]
            tokens,raw=min(choices,key=lambda v:v[0]); budget=max(0,model['context']-len(inp))
            records.append(dict(id=task['id'],input_tokens=len(inp),output_capacity=budget,
                witness_tokens_with_end=tokens,witness_sha256=hashlib.sha256(raw.encode()).hexdigest(),
                certified_fit=tokens+16<=budget,input_fits=len(inp)<model['context'],reserve_tokens=16))
        packets[model['id']]=records
        fits={r['id'] for r in records if r['certified_fit']}
        models.append(dict(model=model['id'],revision=model['revision'],context=model['context'],
            tokenizer_sha256=core.sha(path),native_transport='<|user|>{prompt}<|end|>\n<|assistant|>',
            min_input_tokens=min(r['input_tokens'] for r in records),max_input_tokens=max(r['input_tokens'] for r in records),
            input_fits=sum(r['input_fits'] for r in records),certified_complete_answer_fits=len(fits),
            fit_by_area=dict(Counter(t['family'] for t in tasks if t['id'] in fits))))
    panels={}
    for limit in (256,512):
        relevant=[m for m in inventory['models'] if m['context']<=limit]
        ids=set.intersection(*[{r['id'] for r in packets[m['id']] if r['certified_fit']} for m in relevant])
        subset=[t for t in tasks if t['id'] in ids]
        # For512 only compare512models;256panel already covers all five.
        if limit==512:
            relevant=[m for m in inventory['models'] if m['context']==512]
            ids=set.intersection(*[{r['id'] for r in packets[m['id']] if r['certified_fit']} for m in relevant])
            subset=[t for t in tasks if t['id'] in ids]
        panels[str(limit)]=dict(ids=[t['id'] for t in subset],total=len(subset),
            models=[m['id'] for m in relevant],by_area=dict(Counter(t['family'] for t in subset)),
            missing_cells=[f'{fam}/{sub}' for fam,subs in source.CELLS.items() for sub in subs if not any(t['family']==fam and t['subskill']==sub for t in subset)],
            role='Secondary capacity-controlled panel; never a replacement for384-case score; not area-balanced')
    return dict(model_calls=0,selection='Pinned tokenizers plus verified gold witness length, before compact model outputs;16token margin, no answer-based selection',models=models,panels=panels,packets=packets)


def build(output, inventory_path):
    tasks,targets,parent_sha=core.load_release()
    if output.exists():
        raise FileExistsError('Never overwrite a release')
    edited=deepcopy(tasks); witnesses={}
    for old,new in zip(tasks,edited):
        new['prompt']=description(old)
        raw=compact_reference(old)
        if not core.assess(old,targets[old['id']],raw)['correct']:
            raise ValueError('Witness optimization changed semantics: '+old['id'])
        witnesses[old['id']]=raw
    inventory=json.loads(inventory_path.read_text(encoding='utf-8'))
    contexts=context_inventory(edited,witnesses,inventory)
    output.mkdir(parents=True)
    jsonlines(output/'tasks.jsonl',edited)
    jsonlines(output/'prompts.jsonl',[dict(id=t['id'],prompt=t['prompt']) for t in edited])
    jsonlines(output/'reference-witnesses.jsonl',[dict(id=k,circuit=v) for k,v in witnesses.items()])
    shutil.copyfile(core.RELEASE/'targets.npz',output/'targets.npz')
    dump(output/'context-admission.json',contexts)
    dump(output/'training-exclusion.json',[dict(id=t['id'],group=t['group'],normalized_prompt_sha256=hashlib.sha256(' '.join(t['prompt'].split()).casefold().encode()).hexdigest()) for t in edited])
    dump(output/'provenance.json',dict(parent_manifest_sha256=parent_sha,parent_release='circuit-capability-v1',
         unchanged_fields='Every task field except prompt; target archive byte-identical; numerical scorer unchanged',
         changes='Short English rendering; gate catalogue and rotation conventions live in specification rather than repeated in prompts; short evaluator-only answer witnesses and capacity panels',
         primary_cases=384,model_calls=0,optimizer_updates=0,independent_human_review=False,
         limitations=['Development-consumed tasks; no new unseen evaluation','Synthetic finite framing, unknown pretraining exposure; known12training behavior matches inherited',
                     'Not every original target has a certified answer in256or512tokens; absence of a witness is not impossibility',
                     'Capacity panels are easier biased subsets, not full coverage or a basis for comparing with original27/384'],
         inventory_sha256=core.sha(inventory_path)))
    sources=['benchmark/compact.py','benchmark/compact_reference.py','benchmark/COMPACT-SPECIFICATION.md','tests/test_compact.py']
    files={name:core.sha(output/name) for name in sorted(p.name for p in output.iterdir() if p.is_file())}
    dump(output/'manifest.json',dict(version=VERSION,problems=384,parent_manifest_sha256=parent_sha,
         scoring_runtime={'numpy':'2.5.3','qiskit':'2.5.2'},files=files,source_files={s:core.sha(ROOT/s) for s in sources}))
    return contexts


def load(directory=RELEASE):
    manifest=json.loads((directory/'manifest.json').read_text())
    if manifest['version']!=VERSION:raise ValueError('Wrong benchmark release')
    original,targets,parent_sha=core.load_release()
    if parent_sha!=manifest['parent_manifest_sha256']:raise ValueError('Parent changed')
    for name,wanted in manifest['files'].items():
        path=(directory/name).resolve()
        if not path.is_relative_to(directory.resolve()) or core.sha(path)!=wanted:raise ValueError('Release changed: '+name)
    for name,wanted in manifest['source_files'].items():
        if core.sha(ROOT/name)!=wanted:raise ValueError('Compact source changed: '+name)
    tasks=core.jsonl(directory/'tasks.jsonl')
    if len(tasks)!=len(original):raise ValueError('Task count changed')
    for old,new in zip(original,tasks):
        if {k:v for k,v in new.items() if k!='prompt'}!={k:v for k,v in old.items() if k!='prompt'}:raise ValueError('Task semantics changed')
        if new['prompt']!=description(old):raise ValueError('Request rendering differs')
    if core.jsonl(directory/'prompts.jsonl')!=[dict(id=t['id'],prompt=t['prompt']) for t in tasks]:raise ValueError('Prompt export differs')
    if core.sha(directory/'targets.npz')!=core.sha(core.RELEASE/'targets.npz'):raise ValueError('Numerical targets changed')
    return tasks,targets,core.sha(directory/'manifest.json')


def score(directory,predictions,meta):
    tasks,targets,release_sha=load(directory)
    if meta.get('benchmark_manifest_sha256')!=release_sha:raise ValueError('Wrong benchmark identity')
    # Keep core generation controls; only the separately bound release differs.
    condition=core.validate_run(meta,release_sha)
    result=core.score(tasks,targets,predictions)
    result.update(schema='circuit-capability-compact-score-v1',benchmark_manifest_sha256=release_sha,
                  condition_sha256=condition,run_metadata=meta,eligible_for_core_comparison=False,
                  eligible_for_compact_comparison=meta['status']=='completed' and not result['missing'] and not result['operational_errors'])
    byid={r['id']:r for r in result['cases']}; contexts=json.loads((directory/'context-admission.json').read_text())
    result['capacity_panels']={}
    for name,panel in contexts['panels'].items():
        chosen=[t for t in tasks if t['id'] in set(panel['ids'])]
        verdicts=[byid[t['id']] for t in chosen]
        result['capacity_panels'][name]=dict(total=len(chosen),correct=sum(v['correct'] for v in verdicts),
             by_area=core.summarize(chosen,verdicts,'family'),ids=panel['ids'],missing_cells=panel['missing_cells'],
             caveat=panel['role'])
    return result


def compare(directory,left,right):
    tasks,_,identity=load(directory)
    for report in (left,right):
        if report.get('schema')!='circuit-capability-compact-score-v1' or not report.get('eligible_for_compact_comparison') or report.get('benchmark_manifest_sha256')!=identity:
            raise ValueError('Only complete matching compact runs may be compared')
    # Internal adapter to the inherited paired arithmetic, never mark the saved
    # compact score eligible for the original long-prompt benchmark.
    result=core.paired(tasks,{**left,'eligible_for_core_comparison':True},{**right,'eligible_for_core_comparison':True})
    return dict(version=VERSION,benchmark_manifest_sha256=identity,**result)


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    b=sub.add_parser('build'); b.add_argument('--output',type=Path,required=True); b.add_argument('--inventory',type=Path,default=INVENTORY)
    v=sub.add_parser('verify'); v.add_argument('--release',type=Path,default=RELEASE)
    s=sub.add_parser('score'); s.add_argument('--release',type=Path,default=RELEASE); s.add_argument('--predictions',type=Path,required=True); s.add_argument('--run',type=Path,required=True); s.add_argument('--output',type=Path,required=True)
    c=sub.add_parser('compare'); c.add_argument('--release',type=Path,default=RELEASE); c.add_argument('--left',type=Path,required=True); c.add_argument('--right',type=Path,required=True); c.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.command=='build':
        data=build(a.output,a.inventory);print(json.dumps(dict(problems=384,models=data['models'],panels={k:v['total'] for k,v in data['panels'].items()},model_calls=0)))
    elif a.command=='verify':
        tasks,targets,identity=load(a.release)
        witnesses=core.jsonl(a.release/'reference-witnesses.jsonl')
        if [r['id'] for r in witnesses]!=[t['id'] for t in tasks]:raise ValueError('Witness IDs differ')
        for task,witness in zip(tasks,witnesses):
            if not core.assess(task,targets[task['id']],witness['circuit'])['correct']:raise ValueError('Bad witness')
        print(json.dumps(dict(version=VERSION,problems=len(tasks),verified_witnesses=len(witnesses),manifest_sha256=identity,model_calls=0)))
    elif a.command=='score':
        meta=json.loads(a.run.read_text());result=score(a.release,core.jsonl(a.predictions),meta)
        result.update(predictions_sha256=core.sha(a.predictions),run_metadata_sha256=core.sha(a.run))
        core.write_new(a.output,result);print(json.dumps({k:result[k] for k in ('correct','total','missing','eligible_for_compact_comparison')}))
    else:
        result=compare(a.release,json.loads(a.left.read_text()),json.loads(a.right.read_text()))
        core.write_new(a.output,result);print(json.dumps(result))


if __name__=='__main__':main()
