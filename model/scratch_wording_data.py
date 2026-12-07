"""New English forms for admitted practical groups; no new circuit targets."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict

from model.run_io import save
from model.scratch_bpe import Codec

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(r'F:\quantum-circuit-model-artifacts')
PARENT = BASE/'runs/qc-20261114-scratch-iteration-011'
SOURCE = BASE/'datasets/scratch-practical-20261114-v2'
OUT = BASE/'datasets/scratch-wording-20261115-v1'
RUN = BASE/'runs/qc-20261115-wording-data-001'
TOKENIZER = BASE/'datasets/scratch-tokenizer-20261112-v1/tokenizer.json'
TOKENIZER_SHA = '6b2628b4a574bb144dd7af6dc270cad9e9010d3ce8d611e1d0521a9673c7d82a'
PORTABLE = ('Use the portable gates U, CX, u1, u2, u3, id, x, y, z, h, s, sdg, '
            't, tdg, rx, ry, rz, cx, cy, cz, ch, ccx, crz, cu1, cu3. '
            'Decompose any other operation into this set. ')
CONVENTIONS = ('Qubit numbers mean declaration order starting at zero. Angles '
               'are radians and R_a(t)=exp(-i*t*Pauli_a/2). ')
UNITARY = ('Match the entire operation on arbitrary quantum inputs up to one '
           'global phase; unmentioned wires retain identity. ')
LIMITS = ('Use no classical bits, measurements, extra wires, custom gates, '
          'reset or classical conditions. ')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b''): h.update(chunk)
    return h.hexdigest()


def rows(path):
    with Path(path).open(encoding='utf8') as stream:
        yield from (json.loads(line) for line in stream)


def operation(op, technical=False, alternate=False):
    gate, wires, angle = op
    if technical:
        name = gate.upper() + (f'({angle})' if angle is not None else '')
        return name + ' on ' + ('ordered qubits ' if alternate else '') + str(wires)
    if gate == 'cx':
        return (f'flip qubit {wires[1]} conditioned on qubit {wires[0]} being one'
                if alternate else f'apply controlled NOT with control {wires[0]} and target {wires[1]}')
    if gate == 'h': return f'apply a Hadamard to qubit {wires[0]}'
    if gate == 'x': return f'apply Pauli X to qubit {wires[0]}'
    if gate not in ('rx', 'ry', 'rz'): raise ValueError('Unsupported practical operation')
    axis = gate[-1].upper()
    return (f'give qubit {wires[0]} an {axis}-axis rotation by {angle} radians'
            if alternate else f'rotate qubit {wires[0]} about {axis} by {angle} radians')


def wording(spec, style, heldout=False):
    n, ops = spec['n'], spec['ops']
    if n not in (2, 3, 4) or not 1 <= len(ops) <= 6: raise ValueError('Practical scope differs')
    if style not in range(4): raise ValueError('Unknown wording style')
    if style == 0:
        steps = '; then '.join(operation(op, True, True) for op in ops)
        intro = ('Please supply one complete OpenQASM 2.0 program with qelib1.inc and no surrounding prose. '
                 if heldout else 'Return only one complete OpenQASM 2.0 program without Markdown or explanation. Use qelib1.inc. ')
        return intro + PORTABLE + CONVENTIONS + f'Exactly {n} qubits are available. Apply in sequence: {steps}. ' + UNITARY + LIMITS
    if style == 1:
        steps = '; '.join(operation(op, True) for op in ops)
        intro = ('Generate OpenQASM 2.0 using qelib1.inc. ' if heldout else 'OpenQASM 2.0 only, qelib1.inc. ')
        return intro + f'Exactly {n} qubits; zero-based declaration-order wires; radians. ' + ('Sequence: ' if heldout else 'In order: ') + steps + '. Full unitary up to global phase; idle wires unchanged. ' + LIMITS
    if style == 2:
        steps = '; afterwards '.join(operation(op, alternate=heldout) for op in ops)
        intro = ('The requested action, in chronological order, is: ' if heldout else 'Perform the following sequence: ')
        return intro + steps + f'. The complete register has exactly {n} qubits. ' + CONVENTIONS + UNITARY + LIMITS + 'Respond with just the complete OpenQASM 2.0 program using qelib1.inc.'
    steps = ', and then '.join(operation(op, alternate=not heldout) for op in ops)
    intro = (f'Could you write the entire OpenQASM 2.0 circuit for exactly {n} qubits? '
             if heldout else f'I need a complete circuit using exactly {n} qubits. ')
    return intro + f'On an arbitrary input, {steps}. ' + CONVENTIONS + UNITARY + LIMITS + 'Use qelib1.inc and return the complete OpenQASM 2.0 program alone.'


def derived(row, style, heldout=False):
    prompt = wording(row['spec'], style, heldout)
    ident = 'pw12-' + hashlib.sha256((row['group']+'\0'+prompt).encode()).hexdigest()
    return dict(row, id=ident, prompt=prompt, prompt_style=style+4,
                source=dict(parent_id=row['id'], parent_group=row['group'],
                            numerical_target='unchanged admitted parent reference/spec',
                            wording='diagnostic' if heldout else 'training'))


def selected_validation(values):
    cells = defaultdict(list)
    for row in values: cells[(row['spec']['n'], len(row['spec']['ops']))].append(row)
    if len(cells) != 18: raise ValueError('Complete width/gate cells required')
    result = []
    for key in sorted(cells):
        ordered = sorted(cells[key], key=lambda row: hashlib.sha256(('wording12\0'+row['group']).encode()).digest())
        if len(ordered) < 24: raise ValueError('Insufficient held-out cell')
        result.extend(derived(row, i % 4, True) for i, row in enumerate(ordered[:24]))
    if len(result) != 432 or len({r['group'] for r in result}) != 432: raise ValueError('Fixed unique cohort differs')
    return result


def ledger(event):
    with (ROOT/'ITERATIONS.jsonl').open('a', encoding='utf8') as stream:
        stream.write(json.dumps(event, ensure_ascii=True)+'\n'); stream.flush(); os.fsync(stream.fileno())


def prepare():
    if RUN.exists() or OUT.exists(): raise FileExistsError('Never overwrite preparation')
    parent_plan=json.loads((PARENT/'plan.json').read_text(encoding='utf8'))
    close=json.loads((PARENT/'research-closeout.json').read_text(encoding='utf8'))
    if close['status']!='completed' or not close['worker_exit_verified']: raise ValueError('Closed parent required')
    files=[SOURCE/name for name in ('train.jsonl','validation.jsonl','admission.json')]
    files += [PARENT/'plan.json',PARENT/'research-closeout.json',TOKENIZER,Path(__file__),
              ROOT/'docs/SCRATCH-ITERATION-012.md',ROOT/'tests/test_scratch_wording_data.py']
    files += [ROOT/name for name in ('model/run_io.py','model/scratch_bpe.py',
              'benchmark/capability.py','benchmark/capability_math.py',
              'benchmark/confirmation.py','benchmark/confirmation_overlap.py',
              'benchmark/releases/capability-v1/manifest.json')]
    files += [BASE/'holdouts/circuit-confirmation-v1-r2'/name for name in ('manifest.json','review.json')]
    RUN.mkdir(); now=time.time()
    plan=dict(id=RUN.name,created=now,deadline=now+3600,max_seconds=3600,artifact_bytes=2*(1<<30),
              model_calls=0,optimizer_updates=0,source=str(SOURCE),output=str(OUT),
              source_train_sha256=parent_plan['train_sha256'],expected_rows=119096,expected_groups=14887,
              validation_count=432,files={str(p):sha(p) for p in files},
              hypothesis='Only wording coverage changes; all numerical groups/targets/splits preserved. Admit materialized corpus before any fit.')
    save(RUN/'plan.json',plan,new=True)
    ledger(dict(event='planned',kind='data-preparation',status='prepared',recorded_at=now,**plan))
    print(json.dumps(dict(plan=str(RUN/'plan.json'),deadline=plan['deadline'])),flush=True)


def execute():
    plan=json.loads((RUN/'plan.json').read_text(encoding='utf8'))
    if OUT.exists() or (RUN/'status.json').exists(): raise FileExistsError('Preparation already executed')
    for path,digest in plan['files'].items():
        if sha(path)!=digest: raise ValueError('Pinned preparation input changed: '+path)
    if sha(SOURCE/'train.jsonl')!=plan['source_train_sha256']: raise ValueError('Parent training differs')
    OUT.mkdir();state=dict(status='running',pid=os.getpid(),started=time.time(),model_calls=0,optimizer_updates=0)
    save(RUN/'status.json',state,new=True)
    ledger(dict(event='running',id=RUN.name,kind='data-preparation',recorded_at=time.time(),**state))
    def check():
        if time.time()>=plan['deadline']: raise TimeoutError('Original preparation deadline')
        if (RUN/'STOP').exists() or (ROOT/'STOP').exists(): raise InterruptedError('STOP')
        if shutil.disk_usage(OUT).free<22*(1<<30): raise OSError('Free-space floor/headroom')
        if sum(x.stat().st_size for x in OUT.rglob('*') if x.is_file())>plan['artifact_bytes']: raise OSError('Artifact bound')
    try:
        check(); original=list(rows(SOURCE/'train.jsonl')); unique={}
        for row in original:
            if row['group'] in unique:
                old=unique[row['group']]
                if old['spec']!=row['spec'] or old['reference']!=row['reference']: raise ValueError('Group target differs')
            else: unique[row['group']]=row
        held=list(rows(SOURCE/'validation.jsonl'));protected={r['group'] for r in held}
        if set(unique)&protected or len(unique)!=14887 or len(original)!=59548: raise ValueError('Parent split/count differs')
        added=[derived(unique[g],style) for g in sorted(unique) for style in range(4)]
        source=original+added
        if len(source)!=plan['expected_rows'] or len({x['id'] for x in source})!=len(source): raise ValueError('Corpus ID/count differs')
        validation=selected_validation(held)
        codec=Codec(TOKENIZER,TOKENIZER_SHA);max_prefix=max_target=max_joined=0;style_counts=Counter()
        with (OUT/'train.jsonl').open('x',encoding='utf8',newline='\n') as stream:
            for index,row in enumerate(source):
                if index%1024==0:check()
                prefix,target=codec.encode_example(row['prompt'],row['reference'])
                max_prefix=max(max_prefix,len(prefix));max_target=max(max_target,len(target));max_joined=max(max_joined,len(prefix)+len(target))
                if len(prefix)+len(target)>896:raise ValueError('No filtering/truncation: fixed training length exceeded')
                style_counts[row['prompt_style']]+=1;stream.write(json.dumps(row,ensure_ascii=True)+'\n')
        for name,values in [('wording-validation.jsonl',validation),('wording-prompts.jsonl',[dict(id=x['id'],prompt=x['prompt']) for x in validation])]:
            with (OUT/name).open('x',encoding='utf8',newline='\n') as stream:
                for row in values:stream.write(json.dumps(row,ensure_ascii=True)+'\n')
        sources=[dict(name='practical-wording-train',path=str(OUT/'train.jsonl'),sha256=sha(OUT/'train.jsonl'))]
        save(OUT/'sources.json',sources,new=True)
        commands=[['--release',str(BASE/'holdouts/circuit-confirmation-v1-r2'),'--admit-training','--output',str(OUT/'confirmation-overlap.json')],
                  ['--release',str(ROOT/'benchmark/releases/capability-v1'),'--output',str(OUT/'capability-overlap.json')]]
        for index,args in enumerate(commands):
            check()
            with (RUN/f'overlap-{index}.stdout.txt').open('x') as stdout,(RUN/f'overlap-{index}.stderr.txt').open('x') as stderr:
                subprocess.run([sys.executable,'-B','-m','benchmark.confirmation_overlap','--sources',str(OUT/'sources.json'),*args],cwd=ROOT,stdout=stdout,stderr=stderr,check=True,timeout=max(1,plan['deadline']-time.time()))
            receipt=json.loads(Path(args[-1]).read_text(encoding='utf8'))
            if receipt['all_matching_cases']:raise ValueError('Materialized benchmark behavior collision')
            if any(reason!='checked_static_reference' and count for src in receipt['sources'] for reason,count in src['rows_by_check'].items()):raise ValueError('Unverified training reference')
        check()
        result=dict(status='completed',rows=len(source),groups=len(unique),old_rows=len(original),new_rows=len(added),
                    validation_rows=len(validation),validation_parent='Unchanged held-out practical groups; new wording, development-consumed.',
                    max_prefix=max_prefix,max_target=max_target,max_joined=max_joined,prompt_styles=dict(style_counts),
                    numerical_provenance='Every spec/reference unchanged from admitted parent; original numerical validation and exclusions carry by source identity.',
                    original_rows_unchanged=True,protected_validation_groups=len(protected),model_calls=0,optimizer_updates=0,
                    files={name:sha(OUT/name) for name in ('train.jsonl','wording-validation.jsonl','wording-prompts.jsonl','sources.json','confirmation-overlap.json','capability-overlap.json')},
                    source_files=plan['files'],limitations=['No human semantic review of wording.','Same recipe and already consumed validation groups.','Overlap checks cannot certify every approximate equivalent or related concept.'])
        save(OUT/'admission.json',result,new=True);state.update(result,finished=time.time());save(RUN/'status.json',state)
        ledger(dict(event='closed',id=RUN.name,kind='data-preparation',recorded_at=time.time(),status='completed',model_calls=0,optimizer_updates=0,admission=str(OUT/'admission.json'),admission_sha256=sha(OUT/'admission.json'),what_worked=['All original rows and numerical targets retained;119096rows/14887groups;432fixed held-out wording requests.','Full token coverage and new materialized public/private overlap audits passed.'],what_failed=[],what_not_done=['No model fit, inference, parent wording baseline or checkpoint selection.'],next='Freeze finite continuation fit from immutable scratch11weights with paired retention and wording conditions.'))
        print(json.dumps({k:v for k,v in result.items() if k not in ('files','source_files')}),flush=True)
    except BaseException as error:
        state.update(status='failed',finished=time.time(),error=repr(error));save(RUN/'status.json',state)
        ledger(dict(event='closed',id=RUN.name,kind='data-preparation',recorded_at=time.time(),**state));raise


if __name__=='__main__': {'prepare':prepare,'execute':execute}[sys.argv[1]]()
