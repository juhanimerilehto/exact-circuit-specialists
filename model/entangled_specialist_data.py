"""One bounded CPU-only source audit and state-specialist dataset preparation."""
from collections import Counter, defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import random
import re
import shutil
import sys
import time
import traceback

import numpy as np
from qiskit.quantum_info import Statevector

from benchmark.capability import parse_raw
from benchmark.confirmation import load as load_confirmation
from benchmark.confirmation_overlap import audit as overlap
from model.controlled24_data import protected
from model.entangled_specialist_spec import ANCHORS, canonical, distance, features, key, phase, readback, reference, request, shapes, target, validate
from model.normalized_pipeline_001 import BASE, ROOT, emit, ledger, read, rows, save, sha
from model.scratch_bpe import Codec

RUN = BASE/'runs/qc-20261120-entangled-data-002'
OUT = BASE/'datasets/scratch-entangled-20261120-v2'
ORIGINAL = BASE/'runs/qc-20261120-entangled-data-001'
SOURCE = BASE/'datasets/scratch-20261108-v1/train.jsonl'
MASTER = Path('F:/quantum-autoresearch-native/dataset-recovery-v1/records_v7_alpha.jsonl')
TOKENIZER = BASE/'datasets/scratch-tokenizer-20261112-v1/tokenizer.json'
TOKENIZER_SHA = '6b2628b4a574bb144dd7af6dc270cad9e9010d3ce8d611e1d0521a9673c7d82a'
SEED = 'entangled-state-specialist-data-4101-v1'


def rank(*values):
    return hashlib.sha256(json.dumps([SEED, *values], sort_keys=True).encode()).hexdigest()


def banks():
    return protected()+[('controlled-development', BASE/'datasets/scratch-controlled-20261118-v1/development')]


def publish(value):
    status = read(ROOT/'STATUS.json')
    status['research']['entangled_specialist_data_001'] = value
    if not save(ROOT/'STATUS.json', status): raise OSError('Finite status publication failed')


def write(path, value, new=True):
    if not save(path, value, new=new): raise OSError('Finite publication failed: '+str(path))


def validate_files(plan):
    for path, expected in plan['files'].items():
        if sha(path) != expected: raise ValueError('Frozen input changed: '+path)


def prepare():
    if RUN.exists() or OUT.exists(): raise FileExistsError('Preserve every attempt')
    files = [SOURCE, MASTER, TOKENIZER, ROOT/'docs/ENTANGLED-STATE-SPECIALIST-001-DESIGN.md',
             ROOT/'model/entangled_specialist_spec.py', Path(__file__), ROOT/'tests/test_entangled_specialist_spec.py',
             ROOT/'benchmark/confirmation_overlap.py', ROOT/'benchmark/capability.py', ROOT/'benchmark/capability_math.py',
             ROOT/'model/scratch_bpe.py', ROOT/'model/run_io.py']
    for _, directory in banks(): files += [directory/'tasks.jsonl', directory/'targets.npz']
    hold = dict(banks())['private']; files += [hold/'manifest.json', hold/'review.json']
    for relative in ['qc-20261118-specialist-block-001/fresh-data/groups.jsonl',
                     'qc-20261116-normalized-pipeline-001-circuit-completion-01/groups.jsonl']:
        files.append(BASE/'runs'/relative)
    if any(not f.is_file() for f in files): raise FileNotFoundError([str(f) for f in files if not f.is_file()])
    RUN.mkdir(); now = time.time(); original=read(ORIGINAL/'plan.json')
    plan = dict(id=RUN.name, kind='specialist-data-preparation', created=now, deadline=original['deadline'], max_seconds=7200,
                artifact_bytes=1<<30, max_source_rows=600000, max_candidate_draws=100000,
                model_calls=0, optimizer_updates=0, private_model_calls=0, GPU_use=False,
                train_groups=20000, development_groups=200, confirmation_groups=400,
                train_views=[0,1,2,3], development_views=[0,1,4,5], confirmation_views=[6,7],
                anchors=dict(train=100, development=20, confirmation=40), seed=SEED,
                files={str(p):sha(p) for p in dict.fromkeys(files)},
                authorization='User said Proceed to the separate Bell/GHZ specialist design. This stage is CPU source/data preparation only, with no implicit competing GPU launch.',
                prior_closed_attempt=str(ORIGINAL),original_deadline_preserved=True,
                correction='Original adapter confused an explicitly labeled star cluster state with GHZ because it checked topology alone. Require GHZ state semantics and reject graph edges. Numerical guard unchanged; original source/failure preserved. No model call occurred.',
                decision='Complete source inventory/independent mathematical checks, exact split quotas/lengths, numerical and identifier exclusions, full materialized private overlap, and exact two-pass training order. Independent audit is still required before fit.',
                exclusions='Public/private/prior nine banks; both prior specialist panels projected conservatively to zero-input states; historical nontraining state specifications; all original historical training states additionally excluded from new development/confirmation.')
    write(RUN/'plan.json', plan); ledger(dict(plan, event='planned', status='prepared'))
    print(json.dumps(dict(plan=str(RUN/'plan.json'),deadline=plan['deadline'])), flush=True)


class StateBank:
    """Numerical exclusion only. Includes unitary zero-input projections conservatively."""
    def __init__(self): self.items=defaultdict(list); self.counts=Counter()

    def add(self, n, value, origin):
        vector=np.asarray(value).ravel()
        if vector.size != 1<<n: raise ValueError('State bank width differs')
        support=tuple(np.flatnonzero(abs(vector)>1e-9).tolist())
        if len(support)!=2 or max(abs(abs(vector[list(support)])-1/np.sqrt(2)))>1e-8: return
        self.items[n,support].append((vector,origin)); self.counts[origin.split(':')[0]]+=1

    def matches(self, spec):
        n,a,b,_=validate(spec,admission=False); value=target(spec)
        return [origin for previous,origin in self.items[n,tuple(sorted((a,b)))] if distance(value,previous)<=1e-8]


def source_spec(row, original):
    """Recover a fully specified goal from original math/spec, never from its circuit."""
    if row['family']=='entanglement':
        s=original.get(row.get('source_core'))
        if s is None: raise ValueError('missing_original_core')
        spec=s['spec']
        if (spec.get('family')!='entanglement' or spec.get('topology') not in ('star','chain')
                or spec.get('state','ghz')!='ghz' or 'edges' in spec):
            raise ValueError('outside_equal_weight_ghz_specification')
        n=spec['n_qubits']; return dict(n=n,a='0'*n,b='1'*n,phase='0')
    text=row['prompt']
    m=re.search(r'\(\|0\.\.\.0> \+ exp\(i\*\(([^()]+)\)\)\*\|1\.\.\.1>\)/sqrt\(2\) on wires (\[[0-9, ]+\]) of a (\d+)-qubit register',text)
    if m:
        angle=m[1]; wires=json.loads(m[2]);n=int(m[3])
    else:
        m=re.search(r'On (\d+) qubits initially in zero, prepare the plus GHZ state on qubits (\[[0-9, ]+\])',text)
        if not m: raise ValueError('no_independent_numeric_goal_parse')
        n=int(m[1]);wires=json.loads(m[2]);angle='0'
    if len(set(wires))!=len(wires) or any(type(w) is not int or not 0<=w<n for w in wires):
        raise ValueError('invalid_source_wire_set')
    spec=dict(n=n,a='0'*n,b=format(sum(1<<w for w in wires),'0'+str(n)+'b'),phase=angle)
    validate(spec,admission=False);return spec


def admitted_phase(spec):
    value=phase(spec['phase'])
    for anchor in ANCHORS:
        if abs(np.exp(1j*value)-np.exp(1j*phase(anchor)))<=1e-12: return dict(spec,phase=anchor)
    validate(spec);return spec


def execute():
    plan=read(RUN/'plan.json')
    if (RUN/'status.json').exists() or OUT.exists(): raise FileExistsError('No retry or overwrite')
    validate_files(plan); start=time.time(); state=dict(status='running',phase='source-audit',started=start,pid=__import__('os').getpid(),model_calls=0,optimizer_updates=0,private_model_calls=0)
    write(RUN/'status.json',state);ledger(dict(event='running',id=RUN.name,kind=plan['kind'],recorded_at=start,**state))
    publish(dict(state,run=str(RUN),plan=str(RUN/'plan.json')))
    scanned=0;draws=0
    def check():
        if time.time()>=plan['deadline']: raise TimeoutError('Original two-hour preparation budget')
        if (ROOT/'STOP').exists() or (RUN/'STOP').exists(): raise InterruptedError('STOP')
        if scanned>plan['max_source_rows'] or draws>plan['max_candidate_draws']: raise ValueError('Finite row/draw bound')
        if shutil.disk_usage(BASE).free<21*(1<<30): raise OSError('20GiB free floor plus preparation headroom')
        if sum(f.stat().st_size for d in (RUN,OUT) if d.exists() for f in d.rglob('*') if f.is_file())>plan['artifact_bytes']: raise OSError('One GiB artifact bound')
    try:
        check(); original={}; master_counts=Counter(); original_validation=[]
        for row in rows(MASTER):
            scanned+=1
            if scanned%5000==0: check()
            if row.get('family')!='entanglement': continue
            master_counts['rows:'+row['split']]+=1
            k=row['core_id']
            if k in original and original[k]['spec']!=row['spec']: raise ValueError('Conflicting source core')
            original[k]=dict(spec=row['spec'],split=row['split'],reference=row['circuit_qasm'])
        forbidden=StateBank(); historical_train=StateBank(); eligible={}; source_records=[]; counts=Counter(); maximum_source_error=0.
        for core,record in original.items():
            if record['split']=='train': continue
            try:
                s=source_spec(dict(family='entanglement',source_core=core),original)
                forbidden.add(s['n'],target(s),'historical-nontraining:'+core)
            except ValueError: pass
        load_confirmation(dict(banks())['private'], reviewed=True)
        for label,directory in banks():
            tasks=list(rows(directory/'tasks.jsonl'))
            with np.load(directory/'targets.npz',allow_pickle=False) as z:
                for task in tasks:
                    if task['contract'] not in ('state','unitary'): continue
                    value=z[task['id']]
                    forbidden.add(task['spec']['n'],value if task['contract']=='state' else value[:,0],label+':'+task['id'])
        for name in ('qc-20261118-specialist-block-001/fresh-data/groups.jsonl','qc-20261116-normalized-pipeline-001-circuit-completion-01/groups.jsonl'):
            for row in rows(BASE/'runs'/name):
                full,pure,mapping=parse_raw(row['reference'])
                forbidden.add(full.num_qubits,Statevector.from_instruction(pure).data,'prior-specialist:'+row['id'])
        all_source_groups=defaultdict(set)
        for row in rows(SOURCE):
            scanned+=1
            if scanned%5000==0: check()
            if row.get('family') not in ('ghz','entanglement'):continue
            counts['selected_rows']+=1;all_source_groups[row['family']].add(row['group'])
            result=dict(id=row['id'],group=row['group'],family=row['family'],source_core=row.get('source_core'),source_split=row.get('split'),reference_sha256=hashlib.sha256(row['reference'].encode()).hexdigest())
            try:
                spec=source_spec(row,original);n,*_=validate(spec,admission=False)
                full,pure,mapping=parse_raw(row['reference']);value=Statevector.from_instruction(pure).data
                error=distance(value,target(spec));maximum_source_error=max(maximum_source_error,error)
                if error>1e-10 or full.num_qubits!=n or full.num_clbits or mapping: raise RuntimeError('Original mathematical specification/reference mismatch')
                if row.get('split')!='train' or row.get('source_core') in original and original[row['source_core']]['split']!='train':
                    raise RuntimeError('Historical training ancestry changed')
                historical_train.add(n,value,'historical-training:'+row['group'])
                counts['math_verified_rows']+=1
                spec=admitted_phase(spec);result['spec']=spec
                collision=forbidden.matches(spec)
                if collision: result.update(status='excluded',reason='protected_state_behavior',protected_matches=len(collision))
                else:
                    result.update(status='eligible',reason=None)
                    eligible.setdefault(key(spec),dict(spec=spec,reference=row['reference'],source_id=row['id'],source_group=row['group'],source_core=row.get('source_core'),source='historical-compatible'))
            except ValueError as exc: result.update(status='outside_proposed_phase_or_goal_scope',reason=str(exc))
            counts['status:'+result['status']]+=1;source_records.append(result)
        emit(RUN/'source-row-audit.jsonl',source_records)
        emit(RUN/'compatible-source-groups.jsonl',eligible.values())
        source_audit=dict(status='completed',scanned_rows=scanned,counts=dict(counts),groups={k:len(v) for k,v in all_source_groups.items()},master_counts=dict(master_counts),master_unique_cores=len(original),eligible_distinct_state_groups=len(eligible),maximum_math_reference_error=maximum_source_error,model_calls=0,optimizer_updates=0)
        write(RUN/'source-audit.json',source_audit); print(json.dumps(dict(phase='source-audit-completed',**source_audit)),flush=True)

        anchor_pool=[]
        for n in range(2,6):
            for shape in shapes(n):
                for angle in ANCHORS:
                    spec=dict(shape,phase=angle)
                    if not forbidden.matches(spec):anchor_pool.append(spec)
        assigned={};selected={};strata={}
        # Reserve unseen held-out anchors before training; ancestral training states never enter them.
        for split,quota in [('confirmation',40),('development',20),('train',100)]:
            pool=[s for s in anchor_pool if key(s) not in assigned and (split=='train' or not historical_train.matches(s))]
            pool.sort(key=lambda s:(0 if split=='train' and key(s) in eligible else 1,rank(split,key(s))))
            if len(pool)<quota: raise ValueError('Insufficient disjoint exact-anchor support for '+split)
            selected[split]=pool[:quota]
            assigned.update((key(s),split) for s in selected[split])
            widths=Counter(s['n'] for s in selected[split]);total=dict(train=20000,development=200,confirmation=400)[split]
            strata[split]={str(n):dict(groups=total//4,anchors=widths[n],continuous=total//4-widths[n]) for n in range(2,6)}
        write(RUN/'frozen-strata.json',dict(anchor_pool=len(anchor_pool),strata=strata,selection='Seeded state hash; holdout anchors exclude every compatible/verified historical training state. Equal total width quota; signed continuous phases balanced within width. Frozen before generated-group materialization.'))
        OUT.mkdir(); rng=random.Random(int(rank('draws'),16));groups={};all_ids=set(assigned);maximum=Counter();coverage={};maxerr=0.;rejected_draws=[]
        codec=Codec(TOKENIZER,TOKENIZER_SHA)
        for split,views in [('train',[0,1,2,3]),('development',[0,1,4,5]),('confirmation',[6,7])]:
            state.update(phase='materializing-'+split);write(RUN/'status.json',state,new=False)
            selected_specs=list(selected[split])
            for n in range(2,6):
                want=strata[split][str(n)]['continuous']; byactive=defaultdict(list)
                for shape in shapes(n):byactive[(int(shape['a'],2)^int(shape['b'],2)).bit_count()].append(shape)
                for i in range(want):
                    while True:
                        draws+=1
                        if draws%100==0:check()
                        active=2+i%(n-1);shape=rng.choice(byactive[active]);sign=-1 if i%2 else 1
                        spec=dict(shape,phase=f'{sign*rng.randint(110001,2899999)/1e6:.6f}')
                        ident=key(spec)
                        protected_hits=forbidden.matches(spec);ancestral_hits=historical_train.matches(spec) if split!='train' else []
                        if ident in all_ids or protected_hits or ancestral_hits:
                            rejected_draws.append(dict(draw=draws,split=split,spec=spec,duplicate=ident in all_ids,protected_matches=len(protected_hits),ancestral_training_matches=len(ancestral_hits)))
                            continue
                        all_ids.add(ident);selected_specs.append(spec);break
            selected_specs.sort(key=lambda s:rank(split,'order',key(s)))
            directory=OUT/split;directory.mkdir();material=[];gold=[];prompts=[];tasks=[];targets={};cov=Counter()
            for i,spec in enumerate(selected_specs):
                if i%100==0:check()
                ident='es1-'+key(spec);reused=eligible.get(key(spec)) if split=='train' else None
                raw=reused['reference'] if reused else reference(spec)
                full,pure,mapping=parse_raw(raw);wanted=target(spec);error=distance(Statevector.from_instruction(pure).data,wanted);maxerr=max(maxerr,error)
                if error>1e-10 or full.num_qubits!=spec['n'] or full.num_clbits or mapping:raise ValueError('Independent mathematical reference check failed')
                f=features(spec)
                for name,value in f.items():cov[name+':'+str(value)]+=1
                group=dict(id=ident,group=ident,contract='state',spec=spec,features=f,reference=raw,reference_error=error,source='historical-compatible' if reused else 'new-prospective-coverage',historical_source=reused)
                gold.append(group)
                for style in views:
                    text=request(spec,style)
                    if key(readback(text))!=key(spec):raise ValueError('Prompt math readback differs')
                    prefix,answer=codec.encode_example(text,raw)
                    if len(prefix)+len(answer)>896:raise ValueError('Complete row exceeds prospective training shape; no truncation/drop')
                    for name,length in [('prefix',len(prefix)),('target',len(answer)),('complete',len(prefix)+len(answer))]:maximum[split+':'+name]=max(maximum[split+':'+name],length)
                    rid=ident+'-form'+str(style)
                    row=dict(id=rid,group=ident,contract='state',prompt=text,reference=raw,spec=spec,style=style,authorship='AI-authored synthetic',independent_human=False,features=f)
                    material.append(row);prompts.append(dict(id=rid,prompt=text))
                    tasks.append(dict(id=rid,group=ident,prompt=text,contract='state',spec=dict(n=spec['n'],classical=0,mapping=[])))
                    targets[rid]=wanted
            emit(directory/'groups.jsonl',gold);emit(directory/'validation.jsonl',material);emit(directory/'prompts.jsonl',prompts)
            if split!='train':emit(directory/'tasks.jsonl',tasks);np.savez_compressed(directory/'targets.npz',**targets)
            else:shutil.copyfile(directory/'validation.jsonl',OUT/'train.jsonl')
            groups[split]=gold;coverage[split]=dict(cov)
        emit(RUN/'excluded-draws.jsonl',rejected_draws)
        write(RUN/'draw-summary.json',dict(total_candidate_draws=draws,accepted_continuous=20440,rejected=len(rejected_draws)))
        # Two independent shuffled passes; retain exact draw IDs and all actual native exposure.
        training=list(rows(OUT/'train.jsonl'));order=[]
        for epoch in range(2):
            ids=[r['id'] for r in training];random.Random(int(rank('epoch',epoch),16)).shuffle(ids);order.extend(ids)
        if len(order)!=160000 or len(set(order))!=80000:raise ValueError('Exact proposed exposure differs')
        emit(OUT/'schedule.jsonl',[dict(index=i,id=ident,epoch=i//80000) for i,ident in enumerate(order)])
        lengths={r['id']:tuple(map(len,codec.encode_example(r['prompt'],r['reference']))) for r in training}
        exposure=dict(draws=len(order),updates=10000,supervised_tokens=sum(lengths[k][1] for k in order),native_tokens=sum(sum(lengths[k]) for k in order),padded_tokens=160000*896,groups=20000,rows=80000,passes=2)
        write(OUT/'exposure.json',exposure);write(OUT/'lengths.json',dict(maximum=dict(maximum),training=lengths))
        state.update(phase='full-materialized-overlap');write(RUN/'status.json',state,new=False)
        receipts={}
        sources=[dict(name='entangled-specialist-train',path=str(OUT/'train.jsonl'),sha256=sha(OUT/'train.jsonl'))]
        for name,directory in banks()+[('new-development',OUT/'development'),('new-confirmation',OUT/'confirmation')]:
            check();receipt=overlap(directory,sources)
            if receipt['all_matching_cases'] or any(count for s in receipt['sources'] for reason,count in s['rows_by_check'].items() if reason not in ('checked_static_reference','width_outside_holdout')):raise ValueError('Materialized overlap admission failed: '+name)
            path=RUN/(name+'-overlap.json');write(path,receipt);receipts[name]=dict(path=str(path),sha256=sha(path))
        validate_files(plan);check()
        file_hashes={str(f.relative_to(OUT)):sha(f) for f in OUT.rglob('*') if f.is_file()}
        result=dict(status='completed-awaiting-independent-audit',source_audit=source_audit,groups={k:len(v) for k,v in groups.items()},requests=dict(train=80000,development=800,confirmation=800),coverage=coverage,maximum_tokens=dict(maximum),maximum_independent_reference_error=maxerr,historical_groups_reused=sum(g['source']=='historical-compatible' for g in groups['train']),strata_sha256=sha(RUN/'frozen-strata.json'),overlap_receipts=receipts,exposure=exposure,files=file_hashes,model_calls=0,optimizer_updates=0,private_model_calls=0,training_admitted=False,human_confirmation='not_run',elapsed=time.time()-start)
        write(OUT/'manifest.json',result);write(RUN/'preparation-result.json',result)
        state.update(status='completed',phase='awaiting-independent-data-audit',elapsed=time.time()-start,manifest_sha256=sha(OUT/'manifest.json'))
    except BaseException as exc:
        state.update(status='failed',error=repr(exc),elapsed=time.time()-start)
        write(RUN/'failure.json',dict(error=repr(exc),traceback=traceback.format_exc()))
        raise
    finally:
        write(RUN/'status.json',state,new=False);ledger(dict(event='closed',id=RUN.name,kind=plan['kind'],recorded_at=time.time(),**state))
        publish(dict(state,run=str(RUN),dataset=str(OUT),training_admitted=False,next_action='Inspect actual completion/exit; independently audit complete data, splits, source provenance, token lengths, exact draws and overlap receipts before a model plan. Preserve active broad track.'))
    print(json.dumps(state),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['prepare']:prepare()
    elif sys.argv[1:]==['execute']:execute()
    else:raise SystemExit('prepare or execute; CPU only')
