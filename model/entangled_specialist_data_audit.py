"""Independent CPU admission of completed state data; zero neural calls."""
from collections import Counter
import cmath
import json
import math
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np
from qiskit.quantum_info import Statevector
from benchmark.capability import parse_raw
from model.entangled_specialist_data import OUT, RUN as PREP, SOURCE, TOKENIZER, TOKENIZER_SHA, banks
from model.entangled_specialist_spec import phase, readback, canonical
from model.normalized_pipeline_001 import BASE, ROOT, read, rows, save, sha, ledger
from model.scratch_bpe import Codec

RUN=BASE/'runs/qc-20261120-entangled-data-audit-001'


def expected(spec):
    # Recover indices by explicit little-endian bit accumulation, not the generator's int parser.
    state=np.zeros(2**spec['n'],complex)
    first=sum((ch=='1')*2**i for i,ch in enumerate(reversed(spec['a'])))
    second=sum((ch=='1')*2**i for i,ch in enumerate(reversed(spec['b'])))
    state[first]=math.sqrt(.5);state[second]=cmath.rect(math.sqrt(.5),phase(spec['phase']))
    return state


def error(actual,wanted):
    pivot=next(i for i,x in enumerate(wanted) if abs(x)>1e-12)
    ratio=actual[pivot]/wanted[pivot]
    if abs(ratio)<1e-15:return float('inf')
    return float(np.max(abs(actual-wanted*ratio/abs(ratio))))


def prepare():
    if RUN.exists():raise FileExistsError('Preserve every audit attempt')
    status=read(PREP/'status.json')
    if status['status']!='completed':raise ValueError('Complete preparation and actual worker exit required')
    inputs=[PREP/'plan.json',PREP/'preparation-result.json',PREP/'source-audit.json',PREP/'compatible-source-groups.jsonl',PREP/'frozen-strata.json',OUT/'manifest.json',SOURCE,TOKENIZER,Path(__file__),ROOT/'model/entangled_specialist_score.py',ROOT/'tests/test_entangled_specialist_score.py']
    manifest=read(OUT/'manifest.json');inputs += [OUT/name for name in manifest['files']]
    inputs += [Path(v['path']) for v in manifest['overlap_receipts'].values()]
    for _,directory in banks():inputs += [directory/'tasks.jsonl',directory/'targets.npz']
    RUN.mkdir();now=time.time()
    plan=dict(id=RUN.name,kind='specialist-data-independent-audit',created=now,deadline=now+1800,artifact_bytes=16777216,model_calls=0,optimizer_updates=0,private_model_calls=0,GPU_use=False,files={str(p):sha(p) for p in dict.fromkeys(inputs)},decision='Require exact source joins, independent state/reference/target checks, native lengths, original ancestry exclusions, complete split quotas and exact two-pass exposure. No model or GPU work.')
    assert save(RUN/'plan.json',plan,new=True);ledger(dict(plan,event='planned',status='prepared'))
    print(json.dumps(dict(plan=str(RUN/'plan.json'),deadline=plan['deadline'])),flush=True)


def execute():
    plan=read(RUN/'plan.json')
    if (RUN/'status.json').exists():raise FileExistsError('No audit retry')
    for p,h in plan['files'].items():
        if sha(p)!=h:raise ValueError('Frozen audit input changed: '+p)
    state=dict(status='running',started=time.time(),pid=__import__('os').getpid(),model_calls=0,optimizer_updates=0,private_model_calls=0)
    assert save(RUN/'status.json',state,new=True);ledger(dict(event='running',id=RUN.name,kind=plan['kind'],recorded_at=time.time(),**state))
    def check():
        if time.time()>=plan['deadline']:raise TimeoutError('1800-second audit bound')
        if (RUN/'STOP').exists() or (ROOT/'STOP').exists():raise InterruptedError('STOP')
        if shutil.disk_usage(BASE).free<20*(1<<30):raise OSError('20GiB free floor')
    try:
        manifest=read(OUT/'manifest.json');codec=Codec(TOKENIZER,TOKENIZER_SHA)
        protected_links=set()
        for _,directory in banks():
            for t in rows(directory/'tasks.jsonl'):
                protected_links.update(t.get(k) for k in ('id','group','source_core') if t.get(k))
        originals={r['id']:r for r in rows(SOURCE) if r.get('family') in ('ghz','entanglement')}
        seen=set();allgroups={};lengths={};maxima=Counter();reuse=0;maxerror=0.;counts={};coverage={}
        views=dict(train=[0,1,2,3],development=[0,1,4,5],confirmation=[6,7])
        for split,groupcount in [('train',20000),('development',200),('confirmation',400)]:
            groups=list(rows(OUT/split/'groups.jsonl'));material=list(rows(OUT/split/'validation.jsonl'));prompts=list(rows(OUT/split/'prompts.jsonl'))
            if len(groups)!=groupcount or len(material)!=groupcount*len(views[split]) or len(prompts)!=len(material):raise ValueError('Complete group/view denominator differs')
            if len({r['id'] for r in material})!=len(material):raise ValueError('Duplicate raw request ID')
            bygroup={g['id']:g for g in groups};widths=Counter();anchors=Counter();cohort=Counter()
            for i,g in enumerate(groups):
                if i%100==0:check()
                c=canonical(g['spec'])
                if c in seen:raise ValueError('Cross-split numerical group collision')
                seen.add(c);widths[g['spec']['n']]+=1;anchors[g['spec']['n']]+=g['spec']['phase'] in ('0','pi/2','pi','-pi/2')
                full,pure,mapping=parse_raw(g['reference']);want=expected(g['spec']);err=error(Statevector.from_instruction(pure).data,want);maxerror=max(maxerror,err)
                if err>1e-10 or full.num_qubits!=g['spec']['n'] or full.num_clbits or mapping:raise ValueError('Independent target/reference/resources disagree')
                if g['source']=='historical-compatible':
                    reuse+=1;source=g['historical_source'];raw=originals[source['source_id']]
                    if split!='train' or raw['reference']!=g['reference'] or raw['group']!=source['source_group'] or raw['split']!='train':raise ValueError('Historical source provenance differs')
                    if any(source.get(k) in protected_links for k in ('source_id','source_group','source_core') if source.get(k)):raise ValueError('Protected source identifier/group ancestry')
                for feature,value in g['features'].items():cohort[feature+':'+str(value)]+=1
            strata=read(PREP/'frozen-strata.json')['strata'][split]
            for n in range(2,6):
                if widths[n]!=groupcount//4 or anchors[n]!=strata[str(n)]['anchors']:raise ValueError('Frozen width/anchor allocation differs')
            allgroups[split]=groups;coverage[split]=dict(cohort)
            if split!='train':
                tasks={r['id']:r for r in rows(OUT/split/'tasks.jsonl')}
                with np.load(OUT/split/'targets.npz',allow_pickle=False) as z:
                    if set(z.files)!=set(tasks) or set(tasks)!={r['id'] for r in material}:raise ValueError('Exact evaluator target IDs differ')
                    for r in material:
                        if error(z[r['id']],expected(r['spec']))>1e-12:raise ValueError('Stored target differs from independent amplitudes')
            observed_views={g['id']:[] for g in groups}
            for i,(r,prompt) in enumerate(zip(material,prompts,strict=True)):
                if i%500==0:check()
                group=bygroup[r['group']]
                observed_views[r['group']].append(r['style'])
                if r['spec']!=group['spec'] or r['reference']!=group['reference'] or r['features']!=group['features']:raise ValueError('View changes group target')
                if prompt!={'id':r['id'],'prompt':r['prompt']}:raise ValueError('Prompt-only export differs')
                if canonical(readback(r['prompt']))!=canonical(r['spec']):raise ValueError('Prompt changes mathematical goal')
                a,b=codec.encode_example(r['prompt'],r['reference']);lengths[r['id']]=(len(a),len(b))
                for label,value in [('prefix',len(a)),('target',len(b)),('complete',len(a)+len(b))]:maxima[split+':'+label]=max(maxima[split+':'+label],value)
                if len(a)+len(b)>896:raise ValueError('Overlength row, no silent truncation')
            for g in groups:
                if sorted(observed_views[g['id']])!=views[split]:raise ValueError('Missing/changed wording view')
            counts[split]=dict(groups=len(groups),requests=len(material),widths=dict(widths),anchors=sum(anchors.values()))
        # train.jsonl is byte-identical to the training views, with no evaluator-only data.
        if sha(OUT/'train.jsonl')!=sha(OUT/'train/validation.jsonl'):raise ValueError('Actual training corpus differs')
        order=list(rows(OUT/'schedule.jsonl'));ids=[r['id'] for r in rows(OUT/'train.jsonl')];actual=Counter(r['id'] for r in order)
        if len(order)!=160000 or actual!=Counter({k:2 for k in ids}):raise ValueError('Every training row needs exactly two exposures')
        for epoch in range(2):
            part=order[epoch*80000:(epoch+1)*80000]
            if {r['id'] for r in part}!=set(ids) or any(r['epoch']!=epoch or r['index']!=epoch*80000+i for i,r in enumerate(part)):raise ValueError('Exact two-pass indexed schedule differs')
        exposure=read(OUT/'exposure.json')
        if exposure['supervised_tokens']!=sum(lengths[r['id']][1] for r in order) or exposure['native_tokens']!=sum(sum(lengths[r['id']]) for r in order) or exposure['padded_tokens']!=160000*896:raise ValueError('Exact native/supervised/padded exposure differs')
        if dict(maxima)!=manifest['maximum_tokens'] or reuse!=manifest['historical_groups_reused'] or coverage!=manifest['coverage']:raise ValueError('Aggregate preparation metrics differ')
        for name,receipt in manifest['overlap_receipts'].items():
            value=read(receipt['path'])
            if sha(receipt['path'])!=receipt['sha256'] or value['all_matching_cases'] or len(value['sources'])!=1:raise ValueError('Dirty or changed overlap receipt')
            source=value['sources'][0]
            if source['sha256']!=sha(OUT/'train.jsonl') or source['rows']!=80000 or source['rows_by_check']!={'checked_static_reference':80000}:raise ValueError('Every actual materialized row must be checked')
        for p,h in plan['files'].items():
            if sha(p)!=h:raise ValueError('Audit input changed during verification')
        result=dict(status='completed',training_admitted=True,counts=counts,historical_groups_reused=reuse,independent_reference_checks=20600,all_view_prompt_readbacks=81600,maximum_independent_reference_error=maxerror,maximum_tokens=dict(maxima),exposure=exposure,full_materialized_overlap_banks=len(manifest['overlap_receipts']),source_manifest_sha256=sha(OUT/'manifest.json'),all_data_file_sha256=manifest['files'],model_calls=0,optimizer_updates=0,private_model_calls=0,elapsed=time.time()-state['started'])
        assert save(RUN/'verified-evidence.json',result,new=True);assert save(OUT/'admission.json',dict(result,verification=str(RUN/'verified-evidence.json'),verification_sha256=sha(RUN/'verified-evidence.json')),new=True)
        state.update(status='completed',training_admitted=True,elapsed=result['elapsed'],verification_sha256=sha(RUN/'verified-evidence.json'))
    except BaseException as exc:
        state.update(status='failed',error=repr(exc),elapsed=time.time()-state['started']);save(RUN/'failure.json',dict(error=repr(exc),traceback=traceback.format_exc()),new=True);raise
    finally:
        assert save(RUN/'status.json',state);ledger(dict(event='closed',id=RUN.name,kind=plan['kind'],recorded_at=time.time(),**state))
        status=read(ROOT/'STATUS.json');status['research']['entangled_specialist_data_audit_001']=dict(state,run=str(RUN),dataset=str(OUT));assert save(ROOT/'STATUS.json',status)
    print(json.dumps(state),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['prepare']:prepare()
    elif sys.argv[1:]==['execute']:execute()
    else:raise SystemExit('prepare or execute; zero neural calls')
