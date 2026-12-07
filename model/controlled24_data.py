"""One bounded controlled-function data admission; no model inference."""
from collections import Counter,defaultdict
import copy
import hashlib
import importlib.metadata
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
from qiskit.quantum_info import Operator
from benchmark.capability import parse_raw
from benchmark import confirmation_overlap as overlap
from benchmark.confirmation import load as load_confirmation
from model.controlled24_math import FAMILIES,digest,qualify,expected,request
from model.scratch_numerical_data import components,ancestor_matches,checked_match
from model.scope_data23 import protected as old_protected
from model.scratch_broader_data import checked_receipt
from model.numerical_materialize21 import retained
from model.scratch_bpe import Codec
from model.scratch_semantic_source import BASE,ROOT,sha,records,append
from model.scratch_text_loader_qual import self_identity
from model.run_io import save

RUN=BASE/'runs/qc-20261118-controlled-data-001'
OUT=BASE/'datasets/scratch-controlled-20261118-v1'
PARENT=BASE/'runs/qc-20261117-scratch-iteration-023'
REPLAY=BASE/'datasets/scratch-scope-20261117-v1'
LEGACY=BASE/'datasets/legacy8k-source-7dee224d0cf959eadd5426360b5b36f38909528a/master_circuits.json'
SCOPE=BASE/'runs/qc-20261117-scope-placement-probe-001'
CELLS=[(family,n,mask) for family in FAMILIES for n in range(3 if family=='toffoli' else 2,6) for mask in range(4 if family=='toffoli' else 2)]
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
rows=lambda p:list(records(p))
rank=lambda *v:digest(['controlled24',2401,*v])


def write(path,value,new=False):
    if not save(path,value,new=new):raise OSError('Bounded publication failed: '+str(path))


def jsonl(path,values):
    with Path(path).open('x',encoding='utf8',newline='\n') as f:
        for value in values:f.write(json.dumps(value,ensure_ascii=False)+'\n')


def protected():return old_protected()+[('scope-development',SCOPE)]


def validate(p):
    for path,wanted in p['files'].items():
        if sha(path)!=wanted:raise ValueError('Frozen input changed: '+path)


def angle(rng,pi=False):
    sign='-' if rng.randrange(2) else ''
    if not pi:return sign+f'{rng.randint(1000,29000)/10000:.4f}'
    denominator=rng.choice((3,4,5,7,8,9,11));numerator=rng.randint(1,max(1,int(2.9*denominator/np.pi)))
    return sign+('' if numerator==1 else str(numerator)+'*')+'pi/'+str(denominator)


def specification(rng,cell,attempt):
    family,n,mask=cell;arity=2 if family=='toffoli' else 1;wires=rng.sample(range(n),arity+1)
    return dict(n=n,family=family,controls=sorted(wires[:arity]),values=[(mask>>i)&1 for i in range(arity)],target=wires[-1],
        angle=angle(rng,pi=bool(attempt%2)) if family in ('conditional_phase','conditional_rz') else None,
        pre=None if attempt%8==0 else [rng.randrange(n),angle(rng)],post=None if attempt%8==0 else [rng.randrange(n),angle(rng)])


def seeds():
    """Only qualified source blocks; never admit malformed legacy descriptions."""
    old=rows(REPLAY/'train.jsonl');proof=[]
    for gate,family in [('cx','conditional_x'),('cu1','conditional_phase')]:
        match=None
        pattern=(r'\bcu1\(([^)]+)\) q\[(\d+)\],q\[(\d+)\];' if gate=='cu1' else r'\bcx q\[(\d+)\],q\[(\d+)\];')
        for row in old:
            found=re.search(pattern,row['reference'])
            if found:match=row,found;break
        if match is None:raise ValueError('Existing qualified primitive absent: '+gate)
        row,m=match;theta=m.group(1) if gate=='cu1' else None;c,t=map(int,m.groups()[-2:])
        n=int(re.search(r'qreg q\[(\d+)\]',row['reference']).group(1))
        s=dict(n=n,family=family,controls=[c],values=[1],target=t,angle=theta,pre=None,post=None)
        _,_,error,_=qualify(s);proof.append(dict(family=family,source_id=row['id'],source_reference_sha256=hashlib.sha256(row['reference'].encode()).hexdigest(),block=m.group(0),matrix_error=error))
    master=read(LEGACY);ccx=next(r for r in master if r['hash']=='2291c4fcc434cff83126b537a305dd91edceffb7c94c413d90ba3b03b9c0aacf')
    _,pure,_=parse_raw(ccx['qasm']);s=dict(n=3,family='toffoli',controls=[0,1],values=[1,1],target=2,angle=None,pre=None,post=None)
    error=float(np.max(np.abs(Operator(pure).data-expected(s))))
    if len(pure.data)!=1 or error>1e-12:raise ValueError('ArchivedCCXfullblock not as specified')
    proof.append(dict(family='toffoli',source_master_hash=ccx['hash'],matrix_error=error,adaptation='Use verified coherent CCXblock under a newly explicit unitary contract; original terminal measurements are not training labels.'))
    s=dict(n=2,family='conditional_rz',controls=[0],values=[1],target=1,angle='0.731',pre=None,post=None)
    raw='OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nrz(0.731/2) q[1];\ncx q[0],q[1];\nrz(-0.731/2) q[1];\ncx q[0],q[1];\n'
    _,pure,_=parse_raw(raw);error=float(np.max(np.abs(Operator(pure).data-expected(s))))
    if error>1e-12:raise ValueError('CRZexistingprimitive derivation failed')
    proof.append(dict(family='conditional_rz',derivation='RZ(theta/2),CX,RZ(-theta/2),CX; existing supported primitives; new independent semantics.',matrix_error=error,portable_reference_error=qualify(s)[2]))
    return proof


def task(row):
    return dict(id=row['id'],group=row['group'],family=row['family'],contract='unitary',spec=dict(n=row['spec']['n'],classical=0,mapping=[]),
        prompt=row['prompt'],source_function=row['source_function'],control_cell=row['control_cell'],request_style=row['request_style'],bare=row['spec']['pre'] is None)


def prepare():
    if RUN.exists() or OUT.exists() or read(ROOT/'STATUS.json')['research']['active_iteration'] is not None:raise FileExistsError('No duplicate or competing stage')
    close=read(PARENT/'research-closeout.json')
    if close['status']!='completed-and-verified' or sha(close['verification'])!=close['verification_sha256']:raise ValueError('Verified closed23 required')
    prior=read(BASE/'runs/qc-20261116-paired-data-001/plan.json')
    ancestry=prior['ancestry']+[dict(iteration=23,train=str(REPLAY/'train.jsonl'),train_sha256=sha(REPLAY/'train.jsonl'))]
    files={str(Path(a['train'])):sha(a['train']) for a in ancestry}
    paths=[Path(__file__),ROOT/'model/controlled24_math.py',ROOT/'tests/test_controlled24_math.py',ROOT/'docs/CONTROLLED24-PROPOSAL.md',
        ROOT/'docs/THREE-DAY-TRAINING-20261118.md',REPLAY/'admission.json',LEGACY,PARENT/'plan.json',PARENT/'research-closeout.json',PARENT/'verified-evidence.json',PARENT/'checkpoint/tokenizer.json',
        ROOT/'model/scratch_numerical_data.py',ROOT/'model/scratch_broader_data.py',ROOT/'model/scratch_text_loader_qual.py',ROOT/'model/numerical_materialize21.py',ROOT/'model/scratch_bpe.py',ROOT/'model/run_io.py',ROOT/'benchmark/confirmation_overlap.py',ROOT/'benchmark/capability.py',ROOT/'benchmark/semantics.py']
    paths += [Path(v['path']) for v in prior['protected_validation']]
    paths += [directory/name for _,directory in protected() for name in ('tasks.jsonl','targets.npz')]
    hold=dict(protected())['private'];paths += [hold/'manifest.json',hold/'review.json']
    files.update({str(path):sha(path) for path in paths});window=read(ROOT/'STATUS.json')['research']['three_day_training_20261118'];now=time.time()
    p=dict(id=RUN.name,kind='controlled24-data-admission',created=now,deadline=min(now+3600,window['absolute_deadline']),artifact_bytes=2<<30,
        files=files,ancestry=ancestry,protected_validation=prior['protected_validation'],cells=CELLS,bank_per_cell=384,raw_limit_per_cell=1024,
        train_rows=64000,old_rows=40000,new_rows=24000,new_functions=8000,development_functions=384,development_rows=768,
        tokenizer=str(PARENT/'checkpoint/tokenizer.json'),tokenizer_sha256=sha(PARENT/'checkpoint/tokenizer.json'),packages=read(PARENT/'plan.json')['packages'],
        model_calls=0,optimizer_updates=0,private_model_calls=0,
        decision='Fixed36x384qualified candidate bank;whole behavior grouping/protected+ancestry exclusions before hash split. Exact40k replay+8kfunctions x3views;384devfunctions x2views. Fail quota/shape/semantic/overlap disagreement;no expansion,NN ortruncation.')
    RUN.mkdir();write(RUN/'plan.json',p,new=True);append(dict(event='planned',**p));print(json.dumps(dict(status='prepared',plan_sha256=sha(RUN/'plan.json'),deadline=p['deadline'])),flush=True)


def execute():
    p=read(RUN/'plan.json')
    if OUT.exists() or (RUN/'status.json').exists() or read(ROOT/'STATUS.json')['research']['active_iteration'] is not None:raise FileExistsError('No retry or competing work')
    validate(p)
    if any(importlib.metadata.version(k)!=v for k,v in p['packages'].items()):raise ValueError('Pinned runtime changed')
    start=time.time();state=dict(status='running',phase='source-semantics',started=start,model_calls=0,optimizer_updates=0,private_model_calls=0)
    write(RUN/'process-identity.json',self_identity(),new=True);write(RUN/'status.json',state,new=True);append(dict(event='running',id=RUN.name,kind=p['kind'],**state))
    root=read(ROOT/'STATUS.json');root['research'].update(active_iteration=RUN.name,phase='controlled24-data-running');write(ROOT/'STATUS.json',root)
    def check():
        if time.time()>=p['deadline']:raise TimeoutError('Original3600second data budget')
        if (ROOT/'STOP').exists() or (RUN/'STOP').exists():raise InterruptedError('STOP')
        if shutil.disk_usage(BASE).free<23<<30:raise OSError('20GiBfloor plus allowance')
        if sum(f.stat().st_size for d in (RUN,OUT) if d.exists() for f in d.rglob('*') if f.is_file())>p['artifact_bytes']:raise OSError('2GiBartifact bound')
    def record(**values):state.update(**values);write(RUN/'status.json',state)
    try:
        check();OUT.mkdir();write(RUN/'seed-semantics.json',seeds(),new=True)
        load_confirmation(dict(protected())['private'],reviewed=True)
        indexes={}
        for name,directory in protected():
            with np.load(directory/'targets.npz',allow_pickle=False) as bank:indexes[name]=overlap.BehaviorIndex(rows(directory/'tasks.jsonl'),{k:bank[k] for k in bank.files})
        rng=random.Random(2401);candidates=[];targets={};statistics=Counter();global_seen=set()
        for cell in CELLS:
            local=[];seen=set()
            for attempt in range(1024):
                check();s=specification(rng,cell,attempt);raw,target,error,key=qualify(s);statistics['raw_candidates']+=1
                if key in seen:statistics['duplicate_in_cell']+=1;continue
                seen.add(key);ident='ctrl24-candidate-'+digest(s)
                local.append(dict(id=ident,group='ctrl24-behavior-'+key,family=s['family'],contract='unitary',spec=s,reference=raw,control_cell=list(cell),matrix_error=error))
                targets[ident]=target
                if len(local)==384:break
            if len(local)!=384:raise ValueError('Finite pre-exclusion candidate quota failed: '+str(cell))
            candidates+=local;record(phase='candidate-bank',cell=cell,qualified=len(candidates),raw_candidates=statistics['raw_candidates'])
        jsonl(RUN/'candidate-bank.jsonl',candidates);np.savez_compressed(RUN/'candidate-targets.npz',**targets)
        index=overlap.BehaviorIndex([dict(id=r['id'],group=r['group'],contract='unitary',spec=dict(n=r['spec']['n'],classical=0,mapping=[])) for r in candidates],targets)
        record(phase='behavior-linking');linked=components(candidates,index,check)
        record(phase='ancestry-scan');known,ancestry=ancestor_matches(p,index,check,record)
        blocked=set(known)
        for i,r in enumerate(candidates):
            if i%100==0:check();record(phase='protected-candidate-scan',scanned=i)
            for name,guard in indexes.items():
                reason,hits=checked_match(guard,r['reference'])
                if hits:blocked.add(r['id']);statistics[name+'_excluded']+=1
        groups=defaultdict(list)
        for r in candidates:groups[linked[r['id']]].append(r)
        cells=defaultdict(list);dispositions=[]
        for group,values in groups.items():
            contaminated=any(r['id'] in blocked for r in values);representative=min(values,key=lambda r:rank('representative',r['id']))
            if not contaminated:cells[tuple(representative['control_cell'])].append(dict(representative,group='ctrl24-function-'+digest(sorted(r['id'] for r in values))))
            for r in values:dispositions.append(dict(id=r['id'],component=group,excluded=contaminated,representative=r is representative))
        training=[];development=[];availability={}
        for cell in CELLS:
            bank=sorted(cells[cell],key=lambda r:rank('split',r['id']));count=250 if cell[0]!='toffoli' else (167 if CELLS.index(cell)-24<8 else 166);dev=12 if cell[0]!='toffoli' else 8
            availability[str(cell)]=len(bank)
            if len(bank)<count+dev:raise ValueError('Clean finite quota failed: '+str(cell))
            development += [dict(r,split='development') for r in bank[:dev]];training += [dict(r,split='train') for r in bank[dev:dev+count]]
        if len(training)!=8000 or len(development)!=384:raise ValueError('Exact function split differs')
        jsonl(OUT/'canonical-training.jsonl',training);jsonl(OUT/'canonical-development.jsonl',development);jsonl(RUN/'candidate-dispositions.jsonl',dispositions)
        write(RUN/'ancestry-scan.json',dict(known=sorted(known),summary=ancestry),new=True)
        codec=Codec(p['tokenizer'],p['tokenizer_sha256']);new=[];devrows=[];devtargets={};lengths={};maximum=Counter()
        for split,functions,styles in [('train',training,(0,1,2)),('development',development,(0,2))]:
            for i,source in enumerate(functions):
                if i%100==0:check();record(phase='render',split=split,functions=i)
                for style in styles:
                    prompt=request(source['spec'],style,heldout=split=='development');ident='ctrl24-'+split+'-'+digest([source['id'],style,prompt])
                    row=dict(source,id=ident,source_function=source['id'],prompt=prompt,request_style=style,joint_pool='control24_new')
                    prefix,labels=codec.encode_example(prompt,row['reference']);lengths[ident]=dict(prefix=len(prefix),target=len(labels),complete=len(prefix)+len(labels))
                    if len(prefix)+len(labels)>1152 or (split=='development' and len(prefix)>781):raise ValueError('New complete context exceeds existing qualification;no drop')
                    for key,value in lengths[ident].items():maximum[split+'_'+key]=max(maximum[split+'_'+key],value)
                    if split=='train':new.append(row)
                    else:devrows.append(row);devtargets[ident]=targets[source['id']]
        replay=rows(REPLAY/'train.jsonl');corpus=replay+new
        if len(replay)!=40000 or len(new)!=24000 or len(corpus)!=64000 or len(devrows)!=768:raise ValueError('Exact row denominators differ')
        for i,row in enumerate(replay):
            if i%100==0:check()
            prefix,labels=codec.encode_example(row['prompt'],row['reference']);lengths[row['id']]=dict(prefix=len(prefix),target=len(labels),complete=len(prefix)+len(labels))
            if len(prefix)+len(labels)>1152:raise ValueError('Old replay shape changed')
            for key,value in lengths[row['id']].items():maximum['train_'+key]=max(maximum['train_'+key],value)
        old_order=sorted((r['id'] for r in replay),key=lambda ident:rank('old-order',ident));byfunction=defaultdict(list)
        for row in new:byfunction[row['source_function']].append(row)
        function_order=sorted(byfunction,key=lambda ident:rank('new-order',ident));new_order=[]
        for turn in range(3):
            for i,ident in enumerate(function_order):new_order.append(byfunction[ident][(turn+i)%3]['id'])
        order=[ident for step in range(4000) for ident in old_order[step*10:step*10+10]+new_order[step*6:step*6+6]]
        byid={r['id']:r for r in corpus};updates=[]
        if len(order)!=64000 or len(set(order))!=64000 or len(byid)!=64000 or set(order)!=set(byid):raise ValueError('Every row once required')
        for step in range(4000):
            ids=order[step*16:(step+1)*16];kept=[ident for ident in ids if retained(byid[ident])]
            updates.append(dict(step=step+1,ids=ids,supervised_tokens=sum(lengths[k]['target'] for k in ids),retention_examples=len(kept),retention_supervised_tokens=sum(lengths[k]['target'] for k in kept),reference_forward_examples=16,reference_forward_tokens=sum(lengths[k]['complete'] for k in ids),reference_padded_tokens=18432))
        exposure={key:sum(u[key] for u in updates) for key in updates[0] if key not in ('step','ids')}
        if exposure['retention_examples']!=1200:raise ValueError('Old retention cohort changed')
        jsonl(OUT/'train.jsonl',corpus);jsonl(OUT/'schedule.jsonl',order);jsonl(OUT/'updates.jsonl',updates);write(OUT/'lengths.json',lengths,new=True)
        d=OUT/'development';d.mkdir();jsonl(d/'validation.jsonl',devrows);jsonl(d/'tasks.jsonl',[task(r) for r in devrows]);jsonl(d/'prompts.jsonl',[dict(id=r['id'],prompt=r['prompt']) for r in devrows]);np.savez_compressed(d/'targets.npz',**devtargets)
        receipts={};sources=[dict(name='training',path=str(OUT/'train.jsonl'),sha256=sha(OUT/'train.jsonl')),dict(name='new-development',path=str(d/'validation.jsonl'),sha256=sha(d/'validation.jsonl'))]
        for name,directory in protected()+[('new-development',d)]:
            check();record(phase='materialized-overlap',bank=name);receipt=overlap.audit(directory,sources[:1] if name=='new-development' else sources)
            if not checked_receipt(receipt):raise ValueError('Materialized overlap or unsupported reference: '+name)
            write(OUT/(name+'-overlap.json'),receipt,new=True);receipts[name]=sha(OUT/(name+'-overlap.json'))
        validate(p);check();report=dict(status='verified-materialization',seconds=time.time()-start,rows=64000,replay_rows=40000,new_rows=24000,new_functions=8000,development_rows=768,development_functions=384,native_maxima=dict(maximum),exposure=exposure,cell_availability=availability,statistics=dict(statistics),ancestry=ancestry,receipts=receipts,model_calls=0,optimizer_updates=0,private_model_calls=0,
            files={str(f.relative_to(OUT)):sha(f) for f in OUT.rglob('*') if f.is_file()},evidence={f.name:sha(f) for f in RUN.iterdir() if f.is_file() and f.name in ('candidate-bank.jsonl','candidate-targets.npz','candidate-dispositions.jsonl','ancestry-scan.json','seed-semantics.json')})
        write(OUT/'admission.json',report,new=True);write(RUN/'report.json',report,new=True);state.update(status='completed',seconds=time.time()-start,phase='awaiting-independent-audit',report_sha256=sha(RUN/'report.json'))
    except BaseException as error:
        state.update(status='failed',seconds=time.time()-start,error=repr(error));(RUN/'failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
    finally:
        write(RUN/'status.json',state);append(dict(event='closed',id=RUN.name,kind=p['kind'],recorded_at=time.time(),**state))
        root=read(ROOT/'STATUS.json');root['research'].update(active_iteration=None,phase='controlled24-data-'+state['status']);write(ROOT/'STATUS.json',root)
    print(json.dumps(state),flush=True)


if __name__=='__main__':{'prepare':prepare,'execute':execute}[sys.argv[1]]()
