"""Materialize existing32k plus8k sentence-placement views; zero neural calls."""
from collections import Counter
import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
import time
import traceback

from benchmark import confirmation_overlap as overlap
from model.scratch_bpe import Codec
from model.scratch_semantic_source import BASE, ROOT, sha, append
from model.scratch_numerical_data import releases
from model.scratch_broader_data import checked_receipt
from model.numerical_materialize21 import retained
from model.scope_placement_probe23 import moved, read, rows, write

RUN = BASE / 'runs/qc-20261117-scope-data-001'
OUT = BASE / 'datasets/scratch-scope-20261117-v1'
OLD = BASE / 'datasets/scratch-paired-20261116-v1'
OLD_RUN = BASE / 'runs/qc-20261116-paired-data-001'
PROBE = BASE / 'runs/qc-20261117-scope-placement-probe-001'
PARENT = BASE / 'runs/qc-20261116-scratch-iteration-022'


def jsonl(path, values):
    with Path(path).open('x', encoding='utf8', newline='\n') as stream:
        for value in values: stream.write(json.dumps(value, ensure_ascii=False) + '\n')


def protected():
    return releases() + [('original-numerical-development', BASE / 'datasets/scratch-numerical-20261116-v1/development'),
                         ('paired-development', OLD / 'development')]


def validate(plan):
    for path, wanted in plan['files'].items():
        if sha(path) != wanted: raise ValueError('Frozen input changed: ' + path)


def rank(kind, ident):
    return hashlib.sha256(('scope23|2301|' + kind + '|' + ident).encode()).hexdigest()


def material(codec, check):
    original = rows(OLD / 'train.jsonl'); additions = []; provenance = []
    if len(original) != 32000: raise ValueError('All32k original rows required')
    full = [r for r in original if r.get('joint_pool') == 'paired22_new' and r['pair_view'] in ('base-full', 'alternate-full')]
    if len(full) != 8000 or len({r['source_function'] for r in full}) != 4000: raise ValueError('Exactly8k full training views required')
    for i, source in enumerate(full):
        if i % 100 == 0: check()
        row = copy.deepcopy(source); row['prompt'] = moved(source['prompt'], source['spec']['n'])
        before, after = codec.encode_prompt(source['prompt']), codec.encode_prompt(row['prompt'])
        if len(before) != len(after) or Counter(before) != Counter(after): raise ValueError('Sentence move changes native contents/length')
        row.update(id='scope23-moved-' + hashlib.sha256(source['id'].encode()).hexdigest(),
                   joint_pool='scope23_moved', scope23_source_id=source['id'], scope23_placement='after')
        additions.append(row); provenance.append(dict(id=row['id'], source_id=source['id'], source_group=source['group'],
            source_function=source['source_function'], numeric_source=source['numeric_source'], pair_view=source['pair_view']))
    # Stratify moved stream across width/count/cohort before hash-ranked round robin.
    cells = {}
    for row in additions:
        key=(row['spec']['n'], len(row['spec']['ops']), row['numeric_source'], row['pair_view'])
        cells.setdefault(key, []).append(row)
    for values in cells.values(): values.sort(key=lambda r: rank('moved', r['id']))
    moved_order=[]
    for i in range(max(map(len, cells.values()))):
        for key in sorted(cells):
            if i < len(cells[key]): moved_order.append(cells[key][i]['id'])
    old_order = sorted((r['id'] for r in original), key=lambda ident: rank('original', ident))
    order=[]; a=b=0
    for step in range(2500):
        old_count = 12 if step % 5 == 4 else 13; new_count=16-old_count
        order.extend(old_order[a:a+old_count] + moved_order[b:b+new_count]);a+=old_count;b+=new_count
    corpus=original+additions
    if a!=32000 or b!=8000 or len(order)!=40000 or len(set(order))!=40000 or set(order)!={r['id'] for r in corpus}: raise ValueError('Exact one-pass exposure/order failed')
    return corpus, provenance, order


def layout(corpus, order, codec, check):
    lengths={};maxima=Counter(); byid={r['id']:r for r in corpus}
    for i,row in enumerate(corpus):
        if i%100==0:check()
        prefix,labels=codec.encode_example(row['prompt'],row['reference'])
        observed=dict(prefix=len(prefix),target=len(labels),complete=len(prefix)+len(labels))
        lengths[row['id']]=observed
        for key,value in observed.items():maxima[key]=max(maxima[key],value)
    if maxima['complete']>1152:raise ValueError('Actual shape exceeds qualification; no truncation')
    updates=[]
    for step in range(2500):
        ids=order[step*16:(step+1)*16];kept=[k for k in ids if retained(byid[k])]
        counts=Counter('moved' if byid[k]['joint_pool']=='scope23_moved' else 'original' for k in ids)
        if counts!=dict(original=12 if step%5==4 else 13,moved=4 if step%5==4 else 3):raise ValueError('Fixed batch mixture differs')
        updates.append(dict(step=step+1,ids=ids,supervised_tokens=sum(lengths[k]['target'] for k in ids),
            retention_examples=len(kept),retention_supervised_tokens=sum(lengths[k]['target'] for k in kept),
            reference_forward_examples=16,reference_forward_tokens=sum(lengths[k]['complete'] for k in ids),reference_padded_tokens=18432))
    totals={k:sum(u[k] for u in updates) for k in updates[0] if k not in ('step','ids')}
    if totals['retention_examples']!=1200:raise ValueError('Old retention cohort changed')
    return lengths,dict(maxima),updates,totals


def prepare():
    if RUN.exists() or OUT.exists() or read(ROOT/'STATUS.json')['research']['active_iteration'] is not None:raise FileExistsError('No duplicate data stage')
    for run in (OLD_RUN,PROBE,PARENT):
        closed=read(run/'research-closeout.json')
        if closed['status']!='completed-and-verified' or sha(Path(closed['verification']))!=closed['verification_sha256']:raise ValueError('Verified closed dependency required')
    original=read(OLD/'admission.json')
    for name,wanted in original['files'].items():
        if sha(OLD/name)!=wanted:raise ValueError('Original admitted file changed')
    paths=[Path(__file__),ROOT/'model/scope_placement_probe23.py',ROOT/'docs/SCRATCH-ITERATION-023-PROPOSAL.md',
           ROOT/'model/scratch_numerical_data.py',ROOT/'model/scratch_broader_data.py',ROOT/'model/numerical_materialize21.py',
           ROOT/'model/scratch_bpe.py',ROOT/'model/run_io.py',ROOT/'benchmark/confirmation_overlap.py',ROOT/'benchmark/capability.py',ROOT/'benchmark/semantics.py',
           OLD/'admission.json',OLD/'train.jsonl',OLD/'lengths.json',PARENT/'plan.json',PARENT/'checkpoint/tokenizer.json']
    paths += [run/name for run in (OLD_RUN,PROBE,PARENT) for name in ('research-closeout.json','verified-evidence.json')]
    paths += [directory/name for _,directory in protected() for name in ('tasks.jsonl','targets.npz')]
    # Pin reviewed private revision without exporting its questions into the corpus.
    hold=dict(protected())['private']; paths += [hold/'manifest.json',hold/'review.json']
    if sha(hold/'manifest.json')!='12e0947c160ef24ce3f89df97cebad441726a4b5383543907609125d23a244d8' or sha(hold/'review.json')!='175864936e1796053e775272330e0d6a580104d8ed7406865e2213d72e0ba6ff':raise ValueError('Private reviewed revision changed')
    now=time.time();p=dict(id=RUN.name,kind='scope23-data',created=now,deadline=now+1800,artifact_bytes=1<<30,
        files={str(path):sha(path) for path in paths},packages=read(PARENT/'plan.json')['packages'],
        tokenizer=str(PARENT/'checkpoint/tokenizer.json'),tokenizer_sha256=sha(PARENT/'checkpoint/tokenizer.json'),
        rows=40000,original_rows=32000,moved_rows=8000,updates=2500,model_calls=0,optimizer_updates=0,private_model_calls=0,
        hypothesis='Counterbalance scope placement while preserving every prior training row and its target.',
        decision='Admit only exact40k preservation/reconstruction,unchanged native length/tokenmultiset,gold targets,clean fresh seven overlap banks,<=1152 complete tokens,and exact2500batch exposure. No model run in data stage.')
    RUN.mkdir();write(RUN/'plan.json',p,new=True);append(dict(event='planned',**p));print(json.dumps(dict(status='prepared',plan_sha256=sha(RUN/'plan.json'))),flush=True)


def execute():
    p=read(RUN/'plan.json')
    if OUT.exists() or (RUN/'status.json').exists() or read(ROOT/'STATUS.json')['research']['active_iteration'] is not None:raise FileExistsError('No retry or competing stage')
    validate(p)
    for key,value in p['packages'].items():
        if importlib.metadata.version(key)!=value:raise ValueError('Pinned runtime changed')
    from model.scratch_text_loader_qual import self_identity
    write(RUN/'worker-identity.json',self_identity(),new=True)
    start=time.time();state=dict(status='running',started=start,phase='materialize',model_calls=0,optimizer_updates=0,private_model_calls=0)
    write(RUN/'status.json',state,new=True);append(dict(event='running',id=RUN.name,kind=p['kind'],**state))
    root=read(ROOT/'STATUS.json');root['research'].update(active_iteration=RUN.name,phase='scope23-data-running');write(ROOT/'STATUS.json',root)
    def check():
        if time.time()>=p['deadline']:raise TimeoutError('Original1800second data deadline')
        if (ROOT/'STOP').exists() or (RUN/'STOP').exists():raise InterruptedError('STOP')
        if shutil.disk_usage(BASE).free<21<<30:raise OSError('20GiBfloor plus allowance')
        if sum(f.stat().st_size for d in (RUN,OUT) if d.exists() for f in d.rglob('*') if f.is_file())>p['artifact_bytes']:raise OSError('1GiBbound')
    try:
        check();OUT.mkdir();codec=Codec(p['tokenizer'],p['tokenizer_sha256'])
        corpus,provenance,order=material(codec,check);lengths,maxima,updates,totals=layout(corpus,order,codec,check)
        jsonl(OUT/'train.jsonl',corpus);jsonl(OUT/'added-provenance.jsonl',provenance);jsonl(OUT/'schedule.jsonl',order);jsonl(OUT/'updates.jsonl',updates);write(OUT/'lengths.json',lengths,new=True)
        receipts={};sources=[dict(name='scope23-training',path=str(OUT/'train.jsonl'),sha256=sha(OUT/'train.jsonl'))]
        for name,directory in protected():
            check();state.update(phase='fresh-overlap',bank=name);write(RUN/'status.json',state)
            receipt=overlap.audit(directory,sources)
            if not checked_receipt(receipt):raise ValueError('Materialized overlap or unsupported row: '+name)
            write(OUT/(name+'-overlap.json'),receipt,new=True);receipts[name]=sha(OUT/(name+'-overlap.json'))
        validate(p);check()
        report=dict(status='verified-materialization',rows=40000,original_rows=32000,moved_rows=8000,moved_functions=4000,
            original_train_sha256=sha(OLD/'train.jsonl'),native_maxima=maxima,actual_exposure=totals,receipts=receipts,
            files={str(path.relative_to(OUT)):sha(path) for path in OUT.iterdir() if path.is_file()},
            seconds=time.time()-start,model_calls=0,optimizer_updates=0,private_model_calls=0,
            limitation='Same inherited training functions and targets; added placement views supply no new semantic families. Pending independent post-exit audit before training admission.')
        write(OUT/'admission.json',report,new=True);write(RUN/'report.json',report,new=True)
        state.update(status='completed',phase='awaiting-independent-audit',seconds=time.time()-start,report_sha256=sha(RUN/'report.json'))
    except BaseException as error:
        state.update(status='failed',seconds=time.time()-start,error=repr(error));(RUN/'failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
    finally:
        write(RUN/'status.json',state);append(dict(event='closed',id=RUN.name,kind=p['kind'],recorded_at=time.time(),**state))
        root=read(ROOT/'STATUS.json');root['research'].update(active_iteration=None,phase='scope23-data-'+state['status']);write(ROOT/'STATUS.json',root)
    print(json.dumps(state),flush=True)


if __name__=='__main__':
    {'prepare':prepare,'execute':execute}[sys.argv[1]]()
