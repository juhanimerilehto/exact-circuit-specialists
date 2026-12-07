"""One bounded source-preserving prefix-view materialization/admission; no NN."""
from collections import Counter, defaultdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from model.scratch_semantic_source import BASE, ROOT, sha, records, append
from model.scratch_goal_fit_probe import read, write_rows, SOURCE
from model.scratch_goal_data import PUBLIC, HOLD, PRIOR
from model.scratch_broader_data import checked_receipt
from model.scratch_bpe import Codec
from model.run_io import save

RUN = BASE / 'runs/qc-20261116-prefix-data-001'
OUT = BASE / 'datasets/scratch-prefix-20261116-v1'
ORIGINAL = BASE / 'datasets/scratch-goal-20261116-v1'
DATA_SOURCE = BASE / 'runs/qc-20261116-goal-data-001'
ROLE = BASE / 'runs/qc-20261116-scratch19-instruction-role-probe-001'
SHORT = 'Return only complete OpenQASM 2.0. Use exactly the numbers of qubits and classical bits requested below.'
OFFSETS = (1, 4, 8, 16, 32, 64, 128, 237)
REPLAY = {'narrow', 'long', 'procedural'}


def desired_view(update, slot):
    if (update + slot // 2) % 2 == 0: return 'exact'
    return 'policy' if (update // 2 + slot // 2) % 2 == 0 else 'whitespace'


def whitespace_table(codec):
    result = {}
    for count in range(1, 2049):
        text = '\n' * count
        n = len(codec.tokenizer.encode(text, add_special_tokens=False).ids)
        if n <= 237: result.setdefault(n, text)
    if not all(n in result for n in OFFSETS): raise ValueError('Fixed whitespace offsets not representable')
    return result


def augmented(row, kind, update, slot, codec, policies, white, base_lengths):
    """Return a new view or a disclosed exact fallback; never mutate source."""
    if kind == 'exact': return row, None
    digest = hashlib.sha256(f'2020|{row["id"]}|{update}|{slot}'.encode()).hexdigest()
    choice = int(digest[:16], 16); headroom = 1152 - sum(base_lengths)
    if kind == 'policy':
        candidates = [('policy_short', policies['short'])] if choice % 4 == 0 else [('policy_full', policies['full']), ('policy_short', policies['short'])]
    else:
        options = [n for n in OFFSETS if n <= headroom]
        candidates = [('whitespace', white[options[choice % len(options)]])] if options else []
    for view, prefix in candidates:
        prompt = prefix + row['prompt']; p, t = codec.encode_example(prompt, row['reference'])
        if len(p) + len(t) > 1152: continue
        ident = 'p20-' + hashlib.sha256((row['id'] + '\0' + prefix).encode()).hexdigest()
        return dict(row, id=ident, prompt=prompt, prefix20_view=view, prefix20_source_row_id=row['id'],
            prefix20_prefix=prefix, prefix20_source_prompt_sha256=hashlib.sha256(row['prompt'].encode()).hexdigest()), None
    return row, 'no-compatible-' + kind + '-prefix-fits'


def derive(codec, source, source_order, policies, check=lambda: None):
    byid = {r['id']: r for r in source}; white = whitespace_table(codec); lengths = {}; derived = {}
    for index, row in enumerate(source):
        if index % 250 == 0: check()
        if 'prefix20_view' in row: raise ValueError('Source already transformed')
        p, t = codec.encode_example(row['prompt'], row['reference']); lengths[row['id']] = (len(p), len(t))
        if len(p) + len(t) > 1152: raise ValueError('Original row outside fixed tensor')
    order = []; updates = []; views = Counter(); fallbacks = Counter(); pool_views = defaultdict(Counter); family_views = defaultdict(Counter)
    for update in range(4000):
        if update % 20 == 0: check()
        ids = []
        for slot, original in enumerate(source_order[update*16:(update+1)*16]):
            row, fallback = augmented(byid[original], desired_view(update, slot), update, slot, codec, policies, white, lengths[original])
            ident = row['id']; view = row.get('prefix20_view', 'exact')
            if ident not in byid and ident not in derived:
                derived[ident] = row; p, t = codec.encode_example(row['prompt'], row['reference']); lengths[ident] = (len(p), len(t))
            ids.append(ident); views[view] += 1; pool_views[row['joint_pool']][view] += 1; family_views[row['family']][view] += 1
            if fallback: fallbacks[fallback] += 1
        order.extend(ids)
        lookup = lambda ident: byid.get(ident) or derived[ident]
        updates.append(dict(step=update+1, ids=ids, source_ids=source_order[update*16:(update+1)*16],
            supervised_tokens=sum(lengths[i][1] for i in ids),
            retention_examples=sum(lookup(i).get('prefix20_view', 'exact') == 'exact' and lookup(i)['joint_pool'] in REPLAY for i in ids)))
    corpus = source + [derived[key] for key in sorted(derived)]
    maxima = dict(prefix=max(p for p, t in lengths.values()), target=max(t for p, t in lengths.values()), complete=max(p+t for p, t in lengths.values()))
    stats = dict(source_rows=len(source), rows=len(corpus), added_aliases=len(derived), source_order_exact=True,
        views=dict(views), fallbacks=dict(fallbacks), pool_views={k: dict(v) for k,v in pool_views.items()}, family_views={k:dict(v) for k,v in family_views.items()},
        native_maxima=maxima, supervised_tokens=sum(u['supervised_tokens'] for u in updates), retention_examples=sum(u['retention_examples'] for u in updates),
        reference_forward_examples=64000, reference_padded_tokens=73728000, reference_native_tokens=sum(sum(lengths[i]) for i in order),
        unique_exposed_rows=len(set(order)), declared_unexposed_corpus_rows=len(corpus)-len(set(order)), source_rows_dropped=0,
        valid_length_qualification_required=maxima['complete'] > 1057)
    if (len(source) != 54174 or len(source_order) != 64000 or set(source_order) != byid.keys()
            or stats['supervised_tokens'] != 8874117 or len(order) != 64000 or maxima['complete'] > 1152): raise ValueError('Exact source/exposure/tensor contract differs')
    return corpus, order, updates, lengths, stats


def validate(plan):
    for path, wanted in plan['files'].items():
        if sha(path) != wanted: raise ValueError('Pinned source changed: ' + path)


def prepare():
    if RUN.exists() or OUT.exists() or read(ROOT/'STATUS.json')['research']['active_iteration'] is not None: raise FileExistsError('Reconcile existing work;never overwrite')
    for directory in (SOURCE, ROLE):
        close = read(directory/'research-closeout.json')
        if not close['worker_exit_verified'] or not close['launcher_exit_verified'] or sha(close['verification']) != close['verification_sha256']: raise ValueError('Exited verified prerequisite required')
    if sha(ROLE/'policy.txt') != read(ROLE/'plan.json')['files'][str(ROLE/'policy.txt')]: raise ValueError('Verified shared policy changed')
    if sha(PUBLIC/'manifest.json') != '4e4dae67319b45c3d5283ac6d2cc2c9e760979ca751ab7cca2a251c4384f39bf': raise ValueError('Frozen public release changed')
    if sha(ORIGINAL/'train.jsonl') != '8fe6f13b894d44c925db51c2e493af0a0abb0588c30c50c51e1433d9b027613f' or sha(ORIGINAL/'schedule.jsonl') != 'd0fec634166a9b97c0b95650030cd670a1c43fc1a34495bf760cf0b0315fec65': raise ValueError('Exact source required')
    sealed = {HOLD/'manifest.json':'12e0947c160ef24ce3f89df97cebad441726a4b5383543907609125d23a244d8', HOLD/'review.json':'175864936e1796053e775272330e0d6a580104d8ed7406865e2213d72e0ba6ff'}
    if any(sha(path) != h for path,h in sealed.items()): raise ValueError('Reviewed private revision changed')
    old = read(DATA_SOURCE/'plan.json'); protected = old['protected_validation']
    files = [ORIGINAL/n for n in ('train.jsonl','schedule.jsonl','admission.json','development/tasks.jsonl','development/targets.npz')]
    files += [DATA_SOURCE/n for n in ('plan.json','verified-evidence.json','research-closeout.json')]
    files += [SOURCE/n for n in ('plan.json','run.json','research-closeout.json','verified-evidence.json')]
    files += [ROLE/n for n in ('plan.json','research-closeout.json','verified-evidence.json','policy.txt')]
    files += [Path(row['path']) for row in protected] + list(sealed) + [PUBLIC/'manifest.json']
    files += [directory/name for directory in (PUBLIC,HOLD,PRIOR) for name in ('tasks.jsonl','targets.npz')]
    files += [ROOT/n for n in ('model/scratch_prefix_data.py','model/scratch_prefix_data_verify.py','tests/test_prefix_data.py','prefix-data-tests.json','docs/PREFIX20-DATA-PREPARATION.md','docs/SCRATCH-ITERATION-020-PROPOSAL.md','model/scratch_goal_fit_probe.py','model/scratch_goal_data.py','model/scratch_broader_data.py','model/scratch_bpe.py','model/scratch_semantic_source.py','model/run_io.py','benchmark/confirmation_overlap.py','benchmark/confirmation.py','benchmark/semantics.py','benchmark/capability.py','benchmark/capability_math.py')]
    parent = read(SOURCE/'plan.json'); files.append(Path(parent['tokenizer']))
    if shutil.disk_usage(BASE).free < 21 << 30: raise OSError('20GiBfloor plus headroom')
    now = time.time(); plan = dict(id=RUN.name,kind='prefix-data-admission',created=now,deadline=now+3600,artifact_bytes=512<<20,
        files={str(path):sha(path) for path in dict.fromkeys(files)},protected_validation=protected,tokenizer=parent['tokenizer'],tokenizer_sha256=parent['tokenizer_sha256'],
        packages={n:importlib.metadata.version(n) for n in ('numpy','qiskit','tokenizers','transformers')},source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),runtime=sys.executable,
        output=str(OUT),seed=2020,proposed_updates=4000,draws=64000,pad=1152,model_calls=0,optimizer_updates=0,private_model_calls=0,
        decision='All54174source rows and reference bytes retained;64ksourceorder identical;only named prefix aliases;all groups inherited;exact8874117targettokens. Fresh4bank materialized overlap receipts plus protected source-link/literal checks;no exclusions/truncation/salting. New validmax above1057 requires separate qualification before fit. CPU verification within original deadline;no NN/fit launch.')
    RUN.mkdir(); save(RUN/'plan.json',plan,new=True); append(dict(event='planned',status='prepared',**plan)); print(json.dumps(dict(plan=str(RUN/'plan.json'),deadline=plan['deadline'])),flush=True)


def literal_check(corpus, protected, releases, check):
    from benchmark.confirmation_overlap import normalize
    forbidden = {key:set() for key in ('id','group','source_core','prompt','reference')}
    sources = [dict(path=str(directory/'tasks.jsonl')) for directory in releases] + protected
    for source in sources:
        for row in records(Path(source['path'])):
            if source.get('cohort') and row.get('cohort') != source['cohort']: continue
            for key in ('id','group','source_core'):
                if row.get(key): forbidden[key].add(row[key])
            if row.get('prompt'): forbidden['prompt'].add(normalize(row['prompt']))
            if row.get('reference'): forbidden['reference'].add(hashlib.sha256(row['reference'].encode()).hexdigest())
    for index,row in enumerate(corpus):
        if index % 250 == 0: check()
        links = [('id',[row['id'],row.get('prefix20_source_row_id')]+row.get('source_ids',[])),('group',[row['group']]+row.get('source_groups',[])),('source_core',[row.get('source_core')]+row.get('source_cores',[]))]
        if any(any(value and value in forbidden[key] for value in values) for key,values in links) or normalize(row['prompt']) in forbidden['prompt'] or hashlib.sha256(row['reference'].encode()).hexdigest() in forbidden['reference']:
            raise ValueError('Protected literal/source link found;preserve all rows and close,never silently exclude')


def execute():
    plan = read(RUN/'plan.json')
    if (RUN/'status.json').exists() or OUT.exists(): raise FileExistsError('No retry')
    validate(plan); state = dict(status='running',phase='materialization',started=time.time(),pid=__import__('os').getpid(),model_calls=0,optimizer_updates=0,private_model_calls=0)
    save(RUN/'status.json',state,new=True); append(dict(event='running',id=RUN.name,kind=plan['kind'],**state))
    root=read(ROOT/'STATUS.json');root['research'].update(active_iteration=RUN.name,phase='prefix20-data-running');save(ROOT/'STATUS.json',root)
    def check():
        if time.time()>=plan['deadline']:raise TimeoutError('Original3600second data deadline')
        if (ROOT/'STOP').exists() or (RUN/'STOP').exists():raise InterruptedError('STOP')
        if shutil.disk_usage(BASE).free<21<<30:raise OSError('20GiBfloor/headroom')
        if sum(p.stat().st_size for d in (RUN,OUT) if d.exists() for p in d.rglob('*') if p.is_file())>plan['artifact_bytes']:raise OSError('512MiBnewdata/run ceiling')
    try:
        for name,version in plan['packages'].items():
            if importlib.metadata.version(name)!=version:raise ValueError('Numerical/tokenizer runtime changed')
        check();codec=Codec(plan['tokenizer'],plan['tokenizer_sha256']);source=list(records(ORIGINAL/'train.jsonl'));source_order=list(records(ORIGINAL/'schedule.jsonl'))
        policies=dict(full=(ROLE/'policy.txt').read_text(encoding='utf8')+'\n',short=SHORT+'\n')
        corpus,order,updates,lengths,stats=derive(codec,source,source_order,policies,check)
        OUT.mkdir();write_rows(OUT/'train.jsonl',corpus);write_rows(OUT/'schedule.jsonl',order);write_rows(OUT/'updates.jsonl',updates);save(OUT/'prefixes.json',dict(**policies,offsets=list(OFFSETS),seed=2020),new=True)
        write_rows(OUT/'native-lengths.jsonl',[dict(id=r['id'],prefix=lengths[r['id']][0],target=lengths[r['id']][1],complete=sum(lengths[r['id']])) for r in corpus])
        releases=[('public',PUBLIC),('private',HOLD),('prior-validation',PRIOR),('new-goal-development',ORIGINAL/'development')]
        from benchmark.confirmation import load
        load(HOLD,reviewed=True)
        literal_check(corpus,plan['protected_validation'],[p for _,p in releases],check)
        from benchmark import confirmation_overlap as overlap
        manifest=[dict(name='prefix20-training',path=str(OUT/'train.jsonl'),sha256=sha(OUT/'train.jsonl'))];save(OUT/'sources.json',manifest,new=True)
        original_reader=overlap.records
        def bounded_reader(path):
            for index,row in enumerate(original_reader(path)):
                if index%100==0:check()
                yield row
        receipts={};overlap.records=bounded_reader
        try:
            for name,release in releases:
                state.update(phase='overlap-'+name);save(RUN/'status.json',state);check();receipt=overlap.audit(release,manifest);check()
                save(OUT/(name+'-overlap.json'),receipt,new=True)
                if not checked_receipt(receipt):raise ValueError('Fresh materialized overlap failed: '+name)
                receipts[name]=dict(path=str(OUT/(name+'-overlap.json')),sha256=sha(OUT/(name+'-overlap.json')))
        finally:overlap.records=original_reader
        validate(plan);check();report=dict(status='completed',training_admitted=True,seconds=time.time()-state['started'],**stats,
            source_train_sha256=sha(ORIGINAL/'train.jsonl'),source_schedule_sha256=sha(ORIGINAL/'schedule.jsonl'),all_source_reference_bytes_preserved=True,
            overlap_receipts=receipts,files={p.name:sha(p) for p in OUT.iterdir() if p.is_file()},model_calls=0,optimizer_updates=0,private_model_calls=0,
            limits='New prefix aliases are not new functions. Four fresh numerical guards and linked/literal checks certify checked exact behavior,not all approximate equivalence. The overlap reader is wrapped only for finite clock/resource/STOP checks;no row is filtered or altered. No model/performance claim or training launch.')
        save(OUT/'admission.json',report,new=True);save(RUN/'report.json',report,new=True);state.update(status='completed',seconds=report['seconds'],admission_sha256=sha(OUT/'admission.json'))
    except BaseException as error:
        state.update(status='failed',seconds=time.time()-state['started'],error=repr(error));raise
    finally:
        save(RUN/'status.json',state);append(dict(event='closed',id=RUN.name,kind=plan['kind'],recorded_at=time.time(),**state))
        root=read(ROOT/'STATUS.json');root['research'].update(active_iteration=None,phase='prefix20-data-'+state['status']);save(ROOT/'STATUS.json',root)
    print(json.dumps({k:report[k] for k in ('status','seconds','rows','views','fallbacks','native_maxima','supervised_tokens','retention_examples')}),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['prepare']:prepare()
    elif sys.argv[1:]==['execute']:execute()
    else:raise SystemExit('prepare | execute;no NN or scheduler')
