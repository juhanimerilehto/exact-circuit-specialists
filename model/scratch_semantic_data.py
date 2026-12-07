"""Exact paired pilot data, bounded replay and clean overlap admission; no NN."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
import traceback

from model.run_io import save
from model.scratch_bpe import Codec
from model.scratch_semantic_source import (BASE, ROOT, TRAIN, VALIDATION, TOKENIZER,
    TOKENIZER_SHA, STYLES, sha, digest, records, append)

AUDIT = BASE/'runs/qc-20261116-semantic-source-audit-001'
RUN = BASE/'runs/qc-20261116-semantic-data-001'
OUT = BASE/'datasets/scratch-semantic-20261116-v1'
PRIOR = BASE/'runs/qc-20261115-broader-corpus-audit-001/protected-validation'
HOLD = BASE/'holdouts/circuit-confirmation-v1-r2'
PUBLIC = ROOT/'benchmark/releases/capability-v1'
PARENT = BASE/'runs/qc-20261115-scratch-iteration-014'


def ranked(values, salt):
    return sorted(values, key=lambda value: (digest(dict(seed=1615, salt=salt, key=value)), value))


def balanced(buckets, count, salt):
    """Round robin complete metadata strata; no model-output selection."""
    queues = {key: iter(ranked(value, salt+str(key))) for key, value in sorted(buckets.items())}
    result = []
    while len(result) < count:
        progressed = False
        for key in tuple(queues):
            try: result.append(next(queues[key])); progressed = True
            except StopIteration: del queues[key]
            if len(result) == count: return result
        if not progressed: raise ValueError('Insufficient source groups for fixed selection')
    return result


def select_replay(rows):
    narrow, broader = defaultdict(list), defaultdict(list)
    for row in rows:
        if row['training_pool'] == 'replay': narrow[row['group']].append(row)
        elif row.get('family') == 'explicit_operations': broader[row['group']].append(row)
    buckets = defaultdict(list)
    for group, candidates in narrow.items():
        spec = candidates[0]['spec']; buckets[(spec['n'], len(spec['ops']))].append(group)
    if set(buckets) != {(n,l) for n in (2,3,4) for l in range(1,7)}:
        raise ValueError('Narrow replay must cover all declared width/length strata')
    picked = balanced(buckets, 3000, 'narrow-groups'); result = []
    for index, group in enumerate(picked):
        candidates = narrow[group]
        if len({r['reference'] for r in candidates}) != 1: raise ValueError('Conflicting replay group target')
        canonical = [r for r in candidates if r['materialization_source'] == 'canonical-replay12']
        formatted = [r for r in candidates if r['materialization_source'] == 'formatted-replay13']
        preferred = [r for r in canonical if r['prompt_style'] == index % 8]
        if not preferred or not formatted: raise ValueError('Canonical/format source coverage changed')
        for pool, salt in [(preferred,'canonical-row'), (formatted,'formatted-row')]:
            ident = ranked([r['id'] for r in pool], salt)[0]
            result.append(dict(next(r for r in pool if r['id']==ident), pilot_pool='narrow-replay'))
    by_width = defaultdict(lambda: defaultdict(list))
    for group, candidates in broader.items():
        spec = candidates[0]['spec']
        by_width[spec['n']][(len(spec['ops']), any(op[0]=='cz' for op in spec['ops']))].append(group)
    if set(by_width) != set(range(1,6)): raise ValueError('Broader replay must cover widths1-5')
    for n in range(1,6):
        for group in balanced(by_width[n], 200, 'broader-'+str(n)):
            candidates = broader[group]
            if len(candidates) != 2 or len({r['reference'] for r in candidates}) != 1:
                raise ValueError('Exactly two coherent source aliases required')
            result.extend(dict(row, pilot_pool='broader-replay') for row in sorted(candidates,key=lambda r:r['id']))
    if len(result) != len({r['id'] for r in result}):
        raise ValueError('Replay identity count changed')
    if len(result) != 8000 or len({r['group'] for r in result}) != 4000:
        raise ValueError('Exact8000rows/4000groups replay required')
    return result


def paired_schedules(control, goal, replay):
    groups = defaultdict(dict)
    by_source = {r['source_id']:r for r in goal}
    for row in control: groups[row['group']][STYLES.index(row['style'])] = row['id']
    if len(groups) != 1741 or any(set(v) != set(range(5)) for v in groups.values()):
        raise ValueError('Complete five-alias1741-group semantic cohort required')
    if set(by_source) != {r['id'] for r in control}: raise ValueError('Paired source IDs differ')
    rng = random.Random(1615); group_order = []; visits = Counter()
    while len(group_order) < 8000:
        epoch = sorted(groups); rng.shuffle(epoch); group_order.extend(epoch)
    semantic = []
    for group in group_order[:8000]:
        style = visits[group] % 5; visits[group] += 1; semantic.append(groups[group][style])
    narrow = ranked([r['id'] for r in replay if r['pilot_pool']=='narrow-replay'], 'narrow-order')
    broader = ranked([r['id'] for r in replay if r['pilot_pool']=='broader-replay'], 'broader-order')
    left, right = [], []
    for step in range(1000):
        a = semantic[step*8:(step+1)*8]
        b = [by_source[ident]['id'] for ident in a]
        retained = narrow[step*6:(step+1)*6]+broader[step*2:(step+1)*2]
        # Same16positions/targets; only eight semantic request texts differ.
        for offset in range(8):
            left.extend([a[offset],retained[offset]])
            right.extend([b[offset],retained[offset]])
    return left, right


def write_rows(path, rows):
    with path.open('x', encoding='utf8', newline='\n') as f:
        for row in rows: f.write(json.dumps(row, ensure_ascii=True, separators=(',', ':'), allow_nan=False)+'\n')
        f.flush(); os.fsync(f.fileno())


def prepare():
    if RUN.exists() or OUT.exists(): raise FileExistsError('Never overwrite a preparation attempt')
    close = json.loads((AUDIT/'research-closeout.json').read_text())
    if close['status'] != 'completed' or not close['worker_exit_verified']:
        raise ValueError('Closed verified source audit required')
    p = json.loads((PARENT/'plan.json').read_text())
    files = [TRAIN, VALIDATION, TOKENIZER]
    files += [AUDIT/name for name in ('plan.json','report.json','verified-evidence.json','research-closeout.json','train-goal-candidates.jsonl','validation-goal-candidates.jsonl')]
    files += [PARENT/name for name in ('plan.json','research-closeout.json','verified-evidence.json')]
    files += [Path(next(c['validation'] for c in p['conditions'] if c['name']=='focused'))]
    files += [PRIOR/name for name in ('tasks.jsonl','targets.npz')]
    files += [PUBLIC/name for name in ('manifest.json','tasks.jsonl','targets.npz')]
    files += [HOLD/name for name in ('manifest.json','review.json','tasks.jsonl','targets.npz')]
    files += [ROOT/name for name in ('model/scratch_semantic_data.py','tests/test_scratch_semantic_data.py','semantic-data-tests.txt','docs/SEMANTIC-PILOT-DATA.md','model/scratch_semantic_source.py','model/scratch_bpe.py','model/run_io.py','benchmark/confirmation_overlap.py','benchmark/capability.py','benchmark/capability_math.py','benchmark/confirmation.py','benchmark/semantics.py')]
    hashes = {str(path):sha(path) for path in files}
    source_plan = json.loads((AUDIT/'plan.json').read_text())
    source_report = json.loads((AUDIT/'report.json').read_text())
    for path,h in {**source_plan['files'], **source_report['files']}.items():
        if sha(path) != h: raise ValueError('Source compatibility input/output changed')
    RUN.mkdir(); now = time.time()
    plan = dict(id=RUN.name,kind='paired-data-admission',created=now,deadline=now+1800,max_seconds=1800,
                artifact_bytes=512 << 20,model_calls=0,optimizer_updates=0,private_model_calls=0,files=hashes,
                output=str(OUT),seed=1615,expected=dict(rows_per_arm=16705,groups_per_arm=5741,semantic_rows=8705,semantic_groups=1741,replay_rows=8000,replay_groups=4000),
                finite_exposure=dict(updates_per_arm=1000,draws_per_arm=16000,batch=16,per_update=dict(semantic=8,narrow_replay=6,broader_replay=2)),
                selection='Choose3000narrow groups round-robin18(width2-4,length1-6)strata,one existing canonical plus one existing formatted row/group; choose200broader explicit groups/width1-5,round-robin(length,CZ)strata,two existing aliases/group. SHA256 metadata ranks seed1615; no answers used.',
                development='Original48product-state source rows/24groups plus their48mathematical rewrites; fixed monitor uses one paired row/group,48focused retention and2public cases/area(24). Public/holdout data used only by evaluator/overlap guard,never training.',
                decision='Require exact target/group/draw pairing, all prescribed rows, native complete lengths<=896, clean fresh public/private/prior-validation receipts on BOTH complete training arms. No model launch authorized by materializer.')
    save(RUN/'plan.json',plan,new=True);append(dict(event='planned',status='prepared',recorded_at=now,**plan))
    print(json.dumps(dict(plan=str(RUN/'plan.json'),deadline=plan['deadline'])),flush=True)


def execute():
    plan=json.loads((RUN/'plan.json').read_text())
    if (RUN/'status.json').exists() or OUT.exists(): raise FileExistsError('Never retry or overwrite')
    for path,h in plan['files'].items():
        if sha(path)!=h: raise ValueError('Frozen input changed: '+path)
    state=dict(status='running',started=time.time(),pid=os.getpid(),model_calls=0,optimizer_updates=0,private_model_calls=0)
    save(RUN/'status.json',state,new=True);append(dict(event='running',id=RUN.name,kind=plan['kind'],recorded_at=time.time(),**state))
    s=json.loads((ROOT/'STATUS.json').read_text());s['research'].update(active_iteration=RUN.name,phase='semantic-paired-data-admission-running');save(ROOT/'STATUS.json',s)
    def check():
        if time.time()>=plan['deadline']:raise TimeoutError('Original1800second preparation deadline')
        if (ROOT/'STOP').exists() or (RUN/'STOP').exists():raise InterruptedError('STOP')
        if shutil.disk_usage(RUN).free<21*(1<<30):raise OSError('20GiBfloor plus preparation headroom')
        if sum(p.stat().st_size for d in (RUN,OUT) if d.exists() for p in d.rglob('*') if p.is_file())>plan['artifact_bytes']:raise OSError('512MiBartifact ceiling')
    try:
        check(); OUT.mkdir(); rows=[]
        for index,row in enumerate(records(TRAIN)):
            if index%1000==0:check()
            rows.append(row)
        replay=select_replay(rows)
        control=[dict(r,pilot_pool='semantic') for r in rows if r.get('family')=='product_state' and r.get('cohort')=='recovered_train']
        goal=[dict(r,pilot_pool='semantic') for r in records(AUDIT/'train-goal-candidates.jsonl')]
        arms={'procedural':control+replay,'mathematical':goal+replay}
        schedules=dict(zip(arms,paired_schedules(control,goal,replay)))
        codec=Codec(TOKENIZER,TOKENIZER_SHA); exposure={}; sources=[]
        for name,values in arms.items():
            check();byid={r['id']:r for r in values};counts=Counter(schedules[name]);lengths={}
            if len(values)!=len(byid) or len(values)!=16705 or len({r['group'] for r in values})!=5741:
                raise ValueError('Exact paired corpus identity count changed')
            for index,row in enumerate(values):
                if index%1000==0:check()
                prefix,target=codec.encode_example(row['prompt'],row['reference'])
                if len(prefix)+len(target)>896:raise ValueError('Preserve overlength row; new qualification needed')
                lengths[row['id']]=(len(prefix),len(target))
            write_rows(OUT/('train-'+name+'.jsonl'),values);write_rows(OUT/('schedule-'+name+'.jsonl'),schedules[name])
            pool_counts=Counter(byid[ident]['pilot_pool'] for ident in schedules[name])
            if pool_counts!=Counter(semantic=8000,**{'narrow-replay':6000,'broader-replay':2000}):raise ValueError('Draw mixture differs')
            exposure[name]=dict(draws=16000,unique_rows=len(counts),unexposed_declared_rows=len(values)-len(counts),groups=len({byid[i]['group'] for i in counts}),pool_draws=dict(pool_counts),supervised_tokens=sum(v*lengths[i][1] for i,v in counts.items()),max_complete_tokens=max(a+b for a,b in lengths.values()),max_prompt_tokens=max(a for a,b in lengths.values()),maximum_row_draws=max(counts.values()),width_draws=dict(Counter(byid[i]['spec'].get('n',byid[i]['spec'].get('n_qubits')) for i in schedules[name])),prefixes={str(step):dict(rows=len(set(schedules[name][:step*16])),groups=len({byid[i]['group'] for i in schedules[name][:step*16]})) for step in (250,500,1000)})
            sources.append(dict(name=name,path=str(OUT/('train-'+name+'.jsonl')),sha256=sha(OUT/('train-'+name+'.jsonl'))))
        left={r['id']:r for r in arms['procedural']};right={r['id']:r for r in arms['mathematical']}
        for a,b in zip(schedules['procedural'],schedules['mathematical']):
            if (left[a]['group'],left[a]['reference'])!=(right[b]['group'],right[b]['reference']):raise ValueError('Draw target/group pairing broken')
            if right[b].get('source_id',b)!=a:raise ValueError('Exact source-row pairing broken')
        if exposure['procedural']['supervised_tokens']!=exposure['mathematical']['supervised_tokens']:raise ValueError('Matched supervised exposure differs')
        # Preserve evaluator-only reference rows; export ONLY ID/prompt for inference.
        validation_goal=list(records(AUDIT/'validation-goal-candidates.jsonl'))
        wanted={r['source_id'] for r in validation_goal}
        validation_control=[r for r in records(VALIDATION) if r['id'] in wanted]
        for name,values in [('goal',validation_goal),('procedural',validation_control)]:
            write_rows(OUT/('development-'+name+'.jsonl'),values)
            write_rows(OUT/('development-'+name+'-prompts.jsonl'),[dict(id=r['id'],prompt=r['prompt']) for r in values])
        build_monitor(validation_control,validation_goal,check)
        save(OUT/'exposure.json',exposure,new=True);save(OUT/'sources.json',sources,new=True)
        from benchmark.confirmation import load
        load(HOLD,reviewed=True)
        from benchmark.confirmation_overlap import audit
        receipts={}
        for name,release in [('public',PUBLIC),('private',HOLD),('prior-validation',PRIOR)]:
            check(); result=audit(release,sources);check()
            save(OUT/(name+'-overlap.json'),result,new=True)
            if result['all_matching_cases'] or any(count for src in result['sources'] for reason,count in src['rows_by_check'].items() if reason not in ('checked_static_reference','width_outside_holdout')):
                raise ValueError('New materialized training admission failed: '+name)
            receipts[name]=dict(path=str(OUT/(name+'-overlap.json')),sha256=sha(OUT/(name+'-overlap.json')),sources=[dict(name=v['name'],rows=v['rows'],rows_by_check=v['rows_by_check'],matches=len(v['matching_cases'])) for v in result['sources']])
        for path,h in plan['files'].items():
            if sha(path)!=h:raise ValueError('Input changed during preparation')
        check();report=dict(status='completed',id=RUN.name,seconds=time.time()-state['started'],training_admitted=True,model_calls=0,optimizer_updates=0,private_model_calls=0,rows_per_arm=16705,groups_per_arm=5741,draws_per_arm=16000,optimizer_updates_per_arm_proposed=1000,matched_targets_groups_source_rows_order_and_supervised_tokens=True,exposure=exposure,overlap_receipts=receipts,files={p.name:sha(p) for p in OUT.iterdir() if p.is_file()},limitations=['A bounded subset of admitted replay; all unselected original rows preserved. Same metadata selection in both arms,not all parent training data revisited.','Every1741semantic group receives4or5draws;705of8705semantic aliases are declared but unexposed in each1000-update arm. No difficult/overlength filtering.','Only24consumed development groups; multiple wording forms are correlated and not independent circuits.','Only2-5qubit product-state goal capability tested; full broad/confirmation goals unchanged.','No model/optimizer/GPU operation; fit budgets, interim policy, exact input hashes and combined resource qualification still required.'])
        save(OUT/'admission.json',report,new=True);save(RUN/'report.json',report,new=True)
        state.update(status='completed',seconds=report['seconds'],report_sha256=sha(RUN/'report.json'),admission_sha256=sha(OUT/'admission.json'))
    except BaseException as exc:
        state.update(status='failed',seconds=time.time()-state['started'],error=repr(exc));(RUN/'failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
    finally:
        save(RUN/'status.json',state);append(dict(event='closed',id=RUN.name,kind=plan['kind'],recorded_at=time.time(),**state))
        s=json.loads((ROOT/'STATUS.json').read_text());s['research'].update(active_iteration=None,phase='semantic-paired-data-'+state['status'],semantic_pilot_data=dict(run=str(RUN),dataset=str(OUT),**state));save(ROOT/'STATUS.json',s)
    print(json.dumps(state),flush=True)


def build_monitor(control,goal,check):
    """Fixed120-case diagnostic panel, distinct from full final conditions."""
    import numpy as np
    from qiskit.quantum_info import Operator, Statevector
    from benchmark.capability import parse_raw
    groups=defaultdict(list)
    for row in control:groups[row['group']].append(row['id'])
    chosen={ranked(ids,'monitor-state-row')[0] for ids in groups.values()}
    if len(chosen)!=24:raise ValueError('Exactly24development groups required')
    selected=[('procedural',r) for r in control if r['id'] in chosen]+[('goal',r) for r in goal if r['source_id'] in chosen]
    p=json.loads((PARENT/'plan.json').read_text())
    focused=Path(next(c['validation'] for c in p['conditions'] if c['name']=='focused'))
    rows=list(records(focused));byid={r['id']:r for r in rows};buckets=defaultdict(list)
    for row in rows:buckets[(row['spec']['n'],len(row['spec']['ops']))].append(row['id'])
    selected += [('retention',byid[i]) for i in balanced(buckets,48,'monitor-retention')]
    tasks=list(records(PUBLIC/'tasks.jsonl'));byid={r['id']:r for r in tasks};families=defaultdict(list)
    for row in tasks:families[row['family']].append(row['id'])
    if len(families)!=12:raise ValueError('Twelve public areas required')
    public_ids=[i for family in sorted(families) for i in ranked(families[family],'monitor-breadth')[:2]]
    selected += [('breadth',byid[i]) for i in public_ids]
    bank={};output=[]
    with np.load(PUBLIC/'targets.npz',allow_pickle=False) as public:
        for cohort,row in selected:
            check();ident='smon-'+cohort+'-'+row['id']
            if cohort=='breadth':spec=row['spec'];target=public[row['id']]
            else:
                circ,pure,mapping=parse_raw(row['reference'])
                if circ.num_clbits or mapping:raise ValueError('Coherent diagnostic resources changed')
                spec=dict(n=circ.num_qubits,classical=0,mapping=[])
                target=Statevector.from_instruction(pure).data if row['contract']=='state' else Operator(pure).data
            output.append(dict(id=ident,source_id=row['id'],group=row['group'],cohort=cohort,prompt=row['prompt'],contract=row['contract'],spec=spec))
            bank[ident]=target
    if len(output)!=len({r['id'] for r in output}):raise ValueError('Diagnostic count changed')
    if len(output)!=120:raise ValueError('Exact120case diagnostic required')
    write_rows(OUT/'monitor-tasks.jsonl',output)
    write_rows(OUT/'monitor-prompts.jsonl',[dict(id=r['id'],prompt=r['prompt']) for r in output])
    np.savez_compressed(OUT/'monitor-targets.npz',**bank)


if __name__=='__main__':
    if sys.argv[1:]==['prepare']:prepare()
    elif sys.argv[1:]==['execute']:execute()
    else:raise SystemExit('Use prepare or execute; zero model calls')
