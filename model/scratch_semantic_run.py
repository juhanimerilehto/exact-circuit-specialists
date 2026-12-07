"""Two manually dispatched, bounded matched fits; raw monitoring and final scoring."""
from collections import Counter
import gc
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np

from model.run_io import save
from model.scratch_bpe import Codec
from model.scratch_practical_gpt import training_example, PARAMETERS
from model.scratch_broader_run import training_update, paired_components
from model.scratch_training_checkpoint import save_checkpoint
from model.scratch_text_loader import load_texts
from model.scratch_semantic_source import BASE, ROOT, TOKENIZER_SHA, sha, records, append
from model.scratch_semantic_data import OUT, RUN as DATA_RUN
from model.scratch_semantic_inference import RUN as BASELINE, predict, score_targets
from model.scratch_optimizer_offload import offloaded_evaluation

PARENT=BASE/'runs/qc-20261115-scratch-iteration-014'
QUAL=BASE/'runs/qc-20261116-semantic-combined-qualification-002'
RUNS={name:BASE/('runs/qc-20261116-scratch-iteration-'+number) for name,number in [('procedural','015'),('mathematical','016')]}
FLOORS=dict(focused=1656,wording=400,wording_form=81,formats=140,format_form=34,
            coherent_long=389,short=575,supported_short=370,compact=6,goal=39,
            goal_group_mean=.8,goal_gain=12)
EXPECTED=[('goal',48),('procedural',48),('wording',432),('focused',1672),('core',384),('compact',384),('long',594),('short',615)]+[('format-'+name,36) for name in ('original','shifted','shortened','matched')]


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def rows(path):return list(records(path))


def learning_rate(step):
    if not 1<=step<=1000:raise ValueError('Outside1000update budget')
    return 5e-5*step/50 if step<=50 else 5e-6+(5e-5-5e-6)*.5*(1+math.cos(math.pi*(step-50)/950))


def release_files():
    files={}
    for release in ('capability-v1','compact-v1'):
        directory=ROOT/'benchmark/releases'/release;manifest=read(directory/'manifest.json')
        base=ROOT if release=='capability-v1' else directory
        files.update({str(base/name):h for name,h in manifest['files'].items()})
        files.update({str(ROOT/name):h for name,h in manifest.get('source_files',{}).items()})
    return files


def decision(scores,clean,parent_goal=0):
    if set(scores)!={name for name,count in EXPECTED} or any(scores[name]['total']!=count or len(scores[name]['cases'])!=count for name,count in EXPECTED):
        raise ValueError('All4321fixed final cases required')
    supported=sum(c['correct'] for c in scores['short']['cases'] if 2<=c['width']<=4)
    coherent=sum(c['correct'] for c in scores['long']['cases'] if c['contract']=='unitary')
    forms=[scores['format-'+name]['correct'] for name in ('original','shifted','shortened','matched')]
    wording_forms=[c['correct'] for c in scores['wording']['breakdowns']['prompt_style'].values()]
    retention=(scores['focused']['correct']>=1656 and scores['wording']['correct']>=400 and min(wording_forms)>=81
               and sum(forms)>=140 and min(forms)>=34 and coherent>=389 and scores['short']['correct']>=575
               and supported>=370 and scores['compact']['correct']>=6)
    goal=scores['goal']['correct']>=39 and scores['goal']['group_mean_accuracy']>=.8 and scores['goal']['correct']-parent_goal>=12
    broad=scores['core']['correct']>=308 and scores['compact']['correct']>=308
    strict_wording=scores['wording']['correct']>=389 and min(wording_forms)>=87
    return dict(research_advancement_eligible=bool(clean and retention and goal),retention_passed=bool(clean and retention),
                targeted_goal_passed=bool(clean and goal),broad_gate_passed=bool(clean and broad),strict_wording_passed=bool(clean and strict_wording),
                qualifies_for_confirmation_lock=bool(clean and retention and goal and broad and strict_wording),
                checkpoint_selected=False,private_model_calls=0,supported_short_correct=supported,coherent_long_correct=coherent,
                format_correct=sum(forms),wording_forms=wording_forms)


def load_plan(path):
    p=read(path)
    if (p['schema']!='scratch-semantic-fit-v1' or p['arm'] not in RUNS or p['run']!=str(RUNS[p['arm']])
            or p['steps']!=1000 or p['batch']!=16 or p['microbatch']!=2 or p['pad']!=896
            or p['seed']!=1615 or p['parameters']!=PARAMETERS or p['max_model_calls']!=4561
            or p['monitor_steps']!=[250,500] or p['checkpoint_steps']!=[250,500,1000]
            or p['selection']!='final-update-1000-only' or p['max_recoveries']!=0 or p['floors']!=FLOORS):
        raise ValueError('Frozen paired1000update contract differs')
    if (p['training_seconds']!=3600 or p['monitor_seconds']!=1200 or p['monitor_phase_seconds']!=600
            or p['final_seconds']!=3600 or p['wall_seconds']!=9000 or p['artifact_bytes']!=8<<30
            or p['reserved_bytes']!=8<<30 or p['absolute_deadline']!=p['created']+12*3600):
        raise ValueError('Finite time/storage/memory contract differs')
    if p['parent']['checkpoint_files']['model.safetensors']!='688d49d4684f6585ad229f9c29a742c2aa0551bd6bbae7b34b1e7d11c673522c':
        raise ValueError('Both arms require identical own scratch14 parent')
    if ([(c['name'],c['count']) for c in p['conditions']]!=EXPECTED or p['train_rows']!=16705
            or sha(p['train'])!=p['train_sha256'] or sha(p['schedule'])!=p['schedule_sha256']):
        raise ValueError('Exact admitted inputs/counts differ')
    for path,h in p['files'].items():
        if sha(path)!=h:raise ValueError('Frozen file changed: '+path)
    return p


def prepare():
    if any(path.exists() for path in RUNS.values()):raise FileExistsError('Never overwrite either fit preparation')
    if shutil.disk_usage(BASE).free<37*(1<<30):raise OSError('Both8GiBfit budgets plus20GiBfloor/headroom required')
    admission=read(OUT/'admission.json');data_close=read(DATA_RUN/'research-closeout.json')
    qualifier=read(QUAL/'status.json');qual_close=read(QUAL/'research-closeout.json');baseline=read(BASELINE/'status.json')
    if not admission['training_admitted'] or not data_close['worker_exit_verified'] or not qual_close['worker_exit_verified']:
        raise ValueError('Closed admitted data and qualified memory path required')
    if qualifier['status']!='completed' or not qualifier['training_return_verified'] or not baseline['proceed_to_short_matched_pilot']:
        raise ValueError('Baseline/combined resource gate not passed')
    for name,h in admission['files'].items():
        if sha(OUT/name)!=h:raise ValueError('Admitted data changed')
    for name in ('public','private','prior-validation'):
        receipt=read(OUT/(name+'-overlap.json'))
        if receipt['all_matching_cases'] or any(count for src in receipt['sources'] for reason,count in src['rows_by_check'].items() if reason not in ('checked_static_reference','width_outside_holdout')):
            raise ValueError('Materialized overlap admission not clean')
    parent=read(PARENT/'plan.json');parent_fit=read(PARENT/'run.json');parent_close=read(PARENT/'research-closeout.json')
    if not parent_close['source_worker_exited'] or not parent_close['source_launcher_exited']:raise ValueError('Parent still live')
    from benchmark import capability as core,compact
    if core.load_release()[2]!=parent['development_manifest_sha256'] or compact.load()[2]!=parent['compact_manifest_sha256']:
        raise ValueError('Development release identities differ')
    conditions=[dict(name=name,count=48,prompts=str(OUT/('development-'+name+'-prompts.jsonl')),validation=str(OUT/('development-'+name+'.jsonl'))) for name in ('goal','procedural')]+parent['conditions']
    codec=Codec(PARENT/'checkpoint/tokenizer.json',TOKENIZER_SHA)
    for c in conditions:
        prompts=rows(c['prompts'])
        if len(prompts)!=c['count'] or len({r['id'] for r in prompts})!=len(prompts) or any(set(r)!={'id','prompt'} for r in prompts):
            raise ValueError('Exact prompt-only evaluation files required')
        if max(len(codec.encode_prompt(r['prompt'])) for r in prompts)>781:raise ValueError('Unqualified generation prefix')
    paths=[OUT/name for name in admission['files']]+[OUT/'admission.json']
    for directory in (DATA_RUN,BASELINE,QUAL):
        paths += [directory/name for name in ('plan.json','status.json','verified-evidence.json','research-closeout.json')]
    paths += [BASELINE/name for name in ('tasks.jsonl','targets.npz','score.json')]
    paths += [PARENT/name for name in ('plan.json','run.json','verified-evidence.json','research-closeout.json')]
    paths += [PARENT/'checkpoint'/name for name in parent_fit['checkpoint_files']]
    for c in conditions:
        paths.append(Path(c['prompts']))
        if 'validation' in c:paths.append(Path(c['validation']))
        if c['name'] not in ('goal','procedural'):paths.append(PARENT/(c['name']+'-score.json'))
    paths += [ROOT/name for name in ('model/scratch_semantic_run.py','tests/test_scratch_semantic_run.py','semantic-run-tests.txt',
        'docs/SEMANTIC-PILOT-FITS.md','docs/SEMANTIC-PILOT-PROPOSAL.md','docs/SEMANTIC-PILOT-MEMORY-RECOVERY.md','docs/SEMANTIC-PILOT-MEMORY-RESULTS.md',
        'docs/SEMANTIC-PILOT-PREPARATION-RESULTS.md','model/scratch_semantic_inference.py','model/scratch_semantic_source.py','model/scratch_semantic_data.py',
        'model/scratch_optimizer_offload.py','model/scratch_semantic_qualification.py','model/scratch_text_loader.py','model/scratch_broader_run.py',
        'model/scratch_practical_gpt.py','model/scratch_fixed_batches.py','model/scratch_batches.py','model/scratch_training_checkpoint.py','model/run_io.py',
        'model/scratch_bpe.py','model/scratch_causal_greedy.py','model/scratch_practical_score.py','model/scratch_practical_data_v2.py',
        'model/scratch_transfer_score.py','model/scratch_transfer_data_v2.py','benchmark/capability.py','benchmark/capability_math.py','benchmark/compact.py','benchmark/semantics.py')]
    paths += [ROOT/'benchmark/releases'/release/name for release in ('capability-v1','compact-v1') for name in ('manifest.json','tasks.jsonl','targets.npz') if (ROOT/'benchmark/releases'/release/name).exists()]
    release_inputs=release_files()
    paths += [Path(name) for name in release_inputs]
    # Bind the protected release identity and receipts, never its private prompts/targets.
    paths += [BASE/'holdouts/circuit-confirmation-v1-r2'/name for name in ('manifest.json','review.json')]
    files={str(path):sha(path) for path in dict.fromkeys(paths)}
    if any(files[name]!=h for name,h in release_inputs.items()):raise ValueError('Frozen benchmark binding differs')
    if any(importlib.metadata.version(k)!=v for k,v in parent['packages'].items()):raise ValueError('Runtime differs')
    now=time.time()
    for arm,run in RUNS.items():
        run.mkdir();p=dict(schema='scratch-semantic-fit-v1',id=run.name,kind='scratch-training',arm=arm,run=str(run),created=now,absolute_deadline=now+12*3600,
            steps=1000,seed=1615,batch=16,microbatch=2,pad=896,parameters=PARAMETERS,
            train=str(OUT/('train-'+arm+'.jsonl')),train_sha256=sha(OUT/('train-'+arm+'.jsonl')),train_rows=16705,
            schedule=str(OUT/('schedule-'+arm+'.jsonl')),schedule_sha256=sha(OUT/('schedule-'+arm+'.jsonl')),
            parent=dict(id=parent['id'],checkpoint=str(PARENT/'checkpoint'),checkpoint_files=parent_fit['checkpoint_files'],initialization='Own scratch14final;random seed1401lineage,fresh AdamW seed1615;not optimizer resume.'),
            tokenizer=str(PARENT/'checkpoint/tokenizer.json'),tokenizer_sha256=TOKENIZER_SHA,files=files,packages=parent['packages'],
            monitor_steps=[250,500],checkpoint_steps=[250,500,1000],selection='final-update-1000-only',max_recoveries=0,max_model_calls=4561,
            training_seconds=3600,monitor_seconds=1200,monitor_phase_seconds=600,final_seconds=3600,wall_seconds=9000,
            artifact_bytes=8<<30,reserved_bytes=8<<30,canary=dict(updates=100,max_seconds=300,projection_factor=1.3),
            conditions=conditions,development_manifest_sha256=parent['development_manifest_sha256'],compact_manifest_sha256=parent['compact_manifest_sha256'],
            floors=FLOORS,baseline_goal_correct=0,monitor_count=120,
            qualification=str(QUAL/'research-closeout.json'),admission_sha256=sha(OUT/'admission.json'),
            preparation_note='CPU preflight caught different manifest schemas and path bases: core files are repository-relative,compact files release-relative with optional source_files. Bound exactly as the existing evaluators and tested both before any run directory/plan/model call existed.',
            disclosure='Same1000updates/16000draws/1672733targettokens and896pad;8semantic+6narrow+2broader perupdate. Every1741semanticgroup visited4or5times;705declared aliases unused. Only semantic request representation differs. Interim checks monitoring only;both arms start same14parent. Full77/96goalunchanged.')
        save(run/'plan.json',p,new=True);load_plan(run/'plan.json')
        append(dict(event='planned',status='prepared',recorded_at=time.time(),id=p['id'],kind=p['kind'],arm=arm,
            hypothesis='Matched procedural versus mathematical product-state requests;identical parent/groups/targets/order/compute;retain currentprocedural skills.',
            plan=str(run/'plan.json'),plan_sha256=sha(run/'plan.json'),parent_sha256=p['parent']['checkpoint_files']['model.safetensors'],
            train=p['train'],train_sha256=p['train_sha256'],schedule_sha256=p['schedule_sha256'],optimizer_updates=1000,training_draws=16000,
            max_model_calls=4561,monitor_steps=p['monitor_steps'],selection=p['selection'],training_seconds=3600,monitor_seconds=1200,final_seconds=3600,wall_seconds=9000,
            absolute_deadline=p['absolute_deadline'],artifact_bytes=p['artifact_bytes'],reserved_bytes=p['reserved_bytes'],floors=FLOORS,private_model_calls=0))
    status=read(ROOT/'STATUS.json');status['research'].update(phase='semantic-two-arms-prepared;NOT-LAUNCHED',semantic_fit_plans={arm:dict(run=str(run),plan_sha256=sha(run/'plan.json')) for arm,run in RUNS.items()});save(ROOT/'STATUS.json',status)
    print(json.dumps({arm:str(run/'plan.json') for arm,run in RUNS.items()}),flush=True)


def metadata(p,weights,identity):
    return dict(benchmark_manifest_sha256=identity,status='completed',model_id='scratch-practical-gpt-124m',model_revision=weights,
        training_data_disclosure=p['parent']['initialization']+';1000update '+p['arm']+' arm;train SHA256 '+p['train_sha256'],
        transport_template='Pinned1497-token byteBPE;BOS0+exact prompt+SEP1;EOS2;PAD3 independent left padding/logical positions;actual native packets preserved.',
        runtime='PyTorch '+p['packages']['torch']+';GPT2LMHeadModel124428416parameters/12layers/896width/14heads/8192positions;FP32weights/Adam,BF16autocast,TF32off,SDPA;train16as2x8,pad896;generation8;roundup_power2_divisions:2;optimizer moments offloaded only during250/500monitoring.',
        input_policy='exact prompts.jsonl text; native transport only; no extra task instructions',
        generation=dict(attempts_per_task=1,do_sample=False,temperature=0,max_new_tokens=4096,tools=False,grammar=False,repair=False,few_shot_examples=0),
        reasoning_mode='disabled',notes='Complete raw first circuit;no scaffold,extraction,repair,retry or compiler. Final1000only;250/500fixed checks monitoring only, separately counted. No private inference.')


def execute(plan_path):
    p=load_plan(plan_path);run=Path(p['run'])
    if (run/'run.json').exists() or (run/'closeout.json').exists():raise FileExistsError('Never restart a fit')
    if p['arm']=='mathematical':
        first=read(RUNS['procedural']/'research-closeout.json')
        if first['status']!='completed' or not first['worker_exit_verified']:raise ValueError('First arm must be fully reconciled/exited before second dispatch')
    elif (RUNS['mathematical']/'run.json').exists():raise ValueError('Never dispatch control after treatment started')
    if os.environ.get('PYTORCH_CUDA_ALLOC_CONF')!='roundup_power2_divisions:2':raise ValueError('Qualified allocator required')
    for name,version in p['packages'].items():
        if importlib.metadata.version(name)!=version:raise ValueError('Pinned runtime changed')
    import torch
    from transformers import GPT2LMHeadModel
    torch.set_num_threads(4);torch.manual_seed(1615);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    began=time.time();monitor_seconds=0.;state=dict(status='running',phase='training',pid=os.getpid(),started=began,optimizer_updates=0,examples=0,model_calls=0,
        supervised_tokens=0,monitor_seconds=0.,status_write_failures=0,plan_sha256=sha(plan_path),checkpoint_states=[])
    save(run/'run.json',state,new=True);append(dict(event='running',id=p['id'],kind=p['kind'],arm=p['arm'],recorded_at=time.time(),**state))
    root=read(ROOT/'STATUS.json');r=root['research'];r.update(active_iteration=p['id'],active_run_directory=str(run),phase='semantic-'+p['arm']+'-training',primary_fits_started=r['primary_fits_started']+1);save(ROOT/'STATUS.json',root)
    def calls():return sum(read(f)['model_calls'] for f in run.glob('*-generation-status.json'))
    def publish():
        state['model_calls']=calls()
        if not save(run/'run.json',state):state['status_write_failures']+=1
    def check():
        if time.time()>=p['absolute_deadline'] or time.time()-began>=p['wall_seconds']:raise TimeoutError('Original combined wall/calendar ceiling')
        if (ROOT/'STOP').exists() or (run/'STOP').exists():raise InterruptedError('STOP')
        if shutil.disk_usage(run).free<20*(1<<30):raise OSError('20GiBfree-space floor')
        if torch.cuda.is_initialized() and torch.cuda.memory_reserved()>p['reserved_bytes']:
            raise MemoryError(f'8GiBown reserved guard:allocated={torch.cuda.memory_allocated()},reserved={torch.cuda.memory_reserved()}')
        if sum(f.stat().st_size for f in run.rglob('*') if f.is_file())>p['artifact_bytes']:raise OSError('8GiBnew-artifact ceiling')
    def train_check():
        check();elapsed=time.time()-began-monitor_seconds
        if elapsed>=p['training_seconds']:raise TimeoutError('3600active-training ceiling')
        if state['optimizer_updates']<100 and elapsed>=300:raise TimeoutError('100update/300second actual canary')
    try:
        check()
        if shutil.disk_usage(run).free<(37 if p['arm']=='procedural' else 29)*(1<<30):raise OSError('Planned fit storage plus20GiBfloor/headroom required')
        if not torch.cuda.is_bf16_supported() or torch.cuda.mem_get_info()[0]<8*(1<<30):raise RuntimeError('Idle GPU with8GiBfree/BF16 required')
        byid=load_texts(p['train'],expected_rows=p['train_rows'],expected_sha256=p['train_sha256'],check=train_check)
        order=rows(p['schedule'])
        if len(order)!=16000 or not set(order)<=byid.keys():raise ValueError('Exact16000draw schedule required')
        codec=Codec(p['tokenizer'],p['tokenizer_sha256'])
        model,info=GPT2LMHeadModel.from_pretrained(p['parent']['checkpoint'],local_files_only=True,use_safetensors=True,attn_implementation='sdpa',output_loading_info=True)
        if any(info.values()) or sum(x.numel() for x in model.parameters())!=PARAMETERS:raise ValueError('Exact124Mparent failed loading')
        model=model.to('cuda').train();model.config.use_cache=False;decay=[];nodecay=[]
        for name,param in model.named_parameters():(nodecay if name.endswith('bias') or '.ln_' in name else decay).append(param)
        optimizer=torch.optim.AdamW([dict(params=decay,weight_decay=.1),dict(params=nodecay,weight_decay=0.)],lr=5e-5,betas=(.9,.95),eps=1e-8,foreach=False)
        monitor_prompts=rows(OUT/'monitor-prompts.jsonl');monitor_tasks=rows(OUT/'monitor-tasks.jsonl')
        with (run/'steps.jsonl').open('x',encoding='utf8') as log:
            for step in range(1,1001):
                train_check();lr=learning_rate(step)
                for group in optimizer.param_groups:group['lr']=lr
                ids=order[(step-1)*16:step*16]
                examples=[training_example(codec,byid[i]['prompt'],byid[i]['reference']) for i in ids]
                event=training_update(model,optimizer,examples,microbatch=2,device='cuda',check=train_check,padded_length=896)
                event.update(step=step,lr=lr,elapsed=time.time()-began,active_training_seconds=time.time()-began-monitor_seconds)
                log.write(json.dumps(event)+'\n');log.flush();os.fsync(log.fileno())
                state.update(optimizer_updates=step,examples=step*16,supervised_tokens=state['supervised_tokens']+event['supervised_tokens'],last_loss=event['loss'])
                if step==100:
                    active=time.time()-began-monitor_seconds;projection=active/100*1000*1.3
                    if active>300 or projection>3600:raise TimeoutError('Actual canary/projection failed')
                    state.update(resource_canary_passed=True,resource_canary_seconds=active,projected_training_seconds_with_margin=projection);publish()
                if step in p['checkpoint_steps']:
                    train_check();directory=save_checkpoint(run,model,optimizer,step=step,elapsed=time.time()-began-monitor_seconds,plan_sha=sha(plan_path),schedule_sha=p['schedule_sha256'])
                    state['checkpoint_states'].append(dict(step=step,path=str(directory),manifest_sha256=sha(directory/'manifest.json')));publish()
                if step in p['monitor_steps']:
                    optimizer.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache();train_check()
                    monitor_start=time.time();state.update(phase='monitor-'+str(step));publish()
                    def monitor_check():
                        check()
                        if time.time()-monitor_start>=600 or monitor_seconds+time.time()-monitor_start>=1200:raise TimeoutError('Fixed interim phase/combined ceiling')
                    def monitor():
                        return predict(model,codec,monitor_prompts,run/(f'monitor-{step}-predictions.jsonl'),check=monitor_check,status_path=run/(f'monitor-{step}-generation-status.json'))
                    offloaded_evaluation(model,optimizer,monitor,check=monitor_check,record=lambda value:state.update(**value))
                    with np.load(OUT/'monitor-targets.npz',allow_pickle=False) as bank:
                        result=score_targets(monitor_tasks,bank,rows(run/(f'monitor-{step}-predictions.jsonl')))
                    monitor_check();save(run/(f'monitor-{step}-score.json'),result,new=True)
                    monitor_seconds+=time.time()-monitor_start
                    state.update(phase='training',monitor_seconds=monitor_seconds,last_monitor=dict(step=step,by_cohort=result['by_cohort']));publish()
                    if not model.training or model.config.use_cache:raise ValueError('Monitoring failed return to training mode')
                if step%20==0:publish()
        train_check()
        if state['supervised_tokens']!=1672733:raise ValueError('Actual supervised exposure differs')
        checkpoint=run/'checkpoint';checkpoint.mkdir();model.config.use_cache=True;model.save_pretrained(checkpoint,safe_serialization=True)
        for name in ('tokenizer.json','native-tokenizer.json'):shutil.copyfile(Path(p['parent']['checkpoint'])/name,checkpoint/name)
        train_check()
        state.update(training_completed=True,phase='final-evaluation',training_seconds=time.time()-began-monitor_seconds,
                     checkpoint_files={f.name:sha(f) for f in checkpoint.iterdir() if f.is_file()})
        publish();optimizer.zero_grad(set_to_none=True)
        del optimizer,model,decay,nodecay,param,group,byid,order,examples
        gc.collect();torch.cuda.empty_cache();check()
        root=read(ROOT/'STATUS.json');root['research']['primary_fits_trained']+=1;root['research']['phase']='semantic-'+p['arm']+'-final-evaluation';save(ROOT/'STATUS.json',root)
        final_start=time.time()
        def final_check():
            check()
            if time.time()-final_start>=3600:raise TimeoutError('3600second final evaluation ceiling')
        model,info=GPT2LMHeadModel.from_pretrained(checkpoint,local_files_only=True,use_safetensors=True,attn_implementation='sdpa',output_loading_info=True)
        if any(info.values()):raise ValueError('Final checkpoint did not load exactly')
        model=model.to('cuda').eval();scores={};weight=state['checkpoint_files']['model.safetensors']
        from benchmark import capability as core,compact
        from model.scratch_practical_score import score as focused_score
        from model.scratch_transfer_score import score as transfer_score
        parent_goal_score=read(BASELINE/'score.json')
        for c in p['conditions']:
            final_check();name=c['name'];prompts=rows(c['prompts'])
            if len(prompts)!=c['count']:raise ValueError('Fixed final condition count differs')
            predict(model,codec,prompts,run/(name+'-predictions.jsonl'),check=final_check,status_path=run/(name+'-generation-status.json'))
            predictions=rows(run/(name+'-predictions.jsonl'))
            if name in ('goal','procedural'):
                tasks=[r for r in rows(BASELINE/'tasks.jsonl') if r['cohort']==name]
                with np.load(BASELINE/'targets.npz',allow_pickle=False) as bank:result=score_targets(tasks,bank,predictions)
                previous=dict(parent_goal_score,cases=[r for r in parent_goal_score['cases'] if r['cohort']==name])
            elif name=='core':
                tasks,targets,identity=core.load_release();meta=metadata(p,weight,identity);core.validate_run(meta,identity)
                if identity!=p['development_manifest_sha256']:raise ValueError('Core release differs')
                save(run/'core-benchmark-run.json',meta,new=True);result=core.score(tasks,targets,predictions)
                result.update(benchmark_manifest_sha256=identity,condition_sha256=core.validate_run(meta,identity),run_metadata=meta,run_metadata_sha256=sha(run/'core-benchmark-run.json'),eligible_for_core_comparison=not result['missing'] and not result['operational_errors'])
                previous=read(PARENT/'core-score.json')
            elif name=='compact':
                meta=metadata(p,weight,p['compact_manifest_sha256']);save(run/'compact-benchmark-run.json',meta,new=True)
                result=compact.score(compact.RELEASE,predictions,meta);previous=read(PARENT/'compact-score.json')
            else:
                result=(focused_score if name in ('wording','focused') or name.startswith('format-') else transfer_score)(rows(c['validation']),predictions)
                result['validation_sha256']=sha(c['validation']);previous=read(PARENT/(name+'-score.json'))
            result['predictions_sha256']=sha(run/(name+'-predictions.jsonl'));save(run/(name+'-score.json'),result,new=True)
            save(run/('parent14-'+name+'-comparison.json'),paired_components(previous,result),new=True)
            scores[name]=result;state.update(last_final_condition=name,last_final_correct=result['correct']);publish()
        del model;gc.collect();torch.cuda.empty_cache();final_check()
        clean=calls()==4561 and all(not x['missing'] and not x['operational_errors'] for x in scores.values())
        verdict=decision(scores,clean,p['baseline_goal_correct'])
        for path,h in p['files'].items():
            if sha(path)!=h:raise ValueError('Frozen file changed during fit')
        state.update(status='completed',phase='closed',seconds=time.time()-began,final_evaluation_seconds=time.time()-final_start,
                     peak_reserved_bytes=torch.cuda.max_memory_reserved(),**verdict);publish()
        close=dict(status='completed',finished=time.time(),optimizer_updates=1000,model_calls=calls(),private_model_calls=0,
                   checkpoint_sha256=weight,**{k:v for k,v in verdict.items() if k!='private_model_calls'},
                   conditions={name:{k:s[k] for k in ('total','correct','syntax_valid','constraints_valid','missing','operational_errors')} for name,s in scores.items()})
        save(run/'closeout.json',close,new=True)
    except BaseException as error:
        state.update(status='failed',seconds=time.time()-began,error=repr(error));publish()
        (run/'failure.txt').write_text(traceback.format_exc(),encoding='utf8')
        save(run/'closeout.json',dict(status='failed',optimizer_updates=state['optimizer_updates'],model_calls=calls(),private_model_calls=0,error=repr(error)),new=True)
        raise
    finally:
        append(dict(event='closed',id=p['id'],kind=p['kind'],arm=p['arm'],recorded_at=time.time(),**state))
        root=read(ROOT/'STATUS.json');r=root['research'];r.update(active_iteration=None,phase='semantic-'+p['arm']+'-'+state['status'])
        r['scratch_iteration_'+('15' if p['arm']=='procedural' else '16')]=dict(run=str(run),**state)
        if state['status']=='completed':
            for key in ('primary_iterations_fully_evaluated','primary_iterations_complete_main_benchmarks','primary_iterations_core_evaluated'):r[key]+=1
        save(ROOT/'STATUS.json',root)
    print(json.dumps(state),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['prepare']:prepare()
    elif len(sys.argv)==3 and sys.argv[1]=='execute':execute(Path(sys.argv[2]))
    else:raise SystemExit('prepare | execute PLAN_JSON; no scheduler or automatic dispatch')
