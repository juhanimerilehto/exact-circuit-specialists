"""Approved checkpoint continuation; same examples, model, schedule and raw tests."""
from contextlib import ExitStack
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import random
from types import SimpleNamespace
import sys
import time
import traceback

import numpy as np
from model import entangled_specialist_run as native
from model.normalized_pipeline_001 import BASE,ROOT,read,rows,save,sha,ledger
from model.entangled_specialist_data import OUT
from model.entangled_specialist_score import score,development_gate,confirmation_gate,paired
from model.scratch_training_checkpoint import inspect_checkpoint,load_checkpoint,save_checkpoint
from model.baseline import gpu_locks,join_job
from model.scratch_text_loader_qual import self_identity

SOURCE=BASE/'runs/qc-20261120-entangled-specialist-001'
RUN=BASE/'runs/qc-20261122-entangled-specialist-recovery-001'
STATE=SOURCE/'recovery-checkpoints/step-00002500'
DIAG=BASE/'runs/qc-20261122-entangled-interruption-audit-001'


def write(path,value,new=False):
    if not save(path,value,new=new):raise OSError('Finite recovery publication failed: '+str(path))


def publish(state):
    root=read(ROOT/'STATUS.json');root['research']['entangled_specialist_recovery_001']=dict(state,run=str(RUN));write(ROOT/'STATUS.json',root)


def check_plan(p):
    required=dict(id=RUN.name,start_step=2500,target_step=10000,max_new_optimizer_updates=7500,replayed_updates=2307,max_new_real_requests=2368,new_synthetic_histories=0,training_seconds=21600,generation_seconds=14400,wall_seconds=43200,gpu_wait_seconds=1800,reserved_bytes=8<<30,artifact_bytes=12<<30,checkpoint_steps=[3000,5000,7500,10000],max_additional_neural_restarts=0)
    for k,v in required.items():
        if p.get(k)!=v:raise ValueError('Approved finite continuation differs: '+k)
    if p['absolute_deadline']!=p['created']+43200:raise ValueError('Immutable recovery wall deadline')
    for f,h in p['files'].items():
        if sha(f)!=h:raise ValueError('Frozen continuation input changed: '+f)
    if any(importlib.metadata.version(k)!=v for k,v in p['packages'].items()):raise ValueError('Original qualified runtime differs')
    return p


def prepare():
    if RUN.exists():raise FileExistsError('Preserve all attempts')
    proof=read(ROOT/'entangled-recovery-preflight.json')
    if proof['status']!='passed' or proof['tests_passed']!=19:raise ValueError('Complete CPU recovery preflight required')
    for f,h in proof['files'].items():
        if sha(f)!=h:raise ValueError('Tested recovery source changed: '+f)
    original=read(SOURCE/'plan.json');verified=read(DIAG/'verified-evidence.json')
    if verified['latest_resumable_step']!=2500 or verified['durable_updates']!=4807 or verified['changed_files']:raise ValueError('Verified restoration source required')
    if any((SOURCE/n).exists() for n in ('development-predictions.jsonl','confirmation-predictions.jsonl','checkpoint')):raise ValueError('Never repeat candidate answers or replace a final model')
    inspect_checkpoint(STATE,plan_sha=sha(SOURCE/'plan.json'),schedule_sha=original['schedule_sha256'])
    files=dict(original['files'])
    for path in [SOURCE/'plan.json',SOURCE/'research-closeout.json',SOURCE/'steps.jsonl',SOURCE/'baseline-predictions.jsonl',SOURCE/'baseline-score.json',SOURCE/'initial-model.json',SOURCE/'candidate-resource.json',SOURCE/'baseline-resource.json',STATE/'manifest.json',STATE/'training-state.pt',DIAG/'verified-evidence.json']:
        files[str(path)]=sha(path)
    for name in ('model/entangled_specialist_recovery.py','model/entangled_recovery_control.py','model/entangled_specialist_recovery_verify.py','model/entangled_specialist_verify.py','tests/test_entangled_specialist_recovery.py','tests/test_entangled_recovery_control.py','docs/ENTANGLED-STATE-SPECIALIST-001-RECOVERY-PROPOSAL.md','docs/ENTANGLED-STATE-SPECIALIST-001-RECOVERY-RUN.md','benchmark/run-template.json','entangled-recovery-preflight.json'):
        files[str(ROOT/name)]=sha(ROOT/name)
    lengths=read(OUT/'lengths.json')['training'];order=list(rows(original['schedule']));old_steps=list(rows(SOURCE/'steps.jsonl'))
    token_count=sum(lengths[s['id']][1] for s in order[2500*16:])
    prefix_count=sum(r['supervised_tokens'] for r in old_steps[:2500])
    if prefix_count+token_count!=original['exposure']['supervised_tokens']:raise ValueError('Exact final trajectory exposure differs')
    now=time.time();p=dict(id=RUN.name,kind='checkpoint-training-continuation',source=str(SOURCE),created=now,absolute_deadline=now+43200,start_step=2500,target_step=10000,max_new_optimizer_updates=7500,replayed_updates=2307,original_executed_updates=4807,max_new_real_requests=2368,new_synthetic_histories=0,inherited_baseline_requests=800,inherited_resource_histories=8,training_seconds=21600,generation_seconds=14400,wall_seconds=43200,gpu_wait_seconds=1800,reserved_bytes=8<<30,artifact_bytes=12<<30,checkpoint_steps=[3000,5000,7500,10000],max_additional_neural_restarts=0,source_checkpoint=str(STATE),source_state_sha256=sha(STATE/'training-state.pt'),source_plan_sha256=sha(SOURCE/'plan.json'),schedule=original['schedule'],schedule_sha256=original['schedule_sha256'],tokenizer=original['tokenizer'],tokenizer_sha256=original['tokenizer_sha256'],train=original['train'],train_sha256=original['train_sha256'],packages=original['packages'],panels=original['panels'],files=files,runtime=sys.executable,command=[sys.executable,'-B','-m','model.entangled_specialist_recovery','execute'],new_supervised_tokens=token_count,unique_trajectory_supervised_tokens=original['exposure']['supervised_tokens'],new_training_draws=120000,cumulative_physical_training_draws=196912,authorization='User explicitly said Proceed to the proposed new bounded recovery window on2026-11-22. Continue the existing fit from verified2500;no new data/model/inference condition or answer retry.',original_deadline_preserved=original['absolute_deadline'],original_plan_remains_interrupted=True,selection=original['selection'],resource_qualification='Reuse unchanged architecture/runtime/precision/batch/native transport and original eight full4096-token histories;new synthetic histories0. Actual resumed100updates are counted within7500 and checked for speed/memory.',controller='Detached breakaway process; captured logs; registered Windows job; one worker; hard wall deadline; automatic post-exit CPU audit; no relaunch.')
    p['source_commit']=__import__('subprocess').check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True,creationflags=__import__('subprocess').CREATE_NO_WINDOW).strip()
    p['original_source_commit']=original['source_commit']
    check_plan(p);RUN.mkdir();write(RUN/'plan.json',p,new=True)
    ledger(dict(event='planned',id=RUN.name,kind=p['kind'],status='prepared',recorded_at=now,plan=str(RUN/'plan.json'),plan_sha256=sha(RUN/'plan.json'),max_new_optimizer_updates=7500,max_new_real_requests=2368,model_calls=0,optimizer_updates=0,absolute_deadline=p['absolute_deadline']))
    publish(dict(status='prepared',global_step=2500,optimizer_updates=0,real_model_calls=0,deadline=p['absolute_deadline']))
    print(json.dumps(dict(plan=str(RUN/'plan.json'),sha256=sha(RUN/'plan.json'),deadline=p['absolute_deadline'])),flush=True)


def restore_exact(directory,model,optimizer,*,plan_sha,schedule_sha):
    """Restore using the original helper; verify tensor, Adam and all RNG bytes."""
    import torch
    payload=torch.load(Path(directory)/'training-state.pt',map_location='cpu',weights_only=True)
    wanted_model=native.tensor_hash(SimpleNamespace(state_dict=lambda:payload['model']))
    wanted_optimizer=native.optimizer_hash(SimpleNamespace(param_groups=payload['optimizer']['param_groups'],state=payload['optimizer']['state']))
    manifest=load_checkpoint(directory,model,optimizer,plan_sha=plan_sha,schedule_sha=schedule_sha)
    if native.tensor_hash(model)!=wanted_model or native.optimizer_hash(optimizer)!=wanted_optimizer:raise ValueError('Restored model/Adam state differs')
    if random.getstate()!=payload['python_rng'] or not torch.equal(torch.get_rng_state(),payload['torch_rng']):raise ValueError('Restored CPU/Python RNG differs')
    if payload['cuda_rng'] and any(not torch.equal(a,b) for a,b in zip(torch.cuda.get_rng_state_all(),payload['cuda_rng'],strict=True)):raise ValueError('Restored CUDA RNG differs')
    return dict(step=manifest['step'],model_sha256=wanted_model,optimizer_sha256=wanted_optimizer,all_RNG_exact=True,model_exact=True,optimizer_exact=True,CPU_state_loads=2)


def predict_same(model,codec,prompts,output,check,state):
    # Only redirect the frozen routine's durable status path in this process.
    old=native.RUN
    try:
        native.RUN=RUN
        return native.predict(model,codec,prompts,output,check,state)
    finally:native.RUN=old


def execute():
    join_job(os.environ['QCM_ENTANGLED_JOB'])
    if (RUN/'run.json').exists():raise FileExistsError('No continuation restart')
    write(RUN/'process-identity.json',self_identity(),new=True)
    p=check_plan(read(RUN/'plan.json'))
    if os.environ.get('PYTORCH_CUDA_ALLOC_CONF')!='roundup_power2_divisions:2':raise ValueError('Qualified allocator required')
    state=dict(status='waiting-exclusive-GPU',phase='admission',started=time.time(),pid=os.getpid(),global_step=2500,optimizer_updates=0,real_model_calls=0,replayed_updates=0,inherited_baseline_requests=800,inherited_synthetic_histories=8,new_synthetic_histories=0,generation_seconds=0.)
    write(RUN/'run.json',state,new=True);publish(state);ledger(dict(event='running',id=RUN.name,kind=p['kind'],recorded_at=time.time(),**state))
    def check():
        import torch
        if time.time()>=p['absolute_deadline']-1800:raise TimeoutError('Recovery deadline with1800second audit reserve')
        if (RUN/'STOP').exists() or (ROOT/'STOP').exists():raise InterruptedError('STOP')
        if __import__('shutil').disk_usage(BASE).free<20*(1<<30):raise OSError('20GiB free floor')
        if state['optimizer_updates']>7500 or state['real_model_calls']>2368:raise ValueError('Approved continuation budget exceeded')
        if torch.cuda.is_initialized() and torch.cuda.max_memory_reserved()>8<<30:raise MemoryError('8GiB own peak memory ceiling')
    try:
        with ExitStack() as stack:
            began=time.time();admitted=False
            while time.time()<min(began+1800,p['absolute_deadline']-1800):
                check()
                try:locks=gpu_locks(BASE,stack);admitted=True;break
                except OSError:stack.close();stack=ExitStack();time.sleep(5)
            if not admitted:raise TimeoutError('Bounded exclusive GPU admission')
            try:run_admitted(p,state,check,locks)
            finally:stack.close()
    except BaseException as exc:
        state.update(status='failed',error=repr(exc),elapsed=time.time()-state['started']);write(RUN/'failure.json',dict(error=repr(exc),traceback=traceback.format_exc()),new=True);raise
    finally:
        write(RUN/'run.json',state);publish(state);ledger(dict(event='closed',id=RUN.name,kind=p['kind'],recorded_at=time.time(),**state))


def run_admitted(p,state,check,locks):
    import torch
    from benchmark.capability import assess
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or torch.cuda.mem_get_info()[0]<8<<30:raise RuntimeError('Same CUDA/BF16/eightGiB-free admission required')
    if __import__('shutil').disk_usage(BASE).free<32*(1<<30):raise OSError('12GiB artifacts plus20GiB floor')
    write(RUN/'gpu-admission.json',dict(locks=locks,admitted_at=time.time()),new=True)
    model=native.new_model(4101).cuda();model.config.use_cache=False
    optimizer=torch.optim.AdamW([dict(params=[t for t in model.parameters() if t.ndim>=2],weight_decay=.1),dict(params=[t for t in model.parameters() if t.ndim<2],weight_decay=0.)],lr=3e-4,betas=(.9,.95),eps=1e-8,foreach=False)
    restored=restore_exact(p['source_checkpoint'],model,optimizer,plan_sha=p['source_plan_sha256'],schedule_sha=p['schedule_sha256'])
    if restored['step']!=2500 or sum(t.numel() for t in model.parameters())!=native.PARAMETERS:raise ValueError('Exact original2500state required')
    write(RUN/'restoration.json',restored,new=True);check()
    codec=native.Codec(p['tokenizer'],p['tokenizer_sha256']);corpus={r['id']:r for r in rows(p['train'])};order=[r['id'] for r in rows(p['schedule'])]
    prior_steps={r['step']:r for r in rows(SOURCE/'steps.jsonl')};supervised=0;replay_max_delta=0.;model.train();training_began=time.time();state['phase']='training';state['status']='running';publish(state)
    def traincheck():
        check()
        elapsed=time.time()-training_began
        if elapsed>=21600 or state['optimizer_updates']<100 and elapsed>=300:raise TimeoutError('Resumed training/counted canary ceiling')
    with (RUN/'steps.jsonl').open('x',encoding='utf8') as log:
        for step in range(2501,10001):
            traincheck();ids=order[(step-1)*16:step*16]
            if len(ids)!=16:raise ValueError('Complete original16draw batch required')
            for group in optimizer.param_groups:group['lr']=native.learning_rate(step)
            examples=[native.training_example(codec,corpus[k]['prompt'],corpus[k]['reference']) for k in ids]
            event=native.training_update(model,optimizer,examples,microbatch=2,device='cuda',check=traincheck,padded_length=320)
            supervised+=event['supervised_tokens'];new_step=step-2500
            if step<=4807:
                if event['supervised_tokens']!=prior_steps[step]['supervised_tokens']:raise ValueError('Replayed training batch target exposure differs')
                replay_max_delta=max(replay_max_delta,abs(event['loss']-prior_steps[step]['loss']))
            event.update(step=step,new_step=new_step,draws=step*16,new_draws=new_step*16,learning_rate=native.learning_rate(step),elapsed=time.time()-training_began,replay_of_interrupted_update=step<=4807)
            log.write(json.dumps(event)+'\n');log.flush();os.fsync(log.fileno())
            state.update(global_step=step,optimizer_updates=new_step,replayed_updates=min(step,4807)-2500,training_seconds=time.time()-training_began,replay_loss_max_abs_delta=replay_max_delta)
            if new_step==100:
                seconds=time.time()-training_began
                if seconds/100*7500*1.3>21600:raise TimeoutError('Counted resumed100update projection exceeds6hours')
                write(RUN/'canary.json',dict(status='passed',new_updates=100,global_step=2600,seconds=seconds,projection_with_margin=seconds/100*7500*1.3),new=True)
            if step in p['checkpoint_steps']:
                native.save_checkpoint(RUN,model,optimizer,step=step,elapsed=time.time()-training_began,plan_sha=sha(RUN/'plan.json'),schedule_sha=p['schedule_sha256'])
            if new_step%100==0:
                write(RUN/'run.json',state);publish(state);print(json.dumps(dict(phase='training',global_step=step,new_updates=new_step)),flush=True)
                if sum(f.stat().st_size for f in RUN.rglob('*') if f.is_file())>p['artifact_bytes']:raise OSError('12GiB artifact limit')
    if supervised!=p['new_supervised_tokens']:raise ValueError('Exact continued supervised token exposure differs')
    write(RUN/'training-completed.json',dict(global_step=10000,new_updates=7500,replayed_updates=2307,cumulative_executed_updates=12307,new_draws=120000,cumulative_executed_draws=196912,new_supervised_tokens=supervised,seconds=time.time()-training_began,replay_loss_max_abs_delta=replay_max_delta),new=True)
    model.config.use_cache=True;checkpoint=RUN/'checkpoint';checkpoint.mkdir();model.save_pretrained(checkpoint,safe_serialization=True)
    __import__('shutil').copyfile(p['tokenizer'],checkpoint/'tokenizer.json')
    write(checkpoint/'native-tokenizer.json',dict(kind='digit-isolated-byte-bpe-causal',bos=0,separator=1,eos=2,pad=3,vocab=1497,context=8192,max_prompt=3072,output_cap=4096,sha256=p['tokenizer_sha256']),new=True)
    write(RUN/'checkpoint-files.json',{f.name:sha(f) for f in checkpoint.iterdir() if f.is_file()},new=True)
    del optimizer;gc.collect();torch.cuda.empty_cache();before=native.tensor_hash(model);state['phase']='evaluation';publish(state)
    def generate(name,prompts):
        began=time.time()
        def gencheck():
            check()
            if state['generation_seconds']+time.time()-began>14400:raise TimeoutError('Fourhour generation limit')
        predict_same(model,codec,list(rows(prompts)),RUN/(name+'-predictions.jsonl'),gencheck,state)
        state['generation_seconds']+=time.time()-began;return list(rows(RUN/(name+'-predictions.jsonl')))
    def scored(name,split,preds):
        with np.load(OUT/split/'targets.npz',allow_pickle=False) as z:result=score(list(rows(OUT/split/'validation.jsonl')),z,preds)
        write(RUN/(name+'-score.json'),result,new=True);return result
    development=scored('development','development',generate('development',OUT/'development/prompts.jsonl'))
    write(RUN/'paired-baseline.json',paired(read(SOURCE/'baseline-score.json'),development),new=True)
    for panel in p['panels']:
        directory=Path(panel['directory'])
        disclosure=read(ROOT/'benchmark/run-template.json')
        disclosure.update(benchmark_manifest_sha256=sha(directory/'manifest.json'),status='incomplete',model_id=RUN.name+'-global10000',model_revision=read(RUN/'checkpoint-files.json')['model.safetensors'],training_data_disclosure='Own seed4101 scratch lineage;trainSHA '+p['train_sha256']+';resume2500;7500continued updates including2307replayed;no pretrained weights or private inference.',transport_template='BOS0+exactEnglish+SEP1;independent left padding/logical positions;EOS2/PAD3;native1497byteBPE',runtime='Torch'+p['packages']['torch']+';transformers'+p['packages']['transformers']+';GPUFP32/eager/batch4/TF32off/context8192;native token evidence in '+str(RUN/(panel['name']+'-predictions.jsonl')),notes='One raw first response per fixed ID;finalglobal10000checkpoint only;no normalization,extraction,repair,retries,tools or hidden compiler. Recovery and original evidence separately retained.')
        write(RUN/(panel['name']+'-benchmark-run.json'),disclosure,new=True)
        preds=generate(panel['name'],directory/'prompts.jsonl');byid={r['id']:r for r in preds};cases=[]
        with np.load(directory/'targets.npz',allow_pickle=False) as z:
            for task in rows(directory/'tasks.jsonl'):cases.append(dict(id=task['id'],**assess(task,z[task['id']],byid[task['id']]['circuit'])))
        write(RUN/(panel['name']+'-score.json'),dict(total=384,correct=sum(c['correct'] for c in cases),cases=cases,condition='native-FP32-eager-batch4-4096'),new=True)
        disclosure['status']='completed';write(RUN/(panel['name']+'-benchmark-run.json'),disclosure)
    passed=development_gate(development);write(RUN/'development-decision.json',dict(passed=passed,checkpoint_selection='global10000only'),new=True)
    strict=False
    if passed:
        write(RUN/'confirmation-lock.json',dict(checkpoint_files=read(RUN/'checkpoint-files.json'),inference='native-FP32-eager-batch4-greedy4096',development_score_sha256=sha(RUN/'development-score.json'),prompts_sha256=sha(OUT/'confirmation/prompts.jsonl')),new=True)
        strict=confirmation_gate(scored('confirmation','confirmation',generate('confirmation',OUT/'confirmation/prompts.jsonl')))
    else:write(RUN/'confirmation-not-run.json',dict(reason='Frozen development gate failed',requests=800,correct=None),new=True)
    if native.tensor_hash(model)!=before:raise ValueError('Evaluation changed trained weights')
    write(RUN/'weights-after-evaluation.json',dict(tensor_sha256=before,unchanged=True),new=True);check_plan(p);check()
    state.update(status='completed',phase='awaiting-post-exit-audit',development_correct=development['correct'],development_total=800,development_gate_passed=passed,strict_confirmation_passed=strict,human_confirmation='not_run',promoted=False,peak_reserved_bytes=torch.cuda.max_memory_reserved(),elapsed=time.time()-state['started']);write(RUN/'closeout.json',state,new=True)


def close_verified():
    result=read(RUN/'post-exit-audit/verified-evidence.json');state=read(RUN/'run.json')
    if result['status']!='completed' or result['score_discrepancies'] or state['status']!='completed':raise ValueError('Fully verified worker required')
    outcome='qualified-on-frozen-synthetic-scope' if state['strict_confirmation_passed'] else 'rejected-by-frozen-specialist-gate'
    closed=dict(status='completed-and-independently-verified',outcome=outcome,original_run=str(SOURCE),original_run_status='interrupted-preserved',verification=str(RUN/'post-exit-audit/verified-evidence.json'),verification_sha256=sha(RUN/'post-exit-audit/verified-evidence.json'),worker=state,model_calls_this_closeout=0,optimizer_updates_this_closeout=0,human_confirmation='not_run',promoted=False)
    write(RUN/'research-closeout.json',closed,new=True);publish(dict(closed,global_step=10000))
    ledger(dict(event='research-closed',id=RUN.name,kind='checkpoint-training-continuation',recorded_at=time.time(),**closed))


if __name__=='__main__':
    if sys.argv[1:]==['prepare']:prepare()
    elif sys.argv[1:]==['execute']:execute()
    else:raise SystemExit('prepare or execute; one approved continuation')
