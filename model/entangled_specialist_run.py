"""One finite fresh scratch specialist fit; complete first-response circuits only."""
from contextlib import ExitStack
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
from model.normalized_pipeline_001 import BASE,ROOT,read,rows,save,sha,ledger
from model.entangled_specialist_data import OUT,RUN as DATA_RUN,TOKENIZER,TOKENIZER_SHA
from model.entangled_specialist_data_audit import RUN as DATA_AUDIT
from model.entangled_specialist_score import score,development_gate,confirmation_gate,paired
from model.scratch_bpe import Codec,BOS,SEP,EOS,PAD
from model.scratch_causal_greedy import responses
from model.scratch_practical_gpt import new_model,training_example,PARAMETERS
from model.scratch_practical_run_v2 import training_update
from model.scratch_training_checkpoint import save_checkpoint
from model.baseline import gpu_locks
from model.scratch_text_loader_qual import self_identity

RUN=BASE/'runs/qc-20261120-entangled-specialist-001'
BASELINE=BASE/'runs/qc-20261115-scratch-iteration-013/checkpoint'


def write(path,value,new=False):
    if not save(path,value,new=new):raise OSError('Finite status publication failed: '+str(path))


def publish(state):
    root=read(ROOT/'STATUS.json');root['research']['entangled_specialist_run_001']=dict(state,run=str(RUN))
    write(ROOT/'STATUS.json',root)


def validate_plan(p,files=True):
    required=dict(id=RUN.name,parameters=PARAMETERS,seed=4101,steps=10000,batch=16,microbatch=2,padded_length=320,
                  training_seconds=21600,generation_seconds=14400,resource_seconds=1200,wall_seconds=43200,
                  gpu_wait_seconds=1800,reserved_bytes=8<<30,artifact_bytes=12<<30,
                  max_real_requests=3168,synthetic_sequences=8,max_model_histories=3176,
                  checkpoint_steps=[100,500,2500,5000,10000],max_recoveries=0)
    for k,v in required.items():
        if p.get(k)!=v:raise ValueError('Finite specialist contract differs: '+k)
    if p['absolute_deadline']!=p['created']+p['wall_seconds']:raise ValueError('Immutable absolute wall bound')
    if files:
        for f,h in p['files'].items():
            if sha(f)!=h:raise ValueError('Frozen input changed: '+f)
    return p


def prepare():
    if RUN.exists():raise FileExistsError('Never overwrite or repeat a fit')
    admission=read(OUT/'admission.json');exitproof=read(DATA_AUDIT/'process-exit.json')
    if not admission['training_admitted'] or not exitproof['both_exited'] or not exitproof['exec_session_consumed']:
        raise ValueError('Admitted data and exited independent auditor required')
    if admission['maximum_tokens']['train:complete']>320:raise ValueError('Measured complete training rows must fit320')
    for name,h in admission['all_data_file_sha256'].items():
        if sha(OUT/name)!=h:raise ValueError('Admitted data changed')
    codec=Codec(TOKENIZER,TOKENIZER_SHA);core=ROOT/'benchmark/releases/capability-v1';compact=ROOT/'benchmark/releases/compact-v1'
    if not compact.exists():raise FileNotFoundError('Explicit compact release path needs correction before any plan/model launch')
    panels=[dict(name='core',count=384,directory=str(core)),dict(name='compact',count=384,directory=str(compact))]
    prefixes=[]
    for file in [OUT/'development/prompts.jsonl',OUT/'confirmation/prompts.jsonl',*[Path(c['directory'])/'prompts.jsonl' for c in panels]]:
        for r in rows(file):prefixes.append(len(codec.encode_prompt(r['prompt'])))
    paths=[OUT/'admission.json',OUT/'manifest.json',DATA_AUDIT/'verified-evidence.json',DATA_AUDIT/'process-exit.json',DATA_RUN/'process-exit.json',DATA_RUN/'plan.json',DATA_AUDIT/'plan.json',TOKENIZER]
    paths += [OUT/name for name in admission['all_data_file_sha256']]
    for c in panels:paths += [Path(c['directory'])/n for n in ('manifest.json','prompts.jsonl','tasks.jsonl','targets.npz')]
    paths += [p for p in BASELINE.iterdir() if p.is_file()]
    source_names=['model/entangled_specialist_run.py','model/entangled_specialist_score.py','model/entangled_specialist_spec.py','model/entangled_specialist_data.py','model/entangled_specialist_data_audit.py','model/normalized_pipeline_001.py','model/scratch_text_loader_qual.py','model/scratch_bpe.py','model/scratch_causal_greedy.py','model/scratch_practical_gpt.py','model/scratch_practical_run_v2.py','model/scratch_fixed_batches.py','model/scratch_batches.py','model/scratch_training_checkpoint.py','model/run_io.py','model/baseline.py','benchmark/capability.py','benchmark/capability_math.py','benchmark/semantics.py','tests/test_entangled_specialist_run.py','tests/test_entangled_specialist_score.py','docs/ENTANGLED-STATE-SPECIALIST-001-FIT.md']
    paths += [ROOT/n for n in source_names]
    now=time.time();p=dict(id=RUN.name,kind='scratch-specialist-training',run=str(RUN),created=now,absolute_deadline=now+43200,parameters=PARAMETERS,seed=4101,steps=10000,batch=16,microbatch=2,padded_length=320,training_seconds=21600,generation_seconds=14400,resource_seconds=1200,wall_seconds=43200,gpu_wait_seconds=1800,reserved_bytes=8<<30,artifact_bytes=12<<30,max_real_requests=3168,synthetic_sequences=8,max_model_histories=3176,checkpoint_steps=[100,500,2500,5000,10000],max_recoveries=0,tokenizer=str(TOKENIZER),tokenizer_sha256=TOKENIZER_SHA,train=str(OUT/'train.jsonl'),train_sha256=sha(OUT/'train.jsonl'),schedule=str(OUT/'schedule.jsonl'),schedule_sha256=sha(OUT/'schedule.jsonl'),baseline_checkpoint=str(BASELINE),baseline_weights_sha256=sha(BASELINE/'model.safetensors'),max_prefix=max(prefixes),panels=panels,packages={k:importlib.metadata.version(k) for k in ('torch','transformers','tokenizers','numpy','qiskit','safetensors')},files={str(f):sha(f) for f in dict.fromkeys(paths)},runtime=sys.executable,command=[sys.executable,'-B','-m','model.entangled_specialist_run','execute'],initialization='New GPT2 constructor only; no source/teacher/model tensor transplant. Existing tokenizer only.',authorization='User Proceed to Bell/GHZ specialization. One fresh fit, fixed final-only eligibility, full fixed development/public panels and conditional fresh confirmation; no scheduler or promotion.',resource_amendment='All actual complete training rows<=299: pad320 instead of prospective896, no native tokens/targets/order/exposures dropped. Eight synthetic full histories split four baseline, four candidate after counted100updates; candidate fixture preserves actual model/Adam/RNG.',exposure={**admission['exposure'],'padded_tokens':160000*320},selection='Final10000only; advance on frozen development gate, qualify strictly only800/800confirmation+400/400both views; human pending. No private96-case inference.')
    p['source_commit']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)).strip()
    p['runtime_executables']={str(Path(f)):sha(f) for f in dict.fromkeys([sys.executable,getattr(sys,'_base_executable',sys.executable)])}
    p['files'].update(p['runtime_executables'])
    validate_plan(p,files=False);RUN.mkdir();write(RUN/'plan.json',p,new=True)
    ledger(dict(event='planned',id=RUN.name,kind=p['kind'],status='prepared',recorded_at=now,plan=str(RUN/'plan.json'),plan_sha256=sha(RUN/'plan.json'),steps=10000,max_model_histories=3176,model_calls=0,optimizer_updates=0,absolute_deadline=p['absolute_deadline']))
    publish(dict(status='prepared',plan=str(RUN/'plan.json'),model_calls=0,optimizer_updates=0))
    print(json.dumps(dict(plan=str(RUN/'plan.json'),sha256=sha(RUN/'plan.json'),max_prefix=p['max_prefix'],deadline=p['absolute_deadline'])),flush=True)


def learning_rate(step):
    return 3e-4*step/250 if step<=250 else 3e-5+(3e-4-3e-5)*.5*(1+math.cos(math.pi*(step-250)/9750))


def tensor_hash(model):
    h=hashlib.sha256()
    for name,t in sorted(model.state_dict().items()):h.update(name.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def optimizer_hash(optimizer):
    h=hashlib.sha256()
    for group in optimizer.param_groups:
        h.update(json.dumps({k:v for k,v in group.items() if k!='params'},sort_keys=True).encode())
        for param in group['params']:
            for name,value in sorted(optimizer.state.get(param,{}).items()):
                h.update(name.encode())
                if hasattr(value,'detach'):
                    array=value.detach().cpu().contiguous().numpy();h.update(str(array.dtype).encode());h.update(str(array.shape).encode());h.update(array.tobytes())
                else:h.update(repr(value).encode())
    return h.hexdigest()


def predict(model,codec,prompts,output,check,state):
    import torch
    if len({r['id'] for r in prompts})!=len(prompts) or any(set(r)!={'id','prompt'} for r in prompts):raise ValueError('Unique prompt-only inference export')
    model.eval();model.config._attn_implementation='eager';completed=0
    with output.open('x',encoding='utf8') as stream:
        for offset in range(0,len(prompts),4):
            check();batch=prompts[offset:offset+4];native=[codec.encode_prompt(r['prompt']) for r in batch];width=max(map(len,native))
            padded=[[PAD]*(width-len(x))+x for x in native];masks=[[0]*(width-len(x))+[1]*len(x) for x in native]
            x=torch.tensor(padded,device='cuda');mask=torch.tensor(masks,device='cuda');histories=[[] for _ in batch];persisted=[];began=time.time()
            state['real_model_calls']+=len(batch);write(RUN/'run.json',state)
            try:
                with torch.inference_mode():
                    for index,ended in responses(model,x,mask,eos=EOS,pad=PAD,outputs=histories,check=check,max_tokens=4096):
                        raw,invalid,decoded=codec.decode_answer(histories[index])
                        if ended!=decoded:raise ValueError('Native termination evidence differs')
                        row=dict(id=batch[index]['id'],circuit=raw,attempt=1,input_ids=native[index],model_input_ids=padded[index],attention_mask=masks[index],batch_case_ids=[r['id'] for r in batch],output_ids=histories[index],finish_reason='eos' if ended else 'token_budget',seconds=time.time()-began)
                        if invalid:row['invalid_encoding']=invalid
                        stream.write(json.dumps(row)+'\n');stream.flush();os.fsync(stream.fileno());persisted.append(row['id']);completed+=1
            except BaseException:
                write(output.with_suffix('.interrupted.json'),dict(ids=[r['id'] for r in batch],input_ids=native,model_input_ids=padded,attention_mask=masks,output_ids=histories,persisted_ids=persisted),new=True);raise
            del x,mask;write(RUN/'run.json',state)
    if completed!=len(prompts):raise ValueError('Incomplete first responses')


def fixture(model,p,check,state,label,optimizer=None):
    import torch
    began=time.time();before=tensor_hash(model);optimizer_before=optimizer_hash(optimizer) if optimizer else None;rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state_all();py_rng=random.getstate();saved=[]
    if optimizer:
        for entry in optimizer.state.values():
            for name,t in entry.items():
                if isinstance(t,torch.Tensor) and t.device.type=='cuda':saved.append((entry,name,t.detach().cpu()))
        for entry,name,t in saved:entry[name]=t
    gc.collect();torch.cuda.empty_cache();model.eval();model.config._attn_implementation='eager';width=p['max_prefix']
    x=torch.tensor([[BOS]+[4]*(width-2)+[SEP]]*4,device='cuda');mask=torch.ones_like(x);histories=[[] for _ in range(4)]
    def bounded():
        check()
        if time.time()-began>p['resource_seconds']-state['resource_seconds']:raise TimeoutError('Combined1200second fixture bound')
    state['synthetic_sequences']+=4;write(RUN/'run.json',state)
    with torch.inference_mode():
        for _,_ in responses(model,x,mask,eos=-1,pad=PAD,outputs=histories,check=bounded,max_tokens=4096):pass
    if list(map(len,histories))!=[4096]*4 or tensor_hash(model)!=before or not torch.equal(rng,torch.get_rng_state()) or py_rng!=random.getstate() or any(not torch.equal(a,b) for a,b in zip(cuda_rng,torch.cuda.get_rng_state_all(),strict=True)):
        raise ValueError('Fixture mutated model/RNG or incomplete full histories')
    del x,mask;gc.collect();torch.cuda.empty_cache()
    for entry,name,t in saved:entry[name]=t.cuda()
    if optimizer and optimizer_hash(optimizer)!=optimizer_before:raise ValueError('Resource fixture changed actual Adam state')
    write(RUN/(label+'-resource.json'),dict(status='passed',histories=histories,prefix=width,outputs=4096,EOS_disabled_for_synthetic_only=True,performance_evidence=False,weights_unchanged=True,RNG_unchanged=True,optimizer_CPU_offloaded=bool(optimizer),optimizer_unchanged=True,optimizer_sha256=optimizer_before),new=True)
    state['resource_seconds']+=time.time()-began
    if state['resource_seconds']>1200:raise TimeoutError('Combined resource ceiling including optimizer restoration')
    model.config._attn_implementation='sdpa';write(RUN/'run.json',state)


def execute():
    p=validate_plan(read(RUN/'plan.json'))
    if (RUN/'run.json').exists():raise FileExistsError('No model-run restart')
    if any(importlib.metadata.version(k)!=v for k,v in p['packages'].items()):raise ValueError('Frozen runtime versions differ')
    if os.environ.get('PYTORCH_CUDA_ALLOC_CONF')!='roundup_power2_divisions:2':raise ValueError('Declared allocator required')
    state=dict(status='waiting-for-exclusive-GPU',phase='admission',started=time.time(),pid=os.getpid(),optimizer_updates=0,real_model_calls=0,synthetic_sequences=0,resource_seconds=0.,generation_seconds=0.)
    write(RUN/'run.json',state,new=True);write(RUN/'process-identity.json',self_identity(),new=True)
    ledger(dict(event='running',id=RUN.name,kind=p['kind'],recorded_at=time.time(),**state));publish(state)
    def check():
        import torch
        if time.time()>=p['absolute_deadline']:raise TimeoutError('Original12hour wall deadline')
        if (RUN/'STOP').exists() or (ROOT/'STOP').exists():raise InterruptedError('STOP')
        if shutil.disk_usage(BASE).free<20*(1<<30):raise OSError('20GiB free floor')
        if state['real_model_calls']>3168 or state['synthetic_sequences']>8 or state['optimizer_updates']>10000:raise ValueError('Finite inference/update budget')
        if torch.cuda.is_initialized() and torch.cuda.max_memory_reserved()>p['reserved_bytes']:raise MemoryError('8GiB own peak memory')
    try:
        with ExitStack() as stack:
            admitted=False;began=time.time()
            while time.time()<min(began+1800,p['absolute_deadline']):
                if (RUN/'STOP').exists() or (ROOT/'STOP').exists():raise InterruptedError('STOP')
                try:locks=gpu_locks(BASE,stack);admitted=True;break
                except OSError:stack.close();stack=ExitStack();time.sleep(5)
            if not admitted:raise TimeoutError('Finite1800second exclusive GPU admission')
            # Keep the replacement ExitStack alive through the whole experiment.
            try:run_admitted(p,state,check,locks)
            finally:stack.close()
    except BaseException as exc:
        state.update(status='failed',error=repr(exc),elapsed=time.time()-state['started']);write(RUN/'failure.json',dict(error=repr(exc),traceback=traceback.format_exc()),new=True);raise
    finally:
        write(RUN/'run.json',state);ledger(dict(event='closed',id=RUN.name,kind=p['kind'],recorded_at=time.time(),**state));publish(state)
    print(json.dumps(state),flush=True)


def run_admitted(p,state,check,locks):
    import torch
    from transformers import GPT2LMHeadModel
    from benchmark.capability import assess
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or torch.cuda.mem_get_info()[0]<8<<30:raise RuntimeError('CUDA BF16 and8GiB free admission required')
    if shutil.disk_usage(BASE).free<32*(1<<30):raise OSError('12GiB artifacts plus20GiB free floor required')
    write(RUN/'gpu-admission.json',dict(status='admitted',locks=locks,seconds=time.time()-state['started']),new=True)
    state.update(status='running',phase='baseline');publish(state);codec=Codec(TOKENIZER,TOKENIZER_SHA)
    def gencheck():
        check()
        if time.time()-generation_began>p['generation_seconds']-state['generation_seconds']:raise TimeoutError('Combined4hour generation ceiling')
    def generate(model,name,prompts):
        nonlocal generation_began
        generation_began=time.time();path=RUN/(name+'-predictions.jsonl')
        predict(model,codec,list(rows(prompts)),path,gencheck,state);state['generation_seconds']+=time.time()-generation_began;return list(rows(path))
    def specialist_score(name,predictions,split):
        material=list(rows(OUT/split/'validation.jsonl'))
        with np.load(OUT/split/'targets.npz',allow_pickle=False) as bank:result=score(material,bank,predictions)
        write(RUN/(name+'-score.json'),result,new=True);return result
    generation_began=0.
    model,info=GPT2LMHeadModel.from_pretrained(p['baseline_checkpoint'],local_files_only=True,use_safetensors=True,attn_implementation='eager',output_loading_info=True)
    if any(info.values()) or sum(t.numel() for t in model.parameters())!=PARAMETERS:raise ValueError('Exact scratch13 baseline load')
    model=model.cuda().eval();fixture(model,p,check,state,'baseline')
    baseline=specialist_score('baseline',generate(model,'baseline',OUT/'development/prompts.jsonl'),'development')
    del model;gc.collect();torch.cuda.empty_cache();check()
    state['phase']='training';publish(state);random.seed(4101);model=new_model(4101).cuda().train();model.config.use_cache=False
    write(RUN/'initial-model.json',dict(parameters=PARAMETERS,seed=4101,model_tensors_sha256=tensor_hash(model),parent=None,teacher=None),new=True)
    decay=[t for t in model.parameters() if t.ndim>=2];other=[t for t in model.parameters() if t.ndim<2]
    optimizer=torch.optim.AdamW([dict(params=decay,weight_decay=.1),dict(params=other,weight_decay=0.)],lr=3e-4,betas=(.9,.95),eps=1e-8,foreach=False)
    corpus={r['id']:r for r in rows(OUT/'train.jsonl')};order=[r['id'] for r in rows(OUT/'schedule.jsonl')];training_began=time.time();supervised=0
    def traincheck():
        check()
        if time.time()-training_began-state['resource_seconds']+baseline_resource_seconds>21600:raise TimeoutError('Six active training hours')
        if state['optimizer_updates']<100 and time.time()-training_began>300:raise TimeoutError('Counted100update canary300seconds')
    baseline_resource_seconds=state['resource_seconds']
    with (RUN/'steps.jsonl').open('x',encoding='utf8') as log:
        for step in range(1,10001):
            traincheck();ids=order[(step-1)*16:step*16]
            if len(ids)!=16:raise ValueError('Exact16draw update required')
            for g in optimizer.param_groups:g['lr']=learning_rate(step)
            examples=[training_example(codec,corpus[k]['prompt'],corpus[k]['reference']) for k in ids]
            event=training_update(model,optimizer,examples,microbatch=2,device='cuda',check=traincheck,padded_length=320)
            state['optimizer_updates']=step;supervised+=event['supervised_tokens'];event.update(step=step,draws=step*16,elapsed=time.time()-training_began,learning_rate=learning_rate(step))
            log.write(json.dumps(event)+'\n');log.flush();os.fsync(log.fileno())
            if step==100:
                elapsed=time.time()-training_began
                if elapsed>300 or elapsed/100*10000*1.3>21600:raise TimeoutError('Counted training canary projection failed')
                write(RUN/'canary.json',dict(status='passed',updates=100,seconds=elapsed,projection_with_margin=elapsed*130),new=True)
                optimizer.zero_grad(set_to_none=True);fixture(model,p,check,state,'candidate',optimizer);model.train()
            if step in p['checkpoint_steps']:
                save_checkpoint(RUN,model,optimizer,step=step,elapsed=time.time()-training_began,plan_sha=sha(RUN/'plan.json'),schedule_sha=p['schedule_sha256'])
            if step%100==0:
                write(RUN/'run.json',state);publish(state)
                if sum(f.stat().st_size for f in RUN.rglob('*') if f.is_file())>p['artifact_bytes']:raise OSError('12GiB artifact ceiling')
    if supervised!=p['exposure']['supervised_tokens']:raise ValueError('Actual supervised exposure differs')
    model.config.use_cache=True;checkpoint=RUN/'checkpoint';checkpoint.mkdir();model.save_pretrained(checkpoint,safe_serialization=True);shutil.copyfile(TOKENIZER,checkpoint/'tokenizer.json')
    write(checkpoint/'native-tokenizer.json',dict(kind='digit-isolated-byte-bpe-causal',bos=BOS,separator=SEP,eos=EOS,pad=PAD,vocab=1497,context=8192,max_prompt=3072,output_cap=4096,sha256=TOKENIZER_SHA),new=True)
    write(RUN/'checkpoint-files.json',{f.name:sha(f) for f in checkpoint.iterdir() if f.is_file()},new=True)
    del optimizer;gc.collect();torch.cuda.empty_cache();state['phase']='final-development';publish(state);before_evaluation=tensor_hash(model)
    development=specialist_score('development',generate(model,'development',OUT/'development/prompts.jsonl'),'development');write(RUN/'paired-baseline.json',paired(baseline,development),new=True)
    for panel in p['panels']:
        directory=Path(panel['directory']);preds=generate(model,panel['name'],directory/'prompts.jsonl');byid={r['id']:r for r in preds};cases=[]
        with np.load(directory/'targets.npz',allow_pickle=False) as bank:
            for task in rows(directory/'tasks.jsonl'):cases.append(dict(id=task['id'],**assess(task,bank[task['id']],byid.get(task['id'],{}).get('circuit',''))))
        write(RUN/(panel['name']+'-score.json'),dict(total=384,correct=sum(c['correct'] for c in cases),cases=cases,condition='native-FP32-eager-batch4-4096'),new=True)
    passed=development_gate(development);write(RUN/'development-decision.json',dict(passed=passed,checkpoint_selection='final10000only'),new=True)
    if passed:
        write(RUN/'confirmation-lock.json',dict(checkpoint_files=read(RUN/'checkpoint-files.json'),inference='native-FP32-eager-batch4-greedy4096',development_score_sha256=sha(RUN/'development-score.json'),prompts_sha256=sha(OUT/'confirmation/prompts.jsonl')),new=True)
        confirmation=specialist_score('confirmation',generate(model,'confirmation',OUT/'confirmation/prompts.jsonl'),'confirmation')
        strict=confirmation_gate(confirmation)
    else:
        strict=False;write(RUN/'confirmation-not-run.json',dict(reason='Frozen development gate failed',requests=800,correct=None),new=True)
    if tensor_hash(model)!=before_evaluation:raise ValueError('Evaluation changed candidate tensors')
    write(RUN/'weights-after-evaluation.json',dict(tensor_sha256=before_evaluation,unchanged=True),new=True)
    validate_plan(p);state.update(status='completed',phase='awaiting-post-exit-audit',development_correct=development['correct'],development_total=800,development_gate_passed=passed,strict_confirmation_passed=strict,human_confirmation='not_run',promoted=False,peak_reserved_bytes=torch.cuda.max_memory_reserved(),elapsed=time.time()-state['started'])
    write(RUN/'closeout.json',state,new=True)


if __name__=='__main__':
    if sys.argv[1:]==['prepare']:prepare()
    elif sys.argv[1:]==['execute']:execute()
    else:raise SystemExit('prepare or execute; one finite fit')
