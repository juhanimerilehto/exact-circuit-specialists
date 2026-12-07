"""Qualify actual Adam state -> full cached evaluation -> training transition."""
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

from model.run_io import save
from model.scratch_bpe import PAD
from model.scratch_causal_greedy import responses
from model.scratch_semantic_source import BASE, ROOT, sha, append
from model.scratch_semantic_data import OUT
from model.scratch_semantic_inference import RUN as BASELINE

RUN=BASE/'runs/qc-20261116-semantic-combined-qualification-001'


def tensor_digest(value):
    import torch
    h=hashlib.sha256()
    def add(x):
        if isinstance(x,torch.Tensor):
            h.update(str((str(x.dtype),tuple(x.shape))).encode());h.update(x.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(x,dict):
            for key in sorted(x,key=str):h.update(repr(key).encode());add(x[key])
        elif isinstance(x,(list,tuple)):
            h.update(str(len(x)).encode())
            for item in x:add(item)
        else:h.update(repr(x).encode())
    add(value);return h.hexdigest()


def preserved_evaluation(model,optimizer,function):
    """Monitoring cannot change parameters, optimizer state or the training RNG."""
    import torch
    cpu=torch.get_rng_state().clone();cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []
    training=model.training;cache=model.config.use_cache
    versions=[p._version for p in model.parameters()];before=tensor_digest(optimizer.state_dict())
    try:
        model.eval();result=function()
        if versions!=[p._version for p in model.parameters()] or tensor_digest(optimizer.state_dict())!=before:
            raise ValueError('Monitoring modified weights or optimizer')
        return result
    finally:
        torch.set_rng_state(cpu)
        if cuda:torch.cuda.set_rng_state_all(cuda)
        model.config.use_cache=cache;model.train(training)


def prepare():
    if RUN.exists():raise FileExistsError('Never overwrite or repeat qualification')
    close=json.loads((BASELINE/'research-closeout.json').read_text());baseline=json.loads((BASELINE/'status.json').read_text())
    if close['status']!='completed' or not close['worker_exit_verified'] or not baseline['proceed_to_short_matched_pilot']:
        raise ValueError('Closed baseline must select this pilot')
    p=json.loads((BASELINE/'plan.json').read_text())
    files=[BASELINE/name for name in ('plan.json','status.json','score.json','verified-evidence.json','research-closeout.json')]
    files += [OUT/'admission.json']+[Path(p['parent_checkpoint'])/name for name in p['checkpoint_files']]
    files += [ROOT/name for name in ('model/scratch_semantic_qualification.py','tests/test_scratch_semantic_qualification.py','semantic-qualification-tests.txt','docs/SEMANTIC-PILOT-PROPOSAL.md','model/scratch_broader_run.py','model/scratch_practical_gpt.py','model/scratch_fixed_batches.py','model/scratch_batches.py','model/scratch_causal_greedy.py','model/run_io.py','model/scratch_semantic_source.py','model/scratch_semantic_inference.py')]
    RUN.mkdir();now=time.time()
    plan=dict(id=RUN.name,kind='combined-train-monitor-qualification',created=now,deadline=now+1200,max_seconds=1200,
              model_calls=8,synthetic_generation_sequences=8,real_requests=0,optimizer_updates=2,synthetic_training_draws=32,private_model_calls=0,
              batch=16,microbatch=2,training_pad_to=896,synthetic_complete_tokens=886,generation_batch=8,prefix=781,output_cap=4096,
              own_reserved_limit=8<<30,artifact_bytes=128<<20,parent_checkpoint=p['parent_checkpoint'],checkpoint_files=p['checkpoint_files'],packages=p['packages'],
              files={str(path):sha(path) for path in files},
              inference='Synthetic memory test only: force all8histories to4096by EOS=-1. This is NOT an answer condition. Real pilot inference remains unchangedEOS2/greedy.',
              decision='Require actual finite Adam update,live optimizer moments during full cached inference,unchanged all weights/optimizer/RNG across monitor,and a second finite update after training mode restored;all8histories4096with both8GiBguards within1200seconds. No retry,resume,promotion or reusable trained candidate.')
    save(RUN/'plan.json',plan,new=True);append(dict(event='planned',status='prepared',recorded_at=now,**plan));print(json.dumps(dict(plan=str(RUN/'plan.json'),deadline=plan['deadline'])),flush=True)


def execute():
    p=json.loads((RUN/'plan.json').read_text())
    if (RUN/'status.json').exists():raise FileExistsError('No qualification retry')
    if os.environ.get('PYTORCH_CUDA_ALLOC_CONF')!='roundup_power2_divisions:2':raise ValueError('Qualified allocator required')
    for path,h in p['files'].items():
        if sha(path)!=h:raise ValueError('Frozen qualification source changed')
    for name,version in p['packages'].items():
        if importlib.metadata.version(name)!=version:raise ValueError('Pinned runtime changed')
    import torch
    from transformers import GPT2LMHeadModel
    from model.scratch_broader_run import training_update
    torch.set_num_threads(4);torch.manual_seed(1615);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    state=dict(status='running',started=time.time(),pid=os.getpid(),model_calls=0,optimizer_updates=0,synthetic_training_draws=0,real_requests=0,private_model_calls=0)
    save(RUN/'status.json',state,new=True);append(dict(event='running',id=RUN.name,kind=p['kind'],recorded_at=time.time(),**state))
    status=json.loads((ROOT/'STATUS.json').read_text());status['research'].update(active_iteration=RUN.name,phase='semantic-combined-resource-qualification-running');save(ROOT/'STATUS.json',status)
    def check():
        if time.time()>=p['deadline']:raise TimeoutError('Original1200second qualification deadline')
        if (ROOT/'STOP').exists() or (RUN/'STOP').exists():raise InterruptedError('STOP')
        if shutil.disk_usage(RUN).free<37*(1<<30):raise OSError('Both8GiBfit budgets plus20GiBfloor/headroom required')
        if torch.cuda.is_initialized() and torch.cuda.memory_reserved()>p['own_reserved_limit']:raise MemoryError('8GiBown reserved guard')
        if sum(f.stat().st_size for f in RUN.rglob('*') if f.is_file())>p['artifact_bytes']:raise OSError('128MiBqualification ceiling')
    try:
        check()
        if not torch.cuda.is_bf16_supported() or torch.cuda.mem_get_info()[0]<8*(1<<30):raise RuntimeError('Idle GPU with8GiBfree/BF16 required')
        model,info=GPT2LMHeadModel.from_pretrained(p['parent_checkpoint'],local_files_only=True,use_safetensors=True,attn_implementation='sdpa',output_loading_info=True)
        if any(info.values()) or sum(x.numel() for x in model.parameters())!=124428416:raise ValueError('Exact124Mparent required')
        model=model.to('cuda').train();model.config.use_cache=False
        decay=[];nodecay=[]
        for name,param in model.named_parameters():(nodecay if name.endswith('bias') or '.ln_' in name else decay).append(param)
        optimizer=torch.optim.AdamW([dict(params=decay,weight_decay=.1),dict(params=nodecay,weight_decay=0.)],lr=5e-5,betas=(.9,.95),eps=1e-8,foreach=False)
        rng=torch.Generator().manual_seed(1615)
        examples=[]
        for index in range(16):
            ids=torch.randint(4,1497,(886-index%2*7,),generator=rng).tolist();labels=ids.copy();labels[:200+index*5]=[-100]*(200+index*5)
            examples.append((ids,labels))
        first=training_update(model,optimizer,examples,microbatch=2,device='cuda',check=check,padded_length=896)
        state.update(optimizer_updates=1,synthetic_training_draws=16,first_update=first);save(RUN/'status.json',state)
        optimizer.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache();check()
        weights_before=tensor_digest(dict(model.named_parameters()));optimizer_before=tensor_digest(optimizer.state_dict());cpu_before=torch.get_rng_state().clone();cuda_before=torch.cuda.get_rng_state_all()
        histories=[[] for _ in range(8)]
        def evaluate():
            x=torch.randint(4,1497,(8,781),generator=rng).to('cuda');mask=torch.ones_like(x)
            for index in range(8):
                pad=index*13;mask[index,:pad]=0;x[index,:pad]=PAD;x[index,pad]=0;x[index,-1]=1
            state['model_calls']=8;save(RUN/'status.json',state)
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                done=list(responses(model,x,mask,eos=-1,pad=PAD,outputs=histories,check=check,max_tokens=4096))
            if sorted(done)!=[(i,False) for i in range(8)] or any(len(h)!=4096 for h in histories):raise ValueError('Full synthetic cached histories required')
        preserved_evaluation(model,optimizer,evaluate)
        if weights_before!=tensor_digest(dict(model.named_parameters())) or optimizer_before!=tensor_digest(optimizer.state_dict()):raise ValueError('Evaluation changed tensor values')
        if not torch.equal(cpu_before,torch.get_rng_state()) or any(not torch.equal(a,b) for a,b in zip(cuda_before,torch.cuda.get_rng_state_all())):raise ValueError('Training RNG changed')
        if not model.training or model.config.use_cache:raise ValueError('Training state not restored')
        save(RUN/'synthetic-histories.json',dict(output_ids=histories,native_generation_condition=False),new=True)
        gc.collect();torch.cuda.empty_cache();check()
        second=training_update(model,optimizer,examples,microbatch=2,device='cuda',check=check,padded_length=896)
        if any(float(v['step'])!=2 for v in optimizer.state.values()):raise ValueError('Actual optimizer return did not reach step2')
        for path,h in p['files'].items():
            if sha(path)!=h:raise ValueError('Frozen source/parent changed')
        check();state.update(status='completed',seconds=time.time()-state['started'],optimizer_updates=2,synthetic_training_draws=32,second_update=second,all_weights_optimizer_RNG_preserved_during_monitor=True,training_return_verified=True,synthetic_history_lengths=[len(h) for h in histories],peak_reserved_bytes=torch.cuda.max_memory_reserved(),peak_allocated_bytes=torch.cuda.max_memory_allocated(),device=torch.cuda.get_device_name())
    except BaseException as error:
        state.update(status='failed',seconds=time.time()-state['started'],error=repr(error));(RUN/'failure.txt').write_text(traceback.format_exc(),encoding='utf8')
        if 'histories' in locals() and not (RUN/'synthetic-histories.json').exists():
            save(RUN/'synthetic-histories.json',dict(output_ids=histories,native_generation_condition=False,interrupted=True),new=True)
        raise
    finally:
        save(RUN/'status.json',state);append(dict(event='closed',id=RUN.name,kind=p['kind'],recorded_at=time.time(),**state))
        status=json.loads((ROOT/'STATUS.json').read_text());status['research'].update(active_iteration=None,phase='semantic-combined-qualification-'+state['status'],semantic_combined_qualification=dict(run=str(RUN),**state));save(ROOT/'STATUS.json',status)
    print(json.dumps(state),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['prepare']:prepare()
    elif sys.argv[1:]==['execute']:execute()
    else:raise SystemExit('Use prepare or execute')
