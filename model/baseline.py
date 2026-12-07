"""One offline native-Qwen raw-circuit baseline; zero training and no repair.

prepare -> supervised qualify -> supervised execute. Each stage claims its own
new receipt once. Frozen plans/source/model identities are checked before GPU.
"""
import argparse
from contextlib import ExitStack
import ctypes
from ctypes import wintypes as w
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()


def save(path,obj,new=False):
    path=Path(path)
    if new:
        with path.open('x',encoding='utf-8',newline='\n') as f:
            json.dump(obj,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    else:
        tmp=path.with_suffix(path.suffix+'.tmp')
        with tmp.open('x',encoding='utf-8',newline='\n') as f:
            json.dump(obj,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)


def lines(path):
    with Path(path).open(encoding='utf-8') as f:return [json.loads(x) for x in f if x.strip()]


def context_size(config):
    cfg=getattr(config,'text_config',config)
    value=getattr(cfg,'max_position_embeddings',None) or getattr(cfg,'n_positions',None)
    if type(value) is not int or value<=0:raise ValueError('Unchanged model context required')
    return value


def prompt_packet(tokenizer,prompt):
    rendered=tokenizer.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    if rendered.count(prompt)!=1:raise ValueError('Native transport must preserve exact visible prompt once')
    ids=tokenizer.encode(rendered,add_special_tokens=False)
    if not ids:raise ValueError('Empty native input')
    return rendered,ids


def decode_raw(tokenizer,tokens,eos):
    tokens=list(tokens);reason='token_budget'
    if tokens and tokens[-1] in eos:tokens=tokens[:-1];reason='eos'
    return tokenizer.decode(tokens,skip_special_tokens=False,clean_up_tokenization_spaces=False),reason


def verify(run,weights=False):
    plan=read(run/'plan.json')
    for name,key in [('model-identity.json','model_identity_sha256'),('runtime-identity.json','runtime_identity_sha256')]:
        if sha(run/name)!=plan[key]:raise ValueError('Identity receipt changed: '+name)
    if time.time()>=plan['absolute_deadline_unix']:raise TimeoutError('Original overall deadline')
    if sha(plan['prompts'])!=plan['prompts_sha256']:raise ValueError('Prompt identity changed')
    manifest=ROOT/'benchmark/releases/capability-v1/manifest.json'
    if sha(manifest)!=plan['benchmark_manifest_sha256']:raise ValueError('Benchmark release changed')
    for rel,wanted in read(manifest)['files'].items():
        if sha(ROOT/rel)!=wanted:raise ValueError('Benchmark artifact changed: '+rel)
    if (run/'execution-freeze.json').exists():
        freeze=read(run/'execution-freeze.json')
        for path,wanted in freeze['files'].items():
            if sha(path)!=wanted:raise ValueError('Execution source/input changed: '+path)
    if weights:
        identity=read(run/'model-identity.json')
        for name,record in identity['files'].items():
            if sha(Path(plan['model'])/name)!=record['sha256']:raise ValueError('Parent changed: '+name)
        runtime=read(run/'runtime-identity.json')
        for name,record in runtime['files'].items():
            if sha(Path(plan['runtime'])/name)!=record['sha256']:raise ValueError('Runtime changed: '+name)
    return plan


def prepare(run):
    plan=verify(run,weights=True)
    save(run/'prepare-claim.json',dict(pid=os.getpid(),started=time.time()),new=True)
    from transformers import AutoConfig,AutoTokenizer
    cfg=AutoConfig.from_pretrained(plan['model'],local_files_only=True,trust_remote_code=False)
    tok=AutoTokenizer.from_pretrained(plan['model'],local_files_only=True,trust_remote_code=False)
    context=min(context_size(cfg),tok.model_max_length);vocab=cfg.text_config.vocab_size
    rows=lines(plan['prompts']);seen=set();packets=[]
    if len(rows)!=384:raise ValueError('Exactly384 frozen prompts required')
    for row in rows:
        if set(row)!={'id','prompt'} or row['id'] in seen:raise ValueError('Inference export schema/IDs')
        seen.add(row['id']);rendered,ids=prompt_packet(tok,row['prompt'])
        if any(type(x) is not int or not 0<=x<vocab for x in ids):raise ValueError('Tokenizer vocabulary mismatch')
        if len(ids)+4096>context:raise ValueError('Context admission failed: '+row['id'])
        packets.append(dict(id=row['id'],prompt_sha256=hashlib.sha256(row['prompt'].encode()).hexdigest(),rendered_prompt_sha256=hashlib.sha256(rendered.encode()).hexdigest(),input_token_ids=ids,input_tokens=len(ids),max_new_tokens=4096))
    with (run/'admitted-inputs.jsonl').open('x',encoding='utf-8',newline='\n') as f:
        for packet in packets:f.write(json.dumps(packet)+'\n')
    receipt=dict(status='passed',cases=384,context=context,min_input_tokens=min(p['input_tokens'] for p in packets),max_input_tokens=max(p['input_tokens'] for p in packets),max_input_plus_output=max(p['input_tokens'] for p in packets)+4096,output_tokens=4096,thinking=False,prompts_sha256=plan['prompts_sha256'],admitted_inputs_sha256=sha(run/'admitted-inputs.jsonl'),native_template_sha256=sha(Path(plan['model'])/'chat_template.jinja'),model_calls=0,optimizer_updates=0)
    save(run/'context-admission.json',receipt,new=True);print(json.dumps(receipt),flush=True)


class IO(ctypes.Structure):
    _fields_=[(n,ctypes.c_ulonglong) for n in ('read_ops','write_ops','other_ops','read_bytes','write_bytes','other_bytes')]


class BasicLimits(ctypes.Structure):
    _fields_=[('process_time',ctypes.c_longlong),('job_time',ctypes.c_longlong),('flags',w.DWORD),('min_working',ctypes.c_size_t),('max_working',ctypes.c_size_t),('active_limit',w.DWORD),('affinity',ctypes.c_size_t),('priority',w.DWORD),('scheduling',w.DWORD)]


class ExtendedLimits(ctypes.Structure):
    _fields_=[('basic',BasicLimits),('io',IO),('process_memory',ctypes.c_size_t),('job_memory',ctypes.c_size_t),('peak_process',ctypes.c_size_t),('peak_job',ctypes.c_size_t)]


def kernel():
    k=ctypes.WinDLL('kernel32',use_last_error=True)
    k.CreateJobObjectW.argtypes=[w.LPVOID,w.LPCWSTR];k.CreateJobObjectW.restype=w.HANDLE
    k.OpenJobObjectW.argtypes=[w.DWORD,w.BOOL,w.LPCWSTR];k.OpenJobObjectW.restype=w.HANDLE
    k.SetInformationJobObject.argtypes=[w.HANDLE,ctypes.c_int,w.LPVOID,w.DWORD];k.SetInformationJobObject.restype=w.BOOL
    k.AssignProcessToJobObject.argtypes=[w.HANDLE,w.HANDLE];k.AssignProcessToJobObject.restype=w.BOOL
    k.GetCurrentProcess.restype=w.HANDLE
    k.CloseHandle.argtypes=[w.HANDLE];k.TerminateJobObject.argtypes=[w.HANDLE,w.UINT]
    return k


def create_job(name):
    k=kernel();handle=k.CreateJobObjectW(None,name)
    if not handle:raise ctypes.WinError(ctypes.get_last_error())
    limits=ExtendedLimits();limits.basic.flags=0x2000
    if not k.SetInformationJobObject(handle,9,ctypes.byref(limits),ctypes.sizeof(limits)):
        k.CloseHandle(handle);raise ctypes.WinError(ctypes.get_last_error())
    return k,handle


def join_job(name):
    k=kernel();handle=k.OpenJobObjectW(1,False,name)
    if not handle:raise ctypes.WinError(ctypes.get_last_error())
    try:
        if not k.AssignProcessToJobObject(handle,k.GetCurrentProcess()):raise ctypes.WinError(ctypes.get_last_error())
    finally:k.CloseHandle(handle)


def gpu_locks(store,stack):
    import msvcrt
    paths=[store/'gpu.lock',Path.home()/'AppData/Local/quantum-autoresearch-native/gpu.lock',Path.home()/'AppData/Local/Packages/OpenAI.Codex_2p2nqsd0c76g0/LocalCache/Local/quantum-autoresearch-native/gpu.lock']
    locked=[]
    for path in paths:
        if path!=paths[0] and not path.exists():continue
        if any(os.path.samefile(path,p) for p in locked if path.exists()):continue
        f=stack.enter_context(path.open('a+b' if path==paths[0] else 'r+b'))
        if path==paths[0] and path.stat().st_size==0:f.write(b'0');f.flush()
        f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1);locked.append(path)
    return [str(p) for p in locked]


def worker(run,phase,job):
    join_job(job)
    admission=read(run/f'{phase}-admission.json');plan=verify(run,weights=True)
    status_path=run/('qualification-status.json' if phase=='qualify' else 'predictions.jsonl.run.json')
    state=dict(status='running',phase=phase,pid=os.getpid(),parent_pid=os.getppid(),started=admission['started'],deadline=admission['deadline'],model_calls=0,forward_calls=0,completed=0,optimizer_updates=0,job_joined=True)
    save(status_path,state,new=True)
    def check(force=False,**update):
        state.update(update)
        if time.time()>=admission['deadline']:raise TimeoutError('Original stage deadline')
        if (run/'STOP').exists() or (ROOT/'STOP').exists() or (run/'predictions.jsonl.STOP').exists():raise InterruptedError('STOP requested')
        if force or time.time()-state.get('last_heartbeat',0)>=1:
            if shutil.disk_usage(run).free<plan['limits']['free_floor_bytes']:raise OSError('20GiB free-space floor')
            if sum(p.stat().st_size for p in run.rglob('*') if p.is_file())>plan['limits']['run_bytes']:raise OSError('Owned artifact cap')
            state['last_heartbeat']=time.time();save(status_path,state)
    try:
        with ExitStack() as stack:
            state['gpu_locks']=gpu_locks(run.parents[1],stack);check(True,stage='imports')
            import torch
            import transformers
            from transformers import AutoTokenizer,Qwen3_5ForConditionalGeneration,GenerationConfig,StoppingCriteria,StoppingCriteriaList,LogitsProcessor,LogitsProcessorList
            if transformers.__version__!='5.4.0':raise ValueError('Required offline native Qwen runtime')
            torch.set_num_threads(4);torch.manual_seed(1401);torch.use_deterministic_algorithms(True)
            torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
            if not torch.cuda.is_available():raise RuntimeError('CUDA required')
            check(True,stage='load')
            tok=AutoTokenizer.from_pretrained(plan['model'],local_files_only=True,trust_remote_code=False)
            model=Qwen3_5ForConditionalGeneration.from_pretrained(plan['model'],local_files_only=True,trust_remote_code=False,dtype=torch.float32,attn_implementation='eager').to('cuda').eval().requires_grad_(False)
            if any(p.requires_grad for p in model.parameters()):raise ValueError('Gradients must be disabled')
            versions=[p._version for p in model.parameters()]
            torch.cuda.reset_peak_memory_stats()
            def count_forward(module,args):
                state['forward_calls']+=1
                if phase=='qualify' and state['forward_calls']>4200:raise RuntimeError('Qualification forward cap')
                if torch.cuda.max_memory_allocated()>plan['limits']['torch_peak_allocated_bytes']:raise MemoryError('Owned CUDA allocation cap')
                check()
            model.register_forward_pre_hook(count_forward)
            eos={tok.eos_token_id};pad=tok.pad_token_id
            if None in eos or pad is None:raise ValueError('Explicit native end/pad IDs required')
            class Bound(StoppingCriteria):
                def __call__(self,input_ids,scores,**kwargs):
                    state['current_generated_tokens']=input_ids.shape[1]-state.get('current_input_tokens',input_ids.shape[1]);check()
                    if torch.cuda.max_memory_allocated()>plan['limits']['torch_peak_allocated_bytes']:raise MemoryError('Owned CUDA allocation cap')
                    return False
            class Finite(LogitsProcessor):
                def __call__(self,input_ids,scores):
                    if not torch.isfinite(scores).all():raise FloatingPointError('Nonfinite logits')
                    return scores  # validation only; no values or choices changed
            def generate(ids,limit):
                state['model_calls']+=1;check(True,current_input_tokens=len(ids),current_generated_tokens=0)
                x=torch.tensor([ids],device='cuda')
                cfg=GenerationConfig(do_sample=False,num_beams=1,max_new_tokens=limit,use_cache=True,eos_token_id=list(eos),pad_token_id=pad,disable_compile=True)
                with torch.inference_mode():
                    result=model.generate(input_ids=x,attention_mask=torch.ones_like(x),generation_config=cfg,stopping_criteria=StoppingCriteriaList([Bound()]),logits_processor=LogitsProcessorList([Finite()]))
                generated=result[0,len(ids):].tolist();raw,stop=decode_raw(tok,generated,eos)
                return generated,raw,stop
            if phase=='qualify':
                context=read(run/'context-admission.json');length=context['max_input_tokens']
                check(True,stage='synthetic-context-prefill',synthetic_input_tokens=length)
                token=tok.encode('x',add_special_tokens=False)[0]
                x=torch.full((1,length),token,device='cuda',dtype=torch.long)
                with torch.inference_mode():
                    out=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=True,logits_to_keep=1)
                    if not torch.isfinite(out.logits).all():raise FloatingPointError('Nonfinite prefill')
                    cache=out.past_key_values
                    if cache is None or cache.get_seq_length()!=length:raise ValueError('Prefill cache length mismatch')
                    for i in range(4096):
                        out=model(input_ids=x[:,:1],attention_mask=torch.ones((1,length+i+1),device='cuda',dtype=torch.long),past_key_values=cache,use_cache=True,logits_to_keep=1)
                        if not torch.isfinite(out.logits).all():raise FloatingPointError('Nonfinite cached decode')
                        cache=out.past_key_values
                        if cache.get_seq_length()!=length+i+1:raise ValueError('Sequential cache did not advance')
                        check(stage='synthetic-cached-context',completed=i+1,total=4096)
                del out,cache,x;torch.cuda.empty_cache()
                text='Return only a complete OpenQASM 2.0 program for one qubit initialized to zero, apply RX(0.25), without measurement.'
                rendered,ids=prompt_packet(tok,text)
                check(True,stage='synthetic-generate-control')
                generated,raw,stop=generate(ids,64)
                save(run/'qualification-generate-control.json',dict(purpose='Technical generation/decoding control, not a benchmark score',input_text=text,rendered_text=rendered,input_token_ids=ids,output_token_ids=generated,raw_circuit=raw,stop_reason=stop),new=True)
                state['synthetic_cached_positions']=4096
            else:
                if read(run/'qualify-supervision.json')['status']!='completed' or read(run/'qualification-status.json')['status']!='completed':raise ValueError('Qualification gate not passed')
                context=read(run/'context-admission.json')
                if sha(run/'admitted-inputs.jsonl')!=context['admitted_inputs_sha256']:raise ValueError('Admitted inputs changed')
                packets=lines(run/'admitted-inputs.jsonl');prompts=lines(plan['prompts'])
                with (run/'predictions.jsonl').open('x',encoding='utf-8',newline='\n',buffering=1) as log:
                    for row,packet in zip(prompts,packets):
                        if row['id']!=packet['id']:raise ValueError('Order changed')
                        rendered,ids=prompt_packet(tok,row['prompt'])
                        if ids!=packet['input_token_ids']:raise ValueError('Native input differs from CPU admission')
                        check(True,stage='baseline',current_id=row['id'],total=384)
                        tick=time.time();generated,raw,stop=generate(ids,4096)
                        record=dict(id=row['id'],circuit=raw,attempt=1,input_token_ids=ids,output_token_ids=generated,stop_reason=stop,seconds=time.time()-tick,input_tokens=len(ids),output_tokens=len(generated))
                        log.write(json.dumps(record,ensure_ascii=False)+'\n');log.flush();os.fsync(log.fileno())
                        state['completed']+=1;check(True)
                if state['completed']!=384 or state['model_calls']!=384:raise ValueError('Exactly384 first responses required')
            if versions!=[p._version for p in model.parameters()]:raise ValueError('Model parameter mutation detected')
            state.update(status='completed',stage='closed',finished=time.time(),peak_cuda_allocated=torch.cuda.max_memory_allocated(),peak_cuda_reserved=torch.cuda.max_memory_reserved(),torch=torch.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),weights_unchanged=True)
            save(status_path,state)
    except BaseException as exc:
        state.update(status='failed',finished=time.time(),error_type=type(exc).__name__,error=str(exc));save(status_path,state)
        with (run/f'{phase}-failure.txt').open('x',encoding='utf-8') as f:f.write(traceback.format_exc())
        raise


def supervise(run,phase):
    plan=verify(run,weights=True)
    if not (run/'execution-freeze.json').exists():raise ValueError('Source freeze required')
    if phase=='execute' and read(run/'qualify-supervision.json')['status']!='completed':raise ValueError('Qualification first')
    start=time.time();deadline=min(start+plan['limits']['qualification_seconds' if phase=='qualify' else 'baseline_seconds'],plan['absolute_deadline_unix'])
    admission=dict(phase=phase,started=start,deadline=deadline,controller_pid=os.getpid(),parent_pid=os.getppid())
    save(run/f'{phase}-admission.json',admission,new=True)
    jobname=f"Local\\qcm-{run.name}-{phase}-{os.getpid()}"
    k,job=create_job(jobname);proc=None;reason=None
    command=[sys.executable,'-B','-m','model.baseline','_worker','--run',str(run),'--phase',phase,'--job',jobname]
    try:
        with (run/f'{phase}-stdout.txt').open('xb') as out,(run/f'{phase}-stderr.txt').open('xb') as err:
            proc=subprocess.Popen(command,cwd=ROOT,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
            save(run/f'{phase}-launch.json',dict(**admission,shim_pid=proc.pid,command=command,job=jobname),new=True)
            while proc.poll() is None:
                if time.time()>=deadline or (run/'STOP').exists() or (ROOT/'STOP').exists() or (run/'predictions.jsonl.STOP').exists():
                    reason='Original deadline or STOP';k.TerminateJobObject(job,1)
                    subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                    proc.wait(timeout=30);break
                time.sleep(1)
        status_path=run/('qualification-status.json' if phase=='qualify' else 'predictions.jsonl.run.json')
        state=read(status_path) if status_path.exists() else {}
        success=proc.returncode==0 and state.get('status')=='completed' and state.get('job_joined') is True
        if success:verify(run,weights=True)
        receipt=dict(status='completed' if success else 'failed',phase=phase,started=start,deadline=deadline,finished=time.time(),controller_pid=os.getpid(),shim_pid=proc.pid,worker_pid=state.get('pid'),returncode=proc.returncode,reason=reason,completed=state.get('completed'),model_calls=state.get('model_calls'),forward_calls=state.get('forward_calls'),optimizer_updates=0)
        save(run/f'{phase}-supervision.json',receipt,new=True);print(json.dumps(receipt),flush=True)
        if not success:raise RuntimeError('Phase failed; preserve evidence; no automatic retry')
    finally:
        if proc is not None and proc.poll() is None:
            k.TerminateJobObject(job,1)
            subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        k.CloseHandle(job)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['prepare','qualify','execute','_worker']);parser.add_argument('--run',type=Path,required=True);parser.add_argument('--phase',choices=['qualify','execute']);parser.add_argument('--job');args=parser.parse_args()
    run=args.run.resolve()
    if run.is_relative_to(ROOT):raise ValueError('External run directory required')
    if args.command=='prepare':prepare(run)
    elif args.command=='_worker':worker(run,args.phase,args.job)
    else:supervise(run,args.command)


if __name__=='__main__':main()
