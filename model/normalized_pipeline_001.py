"""One offline, bounded learned-normalizer -> raw-circuit pipeline pilot."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='4'
os.environ['TOKENIZERS_PARALLELISM']='false'
os.environ['HF_HUB_OFFLINE']='1'
import collections
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
BASE=Path('F:/quantum-circuit-model-artifacts')
RUN=BASE/'runs/qc-20261116-normalized-pipeline-001'
OLD=BASE/'runs/qc-20261115-specialist-confirmation-001-recovery-01'
QWEN=Path('C:/Users/juhan/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17')
TARGET=BASE/'runtimes/transformers-5.4.0-target'
SEED='normalized-user-pipeline-001-20261116'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(4<<20),b''):h.update(chunk)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def rows(path):
    with Path(path).open(encoding='utf8') as f:
        for line in f:yield json.loads(line)


def emit(path,values):
    with Path(path).open('x',encoding='utf8',newline='\n') as f:
        for value in values:f.write(json.dumps(value,allow_nan=False)+'\n')
        f.flush();os.fsync(f.fileno())


def ledger(event):
    with (ROOT/'ITERATIONS.jsonl').open('a',encoding='utf8') as f:
        f.write(json.dumps(event,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())


def save(path,value,new=False):
    from model.run_io import save as bounded
    return bounded(path,value,new=new)


def publish(value):
    status=read(ROOT/'STATUS.json')
    status['research']['normalized_pipeline_001']={**value,'run':str(RUN)}
    if not save(ROOT/'STATUS.json',status):raise OSError('Finite pointer publication failed')


def identity():
    from model.scratch_text_loader_qual import self_identity
    return self_identity()


def memory_bytes():
    import ctypes
    from ctypes import wintypes
    class C(ctypes.Structure):
        _fields_=[('cb',wintypes.DWORD),('faults',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in ('peak_working','working','peak_paged','paged','peak_nonpaged','nonpaged','pagefile','peak_pagefile')]
    k=ctypes.WinDLL('kernel32');k.GetCurrentProcess.restype=wintypes.HANDLE
    p=ctypes.WinDLL('psapi');p.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(C),wintypes.DWORD]
    c=C();c.cb=ctypes.sizeof(c)
    if not p.GetProcessMemoryInfo(k.GetCurrentProcess(),ctypes.byref(c),c.cb):raise ctypes.WinError()
    return c.working


def check(deadline):
    if time.time()>deadline:raise TimeoutError('Frozen pipeline deadline')
    if (ROOT/'STOP').exists() or (RUN/'STOP').exists():raise InterruptedError('STOP')
    if shutil.disk_usage(BASE).free<20*(1<<30):raise OSError('20GiBfree floor')
    if memory_bytes()>16*(1<<30):raise MemoryError('16GiBowned CPU memory bound')
    if sum(f.stat().st_size for f in RUN.iterdir() if f.is_file())>2*(1<<30):raise OSError('2GiBartifact ceiling')


def system_instruction():
    return ('You are a lossless quantum-request rewriter. Your only task is to rewrite the user request into the EXACT English template below. '
      'The user may request circuit code, but you must return ONLY the rewritten English request, never code, explanations, headings or Markdown. '
      'Do not solve a new algorithm or invent operations. Preserve the total qubit count, chronological operation order, qubit indices, control and target, rotation axes, signed angle values and all six decimal digits. '
      'The user request has 2 to 4 qubits and 1 to 6 explicit X, H, RX, RY, RZ or CNOT operations, no measurements or extra qubits. '
      'Do not confuse the total qubit count with the last qubit index. Use exactly these operation phrases: '
      'X: "apply Pauli X to qubit W"; H: "apply Hadamard to qubit W"; '
      'RX/RY/RZ: "rotate qubit W about the A axis by T radians" with A equal to X, Y or Z; '
      'CNOT: "apply a controlled NOT with control qubit C and target qubit D". Join operations with "; then ". '
      'Replace N and OPERATIONS in this exact template, keeping all other text unchanged:\n'
      'Use exactly N qubits numbered from zero. For arbitrary quantum input, perform these operations chronologically: OPERATIONS. '
      'Use no classical bits, measurements or extra qubits. Preserve the entire operation including spectator qubits, up to one common global phase. '
      'Rotations use R_a(t)=exp(-i t Pauli_a/2). Return only a complete OpenQASM 2.0 program with qelib1.inc; no explanation.')


def example_messages():
    from model.normalized_pipeline_data import user_request
    from model.scratch_practical_data_v2 import description
    spec=dict(n=2,ops=[('h',[1],None),('rz',[0],'-0.654321')],classical=0,mapping=[])
    return [dict(role='user',content=user_request(spec,0)),dict(role='assistant',content=description(spec,0))]


def prepare():
    if RUN.exists():raise FileExistsError('Preserve existing pipeline run')
    if shutil.disk_usage(BASE).free<22*(1<<30):raise OSError('External headroom')
    RUN.mkdir();start=time.time();deadline=start+900
    prep=dict(id=RUN.name+'-preparation',kind='pipeline-test-preparation',created=start,deadline=deadline,max_draws=10000,model_calls=0,optimizer_updates=0)
    save(RUN/'preparation-plan.json',prep,new=True)
    ledger(dict(event='planned',status='prepared',recorded_at=start,**prep));ledger(dict(event='running',recorded_at=time.time(),pid=os.getpid(),**prep))
    try:
        import numpy as np
        from benchmark.confirmation_overlap import BehaviorIndex
        from benchmark.capability import parse_raw
        from qiskit.quantum_info import Operator
        from model.scratch_practical_data_v2 import specification,behavior_key,matrix,validate_reference,description
        from model.scratch_short_data import qasm
        from model.normalized_pipeline_data import user_request
        audit=read(OLD/'preparation-audit.json');oldplan=read(OLD/'plan.json')
        known={};source_receipts=[]
        paths=[Path(s['path']) for s in audit['sources'] if s['path'].endswith('.jsonl') and 'releases' not in s['path']]+[OLD/'rows.jsonl']
        for path in dict.fromkeys(paths):
            check(deadline);source_receipts.append(dict(path=str(path),sha256=sha(path)))
            for r in rows(path):
                if r.get('contract')=='unitary' and 'reference' in r:known.setdefault(r['group'],r)
        tasks=[];targets={};keys=set()
        for i,r in enumerate(known.values()):
            if i%100==0:check(deadline)
            c,pure,mapping=parse_raw(r['reference'])
            if c.num_qubits not in (2,3,4) or c.num_clbits or mapping:continue
            u=Operator(pure).data;key=behavior_key(c.num_qubits,u)
            if key in keys:continue
            keys.add(key);ident='known-'+str(i);tasks.append(dict(id=ident,contract='unitary',spec=dict(n=c.num_qubits,classical=0,mapping=[])));targets[ident]=u
        index=BehaviorIndex(tasks,targets);public=ROOT/'benchmark/releases/capability-v1'
        ptasks=[r for r in rows(public/'tasks.jsonl') if r['contract']=='unitary']
        with np.load(public/'targets.npz',allow_pickle=False) as z:public_index=BehaviorIndex(ptasks,{r['id']:z[r['id']] for r in ptasks})
        for name in ('tasks.jsonl','targets.npz'):source_receipts.append(dict(path=str(public/name),sha256=sha(public/name)))
        rng=random.Random(int(hashlib.sha256(SEED.encode()).hexdigest(),16));groups=[];requests=[];controls=[];rejected=[];attempts=0;fresh=[]
        keys.add(behavior_key(2,matrix(2,[('h',[1],None),('rz',[0],'-0.654321')])))
        for n in (2,3,4):
            for count in range(1,7):
                accepted=0
                while accepted<6:
                    check(deadline);attempts+=1
                    if attempts>10000:raise TimeoutError('10000draw ceiling')
                    spec=specification(rng,n,count);reference=qasm(spec);u,error=validate_reference(spec,reference);key=behavior_key(n,u)
                    hits=index.matches(reference)[1]+public_index.matches(reference)[1]
                    if key in keys or hits:
                        rejected.append(dict(draw=attempts,key=key,reason='known-numerical-behavior'));continue
                    from benchmark.capability_math import distance
                    if any(width==n and distance(previous,u,phase=True)<=1e-8 for width,previous in fresh):
                        rejected.append(dict(draw=attempts,key=key,reason='fresh-numerical-duplicate'));continue
                    fresh.append((n,u))
                    keys.add(key);ident=f'np001-{len(groups):03d}'
                    groups.append(dict(id=ident,group='normalized-pipeline-'+key,spec=spec,reference=reference,contract='unitary',reference_error=error))
                    controls.append(dict(id=ident,prompt=description(spec,0)))
                    style=(len(groups)-1)%6
                    for s in (style,(style+3)%6):requests.append(dict(id=ident+'-form'+str(s),group_id=ident,style=s,prompt=user_request(spec,s)))
                    accepted+=1
        if len(groups)!=108 or len(requests)!=216 or len({r['prompt'] for r in requests})!=216:raise ValueError('Frozen panel differs')
        emit(RUN/'groups.jsonl',groups);emit(RUN/'user-prompts.jsonl',requests);emit(RUN/'control-prompts.jsonl',controls);emit(RUN/'excluded-draws.jsonl',rejected)
        save(RUN/'normalizer-instruction.json',dict(system=system_instruction(),examples=example_messages()),new=True)
        save(RUN/'preparation-audit.json',dict(groups=108,requests=216,known_targets=len(tasks),attempts=attempts,rejected=len(rejected),
             user_styles=dict(collections.Counter(r['style'] for r in requests)),source_receipts=source_receipts,seed=SEED,
             limits='Same-researcher synthetic explicit-operation requests; no human-independent prose, named-goal synthesis or unknown Qwen pretraining overlap certification.'),new=True)
        # Native Qwen prompt admission runs in its offline tokenizer runtime, without model calls.
        cmd=[sys.executable,'-B','-c',"from model.normalized_pipeline_001 import tokenize_qwen; tokenize_qwen()"]
        subprocess.run(cmd,cwd=ROOT,check=True,timeout=max(1,deadline-time.time()))
        qwen_files={str(f):sha(f) for f in QWEN.iterdir() if f.is_file()}
        scratch_files={str(f):sha(f) for f in Path(oldplan['checkpoint']).iterdir() if f.is_file()}
        deps=[Path(__file__),ROOT/'model/normalized_pipeline_data.py',ROOT/'tests/test_normalized_pipeline.py',ROOT/'docs/NORMALIZED-PIPELINE-001-PLAN.md',
              ROOT/'model/scratch_causal_greedy.py',ROOT/'model/scratch_bpe.py',ROOT/'model/run_io.py',ROOT/'model/baseline.py',
              ROOT/'model/scratch_practical_data_v2.py',ROOT/'model/scratch_short_data.py',ROOT/'benchmark/capability.py',ROOT/'benchmark/capability_math.py']
        deps += [f for f in RUN.iterdir() if f.is_file()]
        created=time.time()
        plan=dict(id=RUN.name,kind='normalized-input-two-model-pipeline-pilot',created=created,absolute_deadline=created+3600,
             max_seconds=3600,qwen_seconds=1800,scratch_seconds=1200,score_seconds=300,max_real_model_calls=756,
             normalizer_calls=216,scratch_requests=540,qualification_histories=6,optimizer_updates=0,artifact_bytes=2*(1<<30),
             qwen=str(QWEN),qwen_runtime=str(TARGET),scratch_checkpoint=oldplan['checkpoint'],scratch_weights_sha256=oldplan['weights_sha256'],
             tokenizer=oldplan['tokenizer'],tokenizer_sha256=oldplan['tokenizer_sha256'],qwen_output_cap=768,scratch_output_cap=4096,
             qwen_condition='pretrained local Qwen3.5-0.8B/FP32/GPU/eager/native system+one example+user/thinking false/greedy/batch1',
             scratch_condition='scratch13/CPUFP32/eager/nativeBOS+rawtext+SEP/greedy/batch4/EOSor4096',
             files={str(f):sha(f) for f in deps},qwen_files=qwen_files,scratch_files=scratch_files,source_receipts=source_receipts,
             decision='All216pipelinecorrect;all216canonical-parseableandunitaryfaithful;all108canonicalcontrolscorrect;cleancomplete. Pilot only; no release or direct-track claims.',
             command=[sys.executable,'-B','-m','model.normalized_pipeline_001','execute'])
        save(RUN/'plan.json',plan,new=True)
        ledger(dict(event='closed',status='completed',recorded_at=time.time(),**prep))
        ledger(dict(event='planned',id=RUN.name,kind=plan['kind'],status='prepared',recorded_at=time.time(),plan=str(RUN/'plan.json'),plan_sha256=sha(RUN/'plan.json'),max_model_calls=756,qualification_histories=6,deadline=plan['absolute_deadline'],model_calls=0,optimizer_updates=0))
        publish(dict(status='prepared',plan=str(RUN/'plan.json'),deadline=plan['absolute_deadline']))
        print(json.dumps(dict(groups=108,user_requests=216,real_model_histories=756,deadline=plan['absolute_deadline'])),flush=True)
    except BaseException as error:
        save(RUN/'preparation-failure.json',dict(error=repr(error),traceback=traceback.format_exc()),new=True)
        ledger(dict(event='closed',id=prep['id'],kind=prep['kind'],status='failed',recorded_at=time.time(),error=repr(error),model_calls=0));raise


def tokenize_qwen():
    sys.path.insert(0,str(TARGET))
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(QWEN,local_files_only=True,trust_remote_code=False)
    instruction=read(RUN/'normalizer-instruction.json');packets=[]
    for r in rows(RUN/'user-prompts.jsonl'):
        messages=[dict(role='system',content=instruction['system']),*instruction['examples'],dict(role='user',content=r['prompt'])]
        rendered=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        ids=tok.encode(rendered,add_special_tokens=False)
        if len(ids)+768>262144:raise ValueError('Native Qwen context overflow')
        packets.append(dict(id=r['id'],input_ids=ids,rendered=rendered))
    emit(RUN/'qwen-input-packets.jsonl',packets)


def verify_inputs(p):
    for path,h in {**p['files'],**p['qwen_files'],**p['scratch_files']}.items():
        if sha(path)!=h:raise ValueError('Frozen pipeline input changed: '+path)


def qwen_stage():
    sys.path.insert(0,str(TARGET))
    import torch
    import transformers
    from transformers import AutoTokenizer,Qwen3_5ForConditionalGeneration,GenerationConfig,StoppingCriteria,StoppingCriteriaList
    from model.baseline import gpu_locks
    p=read(RUN/'plan.json');deadline=min(time.time()+p['qwen_seconds'],p['absolute_deadline'])
    state=dict(status='running',phase='normalizer',pid=os.getpid(),started=time.time(),deadline=deadline,model_calls=0,completed=0,qualification_histories=0,optimizer_updates=0)
    save(RUN/'normalizer-status.json',state,new=True);save(RUN/'normalizer-process.json',identity(),new=True)
    if transformers.__version__!='5.4.0':raise ValueError('Frozen Qwen runtime required')
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.manual_seed(1401);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    def guard():
        check(deadline)
        if torch.cuda.is_initialized() and torch.cuda.max_memory_allocated()>8*(1<<30):raise MemoryError('8GiBowned GPU cap')
    try:
        verify_inputs(p)
        with ExitStack() as stack:
            state['gpu_locks']=gpu_locks(BASE,stack)
            tok=AutoTokenizer.from_pretrained(QWEN,local_files_only=True,trust_remote_code=False)
            if tok.eos_token_id is None or tok.pad_token_id is None:raise ValueError('Native EOS/PAD required')
            model,info=Qwen3_5ForConditionalGeneration.from_pretrained(QWEN,local_files_only=True,trust_remote_code=False,dtype=torch.float32,attn_implementation='eager',output_loading_info=True)
            if any(info.values()):raise ValueError('Exact Qwen source loading required')
            model=model.to('cuda').eval().requires_grad_(False);versions=[x._version for x in model.parameters()];torch.cuda.reset_peak_memory_stats()
            packets=list(rows(RUN/'qwen-input-packets.jsonl'));max_prefix=max(len(r['input_ids']) for r in packets)
            guard();qstart=time.time();synthetic=tok.encode('x',add_special_tokens=False)[0]
            with torch.inference_mode():
                for _ in range(2):
                    state['qualification_histories']+=1;x=torch.full((1,max_prefix),synthetic,device='cuda',dtype=torch.long)
                    result=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=True,logits_to_keep=1);past=result.past_key_values
                    for step in range(768):
                        if step%16==0:guard()
                        result=model(input_ids=x[:,:1],attention_mask=torch.ones((1,max_prefix+step+1),device='cuda',dtype=torch.long),past_key_values=past,use_cache=True,logits_to_keep=1);past=result.past_key_values
                    del result,past,x
            save(RUN/'qwen-qualification.json',dict(histories=2,cached_steps_each=768,seconds=time.time()-qstart,max_prefix=max_prefix,peak_gpu_bytes=torch.cuda.max_memory_allocated()),new=True)
            class Bound(StoppingCriteria):
                def __call__(self,input_ids,scores,**kwargs):
                    if (input_ids.shape[1]-state['current_input_tokens'])%16==0:
                        guard();save(RUN/'active-normalizer-history.json',dict(id=state['current_id'],input_ids=input_ids[0,:state['current_input_tokens']].tolist(),output_ids=input_ids[0,state['current_input_tokens']:].tolist()))
                    return False
            with (RUN/'normalizations.jsonl').open('x',encoding='utf8',newline='\n') as stream:
                for packet in packets:
                    guard();ids=packet['input_ids'];state.update(current_id=packet['id'],current_input_tokens=len(ids));state['model_calls']+=1;save(RUN/'normalizer-status.json',state)
                    if state['model_calls']>216:raise ValueError('216normalizer call cap')
                    x=torch.tensor([ids],device='cuda');started=time.time()
                    with torch.inference_mode():
                        out=model.generate(input_ids=x,attention_mask=torch.ones_like(x),generation_config=GenerationConfig(do_sample=False,num_beams=1,max_new_tokens=768,use_cache=True,eos_token_id=[tok.eos_token_id],pad_token_id=tok.pad_token_id,disable_compile=True),stopping_criteria=StoppingCriteriaList([Bound()]))
                    tokens=out[0,len(ids):].tolist();ended=bool(tokens and tokens[-1]==tok.eos_token_id)
                    text=tok.decode(tokens[:-1] if ended else tokens,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                    record=dict(id=packet['id'],text=text,input_ids=ids,output_ids=tokens,finish_reason='eos' if ended else 'token_budget',seconds=time.time()-started,attempt=1)
                    stream.write(json.dumps(record)+'\n');stream.flush();os.fsync(stream.fileno());state['completed']+=1;save(RUN/'normalizer-status.json',state)
            if versions!=[x._version for x in model.parameters()]:raise ValueError('Normalizer parameters mutated')
            state.update(status='completed',finished=time.time(),peak_gpu_bytes=torch.cuda.max_memory_allocated(),torch=torch.__version__,transformers=transformers.__version__);save(RUN/'normalizer-status.json',state)
    except BaseException as error:
        state.update(status='failed',finished=time.time(),error=repr(error));save(RUN/'normalizer-status.json',state);raise


def specialist_stage(p):
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    import torch
    from transformers import GPT2LMHeadModel
    from model.scratch_bpe import Codec,EOS,PAD
    from model.scratch_causal_greedy import responses
    from model.normalized_pipeline_data import specialist_requests
    deadline=min(time.time()+p['scratch_seconds'],p['absolute_deadline'])
    state=dict(status='running',phase='specialist',pid=os.getpid(),started=time.time(),deadline=deadline,model_calls=0,requests=0,completed=0,qualification_histories=0,optimizer_updates=0,gpu_computations=0)
    save(RUN/'specialist-status.json',state,new=True)
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    model,info=GPT2LMHeadModel.from_pretrained(p['scratch_checkpoint'],local_files_only=True,torch_dtype=torch.float32,attn_implementation='eager',output_loading_info=True)
    if any(info.values()):raise ValueError('Exact scratch source required')
    model=model.cpu().float().eval().requires_grad_(False);versions=[x._version for x in model.parameters()]
    codec=Codec(p['tokenizer'],p['tokenizer_sha256']);requests=specialist_requests(list(rows(RUN/'user-prompts.jsonl')),list(rows(RUN/'normalizations.jsonl')),list(rows(RUN/'control-prompts.jsonl')))
    emit(RUN/'specialist-inputs.jsonl',requests)
    active=[];outputs=[]
    def guard():
        check(deadline)
        if torch.cuda.is_initialized():raise RuntimeError('Specialist CPU condition changed')
        if active and any(outputs):save(RUN/'active-specialist-history.json',dict(ids=[r['id'] for r in active],output_ids=outputs))
    try:
        synthetic=[codec.encode_prompt('CPU fixture. '*40) for _ in range(4)];x=torch.tensor(synthetic);mask=torch.ones_like(x);out=[[] for _ in range(4)]
        state['qualification_histories']=4;save(RUN/'specialist-status.json',state);started=time.time()
        with torch.inference_mode():
            for _ in responses(model,x,mask,eos=EOS,pad=PAD,outputs=out,check=guard,max_tokens=16):pass
        save(RUN/'specialist-qualification.json',dict(histories=4,max_tokens=16,seconds=time.time()-started,output_ids=out),new=True)
        with (RUN/'circuit-predictions.jsonl').open('x',encoding='utf8',newline='\n') as stream:
            for condition in ('direct','pipeline','canonical'):
                subset=[r for r in requests if r['condition']==condition]
                for offset in range(0,len(subset),4):
                    guard();active=subset[offset:offset+4];outputs=[[] for _ in active];valid=[];prefixes=[]
                    for i,r in enumerate(active):
                        state['requests']+=1
                        try:
                            ids=codec.encode_prompt(r['prompt'])
                            if len(ids)+4096>8192:raise ValueError('Native context overflow')
                            valid.append((i,r));prefixes.append(ids)
                        except ValueError as error:
                            record=dict(id=r['id'],source_id=r['source_id'],condition=condition,circuit='',error=str(error),attempt=1,finish_reason='input_error')
                            stream.write(json.dumps(record)+'\n');stream.flush();os.fsync(stream.fileno());state['completed']+=1
                    if not valid:save(RUN/'specialist-status.json',state);continue
                    length=max(map(len,prefixes));x=torch.tensor([[PAD]*(length-len(a))+a for a in prefixes]);mask=(x!=PAD).long();hist=[[] for _ in valid]
                    state['model_calls']+=len(valid);save(RUN/'specialist-status.json',state);began=time.time()
                    def batch_guard():
                        for k,(i,_) in enumerate(valid):outputs[i]=hist[k]
                        guard()
                    with torch.inference_mode():
                        for k,ended in responses(model,x,mask,eos=EOS,pad=PAD,outputs=hist,check=batch_guard,max_tokens=4096):
                            i,r=valid[k];raw,invalid,_=codec.decode_answer(hist[k]);record=dict(id=r['id'],source_id=r['source_id'],condition=condition,circuit=raw,input_ids=prefixes[k],output_ids=list(hist[k]),attempt=1,finish_reason='eos' if ended else 'token_budget',seconds=time.time()-began)
                            if invalid:record['invalid_encoding']=invalid
                            stream.write(json.dumps(record)+'\n');stream.flush();os.fsync(stream.fileno());state['completed']+=1;save(RUN/'specialist-status.json',state)
                    active=[];outputs=[]
        if state['requests']!=540 or state['completed']!=540:raise ValueError('540request accounting differs')
        if versions!=[x._version for x in model.parameters()]:raise ValueError('Specialist parameters mutated')
        state.update(status='completed',finished=time.time());save(RUN/'specialist-status.json',state)
    except BaseException as error:
        if active:save(RUN/'interrupted-specialist-history.json',dict(ids=[r['id'] for r in active],output_ids=outputs),new=True)
        state.update(status='failed',finished=time.time(),error=repr(error));save(RUN/'specialist-status.json',state);raise


def score(p):
    from benchmark.capability import assess
    from benchmark.capability_math import distance
    from model.scratch_practical_data_v2 import matrix,description
    from model.normalized_pipeline_data import parse_canonical
    deadline=min(time.time()+p['score_seconds'],p['absolute_deadline']);groups={r['id']:r for r in rows(RUN/'groups.jsonl')};users={r['id']:r for r in rows(RUN/'user-prompts.jsonl')}
    normalizations=list(rows(RUN/'normalizations.jsonl'));predictions=list(rows(RUN/'circuit-predictions.jsonl'));byid={r['id']:r for r in predictions};fidelity=[]
    if len(normalizations)!=216 or len(predictions)!=540 or len(byid)!=540:raise ValueError('Complete pipeline results required')
    for r in normalizations:
        check(deadline);user=users[r['id']];gold=groups[user['group_id']]['spec'];parsed=parse_canonical(r['text']);faithful=None;error=None
        if parsed is not None:
            try:error=float(distance(matrix(gold['n'],gold['ops']),matrix(parsed['n'],parsed['ops']),phase=True));faithful=error<=1e-8
            except Exception:faithful=False
        fidelity.append(dict(id=r['id'],style=user['style'],template_parseable=parsed is not None,template_exact=parsed is not None and r['text']==description(parsed,0),behavior_faithful=faithful,distance=error))
    cases=[]
    for r in predictions:
        check(deadline);group=groups[r['source_id']] if r['condition']=='canonical' else groups[users[r['source_id']]['group_id']];spec=group['spec']
        verdict=assess(dict(contract='unitary',spec=dict(n=spec['n'],classical=0,mapping=[])),matrix(spec['n'],spec['ops']),r['circuit'])
        if r.get('error') or r.get('invalid_encoding'):verdict.update(correct=False,reason='Operational/input/encoding failure')
        cases.append(dict(id=r['id'],source_id=r['source_id'],condition=r['condition'],style=users[r['source_id']]['style'] if r['condition']!='canonical' else None,**verdict))
    def summary(values):return dict(total=len(values),correct=sum(r['correct'] for r in values),syntax_valid=sum(r['syntax_valid'] for r in values),resources_valid=sum(r['constraints_valid'] for r in values))
    conditions={name:summary([r for r in cases if r['condition']==name]) for name in ('direct','pipeline','canonical')};cby={r['id']:r for r in cases};fby={r['id']:r for r in fidelity}
    pairs=dict(gains=[i for i in users if not cby['direct-'+i]['correct'] and cby['pipeline-'+i]['correct']],losses=[i for i in users if cby['direct-'+i]['correct'] and not cby['pipeline-'+i]['correct']])
    normalizer_summary=dict(total=216,parseable=sum(r['template_parseable'] for r in fidelity),exact=sum(r['template_exact'] for r in fidelity),faithful=sum(r['behavior_faithful'] is True for r in fidelity),unscorable=sum(r['behavior_faithful'] is None for r in fidelity))
    attribution=collections.Counter()
    for ident in users:
        f=fby[ident];c=cby['pipeline-'+ident]
        category='pipeline-correct' if c['correct'] else 'normalizer-noncanonical' if not f['template_parseable'] else 'normalizer-changed-behavior' if f['behavior_faithful'] is not True else 'specialist-failed-after-faithful-normalization'
        attribution[category]+=1
    passed=conditions['pipeline']['correct']==216 and normalizer_summary['faithful']==216 and conditions['canonical']['correct']==108
    result=dict(id=RUN.name,status='completed',pilot_gate_passed=passed,conditions=conditions,normalizer=normalizer_summary,paired=pairs,attribution=dict(attribution),
        by_style={str(s):{name:summary([r for r in cases if r['condition']==name and r['style']==s]) for name in ('direct','pipeline')} for s in range(6)},
        cases=cases,fidelity=fidelity,limitations=['Small synthetic108group/216request pilot; no human-independent prose or99.9%reliability proof','Normalizer0.8Bpretrained; not a claim about larger orchestrators or scratch-only generation','Noncanonical intermediate text is unscorable for the strict fidelity checker; actual end-to-end circuit verdict remains authoritative','One fixed normalizer instruction/example; no prompt or checkpoint search'])
    save(RUN/'score.json',result,new=True)
    document=ROOT/'docs/NORMALIZED-PIPELINE-001-RESULTS.md'
    text='# Normalized user-request-to-circuit pipeline pilot001\n\n'+f"Pilot gate {'passed' if passed else 'failed'}. All216user requests processed. No training or answer repair.\n\n"
    text+='| Condition | Correct / total |\n|---|---:|\n'+''.join(f"| {k} | {v['correct']}/{v['total']} |\n" for k,v in conditions.items())
    text+='\nNormalizer fidelity: '+json.dumps(normalizer_summary)+'.\n\nPaired direct-to-pipeline gains/losses: '+str(len(pairs['gains']))+'/'+str(len(pairs['losses']))+'.\n\n'
    text+='Error attribution: '+json.dumps(dict(attribution))+'.\n\n'+'\n'.join('* '+v for v in result['limitations'])+f'\n\nFull raw records, native IDs and scores: `{RUN}`.\n'
    with document.open('x',encoding='utf8') as f:f.write(text)
    return result


def execute():
    p=read(RUN/'plan.json')
    if (RUN/'status.json').exists():raise FileExistsError('No automatic pipeline rerun')
    state=dict(status='running',pid=os.getpid(),started=time.time(),deadline=p['absolute_deadline'],phase='normalizer',model_calls=0,optimizer_updates=0)
    save(RUN/'status.json',state,new=True);save(RUN/'process-identity.json',identity(),new=True)
    ledger(dict(event='running',id=RUN.name,kind=p['kind'],recorded_at=time.time(),**state));publish(dict(status='running',pid=os.getpid(),deadline=p['absolute_deadline']))
    try:
        verify_inputs(p);check(p['absolute_deadline'])
        with (RUN/'normalizer-stdout.txt').open('x') as stdout,(RUN/'normalizer-stderr.txt').open('x') as stderr:
            child=subprocess.Popen([sys.executable,'-B','-m','model.normalized_pipeline_001','qwen'],cwd=ROOT,stdout=stdout,stderr=stderr)
            state['normalizer_launcher_pid']=child.pid;save(RUN/'status.json',state)
            try:code=child.wait(timeout=min(p['qwen_seconds']+30,max(1,p['absolute_deadline']-time.time())))
            except subprocess.TimeoutExpired:
                subprocess.run(['taskkill','/PID',str(child.pid),'/T','/F'],check=False,capture_output=True);raise TimeoutError('Owned normalizer process exceeded deadline')
        if code or read(RUN/'normalizer-status.json')['status']!='completed':raise RuntimeError('Normalizer worker failed; preserve first responses')
        state['phase']='specialist';state['model_calls']=216;save(RUN/'status.json',state)
        specialist_stage(p)
        state['phase']='scoring';state['model_calls']=216+read(RUN/'specialist-status.json')['model_calls'];save(RUN/'status.json',state)
        result=score(p);verify_inputs(p)
        state.update(status='completed',finished=time.time(),phase='closed',pilot_gate_passed=result['pilot_gate_passed'])
        save(RUN/'research-closeout.json',dict(**state,score_sha256=sha(RUN/'score.json'),qualification_histories=6,
             normalizer_records=216,specialist_records=540,what_worked=['Complete raw normalizer and circuit panel; fixed inputs/weights verified'],
             what_failed=[] if result['pilot_gate_passed'] else ['Prospective pipeline gate failed'],what_not_done=['No training,repairs,retries,release or private96 inference']),new=True)
        save(RUN/'status.json',state);publish(dict(status='completed',pilot_gate_passed=result['pilot_gate_passed'],report='docs/NORMALIZED-PIPELINE-001-RESULTS.md'))
    except BaseException as error:
        state['model_calls']=sum(read(RUN/name).get('model_calls',0) for name in ('normalizer-status.json','specialist-status.json') if (RUN/name).exists())
        state.update(status='failed',finished=time.time(),error=repr(error));save(RUN/'status.json',state)
        (RUN/'failure.txt').write_text(traceback.format_exc(),encoding='utf8');publish(dict(status='failed',error=repr(error)));raise
    finally:ledger(dict(event='closed',id=RUN.name,kind=p['kind'],recorded_at=time.time(),**state))
    print(json.dumps(state),flush=True)


if __name__=='__main__':{'prepare':prepare,'tokenize':tokenize_qwen,'qwen':qwen_stage,'execute':execute}[sys.argv[1]]()
