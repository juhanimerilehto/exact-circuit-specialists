"""Batch CLI for exact-format specialist circuits with mandatory verified delivery."""

import argparse
from contextlib import ExitStack
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from unittest.mock import patch

from model.baseline import gpu_locks, join_job
from model.entangled_recovery_control import supervise_one, write
from model.specialist_normalizer import exact_object
from model.specialist_orchestration_release_boundary import admit
from model.specialist_orchestration_verified_output import verify_first_circuit

MODULE='model.specialist_exact_app'
ROOT=Path(__file__).resolve().parents[1]
CAPS={'REAL':256,'EQUATORIAL':256,'ENTANGLED':4096}
CHECKPOINT_NAMES={'config.json','generation_config.json','model.safetensors','native-tokenizer.json','tokenizer.json'}
REQUEST_ID=re.compile(r'[A-Za-z0-9._-]{1,64}')
MAX_REQUESTS=32


def read(path):
    with path.open(encoding='utf-8') as stream:
        return json.load(stream,object_pairs_hook=exact_object)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read_requests(path):
    with path.open('rb') as stream:
        payload=stream.read((1<<18)+1)
    if len(payload)>1<<18:
        raise ValueError('Request file exceeds 256 KiB')
    requests=[json.loads(line,object_pairs_hook=exact_object) for line in payload.decode('utf-8').splitlines() if line.strip()]
    if not 1<=len(requests)<=MAX_REQUESTS:
        raise ValueError('A batch must contain 1 through 32 requests')
    if any(not isinstance(row,dict) or set(row)!={'id','prompt'} or not isinstance(row['id'],str) or
           not REQUEST_ID.fullmatch(row['id']) or not isinstance(row['prompt'],str) or
           any(0xd800<=ord(ch)<=0xdfff for ch in row['prompt']) for row in requests):
        raise ValueError('Each request requires a valid id and prompt string')
    if len({row['id'] for row in requests})!=len(requests):
        raise ValueError('Request IDs must be unique')
    return requests


def specialist_files(bundle,family):
    manifest=read(bundle/'release.json')
    entry=manifest['specialists'][family]
    if entry['cap']!=CAPS[family] or set(entry['files'])!=CHECKPOINT_NAMES:
        raise ValueError('Unexpected specialist checkpoint layout')
    folder=bundle/'checkpoints'/family
    for name,value in entry['files'].items():
        if digest(folder/name)!=value:
            raise ValueError('Checkpoint digest mismatch')
    return folder,entry


def stopped(output, deadline):
    if time.time()>=deadline:
        raise TimeoutError('First-response deadline')
    if (output/'STOP').exists() or (output/'internal'/'STOP').exists() or (ROOT/'STOP').exists():
        raise InterruptedError('STOP')


def worker(bundle,output,lock_root,deadline):
    join_job(os.environ['QCM_ENTANGLED_JOB'])
    internal=output/'internal'
    write(internal/'process-identity.json',dict(pid=os.getpid(),parent=os.getppid()),new=True)
    from model import entangled_guarded_inference as native
    from model.scratch_bpe import Codec
    from model.scratch_causal_greedy import responses
    import torch
    from transformers import GPT2LMHeadModel

    requests=read(output/'requests.json')
    dispatched=admit(requests,[])
    state=dict(status='running',real_model_calls=0)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    def check():
        stopped(output,deadline)
        if torch.cuda.max_memory_reserved()>8<<30 or state['real_model_calls']>len(requests):
            raise RuntimeError('Inference resource ceiling')
    with ExitStack() as locks:
        gpu_locks(lock_root,locks)
        for family,cap in CAPS.items():
            selected=[dict(id=row['id'],prompt=row['prompt']) for row in dispatched if row['decision']==family]
            if not selected:
                continue
            check()
            folder,entry=specialist_files(bundle,family)
            model,info=GPT2LMHeadModel.from_pretrained(folder,local_files_only=True,use_safetensors=True,
                attn_implementation='eager',torch_dtype=torch.float32,output_loading_info=True)
            if any(info.values()) or sum(parameter.numel() for parameter in model.parameters())!=124428416:
                raise ValueError('Unexpected checkpoint structure')
            model=model.cuda().eval().requires_grad_(False)
            model.config.use_cache=True
            codec=Codec(folder/'tokenizer.json',entry['files']['tokenizer.json'])

            def capped(*inputs,max_tokens,**kwargs):
                if max_tokens!=4096:
                    raise ValueError('Unexpected native decoder cap')
                return responses(*inputs,max_tokens=cap,**kwargs)

            with patch.object(native,'responses',capped):
                native.predict(model,codec,selected,internal/f'{family}-first.jsonl',check,state,run=internal)
            del model
            gc.collect()
            torch.cuda.empty_cache()
    state['status']='completed'
    write(internal/'run.json',state)


def execute_worker(bundle,output,lock_root,deadline):
    command=[sys.executable,'-B','-m',MODULE,'_worker',str(bundle),str(output),str(lock_root),str(deadline)]
    return supervise_one(command,output/'internal',deadline,marker=output/'internal/process-identity.json',
                         grace=0.,cwd=ROOT)


def native_answers(output,dispatched):
    internal=output/'internal'
    answers={}
    for family in CAPS:
        expected={row['id'] for row in dispatched if row['decision']==family}
        if not expected:
            continue
        path=internal/f'{family}-first.jsonl'
        with path.open(encoding='utf-8') as stream:
            records=[json.loads(line,object_pairs_hook=exact_object) for line in stream]
        if len(records)!=len(expected) or {row['id'] for row in records}!=expected:
            raise ValueError('Require exactly one response for every dispatched ID')
        for row in records:
            if (type(row.get('attempt')) is not int or row['attempt']!=1 or
                    not isinstance(row.get('circuit'),str) or row.get('finish_reason') not in ('eos','token_budget')):
                raise ValueError('Invalid native first-response receipt')
            answers[row['id']]=row
    return answers


def run_batch(bundle,requests,output,lock_root,max_seconds):
    output.mkdir(parents=True)
    write(output/'requests.json',requests,new=True)
    dispatch=admit(requests,[])
    selected=[r for r in dispatch if r['forwarded']]
    deadline=time.time()+max_seconds
    failure=None
    answers={}
    if selected:
        try:
            stopped(output,deadline)
            proof=execute_worker(bundle,output,lock_root,deadline)
            if proof['forced_deadline_termination'] or proof['completed_at']>=deadline:
                failure='inference_timeout'
            elif (output/'STOP').exists() or (ROOT/'STOP').exists():
                failure='inference_stopped'
            elif proof['exit_code'] or not proof['both_exited']:
                failure='inference_unavailable'
            else:
                answers=native_answers(output,dispatch)
        except TimeoutError:
            failure='inference_timeout'
        except InterruptedError:
            failure='inference_stopped'
        except (OSError,ValueError,RuntimeError,KeyError,TypeError):
            failure='inference_unavailable'
    results=[]
    for request,row in zip(requests,dispatch,strict=True):
        ident=row['id']
        if not row['forwarded']:
            verdict={'status':'request_outside_verified_contract'}
        elif failure:
            verdict={'status':failure}
        else:
            first=answers[ident]
            try:
                stopped(output,deadline)
                verified=verify_first_circuit(request['prompt'],first['circuit'],first['finish_reason'],
                                              bool(first.get('invalid_encoding')))
                stopped(output,deadline)
                verdict={'status':verified['status']}
                if verified['status']=='verified':
                    verdict['circuit']=verified['circuit']
                elif 'evidence' in verified:
                    verdict['reason']=verified['evidence']['reason']
            except TimeoutError:
                verdict={'status':'inference_timeout'}
            except InterruptedError:
                verdict={'status':'inference_stopped'}
            except Exception:
                verdict={'status':'verification_unavailable'}
        results.append(dict(id=ident,**verdict))
    write(output/'results.json',results,new=True)
    return results


def main():
    if sys.argv[1:2]==['_worker']:
        if len(sys.argv)!=6:
            raise SystemExit('Internal worker arguments required')
        worker(*(Path(arg).resolve() for arg in sys.argv[2:5]),float(sys.argv[5]))
        return
    command=argparse.ArgumentParser(description=__doc__)
    command.add_argument('--bundle',type=Path,default=ROOT)
    command.add_argument('--requests',type=Path,required=True)
    command.add_argument('--output-dir',type=Path,required=True)
    command.add_argument('--gpu-lock-dir',type=Path,required=True)
    command.add_argument('--max-seconds',type=float,default=180)
    args=command.parse_args()
    if not math.isfinite(args.max_seconds) or not 1<=args.max_seconds<=600:
        command.error('max-seconds must be within [1,600]')
    try:
        requests=read_requests(args.requests)
    except (OSError,ValueError) as exc:
        command.error(str(exc))
    run_batch(args.bundle.resolve(),requests,args.output_dir.resolve(),args.gpu_lock_dir.resolve(),args.max_seconds)


if __name__=='__main__':
    main()
