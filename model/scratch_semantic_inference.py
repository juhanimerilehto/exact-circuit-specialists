"""Native raw pilot inference and a finite pre-fit parent baseline; no repair."""
from collections import Counter, defaultdict
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np

from model.run_io import save
from model.scratch_bpe import Codec, EOS, PAD
from model.scratch_causal_greedy import responses
from model.scratch_semantic_source import (BASE, ROOT, TOKENIZER_SHA, sha,
    records, append, desired_state)
from model.scratch_semantic_data import OUT, RUN as DATA_RUN, write_rows

RUN = BASE/'runs/qc-20261116-semantic-parent-baseline-001'
PARENT = BASE/'runs/qc-20261115-scratch-iteration-014'


def score_targets(tasks, bank, predictions):
    from benchmark.capability import assess
    byid={row['id']:row for row in predictions}
    if len(byid)!=len(predictions) or set(byid)-{r['id'] for r in tasks}:
        raise ValueError('Unknown/duplicate first responses')
    cases=[]
    for row in tasks:
        response=byid.get(row['id']);raw=response['circuit'] if response else ''
        verdict=assess(row,bank[row['id']],raw)
        if response and response.get('error'):verdict.update(correct=False,reason='Operational error')
        cases.append(dict(id=row['id'],group=row['group'],cohort=row['cohort'],width=row['spec']['n'],
                          contract=row['contract'],missing=response is None,**verdict))
    def totals(subset):
        groups=defaultdict(list)
        for case in subset:groups[case['group']].append(case['correct'])
        return dict(total=len(subset),groups=len(groups),correct=sum(r['correct'] for r in subset),
                    syntax_valid=sum(r['syntax_valid'] for r in subset),constraints_valid=sum(r['constraints_valid'] for r in subset),
                    group_mean_accuracy=sum(sum(v)/len(v) for v in groups.values())/len(groups) if groups else None,
                    missing=sum(r['missing'] for r in subset))
    return dict(schema='semantic-pilot-raw-score-v1',**totals(cases),
                operational_errors=sum(bool(r.get('error')) for r in predictions),
                by_cohort={key:totals([r for r in cases if r['cohort']==key]) for key in sorted({r['cohort'] for r in cases})},
                cases=cases,limitation='Consumed generated development groups; wording variants are correlated. Not a broad benchmark headline or private confirmation.')


def need_pilot(score):
    goal=score['by_cohort']['goal']
    # Predeclared: do not train a capability already demonstrated by the parent.
    return not (goal['correct']>=39 and goal['group_mean_accuracy']>=.8)


def predict(model, codec, prompts, output_path, *, check, batch_size=8, status_path=None):
    """Same pinned causal generator, BF16 condition and complete first-response evidence."""
    import torch
    if len({r['id'] for r in prompts})!=len(prompts):raise ValueError('Unique exact requests required')
    model.eval();state=dict(status='running',started=time.time(),completed=0,model_calls=0,errors=0)
    if status_path:save(status_path,state,new=True)
    with Path(output_path).open('x',encoding='utf8',newline='\n') as f:
        try:
            for offset in range(0,len(prompts),batch_size):
                gc.collect();torch.cuda.empty_cache();check()
                batch=prompts[offset:offset+batch_size];native=[codec.encode_prompt(row['prompt']) for row in batch]
                width=max(map(len,native));padded=[[PAD]*(width-len(x))+x for x in native]
                masks=[[0]*(width-len(x))+[1]*len(x) for x in native]
                x=torch.tensor(padded,device='cuda');mask=torch.tensor(masks,device='cuda')
                histories=[[] for row in batch];persisted=[];began=time.time()
                state['model_calls']+=len(batch)
                if status_path:save(status_path,state)
                try:
                    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                        for index,ended in responses(model,x,mask,eos=EOS,pad=PAD,outputs=histories,check=check,max_tokens=4096):
                            raw,invalid,decoded_end=codec.decode_answer(histories[index])
                            if ended!=decoded_end:raise ValueError('Native EOS evidence differs')
                            row=dict(id=batch[index]['id'],circuit=raw,attempt=1,input_ids=native[index],model_input_ids=padded[index],
                                     attention_mask=masks[index],batch_case_ids=[r['id'] for r in batch],output_ids=histories[index],
                                     finish_reason='eos' if ended else 'token_budget',seconds=time.time()-began)
                            if invalid:row['invalid_encoding']=invalid
                            f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
                            persisted.append(row['id']);state['completed']+=1
                            if status_path:save(status_path,state)
                except BaseException:
                    save(Path(output_path).with_suffix('.interrupted.json'),dict(ids=[r['id'] for r in batch],input_ids=native,
                         model_input_ids=padded,attention_mask=masks,output_ids=histories,persisted_ids=persisted),new=True)
                    raise
                del x,mask;gc.collect();torch.cuda.empty_cache();check()
            state.update(status='completed',seconds=time.time()-state['started'])
        except BaseException as error:
            state.update(status='failed',seconds=time.time()-state['started'],error=repr(error));raise
        finally:
            if status_path:save(status_path,state)
    return state


def prepare():
    if RUN.exists():raise FileExistsError('Never repeat or overwrite a baseline')
    admission=json.loads((OUT/'admission.json').read_text());close=json.loads((DATA_RUN/'research-closeout.json').read_text())
    if not admission['training_admitted'] or close['status']!='completed' or not close['worker_exit_verified']:
        raise ValueError('Verified closed data admission required')
    for name,h in admission['files'].items():
        if sha(OUT/name)!=h:raise ValueError('Admitted data changed')
    parent_close=json.loads((PARENT/'research-closeout.json').read_text());parent_fit=json.loads((PARENT/'run.json').read_text())
    if (parent_close['status']!='completed-and-verified' or not parent_close['source_worker_exited']
            or not parent_close['source_launcher_exited']
            or sha(Path(parent_close['verification']))!=parent_close['verification_sha256']):
        raise ValueError('Parent worker must be exited')
    if parent_fit['checkpoint_files']['model.safetensors']!='688d49d4684f6585ad229f9c29a742c2aa0551bd6bbae7b34b1e7d11c673522c':
        raise ValueError('Exact scratch14 parent required')
    goals=list(records(OUT/'development-goal.jsonl'));by_source={r['source_id']:r for r in goals}
    tasks=[];targets={}
    for cohort,values in [('procedural',list(records(OUT/'development-procedural.jsonl'))),('goal',goals)]:
        for row in values:
            source=row if cohort=='goal' else by_source[row['id']]
            spec=source['original_spec'];target=desired_state(spec)
            tasks.append(dict(id=row['id'],group=row['group'],cohort=cohort,prompt=row['prompt'],contract='state',
                              spec=dict(n=spec['n_qubits'],classical=0,mapping=[])))
            targets[row['id']]=target
    if len(tasks)!=len(targets) or len(tasks)!=96:raise ValueError('All96paired requests required')
    codec=Codec(PARENT/'checkpoint/tokenizer.json',TOKENIZER_SHA)
    lengths=[len(codec.encode_prompt(r['prompt'])) for r in tasks]
    if max(lengths)>781:raise ValueError('Baseline exceeds existing qualified prefix shape')
    RUN.mkdir();write_rows(RUN/'tasks.jsonl',tasks)
    write_rows(RUN/'prompts.jsonl',[dict(id=r['id'],prompt=r['prompt']) for r in tasks])
    np.savez_compressed(RUN/'targets.npz',**targets)
    files=[OUT/name for name in admission['files']]+[OUT/'admission.json',DATA_RUN/'research-closeout.json',DATA_RUN/'verified-evidence.json',PARENT/'plan.json',PARENT/'run.json',PARENT/'research-closeout.json',PARENT/'verified-evidence.json']
    files += [PARENT/'checkpoint'/name for name in parent_fit['checkpoint_files']]
    files += [RUN/name for name in ('tasks.jsonl','prompts.jsonl','targets.npz')]
    files += [ROOT/name for name in ('model/scratch_semantic_inference.py','tests/test_scratch_semantic_inference.py','semantic-inference-tests.txt','docs/SEMANTIC-PILOT-PROPOSAL.md','model/scratch_semantic_source.py','model/scratch_semantic_data.py','model/scratch_bpe.py','model/scratch_causal_greedy.py','model/run_io.py','benchmark/capability.py','benchmark/capability_math.py','benchmark/semantics.py')]
    parent=json.loads((PARENT/'plan.json').read_text());now=time.time()
    plan=dict(id=RUN.name,kind='parent-semantic-baseline',created=now,deadline=now+1200,max_seconds=1200,
              max_model_calls=96,optimizer_updates=0,private_model_calls=0,artifact_bytes=256 << 20,
              parameters=124428416,parent_checkpoint=str(PARENT/'checkpoint'),checkpoint_files=parent_fit['checkpoint_files'],
              preparation_note='First preflight rejected a generic parent-exit field absent from the closed14schema. Corrected to its actual verified source_worker_exited/source_launcher_exited fields before any baseline directory,plan,model call or launch existed.',
              tokenizer_sha256=TOKENIZER_SHA,files={str(p):sha(p) for p in files},packages=parent['packages'],
              transport='BOS0+exact prompt+SEP1;PAD3 independent left padding/logical positions;complete raw output thenEOS2',
              inference=dict(batch=8,precision='FP32weights/BF16autocast;TF32off;SDPA',temperature=0,samples=1,output_cap=4096,repair=False,retries=0,scaffold=False),
              qualification='Same parent/decoder/precision/batch8 and at-most781prefix/full4096output shapes as completed14. New prompts max'+str(max(lengths))+'; no new optimizer/combined-fit memory claim.',
              prospective_decision='If parent goal>=39/48 and mean per-group accuracy>=0.8,do not launch the proposed product-state fits: investigate why that competence fails to transfer to public goals. Otherwise complete separately qualified matched arms; baseline is not a checkpoint/inference lock or confirmation qualification.')
    save(RUN/'plan.json',plan,new=True);append(dict(event='planned',status='prepared',recorded_at=now,**plan))
    print(json.dumps(dict(plan=str(RUN/'plan.json'),deadline=plan['deadline'])),flush=True)


def execute():
    p=json.loads((RUN/'plan.json').read_text())
    if (RUN/'status.json').exists():raise FileExistsError('No baseline retry')
    if os.environ.get('PYTORCH_CUDA_ALLOC_CONF')!='roundup_power2_divisions:2':raise ValueError('Qualified allocator required')
    for path,h in p['files'].items():
        if sha(path)!=h:raise ValueError('Frozen baseline input changed')
    for name,version in p['packages'].items():
        if importlib.metadata.version(name)!=version:raise ValueError('Pinned runtime changed')
    import torch
    from transformers import GPT2LMHeadModel
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    state=dict(status='running',started=time.time(),pid=os.getpid(),model_calls=0,optimizer_updates=0,private_model_calls=0)
    save(RUN/'status.json',state,new=True);append(dict(event='running',id=RUN.name,kind=p['kind'],recorded_at=time.time(),**state))
    s=json.loads((ROOT/'STATUS.json').read_text());s['research'].update(active_iteration=RUN.name,phase='semantic-parent-baseline-running');save(ROOT/'STATUS.json',s)
    def check():
        if time.time()>=p['deadline']:raise TimeoutError('Original1200second baseline deadline')
        if (ROOT/'STOP').exists() or (RUN/'STOP').exists():raise InterruptedError('STOP')
        if shutil.disk_usage(RUN).free<21*(1<<30):raise OSError('20GiBfloor plus baseline headroom')
        if torch.cuda.is_initialized() and torch.cuda.memory_reserved()>8*(1<<30):raise MemoryError('8GiBown reserved guard')
        if sum(f.stat().st_size for f in RUN.rglob('*') if f.is_file())>p['artifact_bytes']:raise OSError('256MiBbaseline ceiling')
    try:
        check()
        if not torch.cuda.is_bf16_supported() or torch.cuda.mem_get_info()[0]<8*(1<<30):raise RuntimeError('BF16 and at least8GiBfree GPU memory required')
        model,info=GPT2LMHeadModel.from_pretrained(p['parent_checkpoint'],local_files_only=True,use_safetensors=True,attn_implementation='sdpa',output_loading_info=True)
        if any(info.values()) or sum(x.numel() for x in model.parameters())!=p['parameters']:raise ValueError('Exact parent load failed')
        model=model.to('cuda').eval();codec=Codec(Path(p['parent_checkpoint'])/'tokenizer.json',TOKENIZER_SHA)
        prompts=list(records(RUN/'prompts.jsonl'))
        if len(prompts)!=96 or any(set(r)!={'id','prompt'} for r in prompts):raise ValueError('Exact prompt-only export required')
        generation=predict(model,codec,prompts,RUN/'predictions.jsonl',check=check,status_path=RUN/'generation-status.json')
        del model;gc.collect();torch.cuda.empty_cache();check()
        predictions=list(records(RUN/'predictions.jsonl'));tasks=list(records(RUN/'tasks.jsonl'))
        with np.load(RUN/'targets.npz',allow_pickle=False) as bank:score=score_targets(tasks,bank,predictions)
        if generation['model_calls']!=96 or score['missing'] or score['operational_errors']:raise ValueError('Incomplete baseline')
        save(RUN/'score.json',score,new=True)
        for path,h in p['files'].items():
            if sha(path)!=h:raise ValueError('Frozen input changed during baseline')
        state.update(status='completed',seconds=time.time()-state['started'],model_calls=96,by_cohort=score['by_cohort'],
                     proceed_to_short_matched_pilot=need_pilot(score),peak_reserved_bytes=torch.cuda.max_memory_reserved(),score_sha256=sha(RUN/'score.json'),
                     stop_counts=dict(Counter(r['finish_reason'] for r in predictions)))
        save(RUN/'benchmark-run.json',dict(status='completed',condition='semantic-parent-baseline-native-bf16',model_revision=p['checkpoint_files']['model.safetensors'],model_calls=96,transport=p['transport'],inference=p['inference'],qualification=p['qualification'],private_model_calls=0),new=True)
    except BaseException as error:
        state.update(status='failed',seconds=time.time()-state['started'],error=repr(error))
        if (RUN/'generation-status.json').exists():state['model_calls']=json.loads((RUN/'generation-status.json').read_text())['model_calls']
        (RUN/'failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
    finally:
        save(RUN/'status.json',state);append(dict(event='closed',id=RUN.name,kind=p['kind'],recorded_at=time.time(),**state))
        s=json.loads((ROOT/'STATUS.json').read_text());s['research'].update(active_iteration=None,phase='semantic-parent-baseline-'+state['status'],semantic_parent_baseline=dict(run=str(RUN),**state));save(ROOT/'STATUS.json',s)
    print(json.dumps(state),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['prepare']:prepare()
    elif sys.argv[1:]==['execute']:execute()
    else:raise SystemExit('Use prepare or execute; no training')
