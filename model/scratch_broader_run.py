"""One bounded coherent-repertoire continuation; unchanged raw causal transport."""
from contextlib import nullcontext
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

from model.run_io import save
from model.scratch_bpe import Codec, BOS, EOS, PAD
from model.scratch_fixed_batches import tensors
from model.scratch_practical_gpt import new_model, training_example, causal_loss, PARAMETERS
from model.scratch_causal_greedy import responses
from model.scratch_training_checkpoint import save_checkpoint

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda:source.read(4<<20),b''):digest.update(block)
    return digest.hexdigest()


def rows(path):
    with Path(path).open(encoding='utf8') as source:return [json.loads(line) for line in source]


def load_plan(path):
    p=json.loads(Path(path).read_text())
    if p['schema']!='scratch-broader-fit-v1' or p['parameters']!=PARAMETERS:
        raise ValueError('Selected practical architecture differs')
    if os.environ.get('PYTORCH_CUDA_ALLOC_CONF')!='roundup_power2_divisions:2':
        raise ValueError('Qualified process-local allocator required')
    if (p['steps']!=20000 or p['seed']!=1514 or p['batch']!=16 or p['training_microbatch']!=2
            or p['generation_batch']!=8 or p['training_pad_to']!=896
            or p['checkpoint_steps']!=[1,100,500,5000,10000,15000,20000]
            or p['resource_canary']!=dict(updates=500,max_seconds=900,projection_factor=1.2)
            or p['max_recoveries']!=0 or p['max_combined_optimizer_updates']!=20000):
        raise ValueError('Finite training/recovery contract differs')
    if (p['max_seconds']!=43200 or p['absolute_deadline']!=p['created']+24*3600
            or p['generation_max_seconds']!=16*3600
            or p['generation_absolute_deadline']!=p['created']+40*3600):
        raise ValueError('Original time limits differ')
    if (p['checkpoint_selection']!='final-update-20000-only' or p['max_model_calls']!=4225
            or p['artifact_bytes']!=16*(1<<30)):
        raise ValueError('Candidate/call/storage contract differs')
    if [(c['name'],c['count']) for c in p['conditions']]!=[('wording',432),('focused',1672),('core',384),('compact',384),('long',594),('short',615)]+[('format-'+name,36) for name in ('original','shifted','shortened','matched')]:
        raise ValueError('All ten prospectively ordered cohorts required')
    if p['train_rows']!=281398 or p['train_sha256']!='35f38e4b3538a9281933ef141fc1a3463c0f42682baadfdf421226a03231128b':
        raise ValueError('Admitted coherent corpus differs')
    if p['parent']['checkpoint_files']['model.safetensors']!='236e02e73312f92da35300c70a45b194183917796935475c409581a72d0965bd':
        raise ValueError('Own scratch13 parent required')
    if p['skill_floors']!=SKILL_FLOORS:
        raise ValueError('Prospective quantified selection floors differ')
    if {item['path']:item['sha256'] for item in p['immutable_files']}.get(p['train'])!=p['train_sha256']:
        raise ValueError('Training input must be bound in immutable files')
    for item in p['immutable_files']:
        if sha(item['path'])!=item['sha256']:raise ValueError('Frozen input changed: '+item['path'])
    return p


def learning_rate(step):
    if not 1 <= step <= 20000: raise ValueError('Outside finite update budget')
    return (1e-4*step/500 if step<=500 else
            1e-5+(1e-4-1e-5)*.5*(1+math.cos(math.pi*(step-500)/19500)))


def load_parent(p):
    import torch
    from transformers import GPT2LMHeadModel
    parent=p['parent'];directory=Path(parent['checkpoint'])
    for name,digest in parent['checkpoint_files'].items():
        if sha(directory/name)!=digest:raise ValueError('Immutable scratch parent differs')
    torch.manual_seed(p['seed'])
    model,info=GPT2LMHeadModel.from_pretrained(directory,local_files_only=True,
        use_safetensors=True,attn_implementation='sdpa',output_loading_info=True)
    if any(info.values()) or sum(x.numel() for x in model.parameters())!=PARAMETERS:
        raise ValueError('Scratch lineage failed exact loading')
    return model


def paired_components(left_score,right_score):
    left={x['id']:x for x in left_score['cases']};right={x['id']:x for x in right_score['cases']}
    if left.keys()!=right.keys():raise ValueError('Paired cohort differs')
    result={}
    for metric in ('correct','syntax_valid','constraints_valid'):
        result[metric]=dict(gains=sorted(k for k in left if not left[k][metric] and right[k][metric]),
                            losses=sorted(k for k in left if left[k][metric] and not right[k][metric]))
    return result


SKILL_FLOORS=dict(core=308,compact=308,focused=1656,wording=389,wording_style_fraction=.8,
                  format_total=130,format_each=30,supported_short=358,short=359,long=12)


def decision(scores,baselines,clean,format_baselines):
    expected=[('wording',432),('focused',1672),('core',384),('compact',384),('long',594),('short',615)]+[('format-'+name,36) for name in ('original','shifted','shortened','matched')]
    if set(scores)!={name for name,_ in expected} or any(scores[name]['total']!=count or len(scores[name]['cases'])!=count for name,count in expected):
        raise ValueError('All fixed evaluation denominators required')
    styles=scores['wording']['by']['prompt_style']
    if len(styles)!=4 or any(value['total']!=108 for value in styles.values()):raise ValueError('Fixed wording-style denominators required')
    supported=[case for case in scores['short']['cases'] if case['width'] in (2,3,4)]
    if len(supported)!=376:raise ValueError('Supported short stratum must retain376cases within full615')
    supported_correct=sum(case['correct'] for case in supported)
    wording_gate=scores['wording']['correct']>=389 and all(value['correct']>=math.ceil(.8*value['total']) for value in styles.values())
    formats=[scores['format-'+name] for name in ('original','shifted','shortened','matched')]
    format_gate=sum(value['correct'] for value in formats)>=130 and all(value['correct']>=30 for value in formats)
    retention=(scores['focused']['correct']>=1656 and supported_correct>=358 and scores['short']['correct']>=359 and scores['long']['correct']>=12 and format_gate)
    broad=scores['core']['correct']>=308 and scores['compact']['correct']>=308
    # Case-level losses remain durable evidence; prospective floors do not hide them.
    losses={name:sorted({ident for previous in baselines[name] for ident in paired_components(previous,scores[name])['correct']['losses']}) for name in ('focused','short','long')}
    format_losses={name:paired_components(previous,scores[name])['correct']['losses'] for name,previous in format_baselines.items()}
    accepted=bool(clean and retention and wording_gate and broad)
    return dict(coherent_experiment_accepted=accepted,retention_floors_passed=bool(clean and retention),
                wording_gate_passed=bool(clean and wording_gate),format_gate_passed=bool(clean and format_gate),
                broad_gate_passed=bool(clean and broad),supported_short=dict(correct=supported_correct,total=376),
                practical_competence_milestone=bool(clean and scores['focused']['focused_competence_milestone']),
                prior_union_correct_losses=losses,prior_format_probe_correct_losses=format_losses,
                qualifies_for_confirmation_lock=accepted,checkpoint_selected=False)


def checks(run,deadline):
    import torch
    if time.time()>=deadline:raise TimeoutError('Original calendar/evaluation deadline')
    if (run/'STOP').exists() or (ROOT/'STOP').exists():raise InterruptedError('STOP')
    if shutil.disk_usage(run).free<20*(1<<30):raise OSError('20GiBfree-space floor')
    if torch.cuda.is_initialized() and torch.cuda.memory_reserved()>8*(1<<30):
        raise MemoryError(f"8GiBreserved-memory guard: allocated={torch.cuda.memory_allocated()},reserved={torch.cuda.memory_reserved()}")


def runtime(p):
    import torch,transformers
    if any(importlib.metadata.version(name)!=version for name,version in p['packages'].items()):
        raise ValueError('Pinned research package set differs')
    if torch.__version__!=p['packages']['torch'] or transformers.__version__!=p['packages']['transformers']:
        raise ValueError('Pinned research runtime differs')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('CUDA BF16 required')
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False


def training_update(model,optimizer,examples,*,microbatch,device,check,padded_length=896):
    import torch
    optimizer.zero_grad(set_to_none=True)
    if str(device).startswith('cuda'):
        gc.collect();torch.cuda.empty_cache()
    total=0.;supervised=0
    for offset in range(0,len(examples),microbatch):
        check();part=examples[offset:offset+microbatch];x,mask,y=tensors(part,PAD,device,padded_length=padded_length)
        precision=torch.autocast('cuda',dtype=torch.bfloat16) if str(device).startswith('cuda') else nullcontext()
        with precision:
            output=model(input_ids=x,attention_mask=mask,use_cache=False)
            loss=causal_loss(output.logits,y)
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite causal loss')
        (loss*len(part)/len(examples)).backward();total+=float(loss.detach())*len(part)
        supervised+=sum(sum(token!=-100 for token in labels) for ids,labels in part)
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    if not torch.isfinite(norm):raise FloatingPointError('Nonfinite gradient')
    check();optimizer.step()
    result=dict(loss=total/len(examples),supervised_tokens=supervised,gradient_norm=float(norm))
    if str(device).startswith('cuda'):
        result.update(allocated_bytes=torch.cuda.memory_allocated(),reserved_bytes=torch.cuda.memory_reserved(),
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
    return result


def train(plan_path):
    import torch
    p=load_plan(plan_path);run=Path(p['run']).resolve();runtime(p)
    if run.is_relative_to(ROOT) or not run.is_dir():raise ValueError('Preplanned external run required')
    if any((run/name).exists() for name in ('run.json','steps.jsonl','checkpoint')):
        raise FileExistsError('Never restart or overwrite an existing fit')
    start=time.time();state=dict(status='running',pid=os.getpid(),started=start,deadline=p['absolute_deadline'],
        active_training_seconds_limit=p['max_seconds'],optimizer_updates=0,examples=0,model_calls=0,
        plan_sha256=sha(plan_path),status_write_failures=0,recovery_checkpoints=[])
    save(run/'run.json',state,new=True)
    def publish():
        if not save(run/'run.json',state):state['status_write_failures']+=1
    def check():
        checks(run,p['absolute_deadline'])
        if time.time()-start>=p['max_seconds']:raise TimeoutError('Combined active-training ceiling')
        if state['optimizer_updates']<500 and time.time()-start>=p['resource_canary']['max_seconds']:
            raise TimeoutError('Actual-training canary900second ceiling')
    try:
        check();source=rows(p['train']);byid={r['id']:r for r in source};schedule=rows(run/'schedule.jsonl')
        if len(source)!=p['train_rows'] or len(byid)!=len(source) or len(schedule)!=p['steps']*p['batch']:
            raise ValueError('Exact admitted source/order count differs')
        if set(schedule)!=set(byid):raise ValueError('Schedule must cover only the complete admitted train source')
        codec=Codec(p['tokenizer'],p['tokenizer_sha256']);model=load_parent(p).to('cuda').train()
        model.config.use_cache=False;decay=[];nodecay=[]
        for name,param in model.named_parameters():
            (nodecay if name.endswith('bias') or '.ln_' in name else decay).append(param)
        optimizer=torch.optim.AdamW([dict(params=decay,weight_decay=.1),dict(params=nodecay,weight_decay=0.)],
                                    lr=1e-4,betas=(.9,.95),eps=1e-8,foreach=False)
        state.update(parameters=sum(x.numel() for x in model.parameters()),torch=torch.__version__,
                     device=torch.cuda.get_device_name(),precision='BF16 autocast; FP32 weights/Adam; TF32off')
        publish()
        with (run/'steps.jsonl').open('x',encoding='utf8') as log:
            for step in range(1,p['steps']+1):
                check();lr=learning_rate(step)
                for group in optimizer.param_groups:group['lr']=lr
                ids=schedule[(step-1)*p['batch']:step*p['batch']]
                examples=[training_example(codec,byid[rid]['prompt'],byid[rid]['reference']) for rid in ids]
                event=training_update(model,optimizer,examples,microbatch=p['training_microbatch'],device='cuda',check=check,padded_length=p['training_pad_to'])
                event.update(step=step,examples=step*p['batch'],lr=lr,elapsed=time.time()-start)
                log.write(json.dumps(event)+'\n');log.flush();os.fsync(log.fileno())
                state.update(optimizer_updates=step,examples=event['examples'],last_loss=event['loss'])
                if step in p['checkpoint_steps']:
                    check();directory=save_checkpoint(run,model,optimizer,step=step,elapsed=time.time()-start,
                        plan_sha=sha(plan_path),schedule_sha=sha(run/'schedule.jsonl'))
                    state['recovery_checkpoints'].append(dict(step=step,path=str(directory),manifest_sha256=sha(directory/'manifest.json')))
                    check()
                if step==p['resource_canary']['updates']:
                    elapsed=time.time()-start;projected=elapsed/step*p['steps']*p['resource_canary']['projection_factor']
                    if elapsed>p['resource_canary']['max_seconds'] or projected>p['max_seconds']:
                        raise TimeoutError('Predeclared actual-training resource canary runtime gate')
                    state.update(resource_canary_passed=True,resource_canary_elapsed=elapsed,
                                 resource_canary_projected_seconds_with_margin=projected)
                    publish()
                if step%20==0:
                    if sum(f.stat().st_size for f in run.rglob('*') if f.is_file())>p['artifact_bytes']:
                        raise OSError('Artifact ceiling')
                    publish()
        check();checkpoint=run/'checkpoint';checkpoint.mkdir(exist_ok=False);model.config.use_cache=True
        model.save_pretrained(checkpoint,safe_serialization=True);shutil.copyfile(p['tokenizer'],checkpoint/'tokenizer.json')
        save(checkpoint/'native-tokenizer.json',dict(kind='digit-isolated-byte-bpe-causal',bos=BOS,separator=1,eos=EOS,pad=PAD,
              vocab=1497,context=8192,max_prompt=3072,output_cap=4096,sha256=p['tokenizer_sha256']),new=True)
        check();state.update(status='completed',finished=time.time(),peak_allocated=torch.cuda.max_memory_allocated(),
                             checkpoint_files={f.name:sha(f) for f in checkpoint.iterdir() if f.is_file()})
        publish()
    except BaseException as error:
        state.update(status='failed',finished=time.time(),error=repr(error));publish()
        (run/'failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise


def generate(plan_path,condition):
    import torch
    from transformers import GPT2LMHeadModel
    p=load_plan(plan_path);run=Path(p['run']);runtime(p);fit=json.loads((run/'run.json').read_text())
    if fit['status']!='completed' or fit['optimizer_updates']!=p['steps']:raise ValueError('Final fit required')
    parent_condition=False  # Parent answers are preserved evidence, never repeated.
    checkpoint=Path(p['parent']['checkpoint']) if parent_condition else run/'checkpoint'
    checkpoint_files=p['parent']['checkpoint_files'] if parent_condition else fit['checkpoint_files']
    if any(sha(checkpoint/name)!=digest for name,digest in checkpoint_files.items()):raise ValueError('Checkpoint identity differs')
    clock_file=run/'evaluation-clock.json'
    if not clock_file.exists():
        start=time.time();save(clock_file,dict(started=start,deadline=min(start+p['generation_max_seconds'],p['generation_absolute_deadline'])),new=True)
    clock=json.loads(clock_file.read_text());deadline=clock['deadline'];name=condition['name']
    prediction_path=run/(name+'-predictions.jsonl');status_path=run/(name+'-generation-status.json')
    if prediction_path.exists() or status_path.exists():raise FileExistsError('No answer retry or overwrite')
    prompts=rows(condition['prompts'])
    if len(prompts)!=condition['count'] or len({r['id'] for r in prompts})!=len(prompts):raise ValueError('Fixed cohort differs')
    codec=Codec(checkpoint/'tokenizer.json',p['tokenizer_sha256']);checks(run,deadline)
    gc.collect();torch.cuda.empty_cache()
    model,info=GPT2LMHeadModel.from_pretrained(checkpoint,local_files_only=True,use_safetensors=True,
        attn_implementation='sdpa',output_loading_info=True)
    if any(info.values()):raise ValueError('Final checkpoint did not load exactly: '+str(info))
    model=model.to('cuda').eval();state=dict(status='running',pid=os.getpid(),started=time.time(),deadline=deadline,
        completed=0,model_calls=0,errors=0,batch_size=p['generation_batch'],
        checkpoint_sha256=checkpoint_files['model.safetensors'])
    save(status_path,state,new=True)
    with prediction_path.open('x',encoding='utf8') as output:
        try:
            for offset in range(0,len(prompts),p['generation_batch']):
                gc.collect();torch.cuda.empty_cache();checks(run,deadline)
                batch=prompts[offset:offset+p['generation_batch']];native=[codec.encode_prompt(r['prompt']) for r in batch];width=max(map(len,native))
                padded=[[PAD]*(width-len(ids))+ids for ids in native];masks=[[0]*(width-len(ids))+[1]*len(ids) for ids in native]
                x=torch.tensor(padded,device='cuda');mask=torch.tensor(masks,device='cuda');histories=[[] for _ in batch];persisted=[];began=time.time()
                state['model_calls']+=len(batch);save(status_path,state)
                try:
                    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                        for index,ended in responses(model,x,mask,eos=EOS,pad=PAD,outputs=histories,check=lambda:checks(run,deadline),max_tokens=4096):
                            raw,invalid,decoded_end=codec.decode_answer(histories[index])
                            if ended!=decoded_end:raise ValueError('Native EOS evidence differs')
                            record=dict(id=batch[index]['id'],circuit=raw,attempt=1,input_ids=native[index],
                                model_input_ids=padded[index],attention_mask=masks[index],batch_case_ids=[r['id'] for r in batch],
                                output_ids=histories[index],finish_reason='eos' if ended else 'token_budget',seconds=time.time()-began)
                            if invalid:record['invalid_encoding']=invalid
                            output.write(json.dumps(record,ensure_ascii=False)+'\n');output.flush();os.fsync(output.fileno())
                            state['completed']+=1;persisted.append(batch[index]['id']);save(status_path,state)
                except BaseException:
                    save(run/(name+'-interrupted-batch.json'),dict(ids=[r['id'] for r in batch],input_ids=native,
                        model_input_ids=padded,attention_mask=masks,output_ids=histories,persisted_ids=persisted,seconds=time.time()-began),new=True)
                    raise
            state.update(status='completed',finished=time.time());save(status_path,state)
        except BaseException as error:
            state.update(status='failed',finished=time.time(),error=repr(error));save(status_path,state);raise
    del model;gc.collect();torch.cuda.empty_cache()


def metadata(p,fit,weights,manifest):
    return dict(benchmark_manifest_sha256=manifest,status='completed',model_id='scratch-practical-gpt-124m',model_revision=weights,
        training_data_disclosure='Further training of scratch13 final checkpoint '+p['parent']['checkpoint_files']['model.safetensors']+'; random-initialized lineage, fresh AdamW; admitted coherent-repertoire corpus SHA256 '+p['train_sha256']+'; no pretrained external weights.',
        transport_template='Pinned1497-token digit-isolated byteBPE: BOS0+exact prompt+SEP1; generate complete circuit then EOS2. Independent masked left-padding PAD3 and logical position IDs; actual IDs/masks saved.',
        runtime='PyTorch '+fit['torch']+'; '+fit['device']+';124428416parameters;12layers,width896,14heads;8192native positions;FP32weights/Adam,BF16autocast,TF32off,SDPA;effective training16as2x8;training rightpad896with ignored labels;unused-cache release after zero_grad each update;generation8with between-batch cleanup;roundup_power2_divisions:2.',
        input_policy='exact prompts.jsonl text; native transport only; no extra task instructions',
        generation=dict(attempts_per_task=1,do_sample=False,temperature=0,max_new_tokens=4096,tools=False,grammar=False,repair=False,few_shot_examples=0),
        reasoning_mode='disabled',notes='Raw native output; no extraction, repair, retry, hidden circuit compiler or best sample. Training adds coherent1-5qubit repertoire with all practical-form replay. Broad capability remains separately reported. Only final20000update checkpoint; recovery states never evaluated for selection.')


def evaluate(plan_path):
    from benchmark import capability as core,compact
    from model.scratch_practical_score import score as focused_score
    from model.scratch_transfer_score import score as transfer_score
    p=load_plan(plan_path);run=Path(p['run']);fit=json.loads((run/'run.json').read_text());weights=fit['checkpoint_files']['model.safetensors'];scores={};calls=0
    for condition in p['conditions']:
        name=condition['name'];generate(plan_path,condition)
        prediction_path=run/(name+'-predictions.jsonl');predictions=rows(prediction_path)
        if name=='core':
            tasks,targets,identity=core.load_release();meta=metadata(p,fit,weights,identity);core.validate_run(meta,identity)
            if identity!=p['development_manifest_sha256']:raise ValueError('Frozen core identity differs')
            core.write_new(run/'core-benchmark-run.json',meta);result=core.score(tasks,targets,predictions)
            result.update(benchmark_manifest_sha256=identity,condition_sha256=core.validate_run(meta,identity),run_metadata=meta,
                run_metadata_sha256=sha(run/'core-benchmark-run.json'),eligible_for_core_comparison=not result['missing'] and not result['operational_errors'])
        elif name=='compact':
            meta=metadata(p,fit,weights,p['compact_manifest_sha256']);core.write_new(run/'compact-benchmark-run.json',meta)
            result=compact.score(compact.RELEASE,predictions,meta)
        else:
            result=(focused_score if name in ('focused','wording') or name.startswith('format-') else transfer_score)(rows(condition['validation']),predictions)
            result['validation_sha256']=sha(condition['validation'])
        result['predictions_sha256']=sha(prediction_path);core.write_new(run/(name+'-score.json'),result);scores[name]=result
        generation=json.loads((run/(name+'-generation-status.json')).read_text());calls+=generation['model_calls']
    core_tasks,_,core_identity=core.load_release()
    if core_identity!=p['development_manifest_sha256']:raise ValueError('Paired release identity differs')
    for baseline in p['regression_baselines']:
        for condition in ('core','compact'):
            previous=json.loads(Path(baseline[condition]).read_text())
            report=core.paired(core_tasks,previous,scores[condition]) if condition=='core' else compact.compare(compact.RELEASE,previous,scores[condition])
            report['components']=paired_components(previous,scores[condition])
            core.write_new(run/(baseline['id']+'-'+condition+'-comparison.json'),report)
    for baseline in p['additional_core_baselines']:
        previous=json.loads(Path(baseline['path']).read_text())
        report=core.paired(core_tasks,previous,scores['core']);report['components']=paired_components(previous,scores['core'])
        core.write_new(run/(baseline['id']+'-core-comparison.json'),report)
    for baseline in p['transfer_baselines']:
        name=baseline['condition'];old=json.loads(Path(baseline['path']).read_text());left={c['id']:c for c in old['cases']};right={c['id']:c for c in scores[name]['cases']}
        if left.keys()!=right.keys():raise ValueError('Paired generated-validation cohort differs')
        report=dict(schema='generated-validation-paired-v1',total=len(left),left_sha256=sha(baseline['path']),right_sha256=sha(run/(name+'-score.json')))
        for metric,label in [('correct','correct'),('syntax_valid','syntax'),('constraints_valid','constraint')]:
            report[label+'_gains']=[k for k in left if not left[k][metric] and right[k][metric]]
            report[label+'_losses']=[k for k in left if left[k][metric] and not right[k][metric]]
        core.write_new(run/(baseline['id']+'-'+name+'-comparison.json'),report)
    clean=calls==p['max_model_calls'] and all(not value['missing'] and not value['operational_errors'] for value in scores.values())
    baselines={name:[json.loads(Path(path).read_text(encoding='utf8')) for path in paths] for name,paths in p['retention_baselines'].items()}
    format_baselines={name:json.loads(Path(path).read_text(encoding='utf8')) for name,path in p['format_retention_baselines'].items()}
    gates=decision(scores,baselines,clean,format_baselines)
    return dict(status='completed',finished=time.time(),optimizer_updates=fit['optimizer_updates'],model_calls=calls,
        **gates,
        checkpoint_sha256=weights,conditions={name:{k:value[k] for k in ('total','correct','syntax_valid','constraints_valid','missing','operational_errors')} for name,value in scores.items()})


def execute(plan_path):
    p=load_plan(plan_path);run=Path(p['run'])
    if (run/'closeout.json').exists():raise FileExistsError('Run already closed')
    try:
        train(plan_path);result=evaluate(plan_path);save(run/'closeout.json',result,new=True)
    except BaseException as error:
        save(run/'closeout.json',dict(status='failed',finished=time.time(),error=repr(error)),new=True);raise


if __name__=='__main__':
    if len(sys.argv)!=3 or sys.argv[1]!='execute':raise SystemExit('execute PLAN_JSON')
    execute(sys.argv[2])
