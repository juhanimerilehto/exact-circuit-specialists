"""Read-only post-exit audit/rescore; no model inference or output changes."""
from collections import Counter
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

from model.run_io import save
from model.scratch_bpe import Codec, PAD
from model.scratch_semantic_source import sha, append
from model.scratch_semantic_run_v2 import (ROOT, OUT, BASELINE, PARENT, load_plan,
    read, rows, learning_rate, decision, paired_components, RUNS, FIRST_CLOSE)
from model.scratch_semantic_inference import score_targets


def packets(prompts,predictions,codec,batch_size=8):
    expected={r['id']:r for r in prompts};seen=set();stops=Counter()
    if len(expected)!=len(prompts):raise ValueError('Duplicate prompt IDs')
    batches={r['id']:prompts[offset:offset+batch_size] for offset in range(0,len(prompts),batch_size) for r in prompts[offset:offset+batch_size]}
    for record in predictions:
        ident=record['id']
        if ident not in expected or ident in seen:raise ValueError('Unknown/duplicate raw prediction')
        seen.add(ident);batch=batches[ident];ids=codec.encode_prompt(expected[ident]['prompt'])
        width=max(len(codec.encode_prompt(r['prompt'])) for r in batch);pad=width-len(ids)
        if (record.get('attempt')!=1 or record['input_ids']!=ids or record['model_input_ids']!=[PAD]*pad+ids
                or record['attention_mask']!=[0]*pad+[1]*len(ids) or record['batch_case_ids']!=[r['id'] for r in batch]):
            raise ValueError('Native prompt/padding/batch differs')
        output=record['output_ids'];raw,invalid,ended=codec.decode_answer(output)
        if not 1<=len(output)<=4096 or raw!=record['circuit'] or invalid!=record.get('invalid_encoding'):
            raise ValueError('Raw decode differs; extraction/repair forbidden')
        if record['finish_reason']!=('eos' if ended else 'token_budget') or (not ended and len(output)!=4096):
            raise ValueError('Native stop/cap evidence differs')
        if record.get('error'):raise ValueError('Operational generation error')
        stops[record['finish_reason']]+=1
    if seen!=expected.keys():raise ValueError('Fixed first-response set incomplete')
    return dict(count=len(seen),stop_counts=dict(stops))


def compare_score(stored,recomputed):
    fields=('total','correct','syntax_valid','constraints_valid','missing','operational_errors')
    if any(stored[k]!=recomputed[k] for k in fields):raise ValueError('Rescore aggregate differs')
    left={r['id']:r for r in stored['cases']};right={r['id']:r for r in recomputed['cases']}
    if left.keys()!=right.keys():raise ValueError('Rescore IDs differ')
    maximum=0.
    for ident,a in left.items():
        b=right[ident]
        for key in ('correct','syntax_valid','constraints_valid','behavior_correct','missing'):
            if a.get(key)!=b.get(key):raise ValueError('Rescore verdict differs: '+ident+'/'+key)
        if 'distance' in a and 'distance' in b:
            if math.isfinite(a['distance']) and math.isfinite(b['distance']):
                maximum=max(maximum,abs(a['distance']-b['distance']))
                if abs(a['distance']-b['distance'])>1e-12:raise ValueError('Rescore numerical distance differs')
            elif a['distance']!=b['distance']:raise ValueError('Rescore nonfinite distance differs')
    return maximum


def choose_research_parent(arms):
    eligible=[name for name,value in arms.items() if value['research_advancement_eligible']]
    chosen=max(eligible,key=lambda name:(arms[name]['group_mean_accuracy'],arms[name]['correct'],name=='procedural')) if eligible else None
    difference=arms['mathematical']['correct']-arms['procedural']['correct']
    return dict(recommended_research_parent=chosen,mathematical_minus_procedural_goal_correct=difference,
                semantic_framing_hypothesis_supported=bool(arms['mathematical']['research_advancement_eligible'] and difference>=12),
                checkpoint_selected=False,confirmation_lock=False,private_model_calls=0)


def compare_completed():
    arms={};bindings={}
    for name,run in RUNS.items():
        close_path=FIRST_CLOSE if name=='procedural' else run/'research-closeout.json'
        evidence_path=close_path.parent/'verified-evidence.json'
        close=read(close_path);goal=read(run/'goal-score.json')
        if close['status']!='completed' or not close['worker_exit_verified'] or sha(evidence_path)!=close['verification_sha256']:
            raise ValueError('Both verified completed/exited arms required')
        arms[name]=dict(research_advancement_eligible=close['research_advancement_eligible'],correct=goal['correct'],
                        group_mean_accuracy=goal['group_mean_accuracy'],checkpoint_sha256=close['checkpoint_sha256'])
        bindings[name]=dict(closeout_sha256=sha(close_path),goal_score_sha256=sha(run/'goal-score.json'))
    result=dict(status='completed',arms=arms,bindings=bindings,rule='Frozen SEMANTIC-PILOT-PROPOSAL: eligible highest goal group mean,then row count,then control;hypothesis requires mathematical+12/48andretention.',
                **choose_research_parent(arms),final_success_target='77/96private after full proper development lock;targeted pilot cannot substitute',source_sha256=sha(Path(__file__)))
    save(RUNS['mathematical']/'paired-pilot-comparison.json',result,new=True)
    append(dict(event='paired-pilot-compared',id=RUNS['mathematical'].name,kind='scratch-training-analysis',recorded_at=time.time(),**result))
    print(json.dumps(result),flush=True)


def audit(run):
    from benchmark import capability as core,compact
    from model.scratch_practical_score import score as focused_score
    from model.scratch_transfer_score import score as transfer_score
    run=Path(run);p=load_plan(run/'plan.json');state=read(run/'run.json');close=read(run/'closeout.json');exited=read(run/'process-exit.json')
    if (run/'verified-evidence.json').exists() or (run/'research-closeout.json').exists():raise FileExistsError('Never replace an audit')
    if state['status']!='completed' or close['status']!='completed' or not exited['worker_exit_verified']:
        raise ValueError('Complete terminal run and actual exit proof required')
    if state['plan_sha256']!=sha(run/'plan.json') or state['optimizer_updates']!=1000 or state['examples']!=16000:
        raise ValueError('Original plan/exposure identity differs')
    started=time.time();codec=Codec(p['tokenizer'],p['tokenizer_sha256']);training={r['id']:r for r in rows(p['train'])};order=rows(p['schedule']);steps=rows(run/'steps.jsonl')
    lengths={ident:len(codec.encode_example(r['prompt'],r['reference'])[1]) for ident,r in training.items()}
    if [r['step'] for r in steps]!=list(range(1,1001)):raise ValueError('Actual1000step log incomplete')
    expected_tokens=0
    for offset,event in enumerate(steps):
        target=sum(lengths[i] for i in order[offset*16:(offset+1)*16]);expected_tokens+=target
        if event['supervised_tokens']!=target or event['lr']!=learning_rate(offset+1) or not math.isfinite(event['loss']) or not math.isfinite(event['gradient_norm']):
            raise ValueError('Actual per-update labels/rate/finite loss differs')
    if expected_tokens!=1672733 or state['supervised_tokens']!=expected_tokens:raise ValueError('Actual supervised token total differs')
    if (not state['resource_canary_passed'] or state['resource_canary_seconds']>300 or state['projected_training_seconds_with_margin']>3600
            or state['monitor_seconds']>1200 or state['training_seconds']>3600 or state['final_evaluation_seconds']>3600
            or state['seconds']>9000 or state['started']+state['seconds']>=p['absolute_deadline']):
        raise ValueError('Original resource/time budget failed')
    checkpoints=[]
    from model.scratch_training_checkpoint import inspect_checkpoint
    for step in (250,500,1000):
        directory=run/'recovery-checkpoints'/f'step-{step:08d}'
        checkpoints.append(inspect_checkpoint(directory,plan_sha=sha(run/'plan.json'),schedule_sha=p['schedule_sha256']))
    for name,h in state['checkpoint_files'].items():
        if sha(run/'checkpoint'/name)!=h:raise ValueError('Final checkpoint changed')
    # CPU-only exact tensor equality, including tied-head alias.
    import torch
    from safetensors.torch import load_file
    saved=torch.load(run/'recovery-checkpoints/step-00001000/training-state.pt',map_location='cpu',weights_only=False)['model']
    final=load_file(str(run/'checkpoint/model.safetensors'),device='cpu')
    if set(final)!=set(saved)-{'lm_head.weight'} or any(not torch.equal(value,saved[name]) for name,value in final.items()) or not torch.equal(saved['lm_head.weight'],saved['transformer.wte.weight']):
        raise ValueError('Final state and saved model tensors differ')
    tensor_count=len(final);del saved,final
    reports={};calls=0;maximum_distance_delta=0.
    monitor_tasks=rows(OUT/'monitor-tasks.jsonl');monitor_prompts=rows(OUT/'monitor-prompts.jsonl')
    for step in (250,500):
        name=f'monitor-{step}';predictions=rows(run/(name+'-predictions.jsonl'))
        reports[name]=packets(monitor_prompts,predictions,codec)
        generation=read(run/(name+'-generation-status.json'))
        if generation['status']!='completed' or generation['model_calls']!=120:raise ValueError('Fixed interim not complete')
        with np.load(OUT/'monitor-targets.npz',allow_pickle=False) as bank:result=score_targets(monitor_tasks,bank,predictions)
        maximum_distance_delta=max(maximum_distance_delta,compare_score(read(run/(name+'-score.json')),result));calls+=120
    scores={};parent_semantic=read(BASELINE/'score.json')
    for c in p['conditions']:
        name=c['name'];predictions=rows(run/(name+'-predictions.jsonl'));reports[name]=packets(rows(c['prompts']),predictions,codec)
        generation=read(run/(name+'-generation-status.json'))
        if generation['status']!='completed' or generation['model_calls']!=c['count']:raise ValueError('Final raw request condition not complete')
        calls+=generation['model_calls'];stored=read(run/(name+'-score.json'))
        if name in ('goal','procedural'):
            tasks=[r for r in rows(BASELINE/'tasks.jsonl') if r['cohort']==name]
            with np.load(BASELINE/'targets.npz',allow_pickle=False) as bank:result=score_targets(tasks,bank,predictions)
            previous=dict(parent_semantic,cases=[r for r in parent_semantic['cases'] if r['cohort']==name])
        elif name=='core':
            tasks,bank,identity=core.load_release();meta=read(run/'core-benchmark-run.json');core.validate_run(meta,identity)
            if identity!=p['development_manifest_sha256']:raise ValueError('Core release changed')
            result=core.score(tasks,bank,predictions);previous=read(PARENT/'core-score.json')
        elif name=='compact':
            result=compact.score(compact.RELEASE,predictions,read(run/'compact-benchmark-run.json'));previous=read(PARENT/'compact-score.json')
        else:
            result=(focused_score if name in ('wording','focused') or name.startswith('format-') else transfer_score)(rows(c['validation']),predictions)
            previous=read(PARENT/(name+'-score.json'))
        maximum_distance_delta=max(maximum_distance_delta,compare_score(stored,result))
        if stored['predictions_sha256']!=sha(run/(name+'-predictions.jsonl')) or read(run/('parent14-'+name+'-comparison.json'))!=paired_components(previous,stored):
            raise ValueError('Prediction hash or paired regressions differ')
        scores[name]=stored
    if calls!=4561 or state['model_calls']!=calls or close['model_calls']!=calls:raise ValueError('Actual inference budget differs')
    verdict=decision(scores,True,p['baseline_goal_correct'])
    if any(close[k]!=v or state[k]!=v for k,v in verdict.items()):raise ValueError('Prospective decision differs')
    evidence=dict(status='verified',seconds=time.time()-started,plan_sha256=sha(run/'plan.json'),model_calls=0,optimizer_updates=0,private_model_calls=0,
        actual_fit_optimizer_updates=1000,actual_fit_model_calls=4561,all1000actual_target_exposures_verified=True,supervised_tokens=expected_tokens,
        all4561native_first_response_packets_verified=True,all4561case_verdicts_rescored=True,maximum_rescore_distance_delta=maximum_distance_delta,
        training_states=checkpoints,final_unique_tensors_equal=tensor_count,tied_output_head_equal=True,all12paired_reports_verified=True,
        conditions={name:{k:result[k] for k in ('total','correct','syntax_valid','constraints_valid','missing','operational_errors')} for name,result in scores.items()},
        raw_packet_reports=reports,prospective_verdict=verdict,worker_exit_verified=True,process_exit_sha256=sha(run/'process-exit.json'),
        audit_source_sha256=sha(Path(__file__)),audit_tests_sha256=sha(ROOT/'semantic-fit-audit-v2-tests.txt'))
    save(run/'verified-evidence.json',evidence,new=True)
    research=dict(status='completed',research_outcome='targeted-research-eligible' if verdict['research_advancement_eligible'] else 'rejected-for-research-advancement',
        worker_exit_verified=True,verification_sha256=sha(run/'verified-evidence.json'),checkpoint_sha256=close['checkpoint_sha256'],
        private_model_calls=0,checkpoint_selected=False,confirmation_lock=False,**{k:v for k,v in verdict.items() if k not in ('checkpoint_selected','private_model_calls')})
    save(run/'research-closeout.json',research,new=True)
    append(dict(event='closeout-verified',id=p['id'],kind='scratch-training',arm=p['arm'],recorded_at=time.time(),verification=str(run/'verified-evidence.json'),**research))
    print(json.dumps(dict(run=str(run),**research)),flush=True)


if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('RUN_DIRECTORY; requires actual exit receipt')
    if sys.argv[1]=='compare':compare_completed()
    else:audit(Path(sys.argv[1]))
