"""One post-fit diagnostic: free generation on preselected, seen training tasks.

This is a fitting control, never validation accuracy or checkpoint selection.
The existing final held-out answers are reused, not generated again.
"""
from collections import Counter, defaultdict
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from model.scratch_semantic_source import BASE, ROOT, sha, records, append
from model.run_io import save

SOURCE = BASE / 'runs/qc-20261116-scratch-iteration-019'
RUN = BASE / 'runs/qc-20261116-scratch19-fitting-probe-001'
POOLS = {'goal_fourier', 'goal_variational', 'goal_qaoa', 'goal_other', 'goal_readout'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def rank(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def cell(row):
    spec = row.get('original_spec', row.get('spec', {}))
    return (row['contract'], spec.get('n_qubits', spec.get('n')),
            spec.get('transform', ''), spec.get('code', ''), spec.get('kind', ''),
            'angle' if spec.get('theta') is not None else str(spec.get('logical', '')))


def sample(rows, per_family=12):
    """Hash-ranked distinct behavior groups, round-robin over declared cells."""
    groups = defaultdict(list)
    for row in rows:
        if row['joint_pool'] in POOLS:
            family = 'readout' if row['joint_pool'] == 'goal_readout' else row['family']
            groups[(family, row['behavior_group'])].append(row)
    buckets = defaultdict(lambda: defaultdict(list))
    for (family, group), aliases in sorted(groups.items()):
        chosen = min(aliases, key=lambda r: (rank(['fit-control-v1', r['id']]), r['id']))
        buckets[family][cell(chosen)].append(chosen)
    selected = []
    for family, cells in sorted(buckets.items()):
        queues = [sorted(values, key=lambda r: (rank(['fit-control-v1', family, r['behavior_group']]), r['id']))
                  for _, values in sorted(cells.items(), key=lambda kv: str(kv[0]))]
        chosen = []
        for index in range(max(map(len, queues))):
            for queue in queues:
                if index < len(queue) and len(chosen) < per_family:
                    chosen.append(queue[index])
            if len(chosen) == per_family:
                break
        selected.extend(chosen)
    return selected


def task_target(row):
    from qiskit.quantum_info import Operator
    from benchmark.capability import parse_raw, assess
    from benchmark.capability_math import readout_effects, readout_probabilities
    from model.goal_coverage_math import expected
    circuit, pure, mapping = parse_raw(row['reference'])
    contract = row['contract']
    if row['joint_pool'] == 'goal_readout':
        u = Operator(pure).data
        target = (readout_effects(u, mapping, circuit.num_clbits) if contract == 'measurement'
                  else readout_probabilities(u[:, 0], mapping, circuit.num_clbits))
        family = 'readout'
    else:
        state, operation = expected(row['original_spec'])
        target = operation if contract == 'unitary' else state
        family = row['family']
    task = dict(id=row['id'], group=row['behavior_group'], family=family, contract=contract,
                prompt=row['prompt'], spec=dict(n=circuit.num_qubits, classical=circuit.num_clbits, mapping=mapping))
    if target is None or not assess(task, target, row['reference'])['correct']:
        raise ValueError('Admitted training reference fails diagnostic target: ' + row['id'])
    return task, target


def write_rows(path, values):
    with path.open('x', encoding='utf8', newline='\n') as stream:
        for value in values:
            stream.write(json.dumps(value, allow_nan=False) + '\n')
        stream.flush(); os.fsync(stream.fileno())


def prepare():
    if RUN.exists():
        raise FileExistsError('Never repeat this diagnostic')
    state = read(SOURCE / 'run.json'); proof = read(SOURCE / 'process-exit.json')
    verified = read(SOURCE / 'verified-evidence.json'); source_plan = read(SOURCE / 'plan.json')
    if (state['status'] != 'completed' or not proof['worker_exit_verified'] or not proof['launcher_exit_verified']
            or verified['status'] != 'completed' or state['optimizer_updates'] != 4000
            or state['selection']['exported_step'] != 4000):
        raise ValueError('Verified exited source and its fixed final4000 export required')
    training = list(records(source_plan['train'])); chosen = sample(training)
    if len(chosen) > 144 or len({r['id'] for r in chosen}) != len(chosen):
        raise ValueError('Fixed no-replacement fitting-control budget differs')
    tasks = []; targets = {}
    from model.scratch_bpe import Codec
    codec = Codec(source_plan['tokenizer'], source_plan['tokenizer_sha256'])
    for row in chosen:
        task, target = task_target(row); tasks.append(task); targets[row['id']] = target
    lengths = [len(codec.encode_prompt(t['prompt'])) for t in tasks]
    if not lengths or max(lengths) > 781:
        raise ValueError('Outside qualified native prompt shape')
    schedule = list(records(source_plan['schedule'])); exposures = {}
    byid = {r['id']: r for r in training}
    for step in (1000, 2000, 4000):
        counts = Counter(schedule[:step * 16]); families = defaultdict(Counter)
        for ident, count in counts.items():
            row = byid[ident]
            if row['joint_pool'] not in POOLS: continue
            family = 'readout' if row['joint_pool'] == 'goal_readout' else row['family']
            families[family]['draws'] += count; families[family]['distinct_rows'] += 1
        exposures[str(step)] = dict(families=dict(families), selected={r['id']: counts[r['id']] for r in chosen})
    if any(count == 0 for count in exposures['4000']['selected'].values()):
        raise ValueError('A seen-task control was not actually scheduled for training')
    support = {}
    for family in sorted({t['family'] for t in tasks}):
        pool = [r for r in training if r['joint_pool'] in POOLS and
                ('readout' if r['joint_pool'] == 'goal_readout' else r['family']) == family]
        selected = [r for r in chosen if r in pool]
        support[family] = dict(source_rows=len(pool), source_groups=len({r['behavior_group'] for r in pool}),
            selected=len(selected), source_cells=sorted({str(cell(r)) for r in pool}),
            sampled_cells=sorted({str(cell(r)) for r in selected}))
    RUN.mkdir(); write_rows(RUN / 'selected-training-rows.jsonl', chosen)
    write_rows(RUN / 'tasks.jsonl', tasks)
    write_rows(RUN / 'prompts.jsonl', [dict(id=t['id'], prompt=t['prompt']) for t in tasks])
    np.savez_compressed(RUN / 'targets.npz', **targets)
    save(RUN / 'support-and-exposure.json', dict(support=support, exposures=exposures), new=True)
    files = [SOURCE / n for n in ('plan.json', 'run.json', 'process-exit.json', 'verified-evidence.json', 'selection.json')]
    files += [SOURCE / 'checkpoint' / n for n in state['checkpoint_files']]
    files += [SOURCE / 'evaluation/4000' / n for n in ('new-goal-score.json', 'long-score.json')]
    files += [Path(source_plan[n]) for n in ('train', 'schedule', 'tokenizer')]
    files += [RUN / n for n in ('selected-training-rows.jsonl', 'tasks.jsonl', 'prompts.jsonl', 'targets.npz', 'support-and-exposure.json')]
    files += [ROOT / n for n in ('model/scratch_goal_fit_probe.py', 'model/goal_coverage_math.py', 'model/goal_development_score.py',
        'model/scratch_semantic_inference.py', 'model/scratch_semantic_fit_audit_v2.py', 'model/scratch_causal_greedy.py',
        'model/scratch_bpe.py', 'model/run_io.py', 'benchmark/capability.py', 'benchmark/capability_math.py',
        'tests/test_goal_fit_probe.py', 'docs/SCRATCH19-FITTING-PROBE.md')]
    now = time.time()
    plan = dict(id=RUN.name, kind='seen-training-free-generation-diagnostic', created=now, deadline=now + 1800,
        max_model_calls=len(tasks), optimizer_updates=0, private_model_calls=0, artifact_bytes=256 << 20,
        max_gpu_reserved_bytes=8 << 30, source_plan_sha256=sha(SOURCE / 'plan.json'),
        checkpoint=str(SOURCE / 'checkpoint'), checkpoint_sha256=state['checkpoint_files']['model.safetensors'],
        source_step=4000, tokenizer=source_plan['tokenizer'], tokenizer_sha256=source_plan['tokenizer_sha256'],
        packages=source_plan['packages'], files={str(p): sha(p) for p in files}, max_prefix=max(lengths),
        selection='Hash-ranked distinct training behavior groups, round-robin cells;at most12perfamily including readout. No answer-dependent selection.',
        inference='Exact seen source prompts only;native BOS/SEP;greedy BF16/FP32weights/SDPA/TF32off/batch8/full4096cap;one raw answer;no scaffold/repair/retry.',
        prospective_interpretation='Known-training controls diagnose fitting,not validation. Report every family/cell/exposure alongside already generated final held-out results. Poor seen generation supports a fitting/binding problem;good seen but poor held-out supports a transfer gap. These small non-IID samples do not prove a sole cause or authorize a fit. No checkpoint selection,private lock,weight update or answer union.')
    save(RUN / 'plan.json', plan, new=True); append(dict(event='planned', status='prepared', **plan))
    print(json.dumps(dict(plan=str(RUN / 'plan.json'), count=len(tasks), support=support)), flush=True)


def execute():
    plan = read(RUN / 'plan.json')
    if (RUN / 'run.json').exists(): raise FileExistsError('No diagnostic retry')
    if os.environ.get('PYTORCH_CUDA_ALLOC_CONF') != 'roundup_power2_divisions:2':
        raise ValueError('Qualified allocator required')
    for name, wanted in plan['files'].items():
        if sha(name) != wanted: raise ValueError('Pinned diagnostic input changed: ' + name)
    for name, wanted in plan['packages'].items():
        if importlib.metadata.version(name) != wanted: raise ValueError('Pinned runtime differs: ' + name)
    root = read(ROOT / 'STATUS.json')
    if root['research'].get('active_iteration') not in (None, RUN.name):
        raise ValueError('Another active experiment must close first')
    import torch
    from transformers import GPT2LMHeadModel
    from model.scratch_bpe import Codec
    from model.scratch_semantic_inference import predict
    from model.goal_development_score import score
    from model.scratch_semantic_fit_audit_v2 import packets
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    began = time.time(); state = dict(status='running', started=began, pid=os.getpid(), model_calls=0, optimizer_updates=0, private_model_calls=0)
    save(RUN / 'run.json', state, new=True); append(dict(event='running', id=RUN.name, kind=plan['kind'], **state))
    root['research'].update(active_iteration=RUN.name, phase='scratch19-fitting-probe-running')
    save(ROOT / 'STATUS.json', root)
    def check():
        if time.time() >= plan['deadline']: raise TimeoutError('Original1800second diagnostic deadline')
        if (ROOT / 'STOP').exists() or (RUN / 'STOP').exists(): raise InterruptedError('STOP')
        if shutil.disk_usage(RUN).free < 21 << 30: raise OSError('20GiBfloor plus diagnostic headroom')
        if torch.cuda.is_initialized() and torch.cuda.memory_reserved() > plan['max_gpu_reserved_bytes']: raise MemoryError('Own8GiBguard')
        if sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file()) > plan['artifact_bytes']: raise OSError('256MiBguard')
    try:
        check()
        if not torch.cuda.is_bf16_supported() or torch.cuda.mem_get_info()[0] < 8 << 30: raise RuntimeError('Qualified BF16/free GPU memory required')
        model, info = GPT2LMHeadModel.from_pretrained(plan['checkpoint'], local_files_only=True, use_safetensors=True,
            attn_implementation='sdpa', output_loading_info=True)
        if any(info.values()) or sum(p.numel() for p in model.parameters()) != 124428416: raise ValueError('Exact124Mload required')
        model = model.to('cuda').eval(); codec = Codec(plan['tokenizer'], plan['tokenizer_sha256'])
        prompts = list(records(RUN / 'prompts.jsonl'))
        if len(prompts) != plan['max_model_calls'] or any(set(p) != {'id', 'prompt'} for p in prompts): raise ValueError('Exact prompt-only set required')
        generation = predict(model, codec, prompts, RUN / 'predictions.jsonl', check=check, status_path=RUN / 'generation-status.json')
        del model; gc.collect(); torch.cuda.empty_cache(); check()
        predictions = list(records(RUN / 'predictions.jsonl')); native = packets(prompts, predictions, codec)
        with np.load(RUN / 'targets.npz', allow_pickle=False) as bank:
            result = score(list(records(RUN / 'tasks.jsonl')), bank, predictions)
        if result['missing'] or result['operational_errors'] or generation['model_calls'] != plan['max_model_calls']: raise ValueError('Incomplete controls')
        result.update(limitation='Seen training tasks;fitting diagnostic only,NOT validation accuracy.', predictions_sha256=sha(RUN / 'predictions.jsonl'))
        save(RUN / 'score.json', result, new=True)
        held = read(SOURCE / 'evaluation/4000/new-goal-score.json')
        save(RUN / 'train-versus-heldout.json', dict(seen_training=result['by_family'], heldout=held['by_family'],
            support_and_exposure=str(RUN / 'support-and-exposure.json'), native=native,
            limitation='Different instances and sampling distributions;not a paired causal estimate. Existing held-out answers reused;no neural calls on validation/private.'), new=True)
        for name, wanted in plan['files'].items():
            if sha(name) != wanted: raise ValueError('Frozen diagnostic input changed')
        check()
        state.update(status='completed', seconds=time.time()-began, model_calls=generation['model_calls'], correct=result['correct'],
            total=result['total'], peak_reserved_bytes=torch.cuda.max_memory_reserved(), score_sha256=sha(RUN / 'score.json'))
        save(RUN / 'run.json', state); save(RUN / 'closeout.json', state, new=True)
    except BaseException as error:
        state.update(status='failed', seconds=time.time()-began, error=repr(error))
        if (RUN / 'generation-status.json').exists(): state['model_calls'] = read(RUN / 'generation-status.json')['model_calls']
        save(RUN / 'run.json', state); save(RUN / 'closeout.json', state, new=True)
        raise
    finally:
        append(dict(event='closed', id=RUN.name, kind=plan['kind'], recorded_at=time.time(), **state))
        root = read(ROOT / 'STATUS.json')
        if root['research'].get('active_iteration') == RUN.name:
            root['research'].update(active_iteration=None, phase='scratch19-fitting-probe-' + state['status'])
            save(ROOT / 'STATUS.json', root)
    print(json.dumps(state), flush=True)


def verify():
    """Post-exit CPU rescore and exact selection/input/target/exposure bindings."""
    if (RUN / 'verified-evidence.json').exists(): raise FileExistsError('Never repeat verification')
    proof = read(RUN / 'process-exit.json'); state = read(RUN / 'run.json'); plan = read(RUN / 'plan.json')
    if state['status'] != 'completed' or not proof['worker_exit_verified'] or not proof['launcher_exit_verified']:
        raise ValueError('Actual source exit required')
    began = time.time(); deadline = began + 300
    def check():
        if time.time() >= deadline: raise TimeoutError('Original300second CPU verification ceiling')
    verification = dict(id=RUN.name + '-verification', kind='seen-task-probe-verification', created=began, deadline=deadline,
        model_calls=0, optimizer_updates=0, private_model_calls=0, source_plan_sha256=sha(RUN / 'plan.json'))
    save(RUN / 'verification-plan.json', verification, new=True); append(dict(event='planned', **verification))
    append(dict(event='running', id=verification['id'], kind=verification['kind'], recorded_at=time.time()))
    try:
        for name, wanted in plan['files'].items():
            if sha(name) != wanted: raise ValueError('Pinned input differs during verification')
        source_plan = read(SOURCE / 'plan.json'); chosen = sample(list(records(source_plan['train'])))
        if chosen != list(records(RUN / 'selected-training-rows.jsonl')): raise ValueError('Metadata-only training selection differs')
        from model.scratch_bpe import Codec
        from model.scratch_semantic_fit_audit_v2 import packets, compare_score
        from model.goal_development_score import score
        tasks = list(records(RUN / 'tasks.jsonl')); prompts = list(records(RUN / 'prompts.jsonl'))
        if prompts != [dict(id=t['id'], prompt=t['prompt']) for t in tasks]: raise ValueError('Prompt-only export differs')
        with np.load(RUN / 'targets.npz', allow_pickle=False) as bank:
            for row, task in zip(chosen, tasks):
                check(); expected_task, target = task_target(row)
                if task != expected_task or not np.array_equal(target, bank[row['id']]): raise ValueError('Independent source target differs')
            predictions = list(records(RUN / 'predictions.jsonl'))
            native = packets(prompts, predictions, Codec(plan['tokenizer'], plan['tokenizer_sha256']))
            recomputed = score(tasks, bank, predictions)
        delta = compare_score(read(RUN / 'score.json'), recomputed)
        stored = read(RUN / 'score.json')
        if (stored['by_family'] != recomputed['by_family'] or stored['by_contract'] != recomputed['by_contract']
                or stored['predictions_sha256'] != sha(RUN / 'predictions.jsonl')
                or state['score_sha256'] != sha(RUN / 'score.json')):
            raise ValueError('Score family/contract/prediction binding differs')
        if len(tasks) != len(chosen) or state['model_calls'] != len(tasks) or len(tasks) > 144:
            raise ValueError('Actual request budget differs')
        if state['started'] + state['seconds'] >= plan['deadline'] or state['peak_reserved_bytes'] > 8 << 30:
            raise ValueError('Original resource budget failed')
        check()
        result = dict(status='completed', seconds=time.time()-began, native=native, maximum_rescore_distance_difference=delta,
            selection_and_targets_verified=True, source_score_sha256=sha(RUN / 'score.json'), model_calls=0, optimizer_updates=0, private_model_calls=0)
        save(RUN / 'verified-evidence.json', result, new=True)
        append(dict(event='closed', id=verification['id'], kind=verification['kind'], recorded_at=time.time(), **result))
        print(json.dumps(result), flush=True)
    except BaseException as error:
        append(dict(event='closed', id=verification['id'], kind=verification['kind'], status='failed', error=repr(error), recorded_at=time.time(), model_calls=0, optimizer_updates=0, private_model_calls=0))
        raise


if __name__ == '__main__':
    if sys.argv[1:] == ['prepare']: prepare()
    elif sys.argv[1:] == ['execute']: execute()
    elif sys.argv[1:] == ['verify']: verify()
    else: raise SystemExit('prepare | execute | verify;one diagnostic,no scheduler')
