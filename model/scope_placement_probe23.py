"""One matched sentence-placement diagnostic on the immutable failed fit22.

No training, default input transformation, output repair, or checkpoint selection.
Both arms are new first answers under an explicitly named batch-1 condition.
"""
from collections import Counter, defaultdict
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
from benchmark.capability import assess, parse_raw
from model.run_io import save
from model.scratch_bpe import Codec
from model.scratch_semantic_source import BASE, ROOT, sha, records, append
from model.scratch_wording_data import UNITARY

RUN = BASE / 'runs/qc-20261117-scope-placement-probe-001'
SOURCE = BASE / 'runs/qc-20261116-scratch-iteration-022'
DATA = BASE / 'datasets/scratch-paired-20261116-v1'
WEIGHTS = 'c31a0097dd01b73d59c2b5436e5cec3c301a4be140d75258bc30b44512ea4b2e'
read = lambda p: json.loads(Path(p).read_text(encoding='utf-8-sig'))
rows = lambda p: list(records(p))


def write(path, value, *, new=False):
    if not save(path, value, new=new):
        raise OSError('Bounded publication failed: ' + str(path))


def moved(prompt, n):
    sentence = f'Exactly {n} qubits are available. '
    if prompt.count(sentence) != 1 or prompt.count(UNITARY) != 1:
        raise ValueError('Unique unchanged scope and contract sentences required')
    if prompt.index(sentence) >= prompt.index('Apply in sequence: '):
        raise ValueError('Source must place scope before operations')
    result = prompt.replace(sentence, '', 1).replace(UNITARY, sentence + UNITARY, 1)
    if len(result) != len(prompt) or result == prompt:
        raise ValueError('Only one intact sentence may move')
    return result


def selected_functions():
    """Two common functions/cell; precisions exactly five each; all20pi."""
    common = rows(DATA / 'canonical-new-development.jsonl')
    validation = rows(DATA / 'development/validation.jsonl')
    chosen = []
    for ordinal, (n, count) in enumerate((n, c) for n in range(1, 6) for c in (1, 3)):
        for places in (ordinal % 4 + 1, (ordinal + 2) % 4 + 1):
            candidates = [r for r in common if r['bucket'] == [n, count, places]]
            if len(candidates) != 2:
                raise ValueError('Fixed admitted two-function bucket changed')
            chosen.append(min(candidates, key=lambda r: hashlib.sha256(
                ('scope-placement23-seed2301|' + r['id']).encode()).hexdigest())['id'])
    if len(chosen) != 20 or len(set(chosen)) != 20:
        raise ValueError('Exactly20common functions required')
    source = {r['id']: r for r in common}
    if Counter(source[k]['decimal_places'] for k in chosen) != Counter({i: 5 for i in range(1, 5)}):
        raise ValueError('Precision balance differs')
    pi = sorted({r['source_function'] for r in validation if r['numeric_source'] == 'pi'})
    if len(pi) != 20:
        raise ValueError('All20existing pi development functions required')
    return chosen + pi


def build(codec):
    validation = rows(DATA / 'development/validation.jsonl')
    lookup = {(r['source_function'], r['pair_view']): r for r in validation}
    tasks, references, targets = [], {}, {}
    with np.load(DATA / 'development/targets.npz', allow_pickle=False) as bank:
        for function in selected_functions():
            for view in ('base-full', 'alternate-full'):
                row = lookup[function, view]
                before = row['prompt']; after = moved(before, row['spec']['n'])
                a, b = codec.encode_prompt(before), codec.encode_prompt(after)
                if len(a) != len(b) or Counter(a) != Counter(b) or a == b or len(a) > 781:
                    raise ValueError('Token content/length or qualified-shape control failed')
                pair = row['id']
                for arm, prompt in (('before', before), ('after', after)):
                    ident = 'scope23-' + arm + '-' + pair
                    task = {k: row[k] for k in ('group', 'source_function', 'numeric_source', 'pair_view', 'family', 'contract', 'spec')}
                    task.update(id=ident, pair=pair, arm=arm, prompt=prompt)
                    tasks.append(task); references[ident] = row['reference']
                    targets[ident] = bank[row['id']].copy()
                    if not assess(task, targets[ident], row['reference'])['correct']:
                        raise ValueError('Unchanged reference/whole-operation ceiling failed')
    if len(tasks) != 160 or len(targets) != 160:
        raise ValueError('Fixed160 requests required')
    return tasks, references, targets


def summary(cases):
    groups = defaultdict(dict)
    for c in cases:
        if c['arm'] in groups[c['pair']]: raise ValueError('Duplicate pair arm')
        groups[c['pair']][c['arm']] = c
    if len(cases) != 160 or len(groups) != 80 or any(set(g) != {'before', 'after'} for g in groups.values()):
        raise ValueError('All80matched pairs required')
    def cell(values):
        gains = sum(not g['before']['correct'] and g['after']['correct'] for g in values)
        losses = sum(g['before']['correct'] and not g['after']['correct'] for g in values)
        return dict(pairs=len(values), before_correct=sum(g['before']['correct'] for g in values),
                    after_correct=sum(g['after']['correct'] for g in values), gains=gains, losses=losses,
                    discordant=gains + losses, net_losses=losses - gains)
    total = cell(list(groups.values()))
    return dict(**total, by_numeric_source={s: cell([g for g in groups.values() if g['before']['numeric_source'] == s])
                for s in ('common_decimal', 'pi')},
                by_view={v: cell([g for g in groups.values() if g['before']['pair_view'] == v])
                         for v in ('base-full', 'alternate-full')},
                placement_sensitive=bool(total['net_losses'] >= 8 or total['discordant'] >= 16),
                interpretation='Descriptive80pairs/40correlated functions; threshold fixed before inference. No significance/generalization or private claim.')


def failure_category(task, raw, verdict):
    if verdict['correct']: return 'correct'
    if not verdict['syntax_valid']: return 'syntax'
    if not verdict['constraints_valid']: return 'resource_or_mapping'
    circuit, pure, _ = parse_raw(raw)
    actual = [(x.operation.name.lower(), [pure.find_bit(q).index for q in x.qubits]) for x in pure.data if x.operation.name != 'barrier']
    expected = [(op[0].lower(), op[1]) for op in task['spec']['ops']]
    if len(actual) != len(expected): return 'operation_count'
    if [x[0] for x in actual] != [x[0] for x in expected]: return 'gate_sequence'
    if [x[1] for x in actual] != [x[1] for x in expected]: return 'wire_sequence'
    return 'parameters_or_equivalent_decomposition'


def score(tasks, targets, predictions):
    byid = {r['id']: r for r in predictions}; ids = {r['id'] for r in tasks}
    if len(byid) != len(predictions) or set(byid) - ids or any(r.get('attempt') != 1 for r in predictions):
        raise ValueError('Unique first responses only')
    cases = []
    for task in tasks:
        p = byid.get(task['id']); raw = p['circuit'] if p else ''
        verdict = assess(task, targets[task['id']], raw)
        if p is None or p.get('error'): verdict.update(correct=False)
        cases.append(dict(**{k: task[k] for k in ('id', 'pair', 'arm', 'numeric_source', 'pair_view', 'source_function')},
                          missing=p is None, operational_error=bool(p and p.get('error')),
                          failure_category=failure_category(task, raw, verdict), **verdict))
    return dict(total=160, correct=sum(c['correct'] for c in cases),
                syntax_valid=sum(c['syntax_valid'] for c in cases), constraints_valid=sum(c['constraints_valid'] for c in cases),
                missing=sum(c['missing'] for c in cases), operational_errors=sum(c['operational_error'] for c in cases),
                matched=summary(cases), failure_categories={a: dict(Counter(c['failure_category'] for c in cases if c['arm'] == a)) for a in ('before', 'after')}, cases=cases)


def validate(plan):
    for path, wanted in plan['files'].items():
        if sha(path) != wanted: raise ValueError('Frozen input changed: ' + path)


def prepare():
    if RUN.exists() or read(ROOT / 'STATUS.json')['research']['active_iteration'] is not None:
        raise FileExistsError('No duplicate or competing experiment')
    close = read(SOURCE / 'research-closeout.json')
    if close['status'] != 'completed-and-verified' or sha(SOURCE / 'verified-evidence.json') != close['verification_sha256']:
        raise ValueError('Verified closed22 required')
    checkpoint = SOURCE / 'checkpoint'
    if sha(checkpoint / 'model.safetensors') != WEIGHTS: raise ValueError('Immutable failed22 required')
    codec = Codec(checkpoint / 'tokenizer.json', sha(checkpoint / 'tokenizer.json'))
    tasks, references, targets = build(codec)
    RUN.mkdir(); write(RUN / 'references.json', references, new=True)
    for name, values in [('tasks.jsonl', tasks), ('prompts.jsonl', [dict(id=r['id'], prompt=r['prompt']) for r in tasks])]:
        with (RUN / name).open('x', encoding='utf8', newline='\n') as f:
            for value in values: f.write(json.dumps(value) + '\n')
    np.savez_compressed(RUN / 'targets.npz', **targets)
    files = [Path(__file__), SOURCE / 'research-closeout.json', SOURCE / 'verified-evidence.json', SOURCE / 'plan.json', DATA / 'admission.json', DATA / 'canonical-new-development.jsonl']
    files += [DATA / 'development' / x for x in ('validation.jsonl', 'tasks.jsonl', 'prompts.jsonl', 'targets.npz')]
    files += [RUN / x for x in ('tasks.jsonl', 'prompts.jsonl', 'references.json', 'targets.npz')]
    files += list(checkpoint.iterdir())
    files += [ROOT / x for x in ('model/scratch_bpe.py', 'model/scratch_semantic_inference.py', 'model/scratch_causal_greedy.py',
              'model/scratch_semantic_fit_audit_v2.py', 'model/scratch_semantic_source.py', 'model/scratch_text_loader_qual.py',
              'model/scratch_wording_data.py', 'model/run_io.py', 'benchmark/capability.py', 'benchmark/capability_math.py', 'benchmark/semantics.py', 'docs/SCOPE-PLACEMENT23-PROPOSAL.md')]
    now = time.time()
    plan = dict(id=RUN.name, kind='matched-scope-placement-diagnostic', created=now, absolute_deadline=now + 3600,
                hypothesis='Moving only the qubit-count sentence exposes material request-position sensitivity of fixed22.',
                authorization='Standing human approval for bounded local diagnostics and evidence-led training; no scope/output change.',
                checkpoint=str(checkpoint), checkpoint_sha256=WEIGHTS, tokenizer=str(checkpoint / 'tokenizer.json'), tokenizer_sha256=sha(checkpoint / 'tokenizer.json'),
                files={str(p): sha(p) for p in files}, packages=read(SOURCE / 'plan.json')['packages'],
                source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                max_model_calls=160, optimizer_updates=0, private_model_calls=0, inference_seconds=900, wall_seconds=1200,
                reserved_bytes=8 << 30, artifact_bytes=64 << 20, output_cap=4096, generation_batch_size=1,
                inference='Named scope-placement23: GPU FP32weights/BF16autocast/SDPA/TF32off; native BOS+exact prompt+SEP; greedy first output/EOS or4096; batch1 both arms; no repair/retry/scaffold.',
                selection='20common/20pi functions,2numericforms,2placements=160; selected by fixed hash and quotas before outputs. No comparison/ranking against earlier batch8 answers.',
                preflight=dict(reference_ceiling=160, same_native_token_multiset_and_length=True, max_prefix=max(len(codec.encode_prompt(r['prompt'])) for r in tasks)),
                decision='Placement sensitivity if net losses>=8/80 OR discordances>=16/80 after moving sentence. If positive consider counterbalanced scope placement with old-skill retention; if negative deprioritize placement. No training or checkpoint selected by this diagnostic; broad/private goal unchanged.')
    write(RUN / 'plan.json', plan, new=True); append(dict(event='planned', **plan))
    root = read(ROOT / 'STATUS.json'); root['research'].update(active_iteration=RUN.name, phase='scope-placement23-prepared'); write(ROOT / 'STATUS.json', root)
    print(json.dumps(dict(status='prepared', plan_sha256=sha(RUN / 'plan.json'), preflight=plan['preflight'])), flush=True)


def execute():
    plan = read(RUN / 'plan.json')
    if (RUN / 'run.json').exists() or read(ROOT / 'STATUS.json')['research']['active_iteration'] != RUN.name:
        raise FileExistsError('No retry or competing experiment')
    validate(plan)
    if os.environ.get('PYTORCH_CUDA_ALLOC_CONF') != 'roundup_power2_divisions:2': raise ValueError('Pinned allocator required')
    for name, version in plan['packages'].items():
        if importlib.metadata.version(name) != version: raise ValueError('Pinned runtime changed')
    from model.scratch_text_loader_qual import self_identity
    write(RUN / 'worker-identity.json', self_identity(), new=True)
    import torch
    from transformers import GPT2LMHeadModel
    from model.scratch_semantic_inference import predict
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    began = time.time(); inference_start = None
    state = dict(status='running', started=began, pid=os.getpid(), model_calls=0, optimizer_updates=0, private_model_calls=0)
    write(RUN / 'run.json', state, new=True); append(dict(event='running', id=RUN.name, kind=plan['kind'], **state))
    def check():
        now = time.time()
        if now >= plan['absolute_deadline'] or now - began >= plan['wall_seconds']: raise TimeoutError('Original wall/calendar bound')
        if inference_start is not None and now - inference_start >= plan['inference_seconds']: raise TimeoutError('Inference bound')
        if (ROOT / 'STOP').exists() or (RUN / 'STOP').exists(): raise InterruptedError('STOP')
        if shutil.disk_usage(RUN).free < 21 << 30: raise OSError('20GiBfloor/headroom')
        if torch.cuda.is_initialized() and torch.cuda.memory_reserved() > plan['reserved_bytes']: raise MemoryError('8GiBown reservation')
        if sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file()) > plan['artifact_bytes']: raise OSError('64MiBartifact bound')
    try:
        check()
        if not torch.cuda.is_bf16_supported() or torch.cuda.mem_get_info()[0] < 8 << 30: raise RuntimeError('GPU unavailable')
        model, info = GPT2LMHeadModel.from_pretrained(plan['checkpoint'], local_files_only=True, use_safetensors=True, attn_implementation='sdpa', output_loading_info=True)
        if any(info.values()) or sum(p.numel() for p in model.parameters()) != 124428416: raise ValueError('Exact124Mload required')
        model = model.to('cuda').eval(); codec = Codec(plan['tokenizer'], plan['tokenizer_sha256'])
        prompts = rows(RUN / 'prompts.jsonl')
        if len(prompts) != 160 or any(set(r) != {'id', 'prompt'} for r in prompts): raise ValueError('Prompt-only160 required')
        inference_start = time.time()
        generated = predict(model, codec, prompts, RUN / 'predictions.jsonl', check=check, batch_size=1, status_path=RUN / 'generation.json')
        state.update(model_calls=generated['model_calls'], inference_seconds=time.time() - inference_start); inference_start = None
        del model; gc.collect(); torch.cuda.empty_cache()
        with np.load(RUN / 'targets.npz', allow_pickle=False) as bank: result = score(rows(RUN / 'tasks.jsonl'), bank, rows(RUN / 'predictions.jsonl'))
        if result['missing'] or result['operational_errors'] or state['model_calls'] != 160: raise ValueError('Incomplete diagnostic')
        write(RUN / 'score.json', result, new=True); validate(plan); check()
        state.update(status='completed', seconds=time.time() - began, peak_reserved_bytes=torch.cuda.max_memory_reserved(), matched=result['matched'], score_sha256=sha(RUN / 'score.json'))
        write(RUN / 'benchmark-run.json', dict(condition=plan['inference'], checkpoint_sha256=WEIGHTS, model_calls=160, private_model_calls=0, qualification='Existing batch8 shape781/4096 exceeds batch1 max'+str(plan['preflight']['max_prefix'])+'; same decoder/context/precision.'), new=True)
    except BaseException as error:
        state.update(status='failed', seconds=time.time() - began, error=repr(error), model_calls=read(RUN / 'generation.json')['model_calls'] if (RUN / 'generation.json').exists() else 0)
        (RUN / 'failure.txt').write_text(traceback.format_exc(), encoding='utf8'); raise
    finally:
        write(RUN / 'run.json', state); write(RUN / 'closeout.json', state, new=True)
        append(dict(event='closed', id=RUN.name, kind=plan['kind'], recorded_at=time.time(), **state))
        root = read(ROOT / 'STATUS.json'); root['research'].update(active_iteration=None, phase='scope-placement23-' + state['status']); write(ROOT / 'STATUS.json', root)
    print(json.dumps(state), flush=True)


def verify():
    from model.scratch_semantic_fit_audit_v2 import packets, compare_score
    plan = read(RUN / 'plan.json'); state = read(RUN / 'run.json'); exit_proof = read(RUN / 'process-exit.json')
    if state['status'] != 'completed' or not exit_proof['worker_exit_verified'] or not exit_proof['launcher_exit_verified']: raise ValueError('Completed source exit required')
    if (RUN / 'verified-evidence.json').exists(): raise FileExistsError('No repeat verification')
    began = time.time()
    verification_plan = dict(id=RUN.name + '-verification', kind='scope-placement-verification', created=began,
                             deadline=began + 300, model_calls=0, optimizer_updates=0, private_model_calls=0)
    write(RUN / 'verification-plan.json', verification_plan, new=True)
    append(dict(event='planned', **verification_plan))
    append(dict(event='running', id=verification_plan['id'], kind=verification_plan['kind'], recorded_at=began))
    from model.scratch_text_loader_qual import self_identity
    write(RUN / 'audit-worker-identity.json', self_identity(), new=True)
    validate(plan); codec = Codec(plan['tokenizer'], plan['tokenizer_sha256'])
    rebuilt, references, targets = build(codec)
    if rebuilt != rows(RUN / 'tasks.jsonl') or references != read(RUN / 'references.json'): raise ValueError('Frozen selection/manipulation differs')
    predictions = rows(RUN / 'predictions.jsonl'); native = packets(rows(RUN / 'prompts.jsonl'), predictions, codec, batch_size=1)
    with np.load(RUN / 'targets.npz', allow_pickle=False) as bank:
        if set(bank.files) != set(targets) or any(not np.array_equal(bank[k], v) for k, v in targets.items()): raise ValueError('Targets differ')
        result = score(rebuilt, bank, predictions)
    stored = read(RUN / 'score.json'); delta = compare_score(stored, result)
    if stored != result: raise ValueError('All matched verdicts/categories must rescore identically')
    if state['matched'] != result['matched'] or state['model_calls'] != 160 or state['seconds'] >= 1200 or state['inference_seconds'] >= 900 or state['started'] + state['seconds'] >= plan['absolute_deadline'] or state['peak_reserved_bytes'] > 8 << 30: raise ValueError('Original bounds/result mismatch')
    validate(plan)
    if time.time() - began > 300: raise TimeoutError('300second CPU audit')
    proof = dict(status='completed', seconds=time.time() - began, native=native, maximum_rescore_distance_difference=delta,
                 all160reconstructed_and_rescored=True, matched=result['matched'], model_calls=0, optimizer_updates=0, private_model_calls=0,
                 plan_sha256=sha(RUN / 'plan.json'), predictions_sha256=sha(RUN / 'predictions.jsonl'), score_sha256=sha(RUN / 'score.json'))
    write(RUN / 'verified-evidence.json', proof, new=True)
    append(dict(event='closed', id=verification_plan['id'], kind=verification_plan['kind'], recorded_at=time.time(), verification_sha256=sha(RUN / 'verified-evidence.json'), **proof))
    print(json.dumps(proof), flush=True)


if __name__ == '__main__':
    {'prepare': prepare, 'execute': execute, 'verify': verify}[sys.argv[1]]()
