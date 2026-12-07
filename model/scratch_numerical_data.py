"""One bounded numerical21 data admission and independent post-exit check."""
from collections import Counter, defaultdict
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import numpy as np
from benchmark import confirmation_overlap as overlap_module
from benchmark.confirmation_overlap import BehaviorIndex, first
from model.numerical_data21 import digest, qualified_target, angle_value, PLACES
from model.numerical_materialize21 import (
    candidate_bank, choose_groups, select_replay, render, mix_order, retained,
)
from model.scratch_goal_data import PUBLIC, HOLD, PRIOR
from model.scratch_prefix_data import SHORT, literal_check
from model.scratch_broader_data import checked_receipt
from model.scratch_semantic_source import BASE, ROOT, sha, records, append
from model.scratch_bpe import Codec
from model.run_io import save

RUN = BASE / 'runs/qc-20261116-numerical-data-001'
OUT = BASE / 'datasets/scratch-numerical-20261116-v1'
SOURCE = BASE / 'runs/qc-20261116-scratch-iteration-020'
GOAL = BASE / 'datasets/scratch-goal-20261116-v1/development'
PRODUCT = BASE / 'runs/qc-20261116-semantic-parent-baseline-001'
ROLE = BASE / 'runs/qc-20261116-scratch19-instruction-role-probe-001'
ANCESTRY = ROOT / 'data/numerical21-ancestry.json'
read = lambda p: json.loads(Path(p).read_text(encoding='utf-8-sig'))
rows = lambda p: list(records(p))


def write(path, value, *, new=False):
    if not save(path, value, new=new):
        raise OSError('Bounded metadata publication failed: ' + str(path))


def jsonl(path, values):
    with Path(path).open('x', encoding='utf8', newline='\n') as stream:
        for value in values:
            stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def releases():
    return [('public', PUBLIC), ('private', HOLD), ('prior-validation', PRIOR),
            ('goal-development', GOAL), ('product-development', PRODUCT)]


def protected():
    value = read(BASE / 'runs/qc-20261116-goal-data-001/plan.json')['protected_validation']
    source = read(SOURCE / 'plan.json')
    return value + [dict(name=c['name'], path=c['validation']) for c in source['conditions'] if c['name'] in ('goal', 'procedural')]


def validate(p):
    for path, wanted in p['files'].items():
        if sha(path) != wanted:
            raise ValueError('Frozen preparation input changed: ' + path)


def prepare():
    if RUN.exists() or OUT.exists() or read(ROOT / 'STATUS.json')['research']['active_iteration'] is not None:
        raise FileExistsError('Reconcile existing work; no overwrite or duplicate')
    close = read(SOURCE / 'research-closeout.json')
    if close['status'] != 'completed-and-verified' or sha(close['verification']) != close['verification_sha256']:
        raise ValueError('Closed audited parent20 required')
    ancestry = read(ANCESTRY)
    for item in ancestry['chain']:
        if (sha(item['train']) != item['train_sha256'] or sha(item['plan']) != item['plan_sha256']
                or sha(item['run']) != item['run_sha256']):
            raise ValueError('Verified actual ancestry source changed')
    sealed = {HOLD / 'manifest.json': '12e0947c160ef24ce3f89df97cebad441726a4b5383543907609125d23a244d8',
              HOLD / 'review.json': '175864936e1796053e775272330e0d6a580104d8ed7406865e2213d72e0ba6ff'}
    if any(sha(path) != value for path, value in sealed.items()):
        raise ValueError('Frozen reviewed private revision2 changed')
    source = read(SOURCE / 'plan.json')
    from benchmark.capability import load_release
    _, _, identity = load_release()
    if identity != source['development_manifest_sha256']:
        raise ValueError('Original public development identity changed')
    for receipt in ('numerical21-data-tests.json', 'numerical21-materialization-tests.json'):
        tests = read(ROOT / receipt)
        if tests['status'] != 'passed' or any(sha(path) != value for path, value in tests['files'].items()):
            raise ValueError('Actual data-control source binding differs')
    paths = [Path(__file__), ANCESTRY, Path(source['train']), SOURCE / 'plan.json', SOURCE / 'run.json',
             SOURCE / 'research-closeout.json', SOURCE / 'verified-evidence.json', ROLE / 'policy.txt', Path(source['tokenizer'])]
    paths += [Path(item[name]) for item in ancestry['chain'] for name in ('plan', 'run', 'train')]
    paths += [directory / name for _, directory in releases() for name in ('tasks.jsonl', 'targets.npz')]
    paths += list(sealed)
    paths += [HOLD / name for name in read(HOLD / 'manifest.json')['files']]
    paths += [Path(item['path']) for item in protected()]
    paths += [ROOT / name for name in ('docs/SCRATCH-ITERATION-021-PROPOSAL.md',
        'model/numerical_data21.py', 'model/numerical_materialize21.py', 'tests/test_numerical_data21.py',
        'tests/test_numerical_views21.py', 'numerical21-data-tests.json', 'numerical21-materialization-tests.json',
        'model/scratch_practical_data_v2.py', 'model/scratch_short_data.py', 'model/scratch_wording_data.py',
        'model/scratch_prefix_data.py', 'model/scratch_broader_data.py', 'model/scratch_goal_data.py',
        'model/scratch_bpe.py', 'model/scratch_semantic_source.py', 'model/run_io.py',
        'benchmark/confirmation_overlap.py', 'benchmark/confirmation.py', 'benchmark/semantics.py',
        'benchmark/capability.py', 'benchmark/capability_math.py')]
    paths += [PUBLIC / 'manifest.json']
    if shutil.disk_usage(BASE).free < 21 << 30:
        raise OSError('20GiBfloor plus headroom')
    now = time.time()
    p = dict(id=RUN.name, kind='numerical-data-admission', created=now, deadline=now + 3600,
             artifact_bytes=1 << 30, verification_seconds=1200, seed=2121,
             source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
             runtime=sys.executable, packages={n: importlib.metadata.version(n) for n in ('numpy', 'qiskit', 'tokenizers', 'transformers')},
             files={str(path): sha(path) for path in dict.fromkeys(paths)}, ancestry=ancestry['chain'],
             replay_source=source['train'], tokenizer=source['tokenizer'], tokenizer_sha256=source['tokenizer_sha256'],
             protected_validation=protected(), output=str(OUT), raw_candidate_limit=40000, qualified_candidate_limit=6000,
             train_groups=4000, development_groups=200, new_rows=8000, replay_rows=8000, train_rows=16000,
             updates=1000, batch=16, pad=1152, model_calls=0, optimizer_updates=0, private_model_calls=0,
             decision='Protected-screen raw candidates before the single6000qualified bank;fullfunction group split beforealiases;allancestor sources guarded;no quota extension,drop/truncation or neural execution. Newparent200baseline onlyafter complete admission/verification.')
    RUN.mkdir()
    write(RUN / 'plan.json', p, new=True)
    append(dict(event='planned', status='prepared', **p))
    print(json.dumps(dict(status='prepared', plan=str(RUN / 'plan.json'), deadline=p['deadline'], plan_sha256=sha(RUN / 'plan.json'))), flush=True)


def task(row):
    return dict(id=row['id'], group=row['group'], family=row['family'], prompt=row.get('prompt', ''),
                contract='unitary', spec=dict(n=row['spec']['n'], classical=0, mapping=[]),
                numerical_form=row['numerical_form'], gate_count=row['gate_count'],
                numerical_cell=[row['numerical_form'], row['spec']['n'], row['gate_count']])


def index_for(candidates, bank):
    return BehaviorIndex([task(row) for row in candidates], bank)


def load_indexes():
    from benchmark.confirmation import load
    load(HOLD, reviewed=True)  # Zero-neural-call admission only; no private inference.
    indexes = {}
    for name, directory in releases():
        with np.load(directory / 'targets.npz', allow_pickle=False) as bank:
            indexes[name] = BehaviorIndex(rows(directory / 'tasks.jsonl'), {k: bank[k] for k in bank.files})
    return indexes


def checked_match(index, raw):
    reason, hits = index.matches(raw)
    if reason not in ('checked_static_reference', 'width_outside_holdout'):
        raise ValueError('Unqualified reference; preserve and fail: ' + reason)
    return reason, hits


def components(candidates, index, check):
    parent = {r['id']: r['id'] for r in candidates}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i, row in enumerate(candidates):
        if i % 25 == 0: check()
        _, hits = checked_match(index, row['reference'])
        if row['id'] not in hits:
            raise ValueError('Candidate self-ceiling fails')
        for other in hits:
            a, b = find(row['id']), find(other)
            if a != b: parent[max(a, b)] = min(a, b)
    groups = defaultdict(list)
    for ident in parent: groups[find(ident)].append(ident)
    labels = {key: 'num21-function-' + digest(sorted(value)) for key, value in groups.items()}
    return {ident: labels[find(ident)] for ident in parent}


def ancestor_matches(p, index, check, record=lambda **values: None):
    seen, known, counts, summaries = set(), set(), Counter(), []
    sources = [dict(name=item['iteration'], path=item['train']) for item in p['ancestry']] + p['protected_validation']
    for source in sources:
        total, fresh, hits_here = 0, 0, set()
        for row in records(Path(source['path'])):
            total += 1
            if total % 100 == 0: check()
            if source.get('cohort') and row.get('cohort') != source['cohort']:
                continue
            raw = first(row, ('reference', 'circuit', 'circuit_qasm', 'qasm'))
            if raw is None: raise ValueError('Missing ancestor/protected reference')
            fingerprint = sha_text(raw)
            if fingerprint in seen: continue
            seen.add(fingerprint)
            reason, found = checked_match(index, raw)
            known.update(found); hits_here.update(found); fresh += 1; counts[reason] += 1
            if fresh % 100 == 0: record(ancestor_source=source['name'], unique_ancestor_programs=len(seen), known_candidate_functions=len(known))
        summaries.append(dict(name=source['name'], source_rows=total, newly_checked_programs=fresh, matched_candidate_functions=len(hits_here)))
    return known, dict(unique_reference_programs=len(seen), rows_by_check=dict(counts), sources=summaries)


def sha_text(text):
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()


def policies():
    return dict(full=(ROLE / 'policy.txt').read_text(encoding='utf8') + '\n', short=SHORT + '\n')


def layout(training, development, order, codec, *, check=lambda: None):
    lengths, maxima = {}, Counter()
    for i, row in enumerate(training + development):
        if i % 100 == 0: check()
        prefix, target = codec.encode_example(row['prompt'], row['reference'])
        lengths[row['id']] = dict(prefix=len(prefix), target=len(target), complete=len(prefix) + len(target))
        scope = 'train' if i < len(training) else 'development'
        for key, value in lengths[row['id']].items(): maxima[scope + '_' + key] = max(maxima[scope + '_' + key], value)
    if maxima['train_complete'] > 1152:
        raise ValueError('Full training example exceeds1152;no truncation/drop')
    byid = {r['id']: r for r in training}
    if len(byid) != 16000 or len(order) != 16000 or set(order) != set(byid) or len(set(order)) != 16000:
        raise ValueError('Every admitted training row exactly once required')
    updates = []
    for step in range(1000):
        ids = order[step * 16:(step + 1) * 16]
        if any(byid[rid]['joint_pool'] != 'numerical_new' for rid in ids[::2]) or any(byid[rid]['joint_pool'] == 'numerical_new' for rid in ids[1::2]):
            raise ValueError('8new/8old interleaving differs')
        kept = [rid for rid in ids if retained(byid[rid])]
        updates.append(dict(step=step + 1, ids=ids, supervised_tokens=sum(lengths[rid]['target'] for rid in ids),
            retention_examples=len(kept), retention_supervised_tokens=sum(lengths[rid]['target'] for rid in kept),
            reference_forward_examples=16, reference_forward_tokens=sum(lengths[rid]['complete'] for rid in ids), reference_padded_tokens=18432))
    totals = {key: sum(r[key] for r in updates) for key in ('supervised_tokens', 'retention_examples', 'retention_supervised_tokens', 'reference_forward_examples', 'reference_forward_tokens', 'reference_padded_tokens')}
    if totals['retention_examples'] != 1200 or totals['reference_forward_examples'] != 16000:
        raise ValueError('Declared retention/reference exposure differs')
    return lengths, dict(maxima), updates, totals


def overlap_receipts(p, sources, directories, check):
    previous = overlap_module.records
    def bounded(path):
        for i, row in enumerate(previous(path)):
            if i % 100 == 0: check()
            yield row
    overlap_module.records = bounded
    result = {}
    try:
        for name, directory in directories:
            check()
            receipt = overlap_module.audit(directory, sources)
            if not checked_receipt(receipt): raise ValueError('Materialized protected behavior/source collision: ' + name)
            write(OUT / (name + '-overlap.json'), receipt, new=True)
            result[name] = dict(path=str(OUT / (name + '-overlap.json')), sha256=sha(OUT / (name + '-overlap.json')))
    finally:
        overlap_module.records = previous
    return result


def execute():
    p = read(RUN / 'plan.json')
    if (RUN / 'status.json').exists() or OUT.exists(): raise FileExistsError('No retry or overwrite')
    if read(ROOT / 'STATUS.json')['research']['active_iteration'] is not None: raise ValueError('Another experiment active; reconcile before execution')
    validate(p)
    for name, version in p['packages'].items():
        if importlib.metadata.version(name) != version: raise ValueError('Pinned numerical runtime changed')
    state = dict(status='running', phase='candidate-generation', started=time.time(), pid=os.getpid(), model_calls=0, optimizer_updates=0, private_model_calls=0)
    write(RUN / 'status.json', state, new=True)
    append(dict(event='running', id=RUN.name, kind=p['kind'], recorded_at=time.time(), **state))
    root = read(ROOT / 'STATUS.json'); root['research'].update(active_iteration=RUN.name, phase='numerical21-data-running'); write(ROOT / 'STATUS.json', root)
    def check():
        if time.time() >= p['deadline']: raise TimeoutError('Original3600second preparation deadline')
        if (ROOT / 'STOP').exists() or (RUN / 'STOP').exists(): raise InterruptedError('STOP')
        if shutil.disk_usage(BASE).free < 21 << 30: raise OSError('20GiBfloor plus headroom')
        if sum(f.stat().st_size for d in (RUN, OUT) if d.exists() for f in d.rglob('*') if f.is_file()) > p['artifact_bytes']: raise OSError('Original1GiB artifact ceiling')
    def record(**values):
        state.update(**values); write(RUN / 'status.json', state)
    try:
        check(); OUT.mkdir()
        indexes, screening = load_indexes(), Counter()
        def allowed(row):
            screening['checked'] += 1
            blocked = False
            for name, index in indexes.items():
                _, hits = checked_match(index, row['reference'])
                if hits: screening[name + '_excluded'] += 1; blocked = True
            if screening['checked'] % 100 == 0: record(protected_candidate_checks=screening['checked'])
            return not blocked
        candidates, bank, generated, maximum_error = candidate_bank(allowed, check)
        jsonl(RUN / 'candidate-bank.jsonl', candidates)
        np.savez_compressed(RUN / 'candidate-targets.npz', **bank)
        candidate_index = index_for(candidates, bank)
        record(phase='candidate-behavior-grouping', candidate_rows=len(candidates), raw_candidates=generated['raw_candidates'])
        groups = components(candidates, candidate_index, check)
        record(phase='ancestor-and-prior-scan')
        known, ancestry = ancestor_matches(p, candidate_index, check, record)
        train, development, dispositions = choose_groups(candidates, groups, known)
        jsonl(RUN / 'candidate-dispositions.jsonl', dispositions)
        jsonl(OUT / 'canonical.jsonl', train + development)
        record(phase='views-order-and-lengths', selected_train_groups=4000, selected_development_groups=200)
        codec = Codec(p['tokenizer'], p['tokenizer_sha256'])
        new, dev, new_order = render(train, development, codec, policies(), check)
        def view_counts(values):
            return dict(Counter('policy' if r['prefix21_view'].startswith('policy_') else r['prefix21_view'] for r in values))
        if view_counts(new) != dict(exact=4000, policy=2000, whitespace=2000) or view_counts(dev) != dict(exact=100, policy=50, whitespace=50):
            raise ValueError('Actual numerical input-view quotas differ')
        replay, available = select_replay(rows(p['replay_source']))
        training = replay + new
        order = mix_order(replay, new_order)
        lengths, maxima, updates, totals = layout(training, dev, order, codec, check=check)
        jsonl(OUT / 'train.jsonl', training); jsonl(OUT / 'schedule.jsonl', order); jsonl(OUT / 'updates.jsonl', updates)
        write(OUT / 'lengths.json', lengths, new=True)
        directory = OUT / 'development'; directory.mkdir()
        jsonl(directory / 'validation.jsonl', dev); jsonl(directory / 'tasks.jsonl', [task(row) for row in dev])
        jsonl(directory / 'prompts.jsonl', [dict(id=row['id'], prompt=row['prompt']) for row in dev])
        np.savez_compressed(directory / 'targets.npz', **{row['id']: bank[row['source_candidate_id']] for row in dev})
        literal_check(training, p['protected_validation'], [d for _, d in releases()] + [directory], check)
        literal_check(dev, p['protected_validation'], [d for _, d in releases()], check)
        record(phase='materialized-overlap-audits')
        sources = [dict(name='training', path=str(OUT / 'train.jsonl'), sha256=sha(OUT / 'train.jsonl')),
                   dict(name='new-development', path=str(directory / 'validation.jsonl'), sha256=sha(directory / 'validation.jsonl'))]
        receipts = overlap_receipts(p, sources, releases(), check)
        receipts.update(overlap_receipts(p, sources[:1], [('new-numerical-development', directory)], check))
        validate(p); check()
        report = dict(status='verified-materialization', seconds=time.time() - state['started'], rows=16000, new_rows=8000, replay_rows=8000,
            train_groups=4000, development_groups=200, generated=generated, protected_screening=dict(screening), ancestry=ancestry,
            replay_availability=available, maximum_independent_matrix_error=maximum_error, native_maxima=maxima,
            inference_qualification_required=maxima['development_prefix'] > 781, exposure=totals,
            training_views=dict(Counter(r.get('prefix21_view', 'exact') for r in new)),
            development_views=dict(Counter(r.get('prefix21_view', 'exact') for r in dev)),
            overlap_receipts=receipts, files={str(f.relative_to(OUT)): sha(f) for f in OUT.rglob('*') if f.is_file()},
            candidate_evidence={name: sha(RUN / name) for name in ('candidate-bank.jsonl', 'candidate-targets.npz', 'candidate-dispositions.jsonl')},
            model_calls=0, optimizer_updates=0, private_model_calls=0,
            limitation='Own generated full functions;grouped before wording;ancestors conservatively include every admitted row. Exact checked behavior guards do not prove all approximate/differently embedded equivalences. New development is not final/private evidence.')
        write(OUT / 'admission.json', report, new=True); write(RUN / 'report.json', report, new=True)
        state.update(status='completed', phase='closed', seconds=report['seconds'], admission_sha256=sha(OUT / 'admission.json'))
    except BaseException as error:
        state.update(status='failed', seconds=time.time() - state['started'], error=repr(error))
        raise
    finally:
        write(RUN / 'status.json', state); append(dict(event='closed', id=RUN.name, kind=p['kind'], recorded_at=time.time(), **state))
        root = read(ROOT / 'STATUS.json'); root['research'].update(active_iteration=None, phase='numerical21-data-' + state['status']); write(ROOT / 'STATUS.json', root)
    print(json.dumps({key: report[key] for key in ('status', 'seconds', 'rows', 'train_groups', 'development_groups', 'native_maxima', 'exposure')}), flush=True)


def verify():
    p, state, proof = read(RUN / 'plan.json'), read(RUN / 'status.json'), read(RUN / 'process-exit.json')
    if state['status'] != 'completed' or not proof['worker_exit_verified'] or not proof['launcher_exit_verified']:
        raise ValueError('Actual complete materialization exit required')
    if (RUN / 'verified-evidence.json').exists(): raise FileExistsError('Do not repeat closed verification')
    began = time.time()
    v = dict(id=RUN.name + '-verification', kind='numerical-data-verification', created=began,
             deadline=min(p['deadline'], began + p['verification_seconds']), model_calls=0, optimizer_updates=0, private_model_calls=0)
    write(RUN / 'verification-plan.json', v, new=True); append(dict(event='planned', **v))
    append(dict(event='running', id=v['id'], kind=v['kind'], recorded_at=time.time()))
    def check():
        if time.time() >= v['deadline']: raise TimeoutError('Original preparation/verification deadline')
        if (ROOT / 'STOP').exists() or (RUN / 'STOP').exists(): raise InterruptedError('STOP')
    try:
        validate(p); report = read(OUT / 'admission.json')
        for name, value in report['candidate_evidence'].items():
            check()
            if sha(RUN / name) != value: raise ValueError('Candidate/group evidence changed')
        for name, value in report['files'].items():
            check()
            if sha(OUT / name) != value: raise ValueError('Materialized file changed')
        canonical = rows(OUT / 'canonical.jsonl')
        if len(canonical) != 4200 or len({r['group'] for r in canonical}) != 4200: raise ValueError('4200distinct persisted function groups required')
        candidates = {r['id']: r for r in rows(RUN / 'candidate-bank.jsonl')}
        dispositions = {r['id']: r for r in rows(RUN / 'candidate-dispositions.jsonl')}
        if len(candidates) != 6000 or set(candidates) != set(dispositions): raise ValueError('Complete candidate bank/dispositions required')
        values, maximum_error = {}, 0.0
        for i, row in enumerate(canonical):
            if i % 25 == 0: check()
            original = candidates[row['id']]
            if any(row[key] != original[key] for key in ('spec', 'reference', 'numerical_form', 'decimal_places', 'gate_count')) or dispositions[row['id']]['disposition'] != row['split'] or dispositions[row['id']]['component'] != row['group']:
                raise ValueError('Persisted candidate/spec/split provenance differs')
            if row['spec']['n'] not in range(1, 6) or len(row['spec']['ops']) != row['gate_count'] or row['gate_count'] not in (1, 3):
                raise ValueError('Actual numerical scope/cell differs')
            for gate, wires, theta in row['spec']['ops']:
                if gate not in ('x', 'h', 'rx', 'ry', 'rz', 'cx'): raise ValueError('Unexpected numerical21 operation')
                if theta is None: continue
                if not .11 <= abs(angle_value(theta)) <= 2.9: raise ValueError('Actual angle range differs')
                if row['numerical_form'] == 'decimal':
                    places = row['decimal_places']
                    if places not in PLACES or not re.fullmatch(r'-?\d+\.\d{' + str(places) + '}', theta) or theta[-1] == '0':
                        raise ValueError('Actual decimal precision differs')
                elif row['numerical_form'] != 'pi' or row['decimal_places'] is not None or not re.fullmatch(r'-?(?:[1-9]\d*\*)?pi/[1-9]\d*', theta) or int(theta.rsplit('/', 1)[1]) > 127:
                    raise ValueError('Actual pi-expression form differs')
            raw, value, error = qualified_target(row['spec'])
            if raw != row['reference']: raise ValueError('Complete target bytes differ from independent spec')
            values[row['id']] = value; maximum_error = max(maximum_error, error)
        train = [r for r in canonical if r['split'] == 'train']; development = [r for r in canonical if r['split'] == 'development']
        full_index = index_for(canonical, values)
        for i, row in enumerate(canonical):
            if i % 25 == 0: check()
            if set(checked_match(full_index, row['reference'])[1]) != {row['id']}:
                raise ValueError('Persisted groups contain equivalent whole operations')
        del full_index
        codec = Codec(p['tokenizer'], p['tokenizer_sha256'])
        new, dev, new_order = render(train, development, codec, policies(), check)
        replay, availability = select_replay(rows(p['replay_source']))
        training = rows(OUT / 'train.jsonl')
        if training != replay + new or rows(OUT / 'development/validation.jsonl') != dev: raise ValueError('Actual source rows or exact input views differ')
        order = mix_order(replay, new_order)
        if rows(OUT / 'schedule.jsonl') != order: raise ValueError('Actual interleaved source order differs')
        lengths, maxima, updates, totals = layout(training, dev, order, codec, check=check)
        if (lengths != read(OUT / 'lengths.json') or updates != rows(OUT / 'updates.jsonl') or maxima != report['native_maxima']
                or totals != report['exposure'] or availability != report['replay_availability']): raise ValueError('Actual length/exposure disclosure differs')
        val_bank = {r['id']: values[r['source_candidate_id']] for r in dev}
        with np.load(OUT / 'development/targets.npz', allow_pickle=False) as bank:
            if set(bank.files) != set(val_bank) or any(not np.array_equal(bank[k], value) for k, value in val_bank.items()): raise ValueError('Persisted new target bank differs')
        if rows(OUT / 'development/tasks.jsonl') != [task(r) for r in dev] or rows(OUT / 'development/prompts.jsonl') != [dict(id=r['id'], prompt=r['prompt']) for r in dev]: raise ValueError('Prompt-only export or task metadata differs')
        val_index = index_for(dev, val_bank)
        known, ancestry = ancestor_matches(p, val_index, check)
        if known: raise ValueError('New validation full operation was in prior exposure')
        seen = set()
        for row in training:
            check(); key = sha_text(row['reference'])
            if key in seen: continue
            seen.add(key)
            if checked_match(val_index, row['reference'])[1]: raise ValueError('New validation behavior entered training')
        literal_check(training, p['protected_validation'], [d for _, d in releases()] + [OUT / 'development'], check)
        for name, binding in report['overlap_receipts'].items():
            receipt = read(binding['path'])
            if sha(binding['path']) != binding['sha256'] or not checked_receipt(receipt): raise ValueError('Fresh admission receipt differs')
            directory = dict(releases() + [('new-numerical-development', OUT / 'development')])[name]
            if receipt['tasks_sha256'] != sha(directory / 'tasks.jsonl') or receipt['targets_sha256'] != sha(directory / 'targets.npz'): raise ValueError('Protected bank binding differs')
            for source in receipt['sources']:
                if source['sha256'] != sha(source['path']) or source['rows'] != (16000 if source['name'] == 'training' else 200): raise ValueError('Materialized source receipt differs')
        validate(p); check()
        result = dict(status='completed', seconds=time.time() - began, canonical_targets_checked=4200,
            maximum_independent_matrix_error=maximum_error, replay_rows_exact=8000, all_new_views_rebuilt=True,
            actual_order_and_exposure_verified=True, new_validation_unseen_in_ancestry=True, ancestry=ancestry,
            all_training_disjoint_new_validation=True, overlap_receipts_verified=len(report['overlap_receipts']),
            model_calls=0, optimizer_updates=0, private_model_calls=0)
        write(RUN / 'verified-evidence.json', result, new=True)
        append(dict(event='closed', id=v['id'], kind=v['kind'], status='completed', recorded_at=time.time(), verification_sha256=sha(RUN / 'verified-evidence.json'), model_calls=0, optimizer_updates=0, private_model_calls=0))
        print(json.dumps(result), flush=True)
    except BaseException as error:
        append(dict(event='closed', id=v['id'], kind=v['kind'], status='failed', recorded_at=time.time(), error=repr(error), model_calls=0, optimizer_updates=0, private_model_calls=0))
        raise


if __name__ == '__main__':
    if sys.argv[1:] == ['prepare']: prepare()
    elif sys.argv[1:] == ['execute']: execute()
    elif sys.argv[1:] == ['verify']: verify()
    else: raise SystemExit('prepare | execute | verify;no neural execution or scheduler')
