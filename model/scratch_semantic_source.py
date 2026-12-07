"""Bounded source compatibility audit for a matched product-state pilot; no NN."""
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np

from model.run_io import save
from model.scratch_bpe import Codec

ROOT = Path(__file__).resolve().parents[1]
BASE = Path('F:/quantum-circuit-model-artifacts')
RUN = BASE/'runs/qc-20261116-semantic-source-audit-001'
TRAIN = BASE/'datasets/scratch-broader-20261115-v2/train.jsonl'
VALIDATION = BASE/'datasets/scratch-20261108-v1/validation.jsonl'
MASTER = Path('F:/quantum-autoresearch-native/dataset-recovery-v1/records_v7_alpha.jsonl')
TOKENIZER = BASE/'datasets/scratch-tokenizer-20261112-v1/tokenizer.json'
TOKENIZER_SHA = '6b2628b4a574bb144dd7af6dc270cad9e9010d3ce8d611e1d0521a9673c7d82a'
STYLES = ('intent', 'intent_verbose', 'intent_constrained', 'spec_card', 'verification')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''): h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def records(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        for line in f: yield json.loads(line)


def append(event):
    with (ROOT/'ITERATIONS.jsonl').open('a', encoding='utf8', newline='\n') as f:
        f.write(json.dumps(event, separators=(',', ':'), allow_nan=False)+'\n')
        f.flush(); os.fsync(f.fileno())


def parameters(spec):
    if spec['family'] != 'product_state': raise ValueError('Product-state source specification required')
    n = spec['n_qubits']
    theta, phi = spec['ry_angles'], spec['rz_angles']
    if not isinstance(n, int) or not 2 <= n <= 5 or len(theta) != n or len(phi) != n:
        raise ValueError('Explicit 2-5 wire parameter arrays required')
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in theta+phi):
        raise ValueError('Finite numerical state parameters required')
    return n, theta, phi


def desired_state(spec):
    """Independent closed-form target; source specification, never a circuit parse."""
    n, theta, phi = parameters(spec)
    state = np.ones(1, dtype=complex)
    for wire in range(n-1, -1, -1):
        local = np.array([math.cos(theta[wire]/2),
                          np.exp(1j*phi[wire])*math.sin(theta[wire]/2)])
        state = np.kron(state, local)
    return state


def distance(left, right):
    if left.shape != right.shape or not np.isfinite(left).all() or not np.isfinite(right).all():
        return float('inf')
    pivot = int(np.argmax(np.abs(right)))
    ratio = left[pivot]/right[pivot]
    if abs(ratio) < 1e-15: return float('inf')
    return float(np.max(np.abs(left-right*ratio/abs(ratio))))


def goal_prompt(spec, style):
    """Fully specified state goal, with no gate choice, order or QASM answer hint."""
    n, theta, phi = parameters(spec)
    if style not in range(5): raise ValueError('Five fixed forms only')
    values = '; '.join(f'q[{w}]: theta={theta[w]}, phi={phi[w]}' for w in range(n))
    requests = (
        f'Prepare a product state on exactly {n} qubits. ',
        f'Use exactly {n} qubits to prepare the following separable quantum state. ',
        f'The required output is an unentangled pure state of exactly {n} qubits. ',
        f'Start from the all-zero state of exactly {n} qubits and prepare this tensor product. ',
        f'Return a circuit preparing the specified pure product state, using exactly {n} qubits. ',
    )
    formula = ('The desired factor on q[i] is cos(theta/2)|0> + exp(i*phi)*sin(theta/2)|1>, '
               'with theta and phi for that wire given in radians: ')
    return (requests[style]+formula+values+'. Qubit zero is the least significant bit. '
            'Match the product state up to one overall global phase. '
            'Use no extra qubits, classical registers, measurements, reset or conditions. '
            'Return complete OpenQASM 2.0 only.')


def prepare():
    if RUN.exists(): raise FileExistsError('Preserve every attempt; never overwrite')
    sources = [TRAIN, VALIDATION, MASTER, TOKENIZER,
               BASE/'datasets/scratch-broader-20261115-v2/admission.json',
               BASE/'runs/qc-20261115-broader-data-recovery-001/verified-evidence.json',
               BASE/'runs/qc-20261115-broader-corpus-audit-001/protected-validation/tasks.jsonl',
               BASE/'runs/qc-20261115-broader-corpus-audit-001/protected-validation/targets.npz']
    sources += [ROOT/p for p in ('model/scratch_semantic_source.py', 'tests/test_scratch_semantic_source.py',
                                'semantic-source-tests.txt', 'docs/SEMANTIC-PILOT-SOURCE-AUDIT.md',
                                'model/scratch_bpe.py', 'model/run_io.py')]
    files = {str(p): sha(p) for p in sources}
    if files[str(TRAIN)] != '35f38e4b3538a9281933ef141fc1a3463c0f42682baadfdf421226a03231128b':
        raise ValueError('Admitted parent corpus differs')
    if files[str(VALIDATION)] != '3ca590c05e7fa35c68909d5b5fd9ade58783cb4e3eba7250abaeb7aec0c58a6b':
        raise ValueError('Historical validation differs')
    admission = json.loads((BASE/'datasets/scratch-broader-20261115-v2/admission.json').read_text())
    provenance = admission['provenance']
    audit_path = Path('F:/quantum-autoresearch-native/large-corpus-v1/evidence/semantic-audit.json')
    if sha(audit_path) != provenance['independent_specification_audit_sha256']:
        raise ValueError('Historical independent specification audit changed')
    if files[str(MASTER)] != json.loads(audit_path.read_text())['source_sha256']:
        raise ValueError('Original source differs from historical independent audit')
    files[str(audit_path)] = sha(audit_path)
    RUN.mkdir()
    now = time.time()
    plan = dict(id=RUN.name, kind='source-compatibility-audit', created=now, deadline=now+900,
                max_seconds=900, max_scanned_rows=600000, artifact_bytes=128 << 20,
                model_calls=0, optimizer_updates=0, private_model_calls=0, files=files,
                inputs=dict(train=str(TRAIN), validation=str(VALIDATION), master=str(MASTER)),
                selection='All product_state/recovered_train rows in admitted14; all product_state/recovered_val rows in existing564 validation. Preserve/report other product cohorts as outside this first controlled source match.',
                expected=dict(train_rows=8705, train_groups=1741, validation_rows=48, validation_groups=24),
                contract='Goal prompts come from original numerical specifications, not reference parsing; reference circuits remain byte-identical. Candidate preparation only, NOT training admission.',
                decision='Require complete original-spec joins, independent target-state agreement <=1e-10, complete split/link disjointness and full token lengths. Fresh exact materialized overlap audits, replay mix, schedule, budgets, monitoring/resource qualification remain required before training.')
    save(RUN/'plan.json', plan, new=True)
    append(dict(event='planned', status='prepared', recorded_at=now, **plan))
    print(json.dumps(dict(plan=str(RUN/'plan.json'), deadline=plan['deadline'])), flush=True)


def execute():
    plan = json.loads((RUN/'plan.json').read_text())
    if (RUN/'status.json').exists(): raise FileExistsError('Never repeat an executed attempt')
    for path, expected in plan['files'].items():
        if sha(path) != expected: raise ValueError('Frozen source changed: '+path)
    state = dict(status='running', started=time.time(), pid=os.getpid(), scanned_rows=0,
                 model_calls=0, optimizer_updates=0, private_model_calls=0)
    save(RUN/'status.json', state, new=True)
    append(dict(event='running', id=RUN.name, kind=plan['kind'], recorded_at=time.time(), **state))
    status = json.loads((ROOT/'STATUS.json').read_text(encoding='utf-8-sig'))
    status['research'].update(active_iteration=RUN.name, phase='semantic-source-compatibility-audit-running')
    if not save(ROOT/'STATUS.json', status): raise OSError('Could not publish audit start')

    def check():
        if time.time() >= plan['deadline']: raise TimeoutError('Original 900-second source audit deadline')
        if (RUN/'STOP').exists() or (ROOT/'STOP').exists(): raise InterruptedError('STOP')
        if state['scanned_rows'] > plan['max_scanned_rows']: raise ValueError('600000-row source ceiling')
        if shutil.disk_usage(RUN).free < 21*(1 << 30): raise OSError('20GiB floor plus preparation headroom')
        if sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file()) > plan['artifact_bytes']:
            raise OSError('128MiB source audit artifact ceiling')

    try:
        check(); selected = {}; inventory = {}; train_links = defaultdict(set)
        for label, path, cohort in [('train', TRAIN, 'recovered_train'), ('validation', VALIDATION, 'recovered_val')]:
            keep = []; counts = Counter(); groups = set(); product_groups = set()
            for row in records(path):
                state['scanned_rows'] += 1
                if state['scanned_rows'] % 1000 == 1: check()
                if label == 'train':
                    for key in ('id', 'group', 'source_core'):
                        if row.get(key): train_links[key].add(row[key])
                    train_links['reference'].add(sha_text(row['reference']))
                    train_links['prompt'].add(' '.join(row['prompt'].casefold().split()))
                if row.get('family') != 'product_state': continue
                counts['all_product_rows'] += 1; product_groups.add(row['group'])
                counts['cohort:'+row['cohort']] += 1
                if row['cohort'] != cohort: continue
                if row['contract'] != 'state' or row.get('style') not in STYLES:
                    raise ValueError('Selected product row has unexpected contract/style')
                if row['split'] != ('train' if label == 'train' else 'dev'):
                    raise ValueError('Source split contract changed')
                keep.append(row); groups.add(row['group'])
            selected[label] = keep
            inventory[label] = dict(counts=counts, selected_rows=len(keep), selected_groups=len(groups),
                                    all_product_groups=len(product_groups))
        if any(inventory[label][key] != plan['expected'][label+'_'+key.removeprefix('selected_')]
               for label in selected for key in ('selected_rows', 'selected_groups')):
            raise ValueError('Exact declared cohort counts differ')
        for row in selected['validation']:
            links = {**{k: row.get(k) for k in ('id', 'group', 'source_core')},
                     'reference': sha_text(row['reference']), 'prompt': ' '.join(row['prompt'].casefold().split())}
            if any(v and v in train_links[k] for k, v in links.items()):
                raise ValueError('Validation source links into any admitted parent training row')
        wanted = {row['source_core'] for cohort in selected.values() for row in cohort}
        specs = {}; original_targets = {}; original_splits = {}; master_counts = Counter()
        for record in records(MASTER):
            state['scanned_rows'] += 1
            if state['scanned_rows'] % 1000 == 1: check()
            if record['core_id'] not in wanted: continue
            key = record['core_id']; spec = record['spec']; parameters(spec)
            binding = digest(spec); target = record['circuit_qasm'].strip()
            if key in specs and (digest(specs[key]) != binding or original_targets[key] != target or original_splits[key] != record['split']):
                raise ValueError('Conflicting original source core')
            specs[key] = spec; original_targets[key] = target; original_splits[key] = record['split']; master_counts[key] += 1
        if set(specs) != wanted: raise ValueError('Incomplete original specification joins')
        from qiskit.quantum_info import Statevector
        from benchmark.capability import parse_raw
        codec = Codec(TOKENIZER, TOKENIZER_SHA)
        checked = {}; maxima = Counter(); widths = defaultdict(Counter); degrees = defaultdict(Counter)
        for label, cohort in selected.items():
            seen_groups = {}; observed = defaultdict(set)
            with (RUN/(label+'-goal-candidates.jsonl')).open('x', encoding='utf8', newline='\n') as out:
                for row in cohort:
                    check(); key = row['source_core']; spec = specs[key]
                    if original_splits[key] != ('train' if label == 'train' else 'val'):
                        raise ValueError('Original semantic core split differs')
                    if original_targets[key] != row['reference'].strip():
                        raise ValueError('Admitted complete reference differs from original source')
                    if row['group'] in seen_groups and seen_groups[row['group']] != key:
                        raise ValueError('Multiple source specifications within one group')
                    seen_groups[row['group']] = key; observed[row['group']].add(row['style'])
                    if key not in checked:
                        circ, pure, mapping = parse_raw(row['reference'])
                        if circ.num_qubits != spec['n_qubits'] or circ.num_clbits or mapping:
                            raise ValueError('Coherent source resources changed')
                        wanted_state = desired_state(spec)
                        error = distance(Statevector.from_instruction(pure).data, wanted_state)
                        if error > 1e-10: raise ValueError('Independent mathematical state disagrees: '+str(error))
                        checked[key] = dict(group=row['group'], source_core=key, width=spec['n_qubits'],
                                            error=error, reference_sha256=sha_text(row['reference']),
                                            spec_sha256=digest(spec), source_split=original_splits[key])
                    style = STYLES.index(row['style']); prompt = goal_prompt(spec, style)
                    prefix, target_ids = codec.encode_example(prompt, row['reference'])
                    old_prefix, old_target = codec.encode_example(row['prompt'], row['reference'])
                    if target_ids != old_target: raise ValueError('Target circuit tokenization changed')
                    for name, length in [('prefix',len(prefix)), ('target',len(target_ids)), ('complete',len(prefix)+len(target_ids)), ('original_prefix',len(old_prefix))]:
                        maxima[label+':'+name] = max(maxima[label+':'+name], length)
                    n, theta, phi = parameters(spec); widths[label][n] += 1
                    for value in theta+phi: degrees[label][str(value)] += 1
                    new = dict(row, id='psgoal-'+digest(dict(source_id=row['id'], version=1)),
                               source_id=row['id'], prompt=prompt, prompt_representation='mathematical-product-state-v1',
                               original_prompt_sha256=sha_text(row['prompt']), original_spec=spec)
                    out.write(json.dumps(new, ensure_ascii=True, separators=(',', ':'), allow_nan=False)+'\n')
                out.flush(); os.fsync(out.fileno())
            if label == 'train' and any(v != set(STYLES) for v in observed.values()):
                raise ValueError('All five original aliases per selected training group required')
        with (RUN/'independent-state-checks.jsonl').open('x', encoding='utf8', newline='\n') as f:
            for key in sorted(checked): f.write(json.dumps(checked[key], sort_keys=True)+'\n')
            f.flush(); os.fsync(f.fileno())
        for path, expected in plan['files'].items():
            if sha(path) != expected: raise ValueError('Frozen input changed during audit')
        check()
        report = dict(status='completed', id=RUN.name, seconds=time.time()-state['started'],
                      model_calls=0, optimizer_updates=0, private_model_calls=0, training_admitted=False,
                      inventory=inventory, original_source_core_joins=len(specs), independent_state_checks=len(checked),
                      maximum_state_error=max(x['error'] for x in checked.values()),
                      widths={k:dict(v) for k,v in widths.items()}, maximum_tokens=dict(maxima),
                      numerical_parameter_ranges={k:dict(minimum=min(map(float,v)), maximum=max(map(float,v)), distinct_values=len(v)) for k,v in degrees.items()},
                      train_validation_literal_links_disjoint=True,
                      files={str(RUN/name):sha(RUN/name) for name in ('train-goal-candidates.jsonl','validation-goal-candidates.jsonl','independent-state-checks.jsonl')},
                      limitations=['Selected recovered specification cohort only: other81training/24development product rows preserved in original files and reported, not silently relabeled.',
                                   'Only2-5qubits,mostly1/32-grid positive angles; this does not cover all public product-state subskills or general algorithm synthesis.',
                                   'Historical validation is already consumed development evidence; its24groups are not a fresh unseen confirmation.',
                                   'Original-spec-derived desired-state definitions are task inputs; no circuit tokens, gate choices or benchmark solutions enter rewritten prompts.',
                                   'Source compatibility is not training admission. Fresh complete materialized public/private/prior-validation overlap receipts remain required.'],
                      next='Prepare exact matched arms with unchanged circuit targets/source groups/draw order, explicit replay coverage and fixed monitoring; then run fresh overlap admission and combined resource qualification before any fit.')
        save(RUN/'report.json', report, new=True)
        state.update(status='completed', seconds=report['seconds'], report_sha256=sha(RUN/'report.json'))
    except BaseException as exc:
        state.update(status='failed', error=repr(exc), seconds=time.time()-state['started'])
        (RUN/'failure.txt').write_text(traceback.format_exc(), encoding='utf8')
        raise
    finally:
        save(RUN/'status.json', state)
        append(dict(event='closed', id=RUN.name, kind=plan['kind'], recorded_at=time.time(), **state))
        status = json.loads((ROOT/'STATUS.json').read_text(encoding='utf-8-sig'))
        status['research'].update(active_iteration=None, phase='semantic-source-audit-'+state['status'],
                                 semantic_source_audit=dict(run=str(RUN), **state))
        save(ROOT/'STATUS.json', status)
    print(json.dumps(state), flush=True)


def sha_text(text): return hashlib.sha256(text.encode()).hexdigest()


if __name__ == '__main__':
    if sys.argv[1:] == ['prepare']: prepare()
    elif sys.argv[1:] == ['execute']: execute()
    else: raise SystemExit('Use prepare or execute; zero model calls')
