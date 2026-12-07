"""One bounded goal-data materialization/admission. No neural operations."""
from collections import Counter, defaultdict
import json
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import numpy as np
from qiskit.quantum_info import Operator
from benchmark.capability import parse_raw
from benchmark.capability_math import readout_effects, readout_probabilities
from benchmark.confirmation_overlap import BehaviorIndex, audit as overlap
from model.goal_coverage_math import fingerprint
from model.goal_data_helpers import goal_row, canonicalize_goals, balanced_order, public_row, digest, text_hash
from model.scratch_broader_data import GroupFence, normalized, checked_receipt
from model.scratch_semantic_source import sha, append, records
from model.scratch_bpe import Codec
from model.run_io import save

ROOT = Path(__file__).resolve().parents[1]
BASE = Path('F:/quantum-circuit-model-artifacts')
RUN = BASE / 'runs/qc-20261116-goal-data-001'
OUT = BASE / 'datasets/scratch-goal-20261116-v1'
AUDIT = BASE / 'runs/qc-20261116-goal-coverage-audit-001'
BROADER = BASE / 'datasets/scratch-broader-20261115-v2/train.jsonl'
VALIDATION = BASE / 'datasets/scratch-20261108-v1/validation.jsonl'
JOINT = BASE / 'datasets/scratch-joint-20261116-v1'
TRANSFER = BASE / 'datasets/scratch-transfer-20261111-v2/train.jsonl'
PRIOR_RUN = BASE / 'runs/qc-20261115-broader-corpus-audit-001'
PRIOR = PRIOR_RUN / 'protected-validation'
PUBLIC = ROOT / 'benchmark/releases/capability-v1'
HOLD = BASE / 'holdouts/circuit-confirmation-v1-r2'
TOKENIZER = BASE / 'datasets/scratch-tokenizer-20261112-v1/tokenizer.json'
TOKENIZER_SHA = '6b2628b4a574bb144dd7af6dc270cad9e9010d3ce8d611e1d0521a9673c7d82a'
NEW_POSITIONS = ('goal_fourier',) * 3 + ('goal_variational',) * 2 + ('goal_qaoa', 'goal_other', 'goal_readout')
NEW_COUNTS = dict(goal_fourier=12000, goal_variational=8000, goal_qaoa=4000, goal_other=4000, goal_readout=4000)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_rows(path, values):
    with Path(path).open('x', encoding='utf8', newline='\n') as stream:
        for value in values:
            stream.write(json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(',', ':')) + '\n')
        stream.flush(); os.fsync(stream.fileno())


def link_group(fence, left, right):
    a, b = fence.find(left), fence.find(right)
    if a != b:
        fence.parent[b] = a


def add_links(fence, row, reasons):
    fence.add(row, reasons)
    for core in row.get('source_cores', []):
        fence.add(dict(row, source_core=core))
    for group in row.get('source_groups', []):
        link_group(fence, row['group'], group)
    for ident in row.get('source_ids', []):
        fence.add(dict(row, id=ident))
    if row.get('behavior_group'):
        token = ('goal19-behavior', row['behavior_group'])
        if token in fence.owners:
            link_group(fence, row['group'], fence.owners[token])
        else:
            fence.owners[token] = row['group']


def prepare():
    if RUN.exists() or OUT.exists():
        raise FileExistsError('No overwrite or repeat')
    if read(ROOT / 'STATUS.json')['research']['active_iteration'] is not None:
        raise ValueError('Reconcile active work first')
    close = read(AUDIT / 'research-closeout.json')
    if close['status'] != 'completed-and-verified' or sha(AUDIT / 'verified-evidence.json') != close['verification_sha256']:
        raise ValueError('Verified closed goal audit required')
    expected_sources = {
        str(BROADER): '35f38e4b3538a9281933ef141fc1a3463c0f42682baadfdf421226a03231128b',
        str(JOINT / 'train.jsonl'): 'aaec70ba4b494f5d66fab6178eb7dbbb47f4ae32dc4b329dd1177719fe1e2147',
        str(JOINT / 'schedule.jsonl'): '97577d426d34acc77a806b8633495175cbe71923a17cb0e274e7c89ba5024350',
        str(TRANSFER): '3b401826f69fea481c11c3ce1593e2bd6ae5161fe89177184f3663f59c4ca168',
        str(AUDIT / 'train-core-profiles.jsonl'): '26233e99929f45f7f3f7210d8ac35027be9b619d02165ff7f207cfefd404e11d',
        str(AUDIT / 'validation-core-profiles.jsonl'): '20afa75b1e09b059d8bce7a119eedd8d9055b837d7af083c868ed8ab1e797016',
    }
    if any(sha(path) != value for path, value in expected_sources.items()):
        raise ValueError('Pinned proposal source changed')
    sealed = {HOLD / 'manifest.json': '12e0947c160ef24ce3f89df97cebad441726a4b5383543907609125d23a244d8',
              HOLD / 'review.json': '175864936e1796053e775272330e0d6a580104d8ed7406865e2213d72e0ba6ff'}
    if any(sha(path) != value for path, value in sealed.items()):
        raise ValueError('Reviewed private revision2 identity changed')
    protected = read(PRIOR_RUN / 'plan.json')['protected_validation']
    files = [Path(path) for path in expected_sources] + [VALIDATION, TOKENIZER, JOINT / 'admission.json',
        AUDIT / 'plan.json', AUDIT / 'verified-evidence.json', AUDIT / 'research-closeout.json', PRIOR_RUN / 'plan.json']
    files += [Path(row['path']) for row in protected]
    files += [directory / name for directory, names in [(PUBLIC, ('manifest.json', 'tasks.jsonl', 'targets.npz')),
        (HOLD, ('manifest.json', 'review.json', 'tasks.jsonl', 'targets.npz')), (PRIOR, ('tasks.jsonl', 'targets.npz'))] for name in names]
    files += [ROOT / name for name in ('model/scratch_goal_data.py', 'model/goal_compact_targets.py', 'model/goal_data_helpers.py',
        'model/goal_coverage_math.py', 'tests/test_goal_compact_targets.py', 'tests/test_goal_data_helpers.py', 'tests/test_scratch_goal_data.py',
        'goal-data-tests.json', 'docs/GOAL-DATA-PREPARATION.md', 'docs/SCRATCH-ITERATION-019-PROPOSAL.md',
        'docs/GOAL-COVERAGE-AUDIT-RESULTS.md', 'model/scratch_broader_data.py', 'model/scratch_bpe.py',
        'model/scratch_semantic_source.py', 'model/run_io.py', 'benchmark/confirmation_overlap.py',
        'benchmark/confirmation.py', 'benchmark/semantics.py', 'benchmark/capability.py', 'benchmark/capability_math.py')]
    if shutil.disk_usage(BASE).free < 21 * (1 << 30):
        raise OSError('20GiB floor plus data headroom')
    now = time.time()
    plan = dict(id=RUN.name, kind='goal-data-admission', created=now, deadline=now + 3600, max_seconds=3600,
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        runtime=sys.executable, python_version=sys.version,
        packages={name: importlib.metadata.version(name) for name in ('numpy', 'qiskit', 'tokenizers', 'transformers')},
        artifact_bytes=512 << 20, files={str(f): sha(f) for f in dict.fromkeys(files)}, protected_validation=protected,
        output=str(OUT), seed=1919, intended_old_draws=32000, new_draw_counts=NEW_COUNTS, steps_proposed=4000,
        draws_proposed=64000, native_tensor_proposed=1152, command=[sys.executable, '-m', 'model.scratch_goal_data', 'execute'],
        model_calls=0, optimizer_updates=0, private_model_calls=0,
        hypothesis='Qualified mathematical goal views with complete compact/native-expression labels plus unchanged old rehearsal and readout; data-only intervention before any new fit.',
        decision='Every transformed target matches independent specifications; compact/expression labels also match original whole operations. Whole protected/link/behavior groups excluded before final admission; every remaining numeric group covered in finite64k schedule. Preserve all exclusions, alternatives and overlength concerns. Four fresh final overlap receipts required. No neural operation or training launch.')
    RUN.mkdir(); save(RUN / 'plan.json', plan, new=True)
    append(dict(event='planned', status='prepared', recorded_at=now, **plan))
    print(json.dumps(dict(plan=str(RUN / 'plan.json'), deadline=plan['deadline'])), flush=True)


def execute():
    p = read(RUN / 'plan.json')
    if (RUN / 'status.json').exists() or OUT.exists():
        raise FileExistsError('Preserve executed attempts')
    if any(sha(path) != value for path, value in p['files'].items()):
        raise ValueError('Frozen source changed')
    if {name: importlib.metadata.version(name) for name in p['packages']} != p['packages']:
        raise ValueError('Frozen numerical/tokenizer runtime changed')
    state = dict(status='running', phase='target-qualification', started=time.time(), pid=os.getpid(), qualified_goals=0,
                 model_calls=0, optimizer_updates=0, private_model_calls=0)
    save(RUN / 'status.json', state, new=True)
    append(dict(event='running', id=RUN.name, kind=p['kind'], recorded_at=time.time(), **state))
    root = read(ROOT / 'STATUS.json'); root['research'].update(active_iteration=RUN.name, active_run_directory=str(RUN), phase='goal-data-admission')
    save(ROOT / 'STATUS.json', root)

    def check():
        if time.time() >= p['deadline']: raise TimeoutError('Original3600second data deadline')
        if (RUN / 'STOP').exists() or (ROOT / 'STOP').exists(): raise InterruptedError('STOP')
        if shutil.disk_usage(RUN).free < 21 * (1 << 30): raise OSError('20GiBfloor plus preparation headroom')
        if sum(f.stat().st_size for d in (RUN, OUT) if d.exists() for f in d.rglob('*') if f.is_file()) > p['artifact_bytes']:
            raise OSError('512MiB data artifact ceiling')

    try:
        check(); OUT.mkdir(); codec = Codec(TOKENIZER, TOKENIZER_SHA)
        profiles = {split: list(records(AUDIT / (split + '-core-profiles.jsonl'))) for split in ('train', 'validation')}
        sources = {}
        for split, path in [('train', BROADER), ('validation', VALIDATION)]:
            wanted = {row['core'] for row in profiles[split]}; selected = {}
            for i, row in enumerate(records(path)):
                if i % 1000 == 0: check()
                core = row.get('source_core')
                if core in wanted and core not in selected: selected[core] = row
            if selected.keys() != wanted: raise ValueError('Incomplete source-core join')
            sources[split] = selected
        goals = {}; details = []
        for split in ('train', 'validation'):
            values = []
            for profile in profiles[split]:
                check(); state['current_core'] = profile['core']
                row, detail = goal_row(profile, sources[split][profile['core']], split, codec)
                values.append(row); details.append(detail); state['qualified_goals'] += 1
                if state['qualified_goals'] % 250 == 0: save(RUN / 'status.json', state)
            goals[split] = canonicalize_goals(values, codec) if split == 'train' else values
        write_rows(RUN / 'target-qualification.jsonl', details)
        # Gold stays in an evaluator-only subdirectory; only ID/prompt is exported for inference.
        development = OUT / 'development'; development.mkdir(); bank = {}; tasks = []
        for row in goals['validation']:
            n = row['original_spec']['n_qubits']; ident = row['id']
            tasks.append(dict(id=ident, source_core=row['source_core'], group=row['behavior_group'], family=row['family'],
                              prompt=row['prompt'], contract=row['contract'], spec=dict(n=n, classical=0, mapping=[])))
            bank[ident] = row['_value']
        if len(tasks) != 158 or len({t['id'] for t in tasks}) != 158: raise ValueError('All158protected goal cores required')
        write_rows(development / 'tasks.jsonl', tasks)
        write_rows(development / 'prompts.jsonl', [dict(id=t['id'], prompt=t['prompt']) for t in tasks])
        write_rows(development / 'references.jsonl', [public_row(row) for row in goals['validation']])
        np.savez_compressed(development / 'targets.npz', **bank)
        old = list(records(JOINT / 'train.jsonl')); old_order = list(records(JOINT / 'schedule.jsonl'))
        if len(old) != 32000 or len(set(old_order)) != 32000 or {r['id'] for r in old} != set(old_order):
            raise ValueError('Original32k rehearsal identity/order differs')
        readout = []
        for i, row in enumerate(records(TRANSFER)):
            if i % 250 == 0: check()
            if row['contract'] not in ('measurement', 'probabilities'): continue
            c, pure, mapping = parse_raw(row['reference']); u = Operator(pure).data
            value = readout_effects(u, mapping, c.num_clbits) if row['contract'] == 'measurement' else readout_probabilities(u[:, 0], mapping, c.num_clbits)
            numeric = np.rint(np.stack((value.real, value.imag), axis=-1) / 1e-9).astype('<i8')
            key = digest([row['contract'], c.num_qubits, c.num_clbits, sorted(map(list, mapping)), text_hash(numeric.tobytes().hex())])
            readout.append(dict(row, joint_pool='goal_readout', behavior_group='g19-readout-' + key))
        if len(readout) != 3614: raise ValueError('Preserve all3614readout candidates before exclusion')
        candidates = old + goals['train'] + readout
        if len({r['id'] for r in candidates}) != len(candidates): raise ValueError('Candidate IDs conflict')
        state.update(phase='whole-group-exclusion', candidate_rows=len(candidates)); save(RUN / 'status.json', state)
        from benchmark.confirmation import load
        load(HOLD, reviewed=True)
        releases = [('public', PUBLIC), ('private', HOLD), ('prior-validation', PRIOR), ('new-goal-development', development)]
        indexes = {}; literal = {k: set() for k in ('id', 'group', 'source_core', 'prompt', 'reference')}
        for name, release in releases:
            rows = list(records(release / 'tasks.jsonl'))
            with np.load(release / 'targets.npz', allow_pickle=False) as archive:
                indexes[name] = BehaviorIndex(rows, {key: archive[key] for key in archive.files})
            for row in rows:
                for key in ('id', 'group', 'source_core'):
                    if row.get(key): literal[key].add(row[key])
                literal['prompt'].add(normalized(row['prompt']))
        for source in p['protected_validation']:
            for row in records(Path(source['path'])):
                if source.get('cohort') and row.get('cohort') != source['cohort']: continue
                for key in ('id', 'group', 'source_core'):
                    if row.get(key): literal[key].add(row[key])
                literal['prompt'].add(normalized(row['prompt'])); literal['reference'].add(text_hash(row['reference']))
        fence = GroupFence(); cache = {}

        def reasons_for(row, reference):
            reasons = []
            for key, values in [('id', [row['id']] + row.get('source_ids', [])),
                                ('group', [row['group']] + row.get('source_groups', [])),
                                ('source_core', row.get('source_cores', [row.get('source_core')]))]:
                if any(v and v in literal[key] for v in values): reasons.append('literal:' + key)
            if normalized(row['prompt']) in literal['prompt']: reasons.append('literal:prompt')
            rh = text_hash(reference)
            if rh in literal['reference']: reasons.append('literal:reference')
            if rh not in cache:
                found = []
                for name, index in indexes.items():
                    reason, hits = index.matches(reference)
                    if reason not in ('checked_static_reference', 'width_outside_holdout'):
                        raise ValueError('Unverified exclusion candidate: ' + reason)
                    if hits: found.append('numerical:' + name)
                cache[rh] = found
            return reasons + cache[rh]

        for i, row in enumerate(candidates):
            if i % 100 == 0: check()
            reasons = reasons_for(row, row['reference'])
            for reference in row.get('_source_references', {}).values(): reasons.extend(reasons_for(row, reference))
            add_links(fence, row, sorted(set(reasons)))
            if i % 500 == 0:
                state['exclusion_rows'] = i; save(RUN / 'status.json', state)
        excluded = fence.exclusions()
        write_rows(RUN / 'row-dispositions.jsonl', [dict(id=r['id'], group=r['group'], pool=r['joint_pool'],
            retained=r['group'] not in excluded, reasons=excluded.get(r['group'], []), source_cores=r.get('source_cores', [])) for r in candidates])
        save(RUN / 'excluded-groups.json', dict(groups=excluded, count=len(excluded)), new=True)
        retained = [public_row(r) for r in candidates if r['group'] not in excluded]
        byid = {r['id']: r for r in retained}; old_ids = {r['id'] for r in old}
        surviving_order = [i for i in old_order if i in byid]
        if not surviving_order: raise ValueError('No surviving old rehearsal')
        old_schedule = [surviving_order[i % len(surviving_order)] for i in range(32000)]
        pools = {name: [r for r in retained if r['joint_pool'] == name] for name in NEW_COUNTS}
        new_orders = {name: iter(balanced_order(values, NEW_COUNTS[name], name)) for name, values in pools.items()}
        order = []
        for step in range(4000):
            for offset, name in enumerate(NEW_POSITIONS):
                order += [old_schedule[step * 8 + offset], next(new_orders[name])]
        if len(order) != 64000 or set(order) != set(byid):
            # Multiple aliases per behavior can be declared but unexposed; all groups must be covered.
            if len(order) != 64000 or set(order) - set(byid): raise ValueError('Invalid fixed64k order')
        for name, values in pools.items():
            covered = {byid[i].get('behavior_group', byid[i]['group']) for i in order if byid[i]['joint_pool'] == name}
            if covered != {r.get('behavior_group', r['group']) for r in values}: raise ValueError('A numerical group was omitted')
        state.update(phase='materialize-and-fresh-admission'); save(RUN / 'status.json', state)
        maxima = Counter(); lengths = {}
        for i, row in enumerate(retained):
            if i % 250 == 0: check()
            prefix, target = codec.encode_example(row['prompt'], row['reference']); total = len(prefix) + len(target)
            if total > 1152: raise ValueError('Preserve overlength candidate for new qualification: ' + row['id'])
            lengths[row['id']] = (len(prefix), len(target))
            for key, value in [('prefix', len(prefix)), ('target', len(target)), ('complete', total)]: maxima[key] = max(maxima[key], value)
        write_rows(OUT / 'train.jsonl', retained); write_rows(OUT / 'schedule.jsonl', order)
        updates = []
        for step in range(4000):
            ids = order[step * 16:(step + 1) * 16]
            updates.append(dict(step=step + 1, ids=ids, supervised_tokens=sum(lengths[i][1] for i in ids),
                pool_counts=dict(Counter(byid[i]['joint_pool'] for i in ids)),
                retention_examples=sum(byid[i]['joint_pool'] in ('narrow', 'long', 'procedural') for i in ids)))
        write_rows(OUT / 'updates.jsonl', updates)
        sources_manifest = [dict(name='goal19-train', path=str(OUT / 'train.jsonl'), sha256=sha(OUT / 'train.jsonl'))]
        save(OUT / 'sources.json', sources_manifest, new=True)
        receipts = {}
        for name, release in releases:
            check(); receipt = overlap(release, sources_manifest); check()
            save(OUT / (name + '-overlap.json'), receipt, new=True)
            if not checked_receipt(receipt): raise ValueError('Fresh exact materialized admission failed: ' + name)
            receipts[name] = dict(path=str(OUT / (name + '-overlap.json')), sha256=sha(OUT / (name + '-overlap.json')),
                sources=[dict(rows=s['rows'], rows_by_check=s['rows_by_check'], matching_cases=len(s['matching_cases'])) for s in receipt['sources']])
        if any(sha(path) != value for path, value in p['files'].items()): raise ValueError('Frozen preparation source changed')
        check(); exposure = Counter(order)
        report = dict(status='completed', training_admitted=True, seconds=time.time() - state['started'], rows=len(retained),
            model_calls=0, optimizer_updates=0, private_model_calls=0, candidate_rows=len(candidates),
            old_rows_preserved=len(surviving_order), old_source_rows=32000, old_relative_order_preserved=True,
            old_excluded_ids=[i for i in old_order if i not in byid], old_original_order_exact=old_schedule == old_order,
            schedule_draws=64000, updates_proposed=4000, unique_exposed_rows=len(exposure), declared_unexposed_rows=len(retained) - len(exposure),
            pool_rows=dict(Counter(r['joint_pool'] for r in retained)), pool_draws=dict(Counter(byid[i]['joint_pool'] for i in order)),
            new_behavior_groups={name: len({r['behavior_group'] for r in values}) for name, values in pools.items()},
            goal_development_cases=158, goal_development_groups=len({t['group'] for t in tasks}),
            goal_development_families=dict(Counter(t['family'] for t in tasks)), native_maxima=dict(maxima),
            supervised_tokens=sum(u['supervised_tokens'] for u in updates), retention_examples=sum(u['retention_examples'] for u in updates),
            compact_or_expression_targets=sum(d['compact'] or d['native_expression'] for d in details),
            target_qualification_rows=len(details), excluded_groups=len(excluded), overlap_receipts=receipts,
            files={str(f.relative_to(OUT)): sha(f) for f in OUT.rglob('*') if f.is_file()},
            limitations=['All target construction/canonicalization is training-data preparation only; raw model evaluation is unchanged.',
                'One numeric function can have correlated request/core aliases; group-macro reporting is required.',
                'Checked exact behavior/source links do not certify every approximate equivalence.',
                'No baseline, GPU qualification or fit was performed; data admission is not model-performance evidence.'])
        save(OUT / 'admission.json', report, new=True); save(RUN / 'report.json', report, new=True)
        state.update(status='completed', seconds=report['seconds'], admission_sha256=sha(OUT / 'admission.json'))
    except BaseException as error:
        state.update(status='failed', seconds=time.time() - state['started'], error=repr(error))
        (RUN / 'failure.txt').write_text(traceback.format_exc(), encoding='utf8')
        raise
    finally:
        save(RUN / 'status.json', state)
        append(dict(event='closed', id=RUN.name, kind=p['kind'], recorded_at=time.time(), **state))
    print(json.dumps({k: report[k] for k in ('status', 'seconds', 'rows', 'schedule_draws', 'pool_rows', 'pool_draws',
        'old_rows_preserved', 'old_original_order_exact', 'goal_development_cases', 'native_maxima', 'supervised_tokens', 'retention_examples')}), flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['prepare']: prepare()
    elif sys.argv[1:] == ['execute']: execute()
    else: raise SystemExit('Use prepare or execute; never launches a model')
