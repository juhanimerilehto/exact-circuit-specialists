"""Bounded materialization of audited coherent circuits; no model execution."""
from collections import Counter, defaultdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

from benchmark.confirmation_overlap import BehaviorIndex, audit as overlap
from model.run_io import save
from model.scratch_bpe import Codec
from model.scratch_wording_data import BASE, ROOT, ledger, rows, sha

AUDIT = BASE/'runs/qc-20261115-broader-corpus-audit-001'
RUN = BASE/'runs/qc-20261115-broader-data-001'
OUT = BASE/'datasets/scratch-broader-20261115-v1'
HIST = Path('F:/quantum-autoresearch-native/large-corpus-v1')
MASTER = Path('F:/quantum-autoresearch-native/dataset-recovery-v1/records_v7_alpha.jsonl')
NATIVE = ROOT.parent/'quantum-autoresearch/reports/static-suite-v1/train.jsonl'
HOLD = BASE/'holdouts/circuit-confirmation-v1-r2'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def text_hash(value):
    return hashlib.sha256(value.encode()).hexdigest()


def normalized(value):
    return ' '.join(value.casefold().split())


def row_identity(row):
    return row['group'], row['contract'], row['prompt'], row['reference']


def repaired_description(value):
    # Verification of the frozen historical repair, never a new training repair.
    value = re.split(r'\s+Declared rotation angles\b', value, maxsplit=1)[0].strip()
    return value.replace(', with cz(q[i],q[j]) emitted as cx, h on q[j], cx, h on q[j]', '')


def source_reference(record):
    statements = [s.strip()+';' for s in record['circuit_qasm'].split(';') if s.strip()]
    gates = [s for s in statements if not re.match(r'^(OPENQASM|include|qreg|creg)\b', s)]
    spec = record['spec']; n = spec['n_qubits']
    classical = spec.get('classical_width', 0) if record['family']=='measurement' else 0
    return ('OPENQASM 2.0;\ninclude "qelib1.inc";\n'+f'qreg q[{n}];\n'+
            (f'creg c[{classical}];\n' if classical else '')+'\n'.join(gates)+'\n')


class GroupFence:
    """Propagate a protected match through complete groups and source links."""
    def __init__(self):
        self.parent = {}; self.owners = {}; self.reasons = defaultdict(set)

    def find(self, group):
        self.parent.setdefault(group, group)
        root = group
        while root != self.parent[root]: root = self.parent[root]
        while group != root:
            group, self.parent[group] = self.parent[group], root
        return root

    def add(self, row, reasons=()):
        group = row['group']; root = self.find(group)
        links = [('id', row['id']), ('prompt', normalized(row['prompt'])),
                 ('reference', text_hash(row['reference']))]
        if row.get('source_core'): links.append(('source_core', row['source_core']))
        for link in links:
            if link in self.owners:
                other = self.find(self.owners[link])
                if root != other: self.parent[other] = root
            else: self.owners[link] = group
        self.reasons[group].update(reasons)

    def exclusions(self):
        by_root = defaultdict(set)
        for group, reasons in self.reasons.items(): by_root[self.find(group)].update(reasons)
        return {group: sorted(by_root[self.find(group)]) for group in self.parent if by_root[self.find(group)]}


def coherent(row, profile):
    return (row['contract'] in ('state', 'unitary') and profile['profile_valid'] and
            1 <= profile['width'] <= 5 and profile['classical']==0)


def checked_receipt(receipt):
    return not receipt['all_matching_cases'] and not any(
        count for source in receipt['sources'] for reason, count in source['rows_by_check'].items()
        if reason not in ('checked_static_reference', 'width_outside_holdout'))


def verify_provenance(source, check):
    """Rejoin every historical row to its original audited record or native pool."""
    semantic = json.loads((HIST/'evidence/semantic-audit.json').read_text(encoding='utf8'))
    build = json.loads((HIST/'evidence/build.json').read_text(encoding='utf8'))
    if sha(HIST/'core-audit.jsonl') != semantic['core_audit_sha256'] or sha(MASTER) != semantic['source_sha256']:
        raise ValueError('Historical independent specification audit binding differs')
    if sha(NATIVE) != build['source_hashes'][str(NATIVE)]: raise ValueError('Historical native pool differs')
    core = {r['core_id']: r for r in rows(HIST/'core-audit.jsonl')}
    recovered = {}; native = set(); counts = Counter()
    native_pool = {row_identity(r) for r in rows(NATIVE)}
    for row in rows(source):
        counts[row['cohort']] += 1
        if row['split'] != 'train': raise ValueError('Nontraining historical record')
        if row['cohort']=='recovered_train':
            audited = core[row['source_core']]
            if audited['status']!='qualified_small_track' or audited['split']!='train' or audited['contract']!=row['contract'] or audited['family']!=row['family']:
                raise ValueError('Unqualified or held-out source core')
            recovered[row['id']] = (row['source_core'], row['family'], text_hash(row['prompt']), text_hash(row['reference']))
        elif row['cohort']=='native_replay':
            if row_identity(row) not in native_pool: raise ValueError('Native replay not bound to original pool')
            native.add(row_identity(row))
        else: raise ValueError('Unknown historical source cohort')
    found = set(); original_rows = 0
    for record in rows(MASTER):
        original_rows += 1
        if original_rows % 1000 == 1: check()
        if original_rows > 300000: raise ValueError('Historical provenance row ceiling')
        ident = digest(dict(source=record['record_id'], track='large-v1', split='train'))
        if ident not in recovered: continue
        audited = core[record['core_id']]
        if record['split']!='train' or digest(dict(spec=record['spec'], qasm=record['circuit_qasm']))!=audited['binding']:
            raise ValueError('Original mathematical specification/target binding differs')
        wanted = (record['core_id'], record['family'], text_hash(repaired_description(record['description'])), text_hash(source_reference(record)))
        if recovered[ident] != wanted: raise ValueError('Historical prompt or complete target differs from audited source')
        found.add(ident)
    if found != recovered.keys() or counts != Counter(recovered_train=99815, native_replay=24954):
        raise ValueError('Historical provenance join incomplete')
    return dict(status='verified', original_records=original_rows, recovered_rows=len(found),
                native_replay_rows=counts['native_replay'], native_unique_pairs=len(native),
                independent_specification_audit_sha256=sha(HIST/'evidence/semantic-audit.json'),
                limitation='Reuses frozen historical independent specification evidence; not a new independent English review.')


def prepare():
    if RUN.exists() or OUT.exists(): raise FileExistsError('Never overwrite a preparation attempt')
    audit_plan = json.loads((AUDIT/'plan.json').read_text(encoding='utf8'))
    close = json.loads((AUDIT/'research-closeout.json').read_text(encoding='utf8'))
    if close['status']!='completed' or not close['worker_exit_verified']: raise ValueError('Closed audited source inventory required')
    files = {str(p): sha(p) for p in [Path(x) for x in audit_plan['files']]}
    for path, expected in audit_plan['files'].items():
        if files[path] != expected: raise ValueError('Frozen audit input changed: '+path)
    additional = [AUDIT/f for f in ('plan.json', 'report.json', 'verified-evidence.json', 'research-closeout.json', 'row-profiles.jsonl', 'protected-validation/tasks.jsonl', 'protected-validation/targets.npz', 'protected-validation/notes.json')]
    additional += [HIST/f for f in ('core-audit.jsonl', 'evidence/semantic-audit.json', 'evidence/build.json', 'evidence/catalogue-join.json', 'dataset/manifest.json', 'dataset/source-audit.json')]
    additional += [MASTER, NATIVE, ROOT/'model/scratch_broader_data.py', ROOT/'tests/test_scratch_broader_data.py', ROOT/'scratch14-data-tests.txt', ROOT/'docs/SCRATCH14-DATA-PREPARATION.md']
    additional += [BASE/'datasets'/name/'admission.json' for name in ('scratch-transfer-20261111-v2','scratch-practical-20261114-v2','scratch-wording-20261115-v1','scratch-format-20261115-v1')]
    additional += [BASE/'datasets/scratch-transfer-20261111-v2'/name for name in ('preparation-status.json','cross-corpus-validation-audit.json')]
    additional += [HOLD/f for f in ('tasks.jsonl', 'targets.npz')]
    for path in additional: files[str(path)] = sha(path)
    RUN.mkdir(); now = time.time()
    plan = dict(id=RUN.name, kind='data-preparation', created=now, deadline=now+7200,
                max_seconds=7200, max_source_rows=400000, artifact_bytes=2*(1<<30),
                model_calls=0, optimizer_updates=0, output=str(OUT),
                sources=audit_plan['sources'], protected_validation=audit_plan['protected_validation'],
                tokenizer=audit_plan['tokenizer'], tokenizer_sha256=audit_plan['tokenizer_sha256'], files=files,
                hypothesis='Admit unchanged coherent1-5qubit targets, complete protected-group/link exclusions and exact-pair deduplication; preserve all canonical+varied replay.',
                command=[sys.executable, '-B', '-m', 'model.scratch_broader_data', 'execute'],
                source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                runtime=dict(executable=sys.executable, python=sys.version, packages={name:importlib.metadata.version(name) for name in ('numpy','qiskit','tokenizers','transformers')}),
                done_rule='Every source row accounted, all historical source bindings joined, replay178644 intact, no unresolved coherent profile/length problem, clean public/private/prior-validation materialized receipts, frozen input hashes unchanged. No model or training launch.')
    save(RUN/'plan.json', plan, new=True)
    ledger(dict(event='planned', id=RUN.name, kind='data-preparation', status='prepared', recorded_at=now,
                plan=str(RUN/'plan.json'), plan_sha256=sha(RUN/'plan.json'), deadline=plan['deadline'],
                model_calls=0, optimizer_updates=0, next=plan['done_rule']))
    print(json.dumps(dict(plan=str(RUN/'plan.json'), deadline=plan['deadline'])), flush=True)


def execute():
    p = json.loads((RUN/'plan.json').read_text(encoding='utf8'))
    if OUT.exists() or (RUN/'status.json').exists(): raise FileExistsError('No automatic retry or overwrite')
    for path, expected in p['files'].items():
        if sha(path) != expected: raise ValueError('Frozen input changed: '+path)
    OUT.mkdir(); start = time.time()
    state = dict(status='running', pid=os.getpid(), started=start, source_rows=0, materialized_rows=0, model_calls=0, optimizer_updates=0)
    save(RUN/'status.json', state, new=True)
    ledger(dict(event='running', id=RUN.name, kind='data-preparation', recorded_at=start, **state))
    status = json.loads((ROOT/'STATUS.json').read_text(encoding='utf8'))
    status['research'].update(active_iteration=RUN.name, phase='coherent-data-materialization-running', active_run_directory=str(RUN))
    save(ROOT/'STATUS.json', status)

    def check():
        if time.time() >= p['deadline']: raise TimeoutError('Original7200second preparation deadline')
        if (ROOT/'STOP').exists() or (RUN/'STOP').exists(): raise InterruptedError('STOP')
        if shutil.disk_usage(OUT).free < 22*(1<<30): raise OSError('2GiBheadroom plus20GiBfree floor')
        if sum(f.stat().st_size for d in (RUN, OUT) for f in d.rglob('*') if f.is_file()) > p['artifact_bytes']: raise OSError('2GiBartifact ceiling')

    try:
        check(); state['phase']='provenance'; save(RUN/'status.json', state)
        provenance = verify_provenance(p['sources'][0]['path'], check)
        save(RUN/'provenance.json', provenance, new=True)
        from benchmark.confirmation import load
        load(HOLD, reviewed=True)
        banks = [('public', ROOT/'benchmark/releases/capability-v1'), ('private', HOLD), ('prior-validation', AUDIT/'protected-validation')]
        indexes = {}; literal = {k:set() for k in ('id','group','source_core','prompt','reference')}
        for name, release in banks:
            tasks = list(rows(release/'tasks.jsonl'))
            with np.load(release/'targets.npz', allow_pickle=False) as archive:
                indexes[name] = BehaviorIndex(tasks, {key:archive[key] for key in archive.files})
            for row in tasks:
                literal['id'].add(row['id']); literal['group'].add(row['group']); literal['prompt'].add(normalized(row['prompt']))
        for source in p['protected_validation']:
            for row in rows(source['path']):
                if source.get('cohort') and row.get('cohort')!=source['cohort']: continue
                for key in ('id','group','source_core'):
                    if row.get(key): literal[key].add(row[key])
                literal['prompt'].add(normalized(row['prompt'])); literal['reference'].add(text_hash(row['reference']))
        fence = GroupFence(); cache = {}; identities = {}; profiles = {}; lengths = {}; source_counts = defaultdict(Counter)
        profile_rows = iter(rows(AUDIT/'row-profiles.jsonl'))
        state['phase']='complete-group-exclusion-scan'; save(RUN/'status.json', state)
        for source in p['sources']:
            for row in rows(source['path']):
                state['source_rows'] += 1
                if state['source_rows'] % 1000 == 1: check(); save(RUN/'status.json', state)
                if state['source_rows'] > p['max_source_rows']: raise ValueError('Source row ceiling')
                rh = text_hash(row['reference']); profile = next(profile_rows)
                if (profile['source'], profile['id'], profile['group'], profile['reference_sha256']) != (source['name'], row['id'], row['group'], rh): raise ValueError('Frozen row-profile alignment differs')
                ident = (row['group'], row['contract'], text_hash(row['prompt']), rh)
                if row['id'] in identities and identities[row['id']] != ident: raise ValueError('Conflicting duplicate IDs')
                identities[row['id']] = ident; profiles[rh] = profile['profile']; lengths[row['id']] = profile['causal_tokens']
                reasons = []
                for key, value in [('id',row['id']), ('group',row['group']), ('source_core',row.get('source_core')), ('prompt',normalized(row['prompt'])), ('reference',rh)]:
                    if value and value in literal[key]: reasons.append('literal:'+key)
                if rh not in cache:
                    flags = []
                    for name, index in indexes.items():
                        reason, hits = index.matches(row['reference'])
                        if reason not in ('checked_static_reference','width_outside_holdout'): raise ValueError('Unverified exclusion reference: '+reason)
                        if hits: flags.append('numerical:'+name)
                    cache[rh] = flags
                reasons.extend(cache[rh]); fence.add(row, reasons)
                source_counts[source['name']]['source_rows'] += 1
        if next(profile_rows, None) is not None or state['source_rows'] != 373773: raise ValueError('Incomplete source accounting')
        excluded = fence.exclusions()
        save(RUN/'excluded-groups.json', dict(groups=excluded, count=len(excluded), rule='Full source-group/link closure before scope filtering and exact-pair deduplication; no model results used.'), new=True)
        # Replay first, so an identical broader pair cannot replace its replay role.
        ordered = sorted(p['sources'], key=lambda source: (not source['name'].endswith(('replay12','replay13')), source['name']))
        codec = Codec(p['tokenizer'], p['tokenizer_sha256']); ids = set(); pairs = set(); groups = defaultdict(set)
        pool_counts = Counter(); families = defaultdict(Counter); widths = defaultdict(Counter); max_length = 0
        state['phase']='materialize'; save(RUN/'status.json', state)
        with (OUT/'train.jsonl').open('x', encoding='utf8', newline='\n') as output, (RUN/'row-disposition.jsonl').open('x', encoding='utf8', newline='\n') as dispositions:
            for source in ordered:
                pool = 'replay' if source['name'].endswith(('replay12','replay13')) else 'broader'
                for row in rows(source['path']):
                    profile = profiles[text_hash(row['reference'])]; pair = row_identity(row)
                    if row['contract'] in ('state','unitary') and not profile['profile_valid']: raise ValueError('Unresolved coherent profile; never silently filter')
                    if row['group'] in excluded: reason='protected_group'
                    elif not coherent(row, profile): reason='outside_coherent_scope'
                    elif row['id'] in ids: reason='identical_id_duplicate'
                    elif pair in pairs: reason='identical_pair_duplicate'
                    else:
                        if profile.get('error') or lengths[row['id']] is None or lengths[row['id']]>896: raise ValueError('Unresolved coherent profile/length; never silently filter')
                        prefix, target = codec.encode_example(row['prompt'], row['reference'])
                        if len(prefix)+len(target)!=lengths[row['id']] or len(prefix)+len(target)>896: raise ValueError('Materialized tokenizer coverage differs')
                        ids.add(row['id']); pairs.add(pair); groups[pool].add(row['group'])
                        pool_counts[pool]+=1; families[pool][row.get('family','unknown')]+=1; widths[pool][profile['width']]+=1
                        max_length=max(max_length,len(prefix)+len(target)); state['materialized_rows']+=1
                        output.write(json.dumps(dict(row, training_pool=pool, materialization_source=source['name']), ensure_ascii=True, separators=(',',':'))+'\n')
                        reason='retained'
                    source_counts[source['name']][reason]+=1
                    dispositions.write(json.dumps(dict(source=source['name'],id=row['id'],group=row['group'],reason=reason),ensure_ascii=True,separators=(',',':'))+'\n')
                    if sum(source_counts[source['name']][key] for key in ('retained','protected_group','outside_coherent_scope','identical_id_duplicate','identical_pair_duplicate'))%1000==1: check();save(RUN/'status.json',state)
            output.flush(); os.fsync(output.fileno()); dispositions.flush(); os.fsync(dispositions.fileno())
        if pool_counts['replay']!=178644 or pool_counts['replay']>180000 or not 0<pool_counts['broader']<=140000: raise ValueError('Proposed complete-coverage sampler capacity differs')
        save(OUT/'sources.json', [dict(name='scratch-broader-v1',path=str(OUT/'train.jsonl'),sha256=sha(OUT/'train.jsonl'))], new=True)
        state['phase']='fresh-materialized-admission'; save(RUN/'status.json', state)
        receipts = {}
        for name, release in banks:
            check(); destination = OUT/(name+'-overlap.json')
            if name=='private':
                command=[sys.executable,'-B','-m','benchmark.confirmation_overlap','--release',str(release),'--sources',str(OUT/'sources.json'),'--output',str(destination),'--admit-training']
                with (RUN/'private.stdout.txt').open('x') as stdout, (RUN/'private.stderr.txt').open('x') as stderr:
                    subprocess.run(command,cwd=ROOT,stdout=stdout,stderr=stderr,check=True,timeout=max(1,p['deadline']-time.time()))
                receipt=json.loads(destination.read_text(encoding='utf8'))
            else:
                receipt=overlap(release,json.loads((OUT/'sources.json').read_text(encoding='utf8')));save(destination,receipt,new=True)
            if not checked_receipt(receipt):raise ValueError('Materialized admission failed: '+name)
            receipts[name]=dict(path=str(destination),sha256=sha(destination),matching_cases=0)
        for path, expected in p['files'].items():
            check()
            if sha(path)!=expected:raise ValueError('Frozen preparation input changed: '+path)
        admission=dict(status='completed',id=RUN.name,rows=state['materialized_rows'],groups={k:len(v) for k,v in groups.items()},
                       pools=dict(pool_counts),by_family={k:dict(v) for k,v in families.items()},by_width={k:dict(v) for k,v in widths.items()},
                       source_counts={k:dict(v) for k,v in source_counts.items()},excluded_groups=len(excluded),max_causal_tokens=max_length,
                       provenance=provenance,overlap_receipts=receipts,preparation_plan_sha256=sha(RUN/'plan.json'),
                       files={f.name:sha(f) for f in OUT.iterdir() if f.is_file()},model_calls=0,optimizer_updates=0,
                       limitations=['Known exact numerical behavior and literal/source-link closure, not proof against every approximate/embedded equivalent.',
                                    'Reuses frozen semantic qualification; English template diversity and algorithm generalization remain model-development questions.'],
                       next='Freeze deterministic9replay/7broader320000draw sampler, exact finite124Mfit plan and validation/retention floors before any training.')
        save(OUT/'admission.json',admission,new=True)
        state.update(status='completed',finished=time.time(),admission=str(OUT/'admission.json'),admission_sha256=sha(OUT/'admission.json'))
    except BaseException as error:
        state.update(status='failed',finished=time.time(),error=repr(error))
        (RUN/'failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
    finally:
        save(RUN/'status.json',state)
        ledger(dict(event='closed',id=RUN.name,kind='data-preparation',recorded_at=time.time(),**state))
    print(json.dumps(dict(status=state['status'],rows=admission['rows'],pools=admission['pools'],admission=state['admission'])),flush=True)


if __name__=='__main__':
    {'prepare':prepare,'execute':execute}[sys.argv[1]]()
