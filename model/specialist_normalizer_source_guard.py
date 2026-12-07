"""Veto proposals with missing literal fields. Never admit a new proposal."""

import json
from pathlib import Path
import re
import sys
import time
import traceback

from model.entangled_recovery_control import write
from model.normalized_pipeline_001 import BASE, ROOT, ledger, read, rows, sha
from model.specialist_normalizer import PRODUCTS, ROUTES, validated
from model.specialist_router_hardened import (
    EXTRA_ACTION, OTHER_OUTPUT, REVERSED_REAL, WRONG_BIT_ORDER, asserted,
)

RUN = BASE / 'runs/qc-20261202-specialist-normalizer-v20-001'
PRIOR = tuple(BASE / f'runs/qc-20261202-specialist-normalizer-v{n}-001' for n in (18, 19))
RADIAN = re.compile(r'\b(?:rad|radians?)\b', re.I)
WIRE = re.compile(r'\bq(?:\[([0-9]{1,3})\]|([0-9]{1,3})\b)|\b(?:wire|qubit)\s+([0-9]{1,3}|zero|one|two)\b', re.I)
WORD_WIRES = {'zero': 0, 'one': 1, 'two': 2}
Q0 = r'(?:q\[0\]|q0|qubit\s+0)'
BIT_ORDER = re.compile(
    rf'{Q0}\s+(?:(?:is|as)\s+)?(?:the\s+)?least significant\b|'
    rf'{Q0}\s+(?:at|on)\s+the\s+(?:far\s+)?right\b|'
    rf'\b(?:rightmost bit|bit at the far right)\s+(?:is|as)\s+{Q0}(?=$|[\s.,;])', re.I,
)
AMBIGUOUS_PHASE = re.compile(r'\b(?:phase difference|unsigned phase comparison)\b', re.I)
PHASE_OWNER = re.compile(r'\b(?:relative to|against)\b|\bon (?:the (?:second|latter)|\|[01]+>)', re.I)


def veto(prompt, actual):
    """Keep the original proposal or reject it with a source-visible reason."""
    if actual is None or actual['type'] not in ROUTES:
        return actual, None
    if (asserted(EXTRA_ACTION, prompt) or asserted(OTHER_OUTPUT, prompt) or
            asserted(WRONG_BIT_ORDER, prompt) or REVERSED_REAL.search(prompt)):
        return {'type': 'UNSUPPORTED'}, 'explicit_conflicting_requirement'
    if not RADIAN.search(prompt):
        return {'type': 'CLARIFY'}, 'source_radian_units_missing'
    if actual['type'] in PRODUCTS:
        wire_tokens = ((bracketed or bare or spelled).lower() for bracketed, bare, spelled in WIRE.findall(prompt))
        ids = {int(token) if token.isdecimal() else WORD_WIRES[token] for token in wire_tokens}
        if not set(range(actual['qubits'])) <= ids:
            return {'type': 'CLARIFY'}, 'source_wire_labels_missing'
    else:
        if not asserted(BIT_ORDER, prompt):
            return {'type': 'CLARIFY'}, 'source_bit_order_missing'
        if AMBIGUOUS_PHASE.search(prompt) and not PHASE_OWNER.search(prompt):
            return {'type': 'CLARIFY'}, 'source_phase_direction_missing'
    return actual, None


def event(name, **values):
    ledger(dict(id=RUN.name, event=name, recorded_at=time.time(), **values))


def handoff(active, values):
    status = read(ROOT / 'STATUS.json')
    status['research'].update(
        active_iteration=RUN.name if active else None, active_run_directory=str(RUN) if active else None,
        phase=values['phase'], next_action=values['next_action'],
        specialist_normalizer_v20=dict(run=str(RUN), **values))
    write(ROOT / 'STATUS.json', status)


def prepare():
    if read(ROOT / 'STATUS.json')['research']['active_iteration'] is not None or (ROOT / 'STOP').exists():
        raise ValueError('Close the running comparison and honor STOP first')
    paths = [Path(__file__), ROOT / 'model/specialist_normalizer.py', ROOT / 'model/specialist_router_hardened.py']
    for folder in PRIOR:
        if not read(folder / 'controller-exit-observation.json')['both_exited']:
            raise ValueError('Require physically closed and audited input')
        paths.extend(folder / name for name in ('plan.json', 'data/tasks.jsonl', 'audit/verified-evidence.json',
                      'controller-exit-observation.json'))
    RUN.mkdir()
    now = time.time()
    plan = dict(id=RUN.name, kind='diagnostic', created=now, deadline=now+120, iteration_within_budget=13,
                iteration_budget=99, optimizer_updates=0, max_model_calls=0, max_cases=120, max_artifact_bytes=1<<20,
                hypothesis='A one-way guard can block proposals that invent missing explicit units, wire labels or bit order.',
                evaluation='Replay the two closed 9B versions against their unchanged expectations. Retain the native model '
                           'scores, veto reasons and separate policy outcomes. No new forwarding or model calls.',
                decision='Require no unwanted proposals after veto and retain every correct supported proposal. '
                         'An evaluated veto is not a proof of full-request preservation.',
                files={str(path.resolve()):sha(path) for path in paths})
    write(RUN / 'plan.json', plan, new=True)
    event('planned', status='prepared', plan=str(RUN / 'plan.json'), deadline=plan['deadline'],
          plan_sha256=sha(RUN / 'plan.json'), optimizer_updates=0, max_model_calls=0)
    handoff(True, dict(status='prepared', phase='source-veto-diagnostic-prepared',
                       next_action='Measure the separate source veto on all retained 9B answers.'))


def compare(folder):
    evidence = read(folder / 'audit/verified-evidence.json')
    counts = dict(exact=0, supported_exact=0, unwanted_proposals=0, wrong_supported_spec=0,
                  vetoed=0, correct_supported_lost=0)
    changes = []
    seen = 0
    for task, pred in zip(rows(folder / 'data/tasks.jsonl'), evidence['records'], strict=True):
        expected = validated(task['expected'])
        if task['id'] != pred['id'] or expected != pred['expected']:
            raise ValueError('Frozen tasks or audited results disagree')
        raw = pred['actual']
        after, reason = veto(task['prompt'], raw)
        supported = expected['type'] in ROUTES
        proposed = after is not None and after['type'] in ROUTES
        if proposed and after != raw:
            raise ValueError('The guard cannot create or change specialist proposals')
        correct = expected == after
        counts['exact'] += correct
        counts['supported_exact'] += supported and correct
        counts['unwanted_proposals'] += not supported and proposed
        counts['wrong_supported_spec'] += supported and proposed and not correct
        counts['correct_supported_lost'] += supported and pred['exact'] and not correct
        counts['vetoed'] += reason is not None
        seen += 1
        if reason is not None:
            changes.append(dict(id=task['id'], expected=expected, raw=raw, outcome=after, reason=reason))
    if seen != 60:
        raise ValueError('Retain all 60 frozen cases')
    return dict(panel=folder.name, requests=seen, model=evidence['counts'], guarded=counts, changes=changes,
                veto_gate=not counts['unwanted_proposals'] and not counts['correct_supported_lost'])


def run():
    plan = read(RUN / 'plan.json')
    for path, digest in plan['files'].items():
        if sha(path) != digest:
            raise ValueError(f'Frozen evidence changed: {path}')
    event('running', status='running', model_calls=0)
    try:
        if time.time() >= plan['deadline'] or (ROOT / 'STOP').exists() or (RUN / 'STOP').exists():
            raise InterruptedError('Original deadline or STOP')
        reports = [compare(folder) for folder in PRIOR]
        result = dict(status='verified', phase='source-veto-diagnostic-closed', model_calls=0, optimizer_updates=0,
                      reports=reports, next_action='Keep automatic free-form routing gated on independent full-request verification.')
        if sum(item['requests'] for item in reports) != plan['max_cases'] or len(json.dumps(result)) > plan['max_artifact_bytes']:
            raise ValueError('Offline replay ceiling differs')
        write(RUN / 'research-closeout.json', result, new=True)
        summary = {k:v for k,v in result.items() if k != 'reports'}
        summary['panels'] = [{k:v for k,v in row.items() if k != 'changes'} for row in reports]
        event('closed', **summary, evidence_sha256=sha(RUN / 'research-closeout.json'))
        handoff(False, summary)
        print(json.dumps(summary), flush=True)
    except Exception as exc:
        result = dict(status='failed', phase='source-veto-diagnostic-failed', error=repr(exc),
                      next_action='Preserve the failed diagnostic and original evidence.')
        write(RUN / 'failure.json', dict(**result, traceback=traceback.format_exc()), new=True)
        event('closed', **result)
        handoff(False, result)
        raise


if __name__ == '__main__':
    commands = dict(prepare=prepare, run=run)
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        raise SystemExit('Use prepare or run')
    commands[sys.argv[1]]()
