"""Score all raw focused requests; no output repair or reference model input."""
from collections import Counter
import math

from benchmark.capability import assess
from model.scratch_practical_data_v2 import matrix


def score(rows, predictions):
    references = {row['id']: row for row in rows}
    byid = {row['id']: row for row in predictions}
    if (len(references) != len(rows) or len({row['group'] for row in rows}) != len(rows)
            or len(byid) != len(predictions) or set(byid) - set(references)):
        raise ValueError('Unknown or duplicate focused IDs')
    cases = []
    for row in rows:
        spec = row['spec']
        prediction = byid.get(row['id'])
        task = dict(contract='unitary', spec=dict(n=spec['n'], classical=0, mapping=[]))
        verdict = assess(task, matrix(spec['n'], spec['ops']), prediction['circuit'] if prediction else '')
        if prediction and (prediction.get('error') or prediction.get('invalid_encoding')):
            verdict.update(correct=False, reason='Operational error or invalid native encoding')
        cases.append(dict(id=row['id'], group=row['group'], width=spec['n'],
                          gate_count=len(spec['ops']), prompt_style=row['prompt_style'],
                          missing=prediction is None, **verdict))
    breakdowns = {}
    for field in ('width', 'gate_count', 'prompt_style'):
        breakdowns[field] = {}
        for value in sorted({case[field] for case in cases}):
            subset = [case for case in cases if case[field] == value]
            breakdowns[field][str(value)] = dict(total=len(subset), correct=sum(case['correct'] for case in subset))
    result = dict(schema='practical-focused-validation-score-v1', total=len(rows),
                  correct=sum(case['correct'] for case in cases),
                  syntax_valid=sum(case['syntax_valid'] for case in cases),
                  constraints_valid=sum(case['constraints_valid'] for case in cases),
                  missing=sum(case['missing'] for case in cases),
                  operational_errors=sum(bool(p.get('error')) for p in predictions),
                  by=breakdowns, cases=cases,
                  reason_counts=dict(Counter(case.get('reason', 'correct') for case in cases)),
                  limitation='Held-out numerical groups and wording from the same synthetic procedural recipe; development evidence, not independent user requests or broad/private accuracy.')
    result['focused_competence_milestone'] = (
        result['total'] > 0 and not result['missing'] and not result['operational_errors']
        and result['correct'] >= math.ceil(.9 * result['total'])
        and all(cell['correct'] >= math.ceil(.8 * cell['total'])
                for field in ('width', 'gate_count') for cell in breakdowns[field].values()))
    return result
