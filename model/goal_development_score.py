"""Raw complete-circuit development scores with explicit family/group weighting."""
from collections import defaultdict
from model.scratch_semantic_inference import score_targets


def group_totals(cases):
    groups = defaultdict(list)
    for case in cases:
        groups[case['group']].append(bool(case['correct']))
    return dict(total=len(cases), groups=len(groups), correct=sum(c['correct'] for c in cases),
        group_mean_accuracy=sum(sum(v) / len(v) for v in groups.values()) / len(groups) if groups else None,
        syntax_valid=sum(c['syntax_valid'] for c in cases), constraints_valid=sum(c['constraints_valid'] for c in cases),
        missing=sum(c['missing'] for c in cases))


def score(tasks, bank, predictions):
    if not tasks or any(not isinstance(t.get('family'), str) for t in tasks):
        raise ValueError('Nonempty family-tagged evaluator tasks required')
    result = score_targets([dict(t, cohort=t['family']) for t in tasks], bank, predictions)
    families = result.pop('by_cohort')
    for case in result['cases']:
        case['family'] = case.pop('cohort')
    result.update(schema='mathematical-goal-development-raw-v1', by_family=families,
        by_contract={key: group_totals([c for c in result['cases'] if c['contract'] == key])
                     for key in sorted({c['contract'] for c in result['cases']})},
        family_macro_group_accuracy=sum(v['group_mean_accuracy'] for v in families.values()) / len(families),
        minimum_family_group_accuracy=min(v['group_mean_accuracy'] for v in families.values()),
        limitation='Consumed source-development cores; correlated aliases/conditions. Family-macro means equal family weights after averaging aliases within behavior groups. Not broad/private accuracy.')
    return result


def goal_already_demonstrated(result):
    return result['family_macro_group_accuracy'] >= .8 and result['minimum_family_group_accuracy'] >= .5
