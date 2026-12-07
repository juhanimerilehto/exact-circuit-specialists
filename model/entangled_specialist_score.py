"""Full-denominator raw-circuit scores; never generate, extract or repair."""
from collections import defaultdict

from benchmark.capability import assess


def totals(cases):
    groups=defaultdict(list)
    for c in cases:groups[c['group']].append(c['correct'])
    return dict(total=len(cases),correct=sum(c['correct'] for c in cases),
                syntax_valid=sum(c['syntax_valid'] for c in cases),resources_valid=sum(c['constraints_valid'] for c in cases),
                missing=sum(c['missing'] for c in cases),groups=len(groups),all_views_correct=sum(all(v) for v in groups.values()))


def score(material,targets,predictions):
    expected={r['id'] for r in material};byid={r['id']:r for r in predictions}
    if len(expected)!=len(material) or len(byid)!=len(predictions) or set(byid)-expected:
        raise ValueError('Unique fixed task IDs and one first response required')
    cases=[]
    for row in material:
        pred=byid.get(row['id']);raw=pred['circuit'] if pred else ''
        verdict=assess(dict(id=row['id'],contract='state',spec=dict(n=row['spec']['n'],classical=0,mapping=[])),targets[row['id']],raw)
        if pred and (pred.get('error') or pred.get('invalid_encoding')):verdict['correct']=False
        cases.append(dict(id=row['id'],group=row['group'],style=row['style'],features=row['features'],missing=pred is None,**verdict))
    cohorts={}
    for feature in ('width','active','spectators','phase_kind','negative','nonuniform_branches','noncontiguous'):
        for value in sorted({str(c['features'][feature]) for c in cases}):
            cohorts[feature+':'+value]=totals([c for c in cases if str(c['features'][feature])==value])
    return dict(schema='entangled-specialist-raw-score-v1',**totals(cases),by_style={str(s):totals([c for c in cases if c['style']==s]) for s in sorted({c['style'] for c in cases})},cohorts=cohorts,cases=cases,
                limitation='Correlated synthetic wording pairs/groups; full raw state preparation, not arbitrary-input unitary or real-user certification.')


def development_gate(result):
    return (result['total']==800 and result['groups']==200 and result['correct']>=796 and result['all_views_correct']>=198
            and len(result['by_style'])==4 and all(v['total']==200 and v['correct']>=198 for v in result['by_style'].values())
            and all(result['cohorts']['width:'+str(n)]['total']==200 and result['cohorts']['width:'+str(n)]['correct']>=198 for n in range(2,6))
            and all(v['correct']>=.98*v['total'] for v in result['cohorts'].values()) and result['missing']==0)


def confirmation_gate(result):
    return (result['total']==800 and result['correct']==800 and result['groups']==400
            and result['all_views_correct']==400 and result['missing']==0)


def paired(left,right):
    a={c['id']:c for c in left['cases']};b={c['id']:c for c in right['cases']}
    if set(a)!=set(b):raise ValueError('Paired cases differ')
    return dict(gains=[k for k in a if not a[k]['correct'] and b[k]['correct']],losses=[k for k in a if a[k]['correct'] and not b[k]['correct']])
