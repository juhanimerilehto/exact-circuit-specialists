"""Raw evaluation of synthetic validation prompts; not a capability benchmark."""
from collections import Counter
from benchmark.capability import assess
from model.scratch_transfer_data_v2 import matrix,target

def score(rows,predictions):
 byid={p['id']:p for p in predictions}
 if len(byid)!=len(predictions) or set(byid)-{r['id'] for r in rows}:raise ValueError('Unknown or duplicate prediction')
 cases=[];bywidth={};bycontract={}
 for row in rows:
  spec=row['spec'];n=spec['n'];u=matrix(n,spec['ops']);expected=target(u,spec['mapping'],n);p=byid.get(row['id']);raw=p['circuit'] if p else ''
  t=dict(contract=row['contract'],spec=dict(n=n,classical=spec['classical'],mapping=spec['mapping']))
  verdict=assess(t,expected,raw)
  if p and p.get('error'):verdict.update(correct=False,reason='Operational error')
  case=dict(id=row['id'],width=n,contract=row['contract'],missing=p is None,**verdict);cases.append(case)
 for label,bucket in [('width',bywidth),('contract',bycontract)]:
  for value in sorted({str(c[label]) for c in cases}):
   subset=[c for c in cases if str(c[label])==value];bucket[value]=dict(total=len(subset),correct=sum(c['correct'] for c in subset))
 return dict(schema='synthetic-transfer-validation-score-v1',total=len(rows),correct=sum(c['correct'] for c in cases),syntax_valid=sum(c['syntax_valid'] for c in cases),constraints_valid=sum(c['constraints_valid'] for c in cases),missing=sum(c['missing'] for c in cases),operational_errors=sum(bool(p.get('error')) for p in predictions),by_width=bywidth,by_contract=bycontract,cases=cases,limitation='Generated held-out semantic groups from the same procedural recipe; not independent user requests or private confirmation.')
