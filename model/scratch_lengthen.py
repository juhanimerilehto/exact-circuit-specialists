"""Materialize a deterministic, group-level long-request training mixture."""
import hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=Path(r'F:\quantum-circuit-model-artifacts')
SRC=BASE/'datasets'/'scratch-20261108-v1'
OUT=BASE/'datasets'/'scratch-20261111-length-v1'
HOLD=BASE/'holdouts'/'circuit-confirmation-v1-r2'
EXPECTED_TRAIN='564a85e88cd84bc05848e3b790555d014b7f68f5307a591651051802cf21b771'
EXPECTED_DEV='3ca590c05e7fa35c68909d5b5fd9ade58783cb4e3eba7250abaeb7aec0c58a6b'
PREFIX=('Please write a complete OpenQASM 2.0 program that implements the quantum request below. '
        'Treat the request as a precise specification of the required operation or prepared state. '
        'Pay attention to the stated number of qubits and classical bits, the roles of the wires, '
        'the order of operations, controls, phases, and numerical angles. Use the conventions '
        'and measurement requirements given in the request. The program should carry out the '
        'whole requested behavior, including any necessary register declarations and library '
        'include. Return only the program text, without explanations, examples, markdown fences, '
        'or surrounding commentary. Do not leave any part of the requested circuit unfinished. '
        'The complete request follows:\n')


def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()


def selected(group):
 return hashlib.sha256(('scratch-length-v1:'+group).encode()).digest()[0]<128


def main():
 if OUT.exists():raise FileExistsError('Dataset already exists; no overwrite')
 if OUT.resolve().is_relative_to(ROOT) or shutil.disk_usage(BASE).free<21*(1<<30):raise OSError('External path or free-space floor')
 if sha(SRC/'train.jsonl')!=EXPECTED_TRAIN or sha(SRC/'validation.jsonl')!=EXPECTED_DEV:raise ValueError('Source identity mismatch')
 if sha(HOLD/'manifest.json')!='12e0947c160ef24ce3f89df97cebad441726a4b5383543907609125d23a244d8':raise ValueError('Holdout identity mismatch')
 exclusions=[]
 for release in ('capability-v1','compact-v1'):
  rows=json.loads((ROOT/'benchmark'/'releases'/release/'training-exclusion.json').read_text())
  exclusions.append(({r['id'] for r in rows},{r['group'] for r in rows},{r['normalized_prompt_sha256'] for r in rows}))
 OUT.mkdir(parents=False,exist_ok=False);status=dict(status='in_progress',started=time.time(),model_calls=0,optimizer_updates=0)
 try:
  save=OUT/'train.jsonl';count=changed=0;ids=set();groups={};lengths=[];total_lengths=[]
  with (SRC/'train.jsonl').open(encoding='utf-8-sig') as src,save.open('x',encoding='utf8',newline='\n') as dest:
   for line in src:
    if count%1000==0 and time.time()-status['started']>7200:raise TimeoutError('Preparation deadline reached')
    if count%1000==0 and dest.tell()>1<<30:raise OSError('Artifact-byte limit exceeded')
    row=json.loads(line);rid=row['id'];group=row['group'];prompt=row['prompt'];answer=row['reference']
    if rid in ids:raise ValueError('Duplicate source ID')
    ids.add(rid);choice=selected(group)
    if group in groups and groups[group]!=choice:raise ValueError('Inconsistent group')
    groups[group]=choice
    if choice:row['prompt']=PREFIX+prompt;changed+=1
    if row['reference']!=answer or not row['prompt'].endswith(prompt):raise ValueError('Mutation beyond prompt')
    n=len(row['prompt'].encode());total=n+len(answer.encode())+3
    if total>6144:raise ValueError('Example exceeds unchanged context')
    h=hashlib.sha256(' '.join(row['prompt'].split()).casefold().encode()).hexdigest()
    if any(rid in x or group in y or h in z for x,y,z in exclusions):raise ValueError('Protected development example')
    dest.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n');count+=1;lengths.append(n);total_lengths.append(total)
   dest.flush();os.fsync(dest.fileno())
  if count!=124769 or len(groups)!=20529:raise ValueError('Unexpected input counts')
  with (SRC/'validation.jsonl').open('rb') as src,(OUT/'validation.jsonl').open('xb') as dst:shutil.copyfileobj(src,dst,4<<20);dst.flush();os.fsync(dst.fileno())
  if sha(SRC/'train.jsonl')!=EXPECTED_TRAIN or sha(SRC/'validation.jsonl')!=EXPECTED_DEV or sha(OUT/'validation.jsonl')!=EXPECTED_DEV:raise ValueError('Source changed')
  sources=[dict(name='train',path=str(save),sha256=sha(save)),dict(name='validation',path=str(OUT/'validation.jsonl'),sha256=EXPECTED_DEV)]
  (OUT/'sources.json').write_text(json.dumps(sources,indent=2)+'\n',encoding='utf8')
  cmd=[sys.executable,'-B','-m','benchmark.confirmation_overlap','--release',str(HOLD),'--sources',str(OUT/'sources.json'),'--output',str(OUT/'confirmation-overlap.json'),'--admit-training']
  with (OUT/'audit-stdout.txt').open('x',encoding='utf8') as stdout,(OUT/'audit-stderr.txt').open('x',encoding='utf8') as stderr:
   result=subprocess.run(cmd,cwd=ROOT,stdout=stdout,stderr=stderr,timeout=3600,check=False)
  if result.returncode:raise RuntimeError('Admission audit failed: '+str(result.returncode))
  lengths.sort();total_lengths.sort()
  status.update(status='completed',finished=time.time(),source_train_sha256=EXPECTED_TRAIN,train_sha256=sources[0]['sha256'],validation_sha256=EXPECTED_DEV,
                audit_sha256=sha(OUT/'confirmation-overlap.json'),rows=count,changed_rows=changed,groups=len(groups),changed_groups=sum(groups.values()),
                prefix_sha256=hashlib.sha256(PREFIX.encode()).hexdigest(),prefix_bytes=len(PREFIX.encode()),
                prompt_min=lengths[0],prompt_median=lengths[len(lengths)//2],prompt_max=lengths[-1],max_example=total_lengths[-1],
                semantic_note='Original requests and circuits retained; deterministic group-level generic English prefix only; no benchmark examples or circuit scaffold.')
 except BaseException as e:
  status.update(status='failed',finished=time.time(),error=repr(e));raise
 finally:(OUT/'preparation-status.json').write_text(json.dumps(status,indent=2)+'\n',encoding='utf8')
 print(json.dumps(status),flush=True)

if __name__=='__main__':main()
