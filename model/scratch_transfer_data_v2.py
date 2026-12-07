"""Prospective English-to-complete-QASM transfer corpus; no benchmark inputs."""
import collections,hashlib,json,math,random,shutil,sys,time
from pathlib import Path
import numpy as np
from qiskit import qasm2
from qiskit.quantum_info import Operator
from model.scratch_lengthen import PREFIX

ROOT=Path(__file__).resolve().parents[1];BASE=Path(r'F:\quantum-circuit-model-artifacts');OUT=BASE/'datasets'/'scratch-transfer-20261111-v2'
SEED=2026111104


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def matrix(n,ops):
 """Independent dense little-endian gate construction, without Qiskit."""
 u=np.eye(1<<n,dtype=complex)
 for gate,wires,angle in ops:
  if gate in ('cx','cz'):
   control,target=wires;g=np.eye(1<<n,dtype=complex)
   if gate=='cx':
    g[:]=0
    for k in range(1<<n):g[k^(1<<target) if (k>>control)&1 else k,k]=1
   else:
    for k in range(1<<n):
     if ((k>>control)&1) and ((k>>target)&1):g[k,k]=-1
  else:
   t=float(angle);c=math.cos(t/2);s=math.sin(t/2)
   small={'rx':np.array([[c,-1j*s],[-1j*s,c]]),'ry':np.array([[c,-s],[s,c]]),'rz':np.diag([np.exp(-1j*t/2),np.exp(1j*t/2)])}[gate]
   g=np.zeros((1<<n,1<<n),complex);wire=wires[0]
   for k in range(1<<n):
    for b in (0,1):g[(k&~(1<<wire))|(b<<wire),k]=small[b,(k>>wire)&1]
  u=g@u
 return u


def target(u,mapping,n):
 if not mapping:return u
 values=[]
 for outcome in range(1<<n):
  mask=np.zeros(1<<n)
  for k in range(1<<n):
   v=sum(((k>>q)&1)<<c for q,c in mapping)
   if v==outcome:mask[k]=1
  values.append(u.conj().T@(mask[:,None]*u))
 return np.asarray(values)


def specification(index):
 rng=random.Random(SEED+index);n=1+index%5;ops=[]
 for wire in range(n):ops.append(('ry',[wire],f'{rng.randrange(100001,2900000)/1000000:.6f}'))
 # Nontrivial rotations, off-grid decimal parameters and variable wire order.
 for j in range(4+rng.randrange(5)):
  if n>1 and j>0 and rng.random()<0.30:
   wires=rng.sample(range(n),2);ops.append((rng.choice(['cx','cz']),wires,None))
  else:
   angle=rng.randrange(-2999999,3000000)/1000000
   if abs(angle)<0.05:angle+=0.137219
   ops.append((rng.choice(['rx','ry','rz']),[rng.randrange(n)],f'{angle:.6f}'))
 mapping=[]
 if index%3==0:
  count=1+rng.randrange(n);qs=rng.sample(range(n),count);cs=rng.sample(range(n),count);mapping=sorted(zip(qs,cs))
  # Mix every measured wire so readout does not collapse to an untouched basis channel.
  for wire,_ in mapping:ops.append(('rx',[wire],f'{rng.randrange(100001,2900000)/1000000:.6f}'))
 return dict(n=n,ops=ops,mapping=mapping,classical=n if mapping else 0)


def qasm(spec):
 n=spec['n'];lines=['OPENQASM 2.0;','include "qelib1.inc";',f'qreg q[{n}];']
 if spec['classical']:lines.append(f'creg c[{spec["classical"]}];')
 for g,ws,a in spec['ops']:
  args=','.join(f'q[{w}]' for w in ws);lines.append(f'{g}({a}) {args};' if a is not None else f'{g} {args};')
 for q,c in spec['mapping']:lines.append(f'measure q[{q}] -> c[{c}];')
 return '\n'.join(lines)+'\n'


def description(spec,style):
 n=spec['n'];ops=[]
 for g,ws,a in spec['ops']:
  if a is not None:
   axis=g[-1].upper();ops.append(f'rotate qubit {ws[0]} about the {axis} axis by {a} radians' if style==0 else f'apply an {axis}-axis rotation of {a} radians to qubit {ws[0]}')
  elif g=='cx':ops.append(f'apply a controlled NOT with control qubit {ws[0]} and target qubit {ws[1]}')
  else:ops.append(f'apply controlled Z with control qubit {ws[0]} and target qubit {ws[1]}')
 intro=f'Use exactly {n} qubits, numbered from zero. Starting with an arbitrary quantum input, perform these operations in the stated order: '
 text=intro+'; then '.join(ops)+'. '
 if spec['mapping']:
  text+=f'Use exactly {n} classical bits, initially zero. After the operations, measure only '+', '.join(f'qubit {q} into classical bit {c}' for q,c in spec['mapping'])+'. Leave other qubits unmeasured. Match the resulting classical readout channel for arbitrary input. '
 else:text+='Use no classical bits or measurements. Match the entire quantum operation, up to one common global phase. '
 text+='Use rotations R_a(t)=exp(-i t Pauli_a/2). Return only a complete OpenQASM 2.0 program with the qelib1.inc library. No extra qubits or explanation.'
 if style==1:text=PREFIX+text
 return text


def build():
 if OUT.exists():raise FileExistsError('Dataset exists')
 if shutil.disk_usage(BASE).free<21*(1<<30):raise OSError('Free-space floor')
 OUT.mkdir(exist_ok=False);started=time.time();status=dict(status='running',started=started,seed=SEED,model_calls=0,optimizer_updates=0);counts=collections.Counter();fingerprints={};groups=set();max_error=0.;max_length=0
 try:
  with (OUT/'train.jsonl').open('x',encoding='utf8') as train,(OUT/'validation.jsonl').open('x',encoding='utf8') as dev:
   for i in range(6000):
    if time.time()-started>7200:raise TimeoutError('Preparation deadline')
    spec=specification(i);raw=qasm(spec);u=matrix(spec['n'],spec['ops']);c=qasm2.loads(raw,include_path=(),strict=True);pure=c.remove_final_measurements(inplace=False)
    observed=Operator(pure).data;error=float(np.max(np.abs(observed-u)));max_error=max(max_error,error)
    if error>1e-12:raise ValueError('Independent numerical implementation disagrees')
    value=target(u,spec['mapping'],spec['n']);contract='measurement' if spec['mapping'] else 'unitary'
    # Split by numerical behavior before making wording variants.
    flat=value.ravel().copy()
    if contract=='unitary':
     pivot=np.argmax(np.abs(flat));flat/=flat[pivot]/abs(flat[pivot])
    behavior=hashlib.sha256(np.round(np.stack([flat.real,flat.imag]),7).tobytes()+str((spec['n'],spec['mapping'],contract)).encode()).hexdigest()
    split='validation' if int(behavior[:8],16)%10==0 else 'train'
    if behavior in fingerprints:raise ValueError('Duplicate behavior; preserve preparation failure')
    fingerprints[behavior]=split;groups.add(behavior);counts[split+'_groups']+=1
    for style in range(2 if split=='train' else 1):
     prompt=description(spec,style);length=len(prompt.encode())+len(raw.encode())+3;max_length=max(max_length,length)
     if length>6144:raise ValueError('Example exceeds context')
     row=dict(id=digest([behavior,style]),group=behavior,family='explicit_readout' if spec['mapping'] else 'explicit_operations',contract=contract,prompt=prompt,reference=raw,source='scratch-transfer-generator-v1',split=split,spec=spec)
     stream=train if split=='train' else dev;stream.write(json.dumps(row,separators=(',',':'))+'\n');counts[split+'_rows']+=1
     counts[f'{split}_width_{spec["n"]}']+=1;counts[f'{split}_{contract}']+=1
     if spec['mapping'] and len(spec['mapping'])<spec['n']:counts[split+'_partial_rows']+=1
  status.update(status='numerically-qualified-awaiting-benchmark-audits',finished=time.time(),counts=dict(counts),groups=len(groups),maximum_numerical_error=max_error,max_example=max_length,limitations=['Synthetic procedural tasks; no model performance evidence.','Rounded behavior fingerprint is a split guard, not a proof against every near-equivalent target.','Benchmark exclusions, private structural/group review and final admission are still required.'])
 except BaseException as e:status.update(status='failed',finished=time.time(),error=repr(e));raise
 finally:(OUT/'preparation-status.json').write_text(json.dumps(status,indent=2)+'\n',encoding='utf8')
 print(json.dumps(status),flush=True)

if __name__=='__main__':build()
