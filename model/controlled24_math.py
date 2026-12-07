"""Training-data semantics only; never invoked by model inference."""
import hashlib
import json
import math
import numpy as np
from qiskit.quantum_info import Operator
from benchmark.capability import parse_raw
from model.numerical_data21 import angle_value
from model.scratch_practical_data_v2 import matrix as local_matrix, behavior_key
from model.scratch_wording_data import PORTABLE, CONVENTIONS, UNITARY, LIMITS

FAMILIES=('conditional_x','conditional_phase','conditional_rz','toffoli')


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def validate(s):
    n=s['n'];controls=s['controls'];values=s['values'];target=s['target'];family=s['family']
    if family not in FAMILIES or n not in range(2,6) or len(controls)!=(2 if family=='toffoli' else 1):raise ValueError('Controlled family/width/arity differs')
    if len(values)!=len(controls) or any(v not in (0,1) for v in values):raise ValueError('Explicit binary control values required')
    if len(set(controls+[target]))!=len(controls)+1 or any(w not in range(n) for w in controls+[target]):raise ValueError('Distinct valid wires required')
    if controls!=sorted(controls):raise ValueError('Canonical ordered controls required before aliases')
    if family in ('conditional_phase','conditional_rz'):
        if not .1<=abs(angle_value(s['angle']))<=2.9:raise ValueError('Finite nonzero training angle required')
    elif s['angle'] is not None:raise ValueError('Nonparametric gate takes no angle')
    for name in ('pre','post'):
        if s[name] is not None and (s[name][0] not in range(n) or not .1<=abs(angle_value(s[name][1]))<=2.9):raise ValueError('Explicit local context differs')


def expected(s):
    """Independent basis-column controlled action with arbitrary coherent inputs."""
    validate(s);n=s['n'];u=np.zeros((1<<n,1<<n),dtype=complex)
    theta=angle_value(s['angle']) if s['angle'] is not None else None
    for column in range(1<<n):
        active=all(((column>>c)&1)==v for c,v in zip(s['controls'],s['values']));row=column;phase=1.
        if active:
            if s['family'] in ('conditional_x','toffoli'):row^=1<<s['target']
            elif s['family']=='conditional_phase':phase=np.exp(1j*theta) if (column>>s['target'])&1 else 1.
            else:phase=np.exp((1j if (column>>s['target'])&1 else -1j)*theta/2)
        u[row,column]=phase
    if s['pre'] is not None:u=u@local_matrix(n,[('ry',[s['pre'][0]],angle_value(s['pre'][1]))])
    if s['post'] is not None:u=local_matrix(n,[('rz',[s['post'][0]],angle_value(s['post'][1]))])@u
    return u


def reference(s):
    validate(s);lines=['OPENQASM 2.0;','include "qelib1.inc";',f"qreg q[{s['n']}];"]
    if s['pre'] is not None:lines.append(f"ry({s['pre'][1]}) q[{s['pre'][0]}];")
    negative=[c for c,v in zip(s['controls'],s['values']) if v==0]
    lines += [f'x q[{c}];' for c in negative]
    gate=dict(conditional_x='cx',conditional_phase='cu1',conditional_rz='crz',toffoli='ccx')[s['family']]
    head=gate+(f"({s['angle']})" if s['angle'] is not None else '')
    lines.append(head+' '+','.join(f'q[{w}]' for w in s['controls']+[s['target']])+';')
    lines += [f'x q[{c}];' for c in reversed(negative)]
    if s['post'] is not None:lines.append(f"rz({s['post'][1]}) q[{s['post'][0]}];")
    return '\n'.join(lines)+'\n'


def qualify(s):
    raw=reference(s);target=expected(s);c,pure,mapping=parse_raw(raw)
    error=float(np.max(np.abs(target-Operator(pure).data)))
    if c.num_qubits!=s['n'] or c.num_clbits or mapping or error>1e-12:raise ValueError('Independent whole-matrix/portable reference disagreement')
    return raw,target,error,behavior_key(s['n'],target)


def request(s,style,heldout=False):
    validate(s)
    if style not in (0,1,2):raise ValueError('Three declared English forms only')
    condition=' and '.join(f"qubit {c} has value {v}" for c,v in zip(s['controls'],s['values']))
    if style==1:
        condition=' and '.join(f"bit {c} = {v}" for c,v in zip(s['controls'],s['values']))
        if s['family'] in ('conditional_x','toffoli'):
            action=f"On computational basis states, flip bit {s['target']} exactly when {condition}; keep every other bit unchanged. "
        elif s['family']=='conditional_phase':
            action=f"On computational basis states, multiply the amplitude by exp(i*({s['angle']})) exactly when {condition} and bit {s['target']} = 1; all other amplitudes are unchanged. "
        else:
            action=f"On computational basis states for which {condition}, multiply the amplitude by exp(-i*({s['angle']})/2) if bit {s['target']} = 0 and exp(i*({s['angle']})/2) if bit {s['target']} = 1. For other states use amplitude multiplier 1. "
    elif s['family'] in ('conditional_x','toffoli'):
        action=f"Flip qubit {s['target']} if and only if {condition}. Preserve all control qubits. "
    elif s['family']=='conditional_phase':
        action=f"Apply a phase exp(i*({s['angle']})) only to basis amplitudes where {condition} and qubit {s['target']} has value 1. Leave all other basis amplitudes unchanged. "
    else:
        action=f"Rotate qubit {s['target']} about Z by {s['angle']} radians if and only if {condition}; otherwise perform identity. Preserve the control qubit. "
    pre='' if s['pre'] is None else f"First rotate qubit {s['pre'][0]} about Y by {s['pre'][1]} radians. "
    post='' if s['post'] is None else f"After that conditional action, rotate qubit {s['post'][0]} about Z by {s['post'][1]} radians. "
    intro=('Please return one complete OpenQASM 2.0 program using qelib1.inc, with no surrounding prose. ' if heldout else 'Return only a complete OpenQASM 2.0 program using qelib1.inc. ')
    scope=f"Use exactly {s['n']} qubits. "
    if style==2:return intro+pre+action+post+scope+CONVENTIONS+UNITARY+LIMITS
    return intro+(PORTABLE if style==0 else '')+scope+CONVENTIONS+pre+action+post+UNITARY+LIMITS
