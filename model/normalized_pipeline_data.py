"""Evaluator-owned targets and fixed request forms for a named pipeline pilot."""
import re


def user_request(spec, style):
    parts=[]
    for gate,wires,angle in spec['ops']:
        q=wires[0]
        if style==0:
            phrase=(f'a CNOT controlled by qubit {q} and targeting qubit {wires[1]}' if gate=='cx' else
                    f'an {gate[-1].upper()} rotation of {angle} radians on qubit {q}' if angle is not None else
                    f'a {"Hadamard" if gate=="h" else "Pauli X"} on qubit {q}')
        elif style==1:
            phrase=(f'target {wires[1]} is flipped with control {q} using CNOT' if gate=='cx' else
                    f'wire {q} gets R{gate[-1].upper()}({angle})' if angle is not None else
                    f'wire {q} gets {gate.upper()}')
        elif style==2:
            phrase=(f'Apply CNOT, with target qubit {wires[1]} and control qubit {q}' if gate=='cx' else
                    f'Rotate about {gate[-1].upper()} by {angle} radians on qubit {q}' if angle is not None else
                    f'Apply {"Hadamard" if gate=="h" else "Pauli X"} to qubit {q}')
        elif style==3:
            phrase=(f'CNOT(control={q}, target={wires[1]})' if gate=='cx' else
                    f'{gate.upper()}(angle={angle}, wire={q})' if angle is not None else
                    f'{gate.upper()}(wire={q})')
        elif style==4:
            phrase=(f'qubit {q} controls a NOT on qubit {wires[1]}' if gate=='cx' else
                    f'qubit {q} is rotated by {angle} radians around {gate[-1].upper()}' if angle is not None else
                    f'qubit {q} receives {"Hadamard" if gate=="h" else "Pauli X"}')
        elif style==5:
            phrase=(f'Run a CNOT from control wire {q} to target wire {wires[1]}' if gate=='cx' else
                    f'Run a rotation about {gate[-1].upper()} on wire {q}; its angle is {angle} radians' if angle is not None else
                    f'Run {"Hadamard" if gate=="h" else "Pauli X"} on wire {q}')
        else:raise ValueError('Unknown fixed request form')
        parts.append(phrase)
    n=spec['n']
    common=(f'There are exactly {n} qubits, indexed from 0 to {n-1}. Angles are radians, with R_a(t)=exp(-i*t*Pauli_a/2). '
            'The full operation must work on arbitrary inputs, leaving idle wires unchanged, up to one global phase. '
            'No additional qubits, classical bits or measurements. Return only the entire OpenQASM 2.0 program using qelib1.inc. ')
    if style==0:return common+'I want, in this order: '+'; followed by '.join(parts)+'.'
    if style==1:return 'Execute this chronological list: '+'; then '.join(parts)+'. '+common
    if style==2:return common+'\n'+'\n'.join(f'Step {i+1}: {p}.' for i,p in enumerate(parts))
    if style==3:return 'Operations in time order:\n'+'\n'.join(parts)+'\n'+common
    if style==4:return common+'The sequence is as follows: '+'; after that, '.join(parts)+'.'
    return 'Please preserve the following order: '+'; next, '.join(parts)+'. '+common


def parse_canonical(raw):
    """Evaluator only. Never called to alter/route a model's actual input/output."""
    from model.scratch_practical_data_v2 import description
    match=re.fullmatch(r'Use exactly ([234]) qubits numbered from zero\. For arbitrary quantum input, perform these operations chronologically: (.*?)\. Use no classical bits, measurements or extra qubits\. Preserve the entire operation including spectator qubits, up to one common global phase\. Rotations use R_a\(t\)=exp\(-i t Pauli_a/2\)\. Return only a complete OpenQASM 2\.0 program with qelib1\.inc; no explanation\.',raw.strip(),re.S)
    if not match:return None
    n=int(match[1]);ops=[]
    for phrase in match[2].split('; then '):
        one=re.fullmatch(r'apply (Pauli X|Hadamard) to qubit ([0-3])',phrase)
        rot=re.fullmatch(r'rotate qubit ([0-3]) about the ([XYZ]) axis by (-?\d+\.\d+) radians',phrase)
        cx=re.fullmatch(r'apply a controlled NOT with control qubit ([0-3]) and target qubit ([0-3])',phrase)
        if one:ops.append(('x' if one[1]=='Pauli X' else 'h',[int(one[2])],None))
        elif rot:ops.append(('r'+rot[2].lower(),[int(rot[1])],rot[3]))
        elif cx:ops.append(('cx',[int(cx[1]),int(cx[2])],None))
        else:return None
    if not 1<=len(ops)<=6 or any(q>=n for _,w,_ in ops for q in w) or any(g=='cx' and w[0]==w[1] for g,w,_ in ops):return None
    return dict(n=n,ops=ops,mapping=[],classical=0)


def specialist_requests(users,normalizations,controls):
    """Raw text forwarding, including malformed intermediate output; no repairs."""
    normalized={r['id']:r for r in normalizations}
    if len(normalized)!=len(normalizations) or set(normalized)!={r['id'] for r in users}:raise ValueError('Normalizer ID accounting differs')
    result=[dict(id='direct-'+r['id'],source_id=r['id'],condition='direct',prompt=r['prompt']) for r in users]
    result += [dict(id='pipeline-'+r['id'],source_id=r['id'],condition='pipeline',prompt=normalized[r['id']]['text']) for r in users]
    result += [dict(id='control-'+r['id'],source_id=r['id'],condition='canonical',prompt=r['prompt']) for r in controls]
    return result
