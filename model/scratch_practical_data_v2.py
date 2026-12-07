"""Bounded independent practical-circuit preparation; zero model calls."""
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np
from qiskit.quantum_info import Operator

from benchmark.capability import parse_raw
from model.run_io import save
from model.scratch_bpe import Codec
from model.scratch_lengthen import PREFIX
from model.scratch_short_data import qasm

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(r'F:\quantum-circuit-model-artifacts')
RUN = BASE / 'runs/qc-20261114-practical-data-002'
OUT = BASE / 'datasets/scratch-practical-candidate-20261114-v2'
TOKENIZER = BASE / 'datasets/scratch-tokenizer-20261112-v1/tokenizer.json'
TOKENIZER_SHA = '6b2628b4a574bb144dd7af6dc270cad9e9010d3ce8d611e1d0521a9673c7d82a'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def matrix(n, ops):
    """Independent dense little-endian construction; no Qiskit dependency here."""
    unitary = np.eye(1 << n, dtype=complex)
    for gate, wires, angle in ops:
        full = np.zeros_like(unitary)
        if gate == 'cx':
            control, target = wires
            for column in range(1 << n):
                row = column ^ (1 << target) if (column >> control) & 1 else column
                full[row, column] = 1
        else:
            if gate == 'x':
                small = np.array([[0, 1], [1, 0]], dtype=complex)
            elif gate == 'h':
                small = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
            else:
                theta = float(angle)
                c, s = math.cos(theta / 2), math.sin(theta / 2)
                small = {'rx': np.array([[c, -1j*s], [-1j*s, c]]),
                         'ry': np.array([[c, -s], [s, c]]),
                         'rz': np.diag([np.exp(-1j*theta/2), np.exp(1j*theta/2)])}[gate]
            wire = wires[0]
            for column in range(1 << n):
                for bit in (0, 1):
                    row = (column & ~(1 << wire)) | (bit << wire)
                    full[row, column] = small[bit, (column >> wire) & 1]
        unitary = full @ unitary
    return unitary


def behavior_key(n, unitary):
    flat = unitary.ravel().copy()
    pivot = np.flatnonzero(np.abs(flat) > 1e-10)[0]
    flat /= flat[pivot] / abs(flat[pivot])
    real, imag = np.round(flat.real, 9), np.round(flat.imag, 9)
    # Normalize signed zeros before hashing equivalent decompositions.
    real[real == 0] = 0.; imag[imag == 0] = 0.
    return hashlib.sha256(str(n).encode() + real.tobytes() + imag.tobytes()).hexdigest()


def validate_reference(spec, raw):
    expected = matrix(spec['n'], spec['ops'])
    circuit, pure, mapping = parse_raw(raw)
    error = float(np.max(np.abs(expected - Operator(pure).data)))
    if error > 1e-12 or circuit.num_qubits != spec['n'] or circuit.num_clbits or mapping:
        raise ValueError('Independent full matrix or target profile disagrees')
    return expected, error


def specification(rng, n, count):
    ops = []
    for _ in range(count):
        gate = rng.choice(('x', 'h', 'rx', 'ry', 'rz', 'cx'))
        if gate == 'cx':
            ops.append((gate, rng.sample(range(n), 2), None))
        elif gate in ('x', 'h'):
            ops.append((gate, [rng.randrange(n)], None))
        else:
            magnitude = rng.randrange(110001, 2900000)
            angle = magnitude * (-1 if rng.randrange(2) else 1)
            ops.append((gate, [rng.randrange(n)], f'{angle / 1000000:.6f}'))
    return dict(n=n, ops=ops, mapping=[], classical=0)


def description(spec, style):
    phrases = []
    for gate, wires, angle in spec['ops']:
        if gate == 'cx':
            phrase = (f'apply a controlled NOT with control qubit {wires[0]} and target qubit {wires[1]}'
                      if style != 1 else f'flip qubit {wires[1]} conditional on qubit {wires[0]} being one')
        elif gate in ('x', 'h'):
            name = 'Pauli X' if gate == 'x' else 'Hadamard'
            phrase = f'apply {name} to qubit {wires[0]}'
        else:
            axis = gate[-1].upper()
            phrase = (f'rotate qubit {wires[0]} about the {axis} axis by {angle} radians'
                      if style != 1 else f'apply an {axis}-axis rotation of {angle} radians to qubit {wires[0]}')
        phrases.append(phrase)
    text = (f'Use exactly {spec["n"]} qubits numbered from zero. For arbitrary quantum input, '
            'perform these operations chronologically: ' + '; then '.join(phrases) + '. '
            'Use no classical bits, measurements or extra qubits. Preserve the entire operation '
            'including spectator qubits, up to one common global phase. '
            'Rotations use R_a(t)=exp(-i t Pauli_a/2). '
            'Return only a complete OpenQASM 2.0 program with qelib1.inc; no explanation.')
    return PREFIX + text if style == 2 else text


def prepare():
    if RUN.exists() or OUT.exists():
        raise FileExistsError('Candidate already prepared; no overwrite')
    RUN.mkdir()
    now = time.time()
    files = [Path(__file__), ROOT/'model/scratch_short_data.py', ROOT/'model/scratch_lengthen.py',
             ROOT/'model/scratch_bpe.py', ROOT/'benchmark/capability.py', TOKENIZER,
             ROOT/'tests/test_scratch_practical_data_v2.py', ROOT/'scratch10-data-v2-cpu-tests.txt']
    plan = dict(id=RUN.name, kind='data-preparation', created=now, deadline=now+1800,
                max_seconds=1800, max_attempts=100000, groups_per_width_length=1000,
                widths=[2, 3, 4], gate_counts=[1, 2, 3, 4, 5, 6], seed=2026111410,
                max_groups=18000, artifact_bytes=1 << 30, output=str(OUT), model_calls=0,
                optimizer_updates=0, files={str(p): sha(p) for p in files},
                decision='Require all18000unique numerical groups, every strict-profile and independent matrix check passing, no truncated or difficulty-filtered rows. Admission is separate; candidate is not training-ready.')
    save(RUN/'plan.json', plan, new=True)
    with (ROOT/'ITERATIONS.jsonl').open('a', encoding='utf8') as stream:
        stream.write(json.dumps(dict(event='planned', status='prepared', recorded_at=now,
                                    plan=str(RUN/'plan.json'), **plan))+'\n')
    print(json.dumps(dict(plan=str(RUN/'plan.json'), deadline=plan['deadline'])), flush=True)


def execute():
    plan = json.loads((RUN/'plan.json').read_text())
    if OUT.exists() or (RUN/'status.json').exists():
        raise FileExistsError('Preserve existing preparation; no retry')
    for path, digest in plan['files'].items():
        if sha(path) != digest:
            raise ValueError('Frozen preparation source changed: '+path)
    start = time.time()
    state = dict(status='running', started=start, pid=os.getpid(), model_calls=0, optimizer_updates=0,
                 attempts=0, groups=0, duplicate_behaviors=0, max_numerical_error=0.,
                 max_prompt_tokens=0, max_target_tokens=0, max_causal_tokens=0, counts={})
    OUT.mkdir()
    save(RUN/'status.json', state, new=True)
    def check():
        if time.time() >= plan['deadline'] or state['attempts'] >= plan['max_attempts']:
            raise TimeoutError('Original preparation bound reached')
        if (RUN/'STOP').exists() or (ROOT/'STOP').exists():
            raise InterruptedError('STOP')
        if shutil.disk_usage(OUT).free < 21*(1 << 30):
            raise OSError('Artifact headroom / free-space floor')
    event = dict(event='running', id=plan['id'], kind=plan['kind'], status='running',
                 recorded_at=start, pid=os.getpid(), model_calls=0, optimizer_updates=0)
    with (ROOT/'ITERATIONS.jsonl').open('a', encoding='utf8') as stream:
        stream.write(json.dumps(event)+'\n')
    codec = Codec(TOKENIZER, TOKENIZER_SHA)
    rng = random.Random(plan['seed'])
    seen = set(); counts = collections.Counter()
    try:
        with (OUT/'train.jsonl').open('x', encoding='utf8') as train, \
                (OUT/'validation.jsonl').open('x', encoding='utf8') as validation, \
                (OUT/'duplicates.jsonl').open('x', encoding='utf8') as duplicates:
            for n in plan['widths']:
                for count in plan['gate_counts']:
                    accepted = 0
                    while accepted < plan['groups_per_width_length']:
                        check(); state['attempts'] += 1
                        spec = specification(rng, n, count)
                        raw = qasm(spec); expected, error = validate_reference(spec, raw)
                        state['max_numerical_error'] = max(error, state['max_numerical_error'])
                        behavior = behavior_key(n, expected)
                        if behavior in seen:
                            state['duplicate_behaviors'] += 1
                            duplicates.write(json.dumps(dict(attempt=state['attempts'], group=behavior, spec=spec))+'\n')
                            continue
                        seen.add(behavior); accepted += 1; state['groups'] += 1
                        split = 'validation' if int(behavior[:8], 16) % 10 == 0 else 'train'
                        counts[f'{split}_groups'] += 1; counts[f'{split}_width{n}_gates{count}'] += 1
                        styles = [int(behavior[8:16], 16) % 3] if split == 'validation' else range(3)
                        for style in styles:
                            prompt = description(spec, style)
                            x, y = codec.encode_example(prompt, raw)
                            state['max_prompt_tokens'] = max(len(x), state['max_prompt_tokens'])
                            state['max_target_tokens'] = max(len(y), state['max_target_tokens'])
                            state['max_causal_tokens'] = max(len(x)+len(y), state['max_causal_tokens'])
                            row = dict(id='pc10-'+sha_bytes([behavior, style]), group='pc10-'+behavior,
                                       family='practical_explicit_unitary', contract='unitary', split=split,
                                       prompt=prompt, reference=raw, spec=spec, prompt_style=style,
                                       source='scratch-practical-generator-20261114-v2')
                            stream = validation if split == 'validation' else train
                            stream.write(json.dumps(row, separators=(',', ':'))+'\n')
                            counts[split+'_rows'] += 1
                        if state['groups'] % 1000 == 0:
                            state['counts'] = dict(counts); save(RUN/'status.json', state)
                    for stream in (train, validation, duplicates):
                        stream.flush(); os.fsync(stream.fileno())
        state.update(status='qualified-candidate-awaiting-admission', finished=time.time(), counts=dict(counts),
                     files={name: sha(OUT/name) for name in ('train.jsonl', 'validation.jsonl', 'duplicates.jsonl')})
        if state['groups'] != plan['max_groups']:
            raise ValueError('Candidate group count differs')
        if sum(p.stat().st_size for p in OUT.iterdir() if p.is_file()) > plan['artifact_bytes']:
            raise OSError('Artifact ceiling exceeded')
    except BaseException as error:
        state.update(status='failed', finished=time.time(), error=repr(error)); raise
    finally:
        save(RUN/'status.json', state)
        save(OUT/'preparation-status.json', state, new=True)
        with (ROOT/'ITERATIONS.jsonl').open('a', encoding='utf8') as stream:
            stream.write(json.dumps(dict(event='closed', id=plan['id'], kind=plan['kind'],
                                        status=state['status'], recorded_at=time.time(), evidence=str(OUT/'preparation-status.json'),
                                        **{k: state[k] for k in ('model_calls', 'optimizer_updates', 'groups', 'attempts', 'duplicate_behaviors')}))+'\n')
    print(json.dumps(state), flush=True)


def sha_bytes(value):
    return hashlib.sha256(json.dumps(value, separators=(',', ':')).encode()).hexdigest()


if __name__ == '__main__':
    {'prepare': prepare, 'execute': execute}[sys.argv[1]]()
