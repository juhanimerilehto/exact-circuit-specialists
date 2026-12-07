"""Materialize fully specified real product-state requests and complete circuits."""

from collections import Counter
import hashlib
import itertools
import math
from pathlib import Path
import random
import re

import numpy as np

from model.normalized_pipeline_001 import BASE, ROOT, emit, rows, sha
from model.scratch_practical_gpt import training_example

TOKENIZER = BASE / 'datasets/scratch-tokenizer-20261112-v1/tokenizer.json'
TOKENIZER_SHA = '6b2628b4a574bb144dd7af6dc270cad9e9010d3ce8d611e1d0521a9673c7d82a'
PRIVATE = BASE / 'holdouts/circuit-confirmation-v1-r2'
PUBLIC = ROOT / 'benchmark/releases/capability-v1'
COMPACT = ROOT / 'benchmark/releases/compact-v1'
SPLITS = {'train': (1241, 12800, range(4)), 'comparison': (1242, 200, (0, 2)),
          'fresh': (1243, 200, (4, 5))}
HEADER = 'OPENQASM 2.0;\ninclude "qelib1.inc";\n'
SUFFIX = (' Return the complete OpenQASM 2.0 circuit with qelib1.inc. '
          'Use only the stated qubits and no classical bits or measurements.')


def targets(angles):
    # Product in q[n-1] ... q[0] tensor order, matching the simulator.
    value = np.array([1.0])
    for angle in reversed(angles):
        half = angle / 2_000_000
        value = np.kron(value, [math.cos(half), math.sin(half)])
    return value


def render(angles, order, form):
    n = len(angles)
    values = [(q, f'{angles[q] / 1_000_000:.6f}') for q in order]
    definition = 'The one-wire state for theta is cos(theta/2)|0> + sin(theta/2)|1>.'
    if form == 0:
        assignments = '; '.join(f'q[{q}]: theta={v}' for q, v in values)
        body = f'Prepare a real product state on exactly {n} qubits initialized to zero. {definition} Angles in radians: {assignments}.'
    elif form == 1:
        assignments = ' '.join(f'Wire {q} takes {v} radians.' for q, v in values)
        body = f'Begin with {n} zero qubits. {assignments} {definition} Prepare the tensor product of the given states.'
    elif form == 2:
        assignments = ', '.join(f'(q{q}, {v})' for q, v in values)
        body = f'Use {n} qubits from |0> on every wire. The (wire, theta in radians) pairs are {assignments}. {definition} Prepare these states independently.'
    elif form == 3:
        assignments = ' '.join(f'Target for q[{q}]: {v} rad.' for q, v in values)
        body = f'From the all-zero input on {n} qubits, prepare the following real local states. {definition} {assignments}'
    elif form == 4:
        assignments = ' '.join(f'For qubit {q}, substitute {v} radians for t.' for q, v in values)
        body = (f'I need a separable state on exactly {n} qubits, initially all zero. '
                'On each wire the amplitudes of |0> and |1> should be cos(t/2) and sin(t/2), respectively. '
                f'{assignments}')
    elif form == 5:
        assignments = ' / '.join(f'{v} radians belongs to wire {q}' for q, v in values)
        body = (f'Allocate {n} zero-initialized qubits. Angle assignment: {assignments}. '
                'An assigned angle a means cos(a/2) on the zero component and sin(a/2) on the one component. '
                'The final state is the product of all the specified wire states.')
    else:
        raise ValueError(f'Unknown request form {form}')
    return body + SUFFIX


def readback(prompt, form):
    number = r'(-?\d+\.\d{6})'
    patterns = [rf'q\[(\d+)\]: theta={number}', rf'Wire (\d+) takes {number} radians',
                rf'\(q(\d+), {number}\)', rf'Target for q\[(\d+)\]: {number} rad',
                rf'For qubit (\d+), substitute {number} radians', rf'{number} radians belongs to wire (\d+)']
    pairs = re.findall(patterns[form], prompt)
    if form == 5:
        pairs = [(q, value) for value, q in pairs]
    return tuple((int(q), round(float(value) * 1_000_000)) for q, value in pairs)


def group_angles(rng, index):
    width = 2 + index % 2
    cohort = (index // 2) % 4
    multiplier = -1 if index // 8 % 2 else 1
    pattern = ((1, -1, 1), (0, -1, 1), (1, 1, 1), (-1, 0, -1))[cohort]
    signs = [multiplier * sign for sign in pattern[:width]]
    rng.shuffle(signs)
    if index // 8 % 2 == 0 and cohort == 0:
        # Equal magnitudes on different wires isolate sign and wire swaps.
        magnitude = rng.randint(110001, 2899999)
        return tuple(sign * magnitude for sign in signs)
    return tuple(sign * rng.randint(110001, 2899999) if sign else 0 for sign in signs)


def materialize(directory, codec, check):
    from benchmark.capability import assess
    from benchmark.confirmation import load
    from benchmark.confirmation_overlap import BehaviorIndex, audit

    load(PRIVATE, reviewed=True)
    selectors = []
    for release in (PUBLIC, COMPACT, PRIVATE):
        with np.load(release / 'targets.npz', allow_pickle=False) as bank:
            selectors.append(BehaviorIndex(list(rows(release / 'tasks.jsonl')), bank))

    seen = set()
    all_prompts = set()
    training = []
    stats = Counter()
    maximum = 0
    # Reserve the two evaluation banks before drawing training states or training text.
    for split in ('fresh', 'comparison', 'train'):
        seed, count, forms = SPLITS[split]
        rng = random.Random(seed)
        selected = []
        bank = {}
        for index in range(count):
            check()
            for _ in range(32):
                angles = group_angles(rng, index)
                if angles in seen:
                    continue
                n = len(angles)
                reference = HEADER + f'qreg q[{n}];\n' + ''.join(
                    f'ry({angle / 1_000_000:.6f}) q[{q}];\n' for q, angle in enumerate(angles) if angle)
                checks = [selector.matches(reference) for selector in selectors]
                if any(reason.startswith('unsupported') for reason, _ in checks):
                    raise ValueError('Protected behavior check could not parse a generated reference')
                if not any(hits for _, hits in checks):
                    break
            else:
                raise ValueError('Bounded draw budget exhausted for a requested group')
            seen.add(angles)
            group = 'real-product-' + hashlib.sha256(str(angles).encode()).hexdigest()
            desired = targets(angles)
            task = dict(contract='state', spec=dict(n=n, classical=0, mapping=[]))
            if not assess(task, desired, reference)['correct']:
                raise ValueError('Analytic target differs from simulated reference')
            orders = list(itertools.permutations(range(n)))
            rng.shuffle(orders)
            for offset, form in enumerate(forms):
                order = orders[offset % len(orders)]
                prompt = render(angles, order, form)
                if prompt in all_prompts or readback(prompt, form) != tuple((q, angles[q]) for q in order):
                    raise ValueError('Prompt duplicated or changed angle, sign or wire')
                all_prompts.add(prompt)
                row = dict(id=f'{group}-form{form}', group=group, prompt=prompt, style=form, **task,
                           features=dict(width=n, zero=0 in angles, mixed_signs=min(angles) < 0 < max(angles),
                                         shuffled=order != tuple(range(n))))
                if split == 'train':
                    ids, labels = training_example(codec, prompt, reference)
                    maximum = max(maximum, len(ids))
                    stats['supervised_tokens'] += sum(label != -100 for label in labels)
                    row['reference'] = reference
                else:
                    codec.encode_prompt(prompt)
                    bank[row['id']] = desired
                selected.append(row)
            stats[split + '_groups'] += 1
        if split == 'train':
            training = selected
            emit(directory / 'train.jsonl', training)
            schedule = [row['id'] for row in training]
            random.Random(1244).shuffle(schedule)
            emit(directory / 'schedule.jsonl', (dict(id=key) for key in schedule))
        else:
            path = directory / split
            path.mkdir()
            emit(path / 'tasks.jsonl', selected)
            emit(path / 'prompts.jsonl', (dict(id=row['id'], prompt=row['prompt']) for row in selected))
            np.savez_compressed(path / 'targets.npz', **bank)
    check()
    receipt = audit(PRIVATE, [dict(name='real-product-train', path=directory / 'train.jsonl')])
    if receipt['all_matching_cases'] or sum(source['rows'] for source in receipt['sources']) != len(training):
        raise ValueError('Full training corpus did not pass private overlap audit')
    check()
    return dict(stats, train_rows=len(training), maximum_complete_tokens=maximum,
                benchmark_views='comparison forms 0/2; independently drafted synthetic fresh forms 4/5',
                private_overlap=receipt, private_manifest_sha256=sha(PRIVATE / 'manifest.json'),
                private_review_sha256=sha(PRIVATE / 'review.json'), model_calls=0)
