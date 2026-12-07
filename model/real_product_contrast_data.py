"""Real product-state contrast pairs and independently phrased frozen requests."""

from collections import Counter
import hashlib
import itertools
import random
import re

import numpy as np

from benchmark.capability import assess
from benchmark.confirmation import load
from benchmark.confirmation_overlap import BehaviorIndex, audit
from model.normalized_pipeline_001 import emit, rows, sha
from model.real_product_data import COMPACT, HEADER, PRIVATE, PUBLIC, group_angles, readback, render, targets
from model.scratch_practical_gpt import training_example


def angles_from(row):
    bindings = dict(readback(row['prompt'], row['style']))
    return tuple(bindings[wire] for wire in range(row['spec']['n']))


def new_request(angles, order, style):
    fields = [(wire, f'{angles[wire] / 1_000_000:.6f}') for wire in order]
    if style == 6:
        bindings = ' Next, '.join(f'give q[{wire}] the value {angle}' for wire, angle in fields)
        prompt = (f'Build a {len(angles)}-qubit circuit for the tensor product described below. Start in the '
                  f'zero state. The values are in radians: {bindings}. On each wire with value x, the '
                  'coefficients of zero and one are respectively cos(x/2) and sin(x/2). '
                  'Supply the full OpenQASM 2.0 file including qelib1.inc, with only these qubits and '
                  'without classical registers or measurements.')
        pairs = re.findall(r'give q\[(\d+)\] the value (-?\d+\.\d{6})', prompt)
    else:
        bindings = ' '.join(f'Parameter {angle} belongs to qubit {wire}.' for wire, angle in fields)
        prompt = (f'{bindings} There are exactly {len(angles)} qubits, each initially zero. For every '
                  'listed parameter r in radians, set that qubit to the real state with amplitudes '
                  'cos(r/2) for |0> and sin(r/2) for |1>. Prepare the product of those states. '
                  'Provide only the complete OpenQASM 2.0 program using qelib1.inc. Use no other '
                  'qubits, classical bits or measurements.')
        pairs = [(wire, angle) for angle, wire in re.findall(r'Parameter (-?\d+\.\d{6}) belongs to qubit (\d+)', prompt)]
    if [(int(wire), angle) for wire, angle in pairs] != fields:
        raise ValueError('Fresh wording failed exact wire and parameter readback')
    return prompt


def reference(angles):
    return HEADER + f'qreg q[{len(angles)}];\n' + ''.join(
        f'ry({angle / 1_000_000:.6f}) q[{wire}];\n' for wire, angle in enumerate(angles) if angle)


def contrast_pair(rng, index):
    # Flip one named wire, with the others fixed. Half the pairs use equal magnitudes.
    width = 2 if index % 4 == 0 else 3
    active = list(range(width))
    rng.shuffle(active)
    if width == 3 and index % 3 == 0:
        active.pop()
    magnitudes = [rng.randint(110001, 2899999) for _ in active]
    if index % 2 == 0:
        magnitudes = [magnitudes[0]] * len(active)
    values = [0] * width
    for position, wire in enumerate(active):
        values[wire] = (1 if position % 2 == 0 else -1) * magnitudes[position]
    left = tuple(values)
    values[active[0]] *= -1
    return left, tuple(values)


def materialize(directory, parent_data, codec, check):
    load(PRIVATE, reviewed=True)
    indexes = []
    for release in (PUBLIC, COMPACT, PRIVATE):
        with np.load(release / 'targets.npz', allow_pickle=False) as archive:
            indexes.append(BehaviorIndex(list(rows(release / 'tasks.jsonl')), archive))
    old = list(rows(parent_data / 'train.jsonl'))
    excluded = {angles_from(row) for row in old}
    for name in ('comparison', 'fresh'):
        excluded.update(angles_from(row) for row in rows(parent_data / name / 'tasks.jsonl'))
    seed = random.Random(2150)
    replay_groups = sorted({row['group'] for row in old})
    replay = set(seed.sample(replay_groups, 1000))
    training = [row for row in old if row['group'] in replay]
    if len(training) != 4000:
        raise ValueError('Expected 1,000 complete four-view replay groups')

    def admit(angles):
        if angles in excluded:
            return False
        for index in indexes:
            reason, hits = index.matches(reference(angles))
            if reason.startswith('unsupported'):
                raise ValueError('Protected state guard rejected syntax')
            if hits:
                return False
        return True

    def material(angles, styles, rng, fresh):
        group = 'real-product-' + hashlib.sha256(str(angles).encode()).hexdigest()
        task = dict(contract='state', spec=dict(n=len(angles), classical=0, mapping=[]))
        desired = targets(angles)
        raw = reference(angles)
        if not assess(task, desired, raw)['correct']:
            raise ValueError('Simulator and analytic product target disagree')
        orders = list(itertools.permutations(range(len(angles))))
        rng.shuffle(orders)
        results = []
        for offset, style in enumerate(styles):
            order = orders[offset % len(orders)]
            prompt = new_request(angles, order, style) if fresh else render(angles, order, style)
            if not fresh and readback(prompt, style) != tuple((wire, angles[wire]) for wire in order):
                raise ValueError('Training wording changed the numerical request')
            codec.encode_prompt(prompt)
            row = dict(id=f'{group}-form{style}', group=group, style=style, prompt=prompt, **task,
                       features=dict(width=len(angles), zero=0 in angles,
                                     mixed_signs=min(angles)<0<max(angles), shuffled=order!=tuple(range(len(angles)))))
            if not fresh:
                row['reference'] = raw
            results.append(row)
        return results, desired

    fresh_rng = random.Random(2151)
    fresh_rows = []
    bank = {}
    for index in range(200):
        check()
        for _ in range(32):
            angles = group_angles(fresh_rng, index)
            if admit(angles):
                break
        else:
            raise ValueError('Fresh rejection-sampling budget exceeded')
        excluded.add(angles)
        items, desired = material(angles, (6, 7), fresh_rng, True)
        fresh_rows.extend(items)
        bank.update({row['id']:desired for row in items})
    fresh_path = directory / 'fresh'
    fresh_path.mkdir()
    emit(fresh_path / 'tasks.jsonl', fresh_rows)
    emit(fresh_path / 'prompts.jsonl', (dict(id=row['id'], prompt=row['prompt']) for row in fresh_rows))
    np.savez_compressed(fresh_path / 'targets.npz', **bank)

    rng = random.Random(2152)
    contrast_widths = Counter()
    for index in range(1500):
        check()
        for _ in range(32):
            left, right = contrast_pair(rng, index)
            if admit(left) and admit(right):
                break
        else:
            raise ValueError('Contrast rejection-sampling budget exceeded')
        excluded.update((left, right))
        contrast_widths[len(left)] += 1
        # Match clause order and style across the two sides of the contrast.
        order_state = rng.getstate()
        items, _ = material(left, (0, 2, 4, 5), rng, False)
        training.extend(items)
        rng.setstate(order_state)
        items, _ = material(right, (0, 2, 4, 5), rng, False)
        training.extend(items)

    if len(training) != 16000 or len({row['id'] for row in training}) != len(training):
        raise ValueError('Training draw count or ID uniqueness differs')
    maximum = 0
    supervised = 0
    for row in training:
        x, y = training_example(codec, row['prompt'], row['reference'])
        maximum = max(maximum, len(x))
        supervised += sum(token != -100 for token in y)
    emit(directory / 'train.jsonl', training)
    order = [row['id'] for row in training]
    random.Random(2153).shuffle(order)
    emit(directory / 'schedule.jsonl', (dict(id=key) for key in order))
    check()
    receipt = audit(PRIVATE, [dict(name='real-product-contrast-train', path=directory / 'train.jsonl')])
    if receipt['all_matching_cases'] or receipt['sources'][0]['rows'] != len(training):
        raise ValueError('Full materialized private overlap audit failed')
    check()
    return dict(train_rows=len(training), contrast_pairs=1500, contrast_pairs_by_width=dict(contrast_widths),
                replay_rows=4000, fresh_groups=200, supervised_tokens=supervised,
                padded_length=((maximum+31)//32)*32, maximum_complete_tokens=maximum,
                private_overlap=receipt, private_manifest_sha256=sha(PRIVATE/'manifest.json'),
                private_review_sha256=sha(PRIVATE/'review.json'))
