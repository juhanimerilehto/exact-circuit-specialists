"""Small source-data helpers for one bounded goal-teaching experiment."""
from collections import defaultdict, Counter
import hashlib
import json
import numpy as np
from qiskit.quantum_info import Operator
from benchmark.capability import parse_raw
from model.goal_coverage_math import expected, fingerprint, distance
from model.goal_compact_targets import compact_target, qaoa_expression_target


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def text_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


def goal_row(profile, source, split, codec):
    if text_hash(source['reference']) != profile['reference_sha256'] or source['id'] not in profile['ids']:
        raise ValueError('Exact source alias/reference differs')
    spec = profile['original_spec']
    contract = 'unitary' if profile['operation_compatible'] else 'state'
    if not profile['state_compatible']:
        raise ValueError('Unqualified source state; preserve concern instead of dropping')
    desired_state, desired_operation = expected(spec)
    desired = desired_operation if contract == 'unitary' else desired_state
    original_circuit, original, mapping = parse_raw(source['reference'])
    original_u = Operator(original).data
    if mapping or original_circuit.num_clbits or original_circuit.num_qubits != spec['n_qubits']:
        raise ValueError('Coherent source resources differ')
    reference = source['reference']
    compact = spec['family'] in ('qft_qpe', 'qft_adder')
    expression = spec['family'] == 'qaoa'
    if compact:
        reference = compact_target(spec)
    elif expression:
        reference = qaoa_expression_target(spec)
    circuit, pure, mapping = parse_raw(reference)
    actual = Operator(pure).data
    value = actual if contract == 'unitary' else actual[:, 0]
    if distance(value, desired) > 1e-10 or ((compact or expression) and distance(actual, original_u) > 1e-10):
        raise ValueError('New complete target fails independent/original operation')
    prompt = profile['views'][contract]['prompt']
    if contract == 'state' and spec['family'] in ('oracle', 'search'):
        prompt = prompt.replace('remaining wires are idle.', 'remaining wires start in zero and must end in zero.')
    pool = {'qft_qpe': 'goal_fourier', 'variational': 'goal_variational', 'qaoa': 'goal_qaoa'}.get(spec['family'], 'goal_other')
    fp = fingerprint(desired)
    group = 'g19-behavior-' + digest([contract, spec['n_qubits'], fp])
    row = dict(id=('g19dev-' if split == 'validation' else 'g19-') + digest([profile['core'], contract, prompt]),
               group=profile['groups'][0], behavior_group=group, family=spec['family'], contract=contract,
               prompt=prompt, reference=reference, split=split, source_core=profile['core'], source_cores=[profile['core']],
               source_ids=profile['ids'], source_groups=profile['groups'], original_spec=spec,
               source_reference_sha256=profile['reference_sha256'], joint_pool=pool,
               label_recipe='compact-portable-v1' if compact else 'native-qaoa-expression-v1' if expression else 'unchanged-source',
               _value=desired, _source_references={profile['core']: source['reference']})
    details = dict(core=profile['core'], split=split, family=spec['family'], contract=contract,
                   compact=compact, native_expression=expression, source_operations=len(original.data), target_operations=len(pure.data),
                   original_target_tokens=len(codec.text_ids(source['reference'])) + 1,
                   new_target_tokens=len(codec.text_ids(reference)) + 1,
                   original_sha256=profile['reference_sha256'], new_sha256=text_hash(reference),
                   desired_distance=distance(value, desired),
                   original_operation_distance=distance(actual, original_u) if compact or expression else None)
    return row, details


def canonicalize_goals(rows, codec):
    """Choose one qualified target per behavior; retain every source-link alias."""
    groups = defaultdict(list)
    for row in rows:
        groups[row['behavior_group']].append(row)
    selected = []
    for key, members in sorted(groups.items()):
        canonical = min(members, key=lambda r: (len(codec.text_ids(r['reference'])), len(r['reference']), text_hash(r['reference'])))
        for row in members:
            if row['contract'] != canonical['contract'] or distance(row['_value'], canonical['_value']) > 1e-10:
                raise ValueError('Fingerprint bucket fails actual numerical equivalence')
        c, pure, mapping = parse_raw(canonical['reference']); u = Operator(pure).data
        actual = u if canonical['contract'] == 'unitary' else u[:, 0]
        for row in members:
            if distance(actual, row['_value']) > 1e-10:
                raise ValueError('Canonical complete program fails a member specification')
            selected.append(dict(row, reference=canonical['reference'], canonical_reference_source_core=canonical['source_core'],
                                 canonical_label_recipe=canonical['label_recipe']))
    # Only identical requests/targets within one family/pool collapse. All links remain.
    unique = {}
    for row in sorted(selected, key=lambda r: r['id']):
        key = (row['joint_pool'], row['family'], row['contract'], row['behavior_group'], row['prompt'], row['reference'])
        if key not in unique:
            unique[key] = dict(row)
        else:
            current = unique[key]
            for field in ('source_cores', 'source_ids', 'source_groups'):
                current[field] = sorted(set(current[field]) | set(row[field]))
            current['_source_references'] = {**current['_source_references'], **row['_source_references']}
    return list(unique.values())


def public_row(row):
    return {key: value for key, value in row.items() if not key.startswith('_')}


def balanced_order(rows, count, salt, seed=1919):
    """All behavior groups once, then balanced family/width repeats and alias rotation."""
    groups = defaultdict(list)
    for row in rows:
        groups[row.get('behavior_group', row['group'])].append(row)
    buckets = defaultdict(list)
    for group, values in groups.items():
        row = values[0]; spec = row.get('original_spec', row.get('spec', {}))
        n = spec.get('n_qubits', spec.get('n'))
        stratum = (row['family'], n, spec.get('transform', spec.get('layers', '')))
        buckets[json.dumps(stratum)].append(group)
    if not groups or count < len(groups):
        raise ValueError('Finite pool budget cannot cover every admitted behavior group')
    rank = lambda values, tag: sorted(values, key=lambda x: (digest([seed, salt, tag, x]), x))
    queues = {key: rank(value, key) for key, value in sorted(buckets.items())}
    first = []
    for index in range(max(map(len, queues.values()))):
        for key in queues:
            if index < len(queues[key]): first.append(queues[key][index])
    order = list(first); positions = Counter()
    for group in first: positions[group] += 1
    visits = Counter()
    while len(order) < count:
        for key, queue in queues.items():
            if len(order) == count: break
            index = visits[key] % len(queue)
            group = queue[index]; visits[key] += 1
            order.append(group); positions[group] += 1
    occurrences = Counter(); result = []
    for group in order:
        aliases = sorted(groups[group], key=lambda r: r['id'])
        shift = int(digest([seed, salt, group]), 16) % len(aliases)
        result.append(aliases[(shift + occurrences[group]) % len(aliases)]['id'])
        occurrences[group] += 1
    return result
