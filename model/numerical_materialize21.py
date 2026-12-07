"""Fixed numerical21 candidate, view and replay recipes; no model calls."""
from collections import Counter, defaultdict
import hashlib
import random

from model.numerical_data21 import candidate, digest, wording, SEED, PLACES
from model.scratch_prefix_data import augmented, whitespace_table

CELLS = [(form, n, count) for n in range(1, 6) for count in (1, 3) for form in ('decimal', 'pi')]
BUCKETS = [(form, n, count, places) for form, n, count in CELLS
           for places in (PLACES if form == 'decimal' else (None,))]


def rank(*values):
    return digest(['numerical21', SEED, *values])


def training_design(index):
    a, b, exact = index % 2, 2 + (index // 2) % 2, (index // 4) % 2
    kind = 'policy' if ((index % 2) ^ ((index // 2) % 2) ^ ((index // 4) % 2)) == 0 else 'whitespace'
    return (a, b), exact, kind


def development_design(cell, index, ordinal):
    form, n, count = cell
    parity = (n - 1) ^ (0 if count == 1 else 1) ^ (0 if form == 'decimal' else 1)
    kind = 'exact' if index % 2 == 0 else ('policy' if (index // 2 + parity) % 2 == 0 else 'whitespace')
    return (index + ordinal) % 4, kind


def candidate_bank(allowed, check):
    rng = random.Random(SEED)
    rows, targets, seen, counts = [], {}, set(), Counter()
    maximum_error = 0.0
    for bucket in BUCKETS:
        form, n, count, places = bucket
        wanted = 60 if form == 'decimal' else 300
        accepted = 0
        while accepted < wanted:
            check()
            if counts['raw_candidates'] >= 40000:
                raise ValueError('Original40000raw candidate ceiling')
            counts['raw_candidates'] += 1
            row, value, error = candidate(rng, n, count, form, places)
            maximum_error = max(maximum_error, error)
            if row['group'] in seen:
                counts['duplicate_behavior_hash'] += 1
                continue
            if not allowed(row):
                counts['protected_exclusion'] += 1
                continue
            seen.add(row['group'])
            row['bucket'] = list(bucket)
            rows.append(row)
            targets[row['id']] = value
            accepted += 1
    if len(rows) != 6000 or len(targets) != 6000:
        raise ValueError('One6000qualified candidate bank required')
    return rows, targets, dict(counts), maximum_error


def choose_groups(rows, components, known):
    grouped = defaultdict(list)
    for row in rows:
        grouped[components[row['id']]].append(row)
    by_bucket = defaultdict(list)
    dispositions = []
    for group, values in grouped.items():
        representative = min(values, key=lambda r: rank('representative', r['id']))
        contaminated = any(r['id'] in known for r in values)
        for row in values:
            dispositions.append(dict(id=row['id'], component=group,
                                     disposition='prior-exposure-component' if contaminated else
                                     'equivalent-candidate' if row is not representative else 'clean-candidate'))
        if not contaminated:
            by_bucket[tuple(representative['bucket'])].append(dict(representative, group=group))
    train, validation = [], []
    for bucket in BUCKETS:
        values = sorted(by_bucket[bucket], key=lambda r: rank('split', r['id']))
        wanted_train, wanted_validation = (40, 2) if bucket[0] == 'decimal' else (200, 10)
        if len(values) < wanted_train + wanted_validation:
            raise ValueError('Clean group quota unfilled;no expansion: ' + str(bucket))
        validation += [dict(r, split='development') for r in values[:wanted_validation]]
        train += [dict(r, split='train') for r in values[wanted_validation:wanted_validation + wanted_train]]
    if len(train) != 4000 or len(validation) != 200 or len({r['group'] for r in train + validation}) != 4200:
        raise ValueError('Distinct4000train/200development groups required')
    selected = {r['id']: r['split'] for r in train + validation}
    for item in dispositions:
        if item['id'] in selected:
            item['disposition'] = selected[item['id']]
        elif item['disposition'] == 'clean-candidate':
            item['disposition'] = 'unused-clean-candidate'
    return train, validation, dispositions


def category(row):
    view = row.get('prefix20_view', 'exact')
    return 'policy' if view.startswith('policy_') else view


def select_replay(source):
    pools = sorted({r['joint_pool'] for r in source})
    if len(pools) != 10:
        raise ValueError('Exactly10old pools required')
    buckets = defaultdict(list)
    for row in source:
        buckets[(row['joint_pool'], category(row))].append(row)
    chosen, availability = [], {}
    for pool in pools:
        for view, count in (('exact', 400), ('policy', 200), ('whitespace', 200)):
            values = sorted(buckets[(pool, view)], key=lambda r: rank('replay', r['id']))
            availability[pool + '/' + view] = len(values)
            if len(values) < count:
                raise ValueError('Replay quota unavailable: ' + pool + '/' + view)
            chosen += values[:count]
    if len(chosen) != 8000 or len({r['id'] for r in chosen}) != 8000:
        raise ValueError('Exactly8000unique old rows required')
    return chosen, availability


def ordered_cell(rows, cell):
    form, n, count = cell
    values = [r for r in rows if (r['numerical_form'], r['spec']['n'], r['gate_count']) == cell]
    if form == 'decimal':
        buckets = [sorted((r for r in values if r['decimal_places'] == p), key=lambda r: rank('cell', r['id'])) for p in PLACES]
        if len({len(v) for v in buckets}) != 1:
            raise ValueError('Decimal precision balance differs')
        return [row for group in zip(*buckets) for row in group]
    return sorted(values, key=lambda r: rank('cell', r['id']))


def view(row, style, kind, codec, policies, white, position, slot, *, heldout):
    prompt = wording(row['spec'], style, heldout)
    prefix, target = codec.encode_example(prompt, row['reference'])
    if len(prefix) + len(target) > 1152:
        raise ValueError('Complete exact example exceeds1152;no truncation')
    ident = ('num21-dev-' if heldout else 'num21-train-') + digest([row['id'], style, prompt])
    result = dict(row, id=ident, prompt=prompt, source_candidate_id=row['id'],
                  numerical21_wording_style=style, prompt_style=style + 4, prefix21_view='exact')
    if kind != 'exact':
        result, fallback = augmented(result, kind, position, slot, codec, policies, white, (len(prefix), len(target)))
        if fallback:
            raise ValueError('No prefix fallback permitted in numerical21;preserve and fail')
        for key in list(result):
            if key.startswith('prefix20_'):
                result['prefix21_' + key[len('prefix20_'):]] = result.pop(key)
        result['id'] = ('num21-dev-' if heldout else 'num21-train-') + digest([ident, result['prefix21_prefix']])
    return result


def render(train, validation, codec, policies, check=lambda: None):
    white = whitespace_table(codec)
    training, development, grid = [], [], {}
    for ordinal, cell in enumerate(CELLS):
        values, dev = ordered_cell(train, cell), ordered_cell(validation, cell)
        if len(values) != 200 or len(dev) != 10:
            raise ValueError('All20 numerical cells required')
        grid[cell] = []
        for i, row in enumerate(values):
            check()
            styles, exact, kind = training_design(i)
            pair = [view(row, styles[j], 'exact' if j == exact else kind, codec, policies, white, i, j, heldout=False) for j in range(2)]
            training += pair
            first = (i // 8) % 2
            grid[cell].append((pair[first]['id'], pair[1 - first]['id']))
        for i, row in enumerate(dev):
            style, kind = development_design(cell, i, ordinal)
            development.append(view(row, style, kind, codec, policies, white, i, ordinal, heldout=True))
    new_order = [grid[cell][i][phase] for phase in range(2) for i in range(200) for cell in CELLS]
    if len(training) != 8000 or len(development) != 200 or len(set(new_order)) != 8000:
        raise ValueError('8000new rows and200development requests required')
    return training, development, new_order


def mix_order(replay, new_order):
    buckets = defaultdict(list)
    for row in replay:
        buckets[(row['joint_pool'], category(row))].append(row)
    for values in buckets.values():
        values.sort(key=lambda r: rank('replay-order', r['id']))
    pools = sorted({r['joint_pool'] for r in replay})
    offsets = Counter()
    old_order = []
    for i in range(800):
        for p, pool in enumerate(pools):
            kind = ('exact', 'policy', 'exact', 'whitespace')[(i + p) % 4]
            key = pool, kind
            old_order.append(buckets[key][offsets[key]]['id'])
            offsets[key] += 1
    if len(new_order) != 8000 or len(set(old_order)) != 8000:
        raise ValueError('Complete unique8k/8k source orders required')
    return [value for i in range(8000) for value in (new_order[i], old_order[i])]


def retained(row):
    return row['joint_pool'] in ('narrow', 'long', 'procedural') and row.get('prefix20_view', 'exact') == 'exact'
