"""Balanced real product states with independent variation in prompt clauses."""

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
from model.real_product_contrast_data import angles_from, new_request, reference
from model.real_product_data import COMPACT, PRIVATE, PUBLIC, group_angles, readback, render, targets
from model.scratch_practical_gpt import training_example

START = (
    'Start all of the {n} qubits in the zero state.',
    'Use a register containing exactly {n} qubits, each initialized to |0>.',
    'The input is the all-zero basis vector for a register of width {n}.',
    'Take {n} zero-initialized qubits for this state preparation.',
    'The circuit begins on {n} wires with every wire in |0>.',
)
FORMULA = (
    'Prepare independent real states, with cos(a/2) multiplying |0> and sin(a/2) multiplying |1> for each angle a in radians.',
    'Prepare the tensor product of the given wire states. For an angle in radians, the local amplitudes are cos(half the angle) and sin(half the angle), in basis order 0, 1.',
    'Use the following local state rule in radians: an angle u gives the state cos(u/2)|0> + sin(u/2)|1>. The overall state is their product.',
    'For each specified real parameter s in radians, use coefficients cos(s/2) and sin(s/2) on the zero and one basis vectors. Combine the independent states as a tensor product.',
    'The requested state is separable. At angle t radians, its one-qubit factor has amplitudes cos(t/2) for zero and sin(t/2) for one.',
)
OUTPUT = (
    'Return the complete OpenQASM 2.0 circuit with the qelib1.inc include. Use the stated register width and omit classical bits and measurements.',
    'Write the entire OpenQASM 2.0 program using qelib1.inc. Declare only the requested qubits, with no measurement operations or classical registers.',
    'The reply should be just the full OpenQASM 2.0 source with qelib1.inc, using exactly these wires and no classical bits or readout.',
    'Supply only a complete OpenQASM 2.0 file including qelib1.inc. Keep all declared wires quantum and leave them unmeasured.',
    'Output the whole OpenQASM 2.0 program with qelib1.inc. Do not add qubits, classical registers, or measurements.',
)


def read_assignments(prompt, mode):
    number = r'(-?\d+\.\d{6})'
    patterns = (rf'qubit (\d+) has angle {number}', rf'\[{number} on wire (\d+)\]',
                rf'wire (\d+)\s*=\s*{number}', rf'{number} for q\[(\d+)\]',
                rf'q(\d+) gets {number}', rf'The value on qubit (\d+) is {number}',
                rf'At register index (\d+) use {number}')
    groups = re.findall(patterns[mode], prompt)
    if mode in (1, 3): groups = [(q, value) for value, q in groups]
    return tuple((int(q),round(float(value)*1_000_000)) for q,value in groups)


def varied_request(angles, order, rng):
    mode = rng.randrange(5)
    templates = ('qubit {q} has angle {a}', '[{a} on wire {q}]', 'wire {q} = {a}',
                 '{a} for q[{q}]', 'q{q} gets {a}')
    bindings = '; '.join(templates[mode].format(q=q,a=f'{angles[q]/1_000_000:.6f}') for q in order)
    parts = [rng.choice(START).format(n=len(angles)),rng.choice(FORMULA),
             f'Here are the wire assignments: {bindings}.',rng.choice(OUTPUT)]
    rng.shuffle(parts)
    prompt = ' '.join(parts)
    if read_assignments(prompt,mode)!=tuple((q,angles[q]) for q in order):
        raise ValueError('Varied training prompt readback differs')
    return prompt,mode


def fresh_request(angles, order, style):
    n = len(angles)
    if style==8:
        items=' '.join(f'The value on qubit {q} is {angles[q]/1_000_000:.6f}.' for q in order)
        prompt=(f'Please give me an unmeasured quantum circuit with {n} qubits beginning in |0>. '
                f'Use these signed numbers as radian angles. {items} For a listed angle v, the local '
                'state has cos(v/2) times |0> plus sin(v/2) times |1>. The output state is the tensor '
                'product of those local states. I need the full OpenQASM 2.0 source with qelib1.inc '
                'and no added qubits or classical registers.')
    elif style==9:
        items='; '.join(f'At register index {q} use {angles[q]/1_000_000:.6f}' for q in order)
        prompt=(f'Generate one complete circuit in OpenQASM 2.0 using qelib1.inc. '
                f'{items}. Use radians. Interpret each number x as the one-qubit state whose '
                'components in the computational basis are cos(x/2) and sin(x/2). Prepare their '
                f'product starting from {n} zero qubits. The program must use just those '
                'qubits and must have neither classical bits nor measurements.')
    else:
        raise ValueError('Unknown fresh style')
    if read_assignments(prompt,style-3)!=tuple((q,angles[q]) for q in order):
        raise ValueError('New fresh wording changed the request')
    return prompt


def observed_angles(row):
    style = row['style']
    if style<6:
        return angles_from(row)
    number = r'(-?\d+\.\d{6})'
    if style==6:
        pairs=re.findall(rf'give q\[(\d+)\] the value {number}',row['prompt'])
    else:
        pairs=[(q,v) for v,q in re.findall(rf'Parameter {number} belongs to qubit (\d+)',row['prompt'])]
    named={int(q):round(float(v)*1_000_000) for q,v in pairs}
    return tuple(named[q] for q in range(row['spec']['n']))


def materialize(data, parent1, parent2, codec, check):
    load(PRIVATE,reviewed=True)
    indexes=[]
    for release in (PUBLIC,COMPACT,PRIVATE):
        with np.load(release/'targets.npz',allow_pickle=False) as z:
            indexes.append(BehaviorIndex(list(rows(release/'tasks.jsonl')),z))
    prior1=list(rows(parent1/'train.jsonl'))
    prior2=list(rows(parent2/'train.jsonl'))
    blocked={observed_angles(row) for row in itertools.chain(prior1,prior2)}
    for directory in (parent1/'comparison',parent1/'fresh',parent2/'fresh'):
        blocked.update(observed_angles(row) for row in rows(directory/'tasks.jsonl'))
    rng=random.Random(3150)
    replay={}
    for prior in (prior1,prior2):
        candidates=[row for row in prior if row['id'] not in replay]
        replay.update((row['id'],row) for row in rng.sample(candidates,6400))
    training=list(replay.values())

    def choose(index, source_rng):
        check()
        for _ in range(32):
            angles=group_angles(source_rng,index)
            if angles in blocked:
                continue
            raw=reference(angles)
            checks=[index.matches(raw) for index in indexes]
            if any(reason.startswith('unsupported') for reason,_ in checks):
                raise ValueError('Protected reference unsupported')
            if any(hits for _,hits in checks):
                continue
            desired=targets(angles)
            task=dict(contract='state',spec=dict(n=len(angles),classical=0,mapping=[]))
            if not assess(task,desired,raw)['correct']:
                raise ValueError('Analytic and simulated state differ')
            blocked.add(angles)
            group='real-product-'+hashlib.sha256(str(angles).encode()).hexdigest()
            return angles,raw,desired,task,group
        raise ValueError('32-try disjoint target budget exceeded')

    def row(angles,task,group,order,style,prompt):
        codec.encode_prompt(prompt)
        return dict(id=f'{group}-form{style}',group=group,style=style,prompt=prompt,**task,
                    features=dict(width=len(angles),zero=0 in angles,mixed_signs=min(angles)<0<max(angles),
                                  shuffled=order!=tuple(range(len(angles)))))

    fresh_rng=random.Random(3151)
    fresh=[]
    bank={}
    for index in range(200):
        angles,_,desired,task,group=choose(index,fresh_rng)
        orders=fresh_rng.sample(list(itertools.permutations(range(len(angles)))),2)
        for style,order in zip((8,9),orders,strict=True):
            item=row(angles,task,group,order,style,fresh_request(angles,order,style))
            fresh.append(item)
            bank[item['id']]=desired
    folder=data/'fresh'
    folder.mkdir()
    emit(folder/'tasks.jsonl',fresh)
    emit(folder/'prompts.jsonl',(dict(id=x['id'],prompt=x['prompt']) for x in fresh))
    np.savez_compressed(folder/'targets.npz',**bank)

    training_rng=random.Random(3152)
    cohorts=Counter()
    for index in range(6400):
        angles,raw,_,task,group=choose(index,training_rng)
        width=len(angles)
        orders=list(itertools.permutations(range(width)))
        training_rng.shuffle(orders)
        styles=(4,5,6,7) if index//16%2==0 else (10,11,12,13)
        for offset,style in enumerate(styles):
            order=orders[offset%len(orders)]
            if style<6:
                prompt=render(angles,order,style)
                if readback(prompt,style)!=tuple((q,angles[q]) for q in order):
                    raise ValueError('Consumed training template changed its target')
            elif style<8:
                prompt=new_request(angles,order,style)
            else:
                prompt,_=varied_request(angles,order,training_rng)
            training.append(dict(row(angles,task,group,order,style,prompt),reference=raw))
            cohorts[(style,width,0 in angles)]+=1
    if len(training)!=38400 or len({item['id'] for item in training})!=len(training):
        raise ValueError('Frozen training ID denominator differs')
    maximum=0
    supervised=0
    for item in training:
        x,y=training_example(codec,item['prompt'],item['reference'])
        maximum=max(maximum,len(x))
        supervised+=sum(token!=-100 for token in y)
    emit(data/'train.jsonl',training)
    order=[item['id'] for item in training]
    random.Random(3153).shuffle(order)
    emit(data/'schedule.jsonl',(dict(id=key) for key in order))
    check()
    receipt=audit(PRIVATE,[dict(name='real-product-clause-variation-train',path=data/'train.jsonl')])
    if receipt['all_matching_cases'] or receipt['sources'][0]['rows']!=len(training):
        raise ValueError('Materialized private overlap failed')
    check()
    return dict(train_rows=len(training),replay_rows=len(replay),new_groups=6400,fresh_groups=200,
                cohorts={str(key):value for key,value in sorted(cohorts.items())},supervised_tokens=supervised,
                maximum_complete_tokens=maximum,padded_length=((maximum+31)//32)*32,
                private_overlap=receipt,private_manifest_sha256=sha(PRIVATE/'manifest.json'),
                private_review_sha256=sha(PRIVATE/'review.json'))
