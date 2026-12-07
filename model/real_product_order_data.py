"""Prompt-order circuit supervision for wire-permutation contrast pairs."""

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
from model.real_product_contrast_data import new_request, reference
from model.real_product_data import COMPACT, HEADER, PRIVATE, PUBLIC, group_angles, readback, render, targets
from model.real_product_language_data import fresh_request, varied_request
from model.scratch_practical_gpt import training_example


def group_id(angles):
    return 'real-product-'+hashlib.sha256(str(angles).encode()).hexdigest()


def ordered_reference(angles, order):
    return HEADER+f'qreg q[{len(angles)}];\n'+''.join(
        f'ry({angles[q]/1_000_000:.6f}) q[{q}];\n' for q in order if angles[q])


def independent_request(angles, order, style):
    width=len(angles)
    if style==14:
        bindings=' '.join(f'Use {angles[q]/1_000_000:.6f} for the factor on qubit {q}.' for q in order)
        phrase=(f'Prepare the product of {width} separate single-qubit states from a register of all zeros. '
                'The factor for a value t is cos(t/2) on basis state 0 plus sin(t/2) on basis state 1. '
                'All values are signed radians. '+bindings+' Give a complete OpenQASM 2.0 program with '
                'the qelib1.inc include, using exactly that width and no classical bits or measurements.')
        pairs=[(q,a) for a,q in re.findall(r'Use (-?\d+\.\d{6}) for the factor on qubit (\d+)',phrase)]
    elif style==15:
        bindings=', '.join(f'{q} -> {angles[q]/1_000_000:.6f}' for q in order)
        phrase=(f'I want an OpenQASM 2.0 circuit with qelib1.inc to do the following preparation. '
                f'Initialize {width} qubits to zero and use this wire-to-angle map in radians: {bindings}. '
                'The amplitudes on |0> and |1> are the cosine and sine of half the mapped angle, '
                'respectively. The final state combines these factors without entanglement. '
                'Give the full program with the exact number of qubits and no measurements or classical bits.')
        pairs=re.findall(r'(\d+) -> (-?\d+\.\d{6})',phrase)
    else:
        raise ValueError('Unknown independent wording form')
    if [(int(q),round(float(a)*1_000_000)) for q,a in pairs]!=[(q,angles[q]) for q in order]:
        raise ValueError('Independent prompt binding differs')
    return phrase


def materialize(data, ancestral_training, consumed, codec, check):
    load(PRIVATE,reviewed=True)
    indexes=[]
    for directory in (PUBLIC,COMPACT,PRIVATE):
        with np.load(directory/'targets.npz',allow_pickle=False) as archive:
            indexes.append(BehaviorIndex(list(rows(directory/'tasks.jsonl')),archive))
    latest=list(rows(ancestral_training[-1]))
    blocked={row['group'] for row in latest}
    for filepath in ancestral_training[:-1]:
        blocked.update(row['group'] for row in rows(filepath))
    for bank in consumed:
        blocked.update(row['group'] for row in rows(bank/'tasks.jsonl'))
    training=random.Random(4150).sample(latest,12800)

    def allowed(angles):
        if group_id(angles) in blocked:
            return False
        for index in indexes:
            reason,hits=index.matches(reference(angles))
            if reason.startswith('unsupported'):
                raise ValueError('Protected reference rejected by parser')
            if hits:
                return False
        return True

    def make(angles,order,style,prompt):
        codec.encode_prompt(prompt)
        group=group_id(angles)
        return dict(id=f'{group}-form{style}',group=group,style=style,prompt=prompt,contract='state',
                    spec=dict(n=len(angles),classical=0,mapping=[]),features=dict(width=len(angles),
                    zero=0 in angles,mixed_signs=min(angles)<0<max(angles),shuffled=order!=tuple(range(len(angles)))))

    rng=random.Random(4151)
    fresh=[]
    bank={}
    for index in range(200):
        check()
        for _ in range(32):
            angles=group_angles(rng,index)
            if allowed(angles):
                break
        else:
            raise ValueError('Fresh unique target search exceeded 32 attempts')
        blocked.add(group_id(angles))
        orders=rng.sample(list(itertools.permutations(range(len(angles)))),2)
        for style,order in zip((14,15),orders,strict=True):
            row=make(angles,order,style,independent_request(angles,order,style))
            target=targets(angles)
            if not assess(row,target,ordered_reference(angles,order))['correct']:
                raise ValueError('Fresh target disagrees with independent simulation')
            fresh.append(row)
            bank[row['id']]=target
    path=data/'fresh'
    path.mkdir()
    emit(path/'tasks.jsonl',fresh)
    emit(path/'prompts.jsonl',(dict(id=row['id'],prompt=row['prompt']) for row in fresh))
    np.savez_compressed(path/'targets.npz',**bank)

    rng=random.Random(4152)
    counts=Counter()
    for index in range(4800):
        check()
        for _ in range(32):
            left=group_angles(rng,index)
            choices=[(a,b) for a,b in itertools.combinations(range(len(left)),2) if left[a]!=left[b]]
            if not choices or not allowed(left):
                continue
            a,b=rng.choice(choices)
            swapped=list(left)
            swapped[a],swapped[b]=swapped[b],swapped[a]
            right=tuple(swapped)
            if allowed(right):
                break
        else:
            raise ValueError('Permutation contrast search exceeded 32 attempts')
        orders=list(itertools.permutations(range(len(left))))
        rng.shuffle(orders)
        styles=((0,2,4,5),(6,7,8,9),(10,11,12,13))[index//16%3]
        prompt_rng=rng.getstate()
        for angles in (left,right):
            rng.setstate(prompt_rng)
            blocked.add(group_id(angles))
            target=targets(angles)
            for position,style in enumerate(styles):
                order=orders[position%len(orders)]
                if style<6:
                    prompt=render(angles,order,style)
                    if readback(prompt,style)!=tuple((q,angles[q]) for q in order):
                        raise ValueError('Replayed wording template changed wire binding')
                elif style<8:
                    prompt=new_request(angles,order,style)
                elif style<10:
                    prompt=fresh_request(angles,order,style)
                else:
                    prompt,_=varied_request(angles,order,rng)
                row=make(angles,order,style,prompt)
                raw=ordered_reference(angles,order)
                if not assess(row,target,raw)['correct']:
                    raise ValueError('Prompt-order reference changed the target state')
                training.append(dict(row,reference=raw))
                counts[(len(angles),style,0 in angles)]+=1

    if len(training)!=51200 or len({row['id'] for row in training})!=51200:
        raise ValueError('Exact training IDs or denominator differ')
    supervised=0
    longest=0
    for row in training:
        ids,labels=training_example(codec,row['prompt'],row['reference'])
        longest=max(longest,len(ids))
        supervised+=sum(t!=-100 for t in labels)
    emit(data/'train.jsonl',training)
    order=[row['id'] for row in training]
    random.Random(4153).shuffle(order)
    emit(data/'schedule.jsonl',(dict(id=key) for key in order))
    check()
    receipt=audit(PRIVATE,[dict(name='real-product-prompt-order-train',path=data/'train.jsonl')])
    if receipt['all_matching_cases'] or receipt['sources'][0]['rows']!=51200:
        raise ValueError('Exact pre-fit overlap check failed')
    check()
    return dict(train_rows=len(training),replay_rows=12800,permutation_pairs=4800,
                prompt_order_rows=38400,supervised_tokens=supervised,padded_length=((longest+31)//32)*32,
                cohorts={str(key):value for key,value in sorted(counts.items())},private_overlap=receipt,
                private_manifest_sha256=sha(PRIVATE/'manifest.json'),private_review_sha256=sha(PRIVATE/'review.json'))
