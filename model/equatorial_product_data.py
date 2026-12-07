"""Complete circuits for independent equatorial state factors."""

from collections import Counter
import itertools
import random
import re

import numpy as np

from benchmark.capability import assess
from benchmark.confirmation import load
from benchmark.confirmation_overlap import BehaviorIndex, audit
from model.normalized_pipeline_001 import emit, rows, sha
from model.real_product_data import COMPACT, HEADER, PRIVATE, PUBLIC, group_angles
from model.real_product_language_data import OUTPUT, START
from model.real_product_order_data import group_id
from model.scratch_practical_gpt import training_example

PHASE_RULES = (
    'At phase p radians, the state of an individual wire is (|0> + exp(i*p)|1>)/sqrt(2). Prepare the product of these states.',
    'Each wire has equal magnitude on zero and one. Its coefficient on one relative to zero is exp(i*p), with p given in radians. The requested state is separable.',
    'Prepare independent single-qubit factors. For a phase p in radians, the amplitudes in basis order are 1/sqrt(2) and exp(i*p)/sqrt(2).',
    'Make the tensor product of equatorial factors, each with relative phase p radians on |1> and with positive real amplitude on |0>. Each factor has equal basis magnitudes.',
)
PHASE_CLAUSES = (
    'set the phase on {wire} to {value}', 'use phase {value} for {wire}',
    '{wire} has relative phase {value}', 'the phase for {wire} is {value}',
    '{value} is the phase for {wire}', 'assign phase {value} to {wire}',
    'take p={value} on {wire}', '{wire} gets p={value}',
    'transfer the value {value} to the phase of {wire}', 'phase on {wire}: {value}',
    'the phase pair is ({wire}, {value})', 'the phase pair is ({value}; {wire})',
)
WIRE_NAMES = ('q[{q}]','wire {q}','qubit {q}','register index {q}','q{q}')


def target(phases):
    value = np.array([1+0j])
    for p in reversed(phases):
        value = np.kron(value,np.array([1,np.exp(1j*p/1_000_000)])/np.sqrt(2))
    return value


def reference(phases, order):
    operations = []
    for q in order:
        operations.append(f'h q[{q}];\n')
        if phases[q]:
            operations.append(f'u1({phases[q]/1_000_000:.6f}) q[{q}];\n')
    return HEADER+f'qreg q[{len(phases)}];\n'+''.join(operations)


def prompt_for(phases, order, style, rng):
    pairs = [(str(q), f'{phases[q]/1_000_000:.6f}') for q in order]
    n = len(phases)
    value = r'(-?\d+\.\d{6})'
    if style==0:
        items = '; '.join(f'q[{q}]: p={p}' for q,p in pairs)
        prompt = f'Use exactly {n} initially zero qubits. {PHASE_RULES[0]} Phases in radians: {items}. {OUTPUT[0]}'
        recovered = re.findall(rf'q\[(\d+)\]: p={value}',prompt)
    elif style==1:
        items = ', '.join(f'(wire {q}, {p} radians)' for q,p in pairs)
        prompt = f'{PHASE_RULES[2]} The assignments are {items}. Start all {n} qubits in zero. {OUTPUT[1]}'
        recovered = re.findall(rf'\(wire (\d+), {value} radians\)',prompt)
    elif style in (2,3):
        assignments = []
        recovered = []
        for q,p in pairs:
            wire = rng.choice(WIRE_NAMES)
            template = rng.choice(PHASE_CLAUSES)
            text = template.format(wire=wire.format(q=q),value=p)
            wire_parser = re.escape(wire).replace(re.escape('{q}'),r'(?P<wire>\d+)')
            pattern = re.escape(template).replace(re.escape('{wire}'),wire_parser).replace(
                           re.escape('{value}'),r'(?P<value>-?\d+\.\d{6})')
            matched = re.fullmatch(pattern,text)
            if matched is None:
                raise ValueError('Independent textual readback failed')
            recovered.append((matched['wire'],matched['value']))
            assignments.append(text)
        parts = [rng.choice(START).format(n=n),rng.choice(PHASE_RULES),rng.choice(OUTPUT),
                 'The following signed relative phases are in radians: '+rng.choice(('; ','. ',' / ')).join(assignments)+'.']
        rng.shuffle(parts)
        prompt = ' '.join(parts)
    elif style==4:
        items = ' '.join(f'The factor at register position {q} uses phase {p} radians.' for q,p in pairs)
        prompt = (f'I need a circuit from all zeros on {n} qubits. {items} On each qubit the |0> and |1> '
                  'coefficients have magnitude 1/sqrt(2). Multiply the second coefficient by the complex '
                  'unit exp(i times that position’s phase), with the first coefficient positive real. '
                  'The global target is the product over positions. Return the whole OpenQASM 2.0 program '
                  'including qelib1.inc, with exactly the named qubits and no classical bits or measurements.')
        recovered = re.findall(rf'The factor at register position (\d+) uses phase {value} radians\.',prompt)
    elif style==5:
        items = ' / '.join(f'{p} rad belongs to qubit {q}' for q,p in pairs)
        prompt = (f'Generate a complete OpenQASM 2.0 circuit with qelib1.inc on exactly {n} qubits, initially zero. '
                  f'Prepare an independent state on each wire using these relative phases: {items}. '
                  'The amplitude of the one basis vector equals the amplitude of the zero basis vector '
                  'times e raised to i times that wire’s phase. Both magnitudes are 1/sqrt(2). '
                  'Leave the qubits unmeasured and declare no classical registers.')
        recovered = [(q,p) for p,q in re.findall(rf'{value} rad belongs to qubit (\d+)',prompt)]
    else:
        raise ValueError('Unknown equatorial view')
    if recovered!=pairs:
        raise ValueError('Prompt changed a phase, its sign, or its named wire')
    return prompt


def materialize(data, codec, check):
    load(PRIVATE,reviewed=True)
    protected=[]
    for release in (PUBLIC,COMPACT,PRIVATE):
        with np.load(release/'targets.npz',allow_pickle=False) as z:
            protected.append(BehaviorIndex(list(rows(release/'tasks.jsonl')),z))
    seen=set()
    record_count=Counter()
    maximum=0
    supervised=0
    training=[]

    def choose(index,rng):
        check()
        for _ in range(32):
            phases=group_angles(rng,index)
            group='equatorial-'+group_id(phases).removeprefix('real-product-')
            if group in seen:
                continue
            raw=reference(phases,range(len(phases)))
            tested=[bank.matches(raw) for bank in protected]
            if any(result.startswith('unsupported') for result,_ in tested):
                raise ValueError('Generated circuit did not parse in the holdout guard')
            if any(hits for _,hits in tested):
                continue
            seen.add(group)
            return phases,group,target(phases)
        raise ValueError('32-attempt state sampling bound exceeded')

    for name,seed,count,styles in (('fresh',9151,200,(4,5)),('comparison',9152,200,(0,1)),
                                   ('train',9153,16000,(0,1,2,3))):
        rng=random.Random(seed)
        material=[]
        arrays={}
        for index in range(count):
            phases,group,desired=choose(index,rng)
            n=len(phases)
            orders=list(itertools.permutations(range(n)))
            rng.shuffle(orders)
            for position,style in enumerate(styles):
                order=orders[position%len(orders)]
                text=prompt_for(phases,order,style,rng)
                codec.encode_prompt(text)
                row=dict(id=f'{group}-form{style}',group=group,style=style,prompt=text,contract='state',
                    spec=dict(n=n,classical=0,mapping=[]),features=dict(width=n,zero_phase=0 in phases,
                    mixed_signs=min(phases)<0<max(phases),shuffled=order!=tuple(range(n))))
                raw=reference(phases,order)
                if not assess(row,desired,raw)['correct']:
                    raise ValueError('Independent ideal-state simulation differs from the phase vector')
                if name=='train':
                    tokens,labels=training_example(codec,text,raw)
                    maximum=max(maximum,len(tokens))
                    supervised+=sum(token!=-100 for token in labels)
                    training.append(dict(row,reference=raw))
                else:
                    material.append(row)
                    arrays[row['id']]=desired
                record_count[name,style,n]+=1
        if name!='train':
            folder=data/name
            folder.mkdir()
            emit(folder/'tasks.jsonl',material)
            emit(folder/'prompts.jsonl',(dict(id=row['id'],prompt=row['prompt']) for row in material))
            np.savez_compressed(folder/'targets.npz',**arrays)
    if len(training)!=64000 or len({row['id'] for row in training})!=64000:
        raise ValueError('Frozen training denominator or IDs differ')
    emit(data/'train.jsonl',training)
    order=[row['id'] for row in training]
    random.Random(9154).shuffle(order)
    emit(data/'schedule.jsonl',(dict(id=key) for key in order))
    receipt=audit(PRIVATE,[dict(name='equatorial-product-training',path=data/'train.jsonl')])
    if receipt['all_matching_cases'] or receipt['sources'][0]['rows']!=64000:
        raise ValueError('Full private overlap audit failed')
    check()
    return dict(train_rows=64000,train_groups=16000,validation_groups=400,
                cohorts={str(key):count for key,count in sorted(record_count.items())},supervised_tokens=supervised,
                padded_length=((maximum+31)//32)*32,private_overlap=receipt,
                private_manifest_sha256=sha(PRIVATE/'manifest.json'),private_review_sha256=sha(PRIVATE/'review.json'))
