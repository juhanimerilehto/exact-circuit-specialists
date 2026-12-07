"""Checked text normalization for explicit state-preparation contracts.

This boundary only parses named states and reformats their literal parameters.
It has no gate, decomposition, or circuit assembly code.
"""

from decimal import Decimal
import re

from model.specialist_router import SPECIALISTS, dispatch_for
from model.specialist_router_guard import CARDINALS, WIDTH, constraints

VALUE = r'[-+]?\d+(?:\.\d+)?'
WIRE = r'(?:q\[?|(?:qubit|wire)\s+)(\d+)\]?'
PRODUCT_BINDINGS = (
    (rf'\b{WIRE}\s*(?::\s*(?:theta|p)\s*=|(?:is|phase|angle)(?:\s+also)?\s+|=)\s*({VALUE})',False),
    (rf'({VALUE})\s*(?:radians?\s+)?on (?:wire|qubit)\s+(\d+)',True),
    (rf'for the local state on (\d+), take its parameter to be ({VALUE})\s+radians',False),
    (rf'({VALUE}) denotes the angle of the factor at wire (\d+)',True),
    (rf'for the factor on wire (\d+), the relative phase is ({VALUE})\s+radians',False),
    (rf'phase ({VALUE}) at position (\d+)',True),
    (rf'\b(?:wire|qubit)\s+(\d+)\s+(?:has|gets|takes|uses)\s+(?:phase|angle|value|relative phase)?\s*({VALUE})',False),
    (rf'(?:angle|phase)\s+({VALUE})\s+(?:for|belongs to)\s+(?:wire|qubit)\s+(\d+)',True),
)
WHOLE_KET = re.compile(r'\|([01]{2,})>')
PHASE = r'-?(?:pi(?:/2)?|\d+(?:\.\d+)?)'
ENT_PHASES = (
    rf'exp\(\s*i\s*\*?\s*(?:\(\s*({PHASE})\s*\)|({PHASE}))\s*\)',
    rf'\bphase of the second\s+({PHASE})\s+radians\s+relative to',
    rf'\bsecond branch\s+has (?:a )?relative phase\s+({PHASE})\s+radians\s+to the first',
    rf'\brelative phase\s+({PHASE})\s+radians\s+on the second',
)
ZERO_START = re.compile(r'(?:\b(?:initial\w*|start\w*|begin\w*|from)\b.{0,48}(?:all[- ]zero|\bzero\b|\|0>)|\bzero(?:ed|-initialized) qubits)',re.I)
LSB = re.compile(r'\b(?:q\[?0\]?|qubit\s+0)\s+(?:is\s+)?(?:the\s+)?least significant',re.I)
RESTRICTIONS = re.compile(r'\b(?:arbitrary\s+(?:\w+\s+){0,2}input|then\s+reset|two\s+different\s+outputs|'
                          r'(?:apply|perform)\s+(?:an?\s+)?(?:inverse\s+)?qft|measur(?:e|ing)\s+(?:each|every|all))\b',re.I)
ALL_ZERO = re.compile(r'\b(?:phase|angles?)\s+(?:(?:is|are)\s+)?zero on (?:every|all) wires?\b',re.I)


def widths_in(text):
    values = {int(raw) if raw.isdecimal() else CARDINALS[raw.lower()] for raw in WIDTH.findall(text)}
    matches = re.findall(r'\b(\d{1,4}|two|three|four|five|six)[- ]qubit\s+(?:circuit|product|register|state)',text,re.I)
    values.update(int(raw) if raw.isdecimal() else CARDINALS[raw.lower()] for raw in matches)
    return values


def phase_decimal(text):
    if not re.fullmatch(VALUE,text):
        raise ValueError('signed decimal required')
    value=Decimal(text)
    if value and not Decimal('0.110001')<=abs(value)<=Decimal('2.899999'):
        raise ValueError('outside tested numerical range')
    if any(digit!='0' for digit in text.partition('.')[2][6:]):
        raise ValueError('outside tested precision')
    return int(value*1_000_000)


def product_values(text, width):
    values={}
    for pattern,reverse in PRODUCT_BINDINGS:
        for match in re.finditer(pattern,text,re.I):
            wire,number=match.groups()[::-1] if reverse else match.groups()
            q=int(wire)
            try:
                value=phase_decimal(number)
            except ValueError:
                return 'UNSUPPORTED',None,'parameter_outside_numeric_scope'
            if q>=width:
                return 'CLARIFY',None,'wire_outside_declared_width'
            if q in values and values[q]!=value:
                return 'CLARIFY',None,'conflicting_values_for_wire'
            values[q]=value
    if set(values)!=set(range(width)):
        return 'CLARIFY',None,'exact_wire_map_not_verified'
    if not any(values.values()):
        return 'UNSUPPORTED',None,'all_product_parameters_zero'
    return None,[values[q] for q in range(width)],'literal_map_verified'


def checked_spec(text, model_decision):
    lowered=text.lower()
    kets=list(dict.fromkeys(WHOLE_KET.findall(text)))
    bare=re.search(r'basis strings\s*:\s*([01]{2,})\s+and\s+([01]{2,})',text,re.I)
    if not kets and bare:
        kets=list(bare.groups())
    local_real=('cos' in lowered and 'sin' in lowered or 'cosine' in lowered and 'sine' in lowered)
    local_complex=bool(re.search(r'\b(?:equatorial|relative phases?|phase ratio)\b|exp\(\s*i',lowered))
    family='ENTANGLED' if kets else 'EQUATORIAL' if local_complex else 'REAL' if local_real else None
    safe,reason=constraints(text,family or model_decision)
    positive_operation=any(not re.search(r'\b(?:no|not|never|without|omit|don[’\']t|avoid)\b[^.!?]*$',
        lowered[max(0,match.start()-26):match.start()]) for match in RESTRICTIONS.finditer(lowered))
    if positive_operation or (local_real and local_complex and not kets):
        return 'UNSUPPORTED',None,'explicit_out_of_scope_task'
    if reason!='no_known_structural_conflict' and safe not in SPECIALISTS:
        return safe,None,reason
    widths=widths_in(text)
    if family is None:
        return ('UNSUPPORTED' if model_decision=='UNSUPPORTED' else 'CLARIFY'),None,'state_family_not_verified'
    if len(widths)!=1:
        return 'CLARIFY',None,'one_explicit_width_required'
    width=widths.pop()
    if width not in (range(2,6) if family=='ENTANGLED' else range(2,4)):
        return 'UNSUPPORTED',None,'register_width_outside_contract'
    if not ZERO_START.search(text):
        return 'CLARIFY',None,'explicit_zero_initialization_required'
    if family in ('REAL','EQUATORIAL') and ALL_ZERO.search(text):
        return 'UNSUPPORTED',None,'all_product_parameters_zero'
    if family=='ENTANGLED':
        if len(kets)!=2 or any(len(branch)!=width for branch in kets):
            return 'CLARIFY',None,'two_valid_ordered_branch_literals_required'
        a,b=kets
        if any(x==y=='1' for x,y in zip(a,b)) or sum(x!=y for x,y in zip(a,b))<2:
            return 'UNSUPPORTED',None,'branch_support_outside_contract'
        if not LSB.search(text):
            return 'CLARIFY',None,'explicit_bit_convention_required'
        if not re.search(r'(?:same magnitude|equal\s*(?:-| )?weight|equal\s+magnitude|1/sqrt\(2\)|/sqrt\(2\))',lowered):
            result='UNSUPPORTED' if re.search(r'sqrt\(3\)|unequal',lowered) else 'CLARIFY'
            return result,None,'equal_branch_magnitudes_not_verified'
        if 'radian' not in lowered:
            return 'CLARIFY',None,'explicit_phase_units_required'
        phases=[]
        for pattern in ENT_PHASES:
            phases.extend(value for match in re.finditer(pattern,lowered) for value in match.groups() if value is not None)
        if len(set(phases))!=1:
            return 'CLARIFY',None,'one_explicit_ordered_relative_phase_required'
        phase=phases[0]
        if phase not in ('0','pi/2','pi','-pi/2'):
            try:
                microradians=phase_decimal(phase)
                phase=f'{microradians/1_000_000:.6f}' if microradians else '0'
            except ValueError:
                return 'UNSUPPORTED',None,'phase_outside_contract'
        return family,dict(n=width,a=a,b=b,phase=phase),'literal_branch_contract_verified'
    if 'radian' not in lowered:
        return 'CLARIFY',None,'explicit_phase_units_required'
    if not re.search(r'\b(?:product|independent\w*|separate|separable|each)\b',lowered):
        return 'CLARIFY',None,'independent_factors_not_verified'
    if family=='EQUATORIAL' and not re.search(r'(?:equatorial|equal\s+magnitudes?|sqrt\(2\))',lowered):
        return 'CLARIFY',None,'balanced_complex_factors_not_verified'
    refused,values,reason=product_values(text,width)
    if refused:
        return refused,None,reason
    return family,dict(n=width,values=values),reason


def canonical(route, spec):
    if route=='ENTANGLED':
        from model.entangled_specialist_spec import request
        return request(spec,0)
    order=tuple(range(spec['n']))
    if route=='REAL':
        from model.real_product_data import render
        return render(spec['values'],order,0)
    if route=='EQUATORIAL':
        import random
        from model.equatorial_product_data import prompt_for
        return prompt_for(spec['values'],order,0,random.Random(0))
    raise ValueError('Explicit supported state required before formatting')


def checked_dispatch(requests, outputs):
    decisions=dispatch_for(requests,outputs)
    routed=[]
    for source,item in zip(requests,decisions,strict=True):
        label,spec,reason=checked_spec(source['prompt'],item['decision'])
        row=dict(id=item['id'],model_decision=item['decision'],decision=label,forwarded=spec is not None,
                 reason=reason,original_prompt_sha256=item['original_prompt_sha256'])
        if spec is not None:
            row.update(prompt=canonical(label,spec),verified_source_values=spec)
        else:
            row['message']=('Please provide the missing or ambiguous state details.' if label=='CLARIFY'
                            else 'This request falls outside the available specialist scopes.')
        routed.append(row)
    return routed
