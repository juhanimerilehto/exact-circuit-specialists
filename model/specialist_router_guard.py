"""Conservative, separately measured checks on the router's proposed dispatch."""

from decimal import Decimal
import re

from model.specialist_router import SPECIALISTS, dispatch_for

CARDINALS = {'one':1,'two':2,'three':3,'four':4,'five':5,'six':6,'seven':7,'eight':8}
WIDTH = re.compile(r'\b(\d{1,4}|one|two|three|four|five|six|seven|eight)\s+(?:(?:initially|all|exactly|zero|zeroed|zero-initialized)\s+){0,3}qubits?\b',re.I)
KET = re.compile(r'\|([01]{2,})>')
DECIMAL = re.compile(r'(?<![\w.])-?\d+\.\d+(?![\w.])')
MISSING = re.compile(
    r'\b(?:forgot\s+(?:to|the|which)|yet\s+to\s+(?:choose|provide|decide|specify)|'
    r'(?:haven[’\']t|have not)\s+(?:provided|specified|selected|said|decided|chosen)|'
    r'(?:not|never)\s+(?:known|stated|specified|decided)|still\s+(?:undecided|unknown)|'
    r'(?:could|can|might)\s+be\s+(?:\w+\s+){0,3}or\b)', re.I)
OPERATIONS = re.compile(
    r'\b(?:reset\s+(?:all|every|the|qubit|wire)|'
    r'measur(?:e|ing)\s+(?:each|both|all|every|the|qubit|wire)|'
    r'apply\s+(?:an?\s+)?(?:inverse\s+)?(?:qft|fourier transform)|'
    r'(?:on|to)\s+(?:an?\s+)?arbitrary\s+(?:\w+[- ]?){0,3}input)\b',re.I)


def constraints(prompt, proposed):
    """Report independently visible contradictions. Unrecognized grammar stays unproven."""
    lowered = prompt.lower()
    for action in OPERATIONS.finditer(lowered):
        prior=lowered[max(0,action.start()-26):action.start()]
        if not re.search(r'\b(?:no|not|never|without|omit|don[’\']t|avoid)\b[^.!?]*$',prior):
            return 'UNSUPPORTED','explicit_out_of_scope_operation'
    kets=list(dict.fromkeys(KET.findall(prompt)))
    unbracketed=re.search(r'basis strings\s*:\s*([01]{2,})\s+and\s+([01]{2,})',prompt,re.I)
    if not kets and unbracketed:
        kets=list(unbracketed.groups())
    if len(kets)==2:
        a,b=kets
        if (len(a)!=len(b) or not 2<=len(a)<=5 or sum(x!=y for x,y in zip(a,b))<2
                or any(x==y=='1' for x,y in zip(a,b))):
            return 'UNSUPPORTED','basis_shape_outside_entangled_contract'
    widths={int(w) if w.isdecimal() else CARDINALS[w.lower()] for w in WIDTH.findall(prompt)}
    if widths and all(n not in (2,3,4,5) for n in widths):
        return 'UNSUPPORTED','explicit_width_outside_all_contracts'
    if proposed in ('REAL','EQUATORIAL') and len(widths)==1 and next(iter(widths)) not in (2,3) and not kets:
        return 'UNSUPPORTED','explicit_width_outside_product_contract'
    if MISSING.search(prompt):
        return 'CLARIFY','explicit_missing_or_undecided_requirement'
    if proposed in SPECIALISTS:
        source_without_version=re.sub(r'openqasm\s+\d+\.\d+', '', prompt, flags=re.I)
        for token in DECIMAL.findall(source_without_version):
            value=abs(Decimal(token))
            if value and (value<Decimal('0.110001') or value>Decimal('2.899999') or
                          any(digit!='0' for digit in token.split('.')[1][6:])):
                return 'UNSUPPORTED','explicit_decimal_outside_tested_precision_or_range'
        if kets and proposed!='ENTANGLED':
            return 'CLARIFY','whole_register_kets_conflict_with_product_route'
    return proposed,'no_known_structural_conflict'


def guarded_dispatch(requests, outputs):
    baseline=dispatch_for(requests,outputs)
    results=[]
    for source,item in zip(requests,baseline,strict=True):
        old=item['decision']
        new,reason=constraints(source['prompt'],old)
        row=dict(item,model_decision=old,guard_reason=reason)
        if new!=old:
            if new in SPECIALISTS:
                raise ValueError('The guard cannot introduce a specialist dispatch')
            row.update(decision=new,forwarded=False,message=(
                'Please clarify the missing or conflicting state specifications.' if new=='CLARIFY'
                else 'The requested operation or state lies outside the available specialist scopes.'))
            row.pop('prompt',None)
        results.append(row)
    return results
