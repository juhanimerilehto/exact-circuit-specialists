"""Automatic dispatch for complete state requests in a restricted grammar."""

import re

from model.specialist_router_checked import canonical, phase_decimal
from model.specialist_router_review import reviewed_dispatch
from model.specialist_router import dispatch_for

DECIMAL = r'[+-]?[0-9](?:\.[0-9]{1,6})?'
ASSIGNMENT = rf'(q(?:\[[0-2]\]|[0-2]))\s*=\s*({DECIMAL})'
WIRE_MAP = rf'{ASSIGNMENT}(?:\s*(?:[,;]|\band\b)\s*{ASSIGNMENT}){{1,2}}'
PRODUCT_PREFIX = (
    r'(?:Start from (?:the zero state of|zero on) (?P<n1>[23]) qubits|'
    r'(?:Start|Begin) with (?P<n2>[23]) (?:zero qubits|qubits in (?:the all-zero state|zero))|'
    r'Initialize (?P<n3>[23]) qubits to zero)\. '
)
OUTPUT = (
    r'(?: (?:Return|Send|Provide) (?:the |a )?complete OpenQASM 2\.0 (?:code|program|circuit)'
    r' with qelib1\.inc(?: using that register only)?\.'
    r'(?: (?:No measurements or classical bits|Leave the register unmeasured and use no classical bits)\.)?)?'
)
REAL = (
    r'(?:Produce the product of|Prepare independent real factors) '
    r'cos\((?P<angle>[a-z])/2\)\s*\|0>\s*\+\s*sin\((?P=angle)/2\)\s*\|1>'
    rf'(?: using (?P<using_map>{WIRE_MAP})(?:, all)? in radians|\. Angles in radians: (?P<radian_map>{WIRE_MAP}))\.'
)
EQUATORIAL = (
    r'(?:The target is an equatorial product of local factors with state|'
    r'The joint target is the product of factors|Prepare independent equatorial factors) '
    r'\(\|0>\s*\+\s*exp\(i\*[a-z]\)\s*\|1>\)/sqrt\(2\)'
    rf'(?:\. Assign (?P<using_map>{WIRE_MAP}) in radians|\. Phases in radians: (?P<phase_map>{WIRE_MAP}))\.'
)
BIT_ORDER = (
    r'(?:Qubit 0 is (?:the )?least significant(?: bit)?|'
    r'The rightmost bit is qubit 0|Read (?:qubit 0|q0) as (?:the )?least significant bit)\.'
)
PHASE = rf'(?:pi(?:/2)?|-pi/2|{DECIMAL})'
ENTANGLED = (
    r'(?:Use (?P<n1>[2-5]) qubits initialized to zero|'
    r'(?:Start|Begin) with (?P<n2>[2-5]) (?:zero qubits|qubits in (?:the all-zero state|zero))|'
    r'Start from zero on (?P<n3>[2-5]) qubits)\. '
    rf'(?:Prepare \(\|(?P<a1>[01]{{2,5}})>\s*\+\s*exp\(i\*\((?P<p1>{PHASE})\)\)\s*\*?\s*\|(?P<b1>[01]{{2,5}})>\)/sqrt\(2\)\. '
    rf'|Define the nonzero amplitudes as 1/sqrt\(2\) on \|(?P<a2>[01]{{2,5}})> and '
    rf'exp\(i\*\((?P<p2>{PHASE})\)\)/sqrt\(2\) on \|(?P<b2>[01]{{2,5}})>\. )'
    r'(?:Use radians|The phase is in radians)\. ' + BIT_ORDER
)
REQUESTS = (
    ('REAL', re.compile(PRODUCT_PREFIX + REAL + OUTPUT, re.I | re.ASCII)),
    ('EQUATORIAL', re.compile(PRODUCT_PREFIX + EQUATORIAL + OUTPUT, re.I | re.ASCII)),
    ('ENTANGLED', re.compile(ENTANGLED + OUTPUT, re.I | re.ASCII)),
)


def parse_complete_request(text):
    """Return only exact source fields after consuming the entire request."""
    if len(text) > 4096:
        return None
    for family, pattern in REQUESTS:
        match = pattern.fullmatch(text.strip())
        if match is not None:
            break
    else:
        return None
    fields = match.groupdict()
    width = int(fields['n1'] or fields['n2'] or fields['n3'])
    try:
        if family == 'ENTANGLED':
            a, b = fields['a1'] or fields['a2'], fields['b1'] or fields['b2']
            if len(a) != width or len(b) != width or (int(a, 2) & int(b, 2)):
                return None
            if (int(a, 2) ^ int(b, 2)).bit_count() < 2:
                return None
            phase = (fields['p1'] or fields['p2']).lower()
            if 'pi' not in phase:
                value = phase_decimal(phase)
                phase = f'{value/1_000_000:.6f}' if value else '0'
            return family, dict(n=width, a=a, b=b, phase=phase)

        assignments = fields['using_map'] or fields.get('radian_map') or fields.get('phase_map')
        pairs = re.findall(ASSIGNMENT, assignments, re.ASCII | re.I)
        values = {int(wire.strip('qQ[]')): phase_decimal(value) for wire, value in pairs}
    except ValueError:
        return None
    if len(pairs) != width or set(values) != set(range(width)) or not any(values.values()):
        return None
    return family, dict(n=width, values=[values[wire] for wire in range(width)])


def complete_request_dispatch(requests, outputs):
    results = {}
    pending = []
    for source, row in zip(requests, dispatch_for(requests, outputs), strict=True):
        ident = row['id']
        text = source['prompt']
        record = dict(id=ident, model_decision=row['decision'],
                      original_prompt_sha256=row['original_prompt_sha256'])
        if len(text) > 4096:
            results[ident] = dict(record, decision='CLARIFY', forwarded=False, reason='request_length_limit',
                                  message='Please send one concise state-preparation request.')
        elif (verified := parse_complete_request(text)) is not None:
            family, spec = verified
            results[ident] = dict(
                record, decision=family, forwarded=True, reason='whole_request_matched',
                prompt=canonical(family, spec), verified_source_values=spec,
            )
        else:
            pending.append(source)
    if pending:
        identifiers = {row['id'] for row in pending}
        records = reviewed_dispatch(pending, [row for row in outputs if row['id'] in identifiers])
        results.update((row['id'], row) for row in records)
    return [results[row['id']] for row in requests]
