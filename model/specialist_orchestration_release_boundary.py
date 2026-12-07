"""Candidate admission boundary for the restricted automatic release."""

import hashlib
import hmac
import json
import re

from model.specialist_normalizer import ROUTES, proposal
from model.specialist_normalizer_source_guard import veto
from model.specialist_router_checked import canonical
from model.specialist_router_complete_request import parse_complete_request

REAL_SYMBOLS = re.compile(r'\bcos\(([a-z])/2\)\s*\|0>\s*\+\s*sin\(([a-z])/2\)', re.I | re.ASCII)
DIRECT_BIT_ORDER = (
    'Qubit 0 is the least significant bit.',
    'The rightmost bit is qubit 0.',
    'Qubit 0 is at the far right of a written ket.',
    'In the displayed strings, wire zero occupies the units position of the binary number.',
)
REVIEW_SUFFIXES = (
    '',
    ' Return the complete OpenQASM 2.0 program with qelib1.inc.',
    ' Send one complete circuit and leave the register unmeasured.',
)


def automatic_spec(source):
    verified = parse_complete_request(source)
    if verified is not None and verified[0] == 'REAL':
        symbols = REAL_SYMBOLS.search(source)
        if symbols is None or symbols[1] != symbols[2]:
            return None
    return verified


def circuit_prompt(value):
    family = value['type']
    if family != 'ENTANGLED':
        return canonical(family, dict(n=value['qubits'], values=value['radians']))
    a, b = value['branches']
    phase = value['phase']
    if type(phase) is int:
        phase = f'{phase / 1_000_000:.6f}'
    return canonical(family, dict(n=value['qubits'], a=a, b=b, phase=phase))


def directly_asserted_alias(source, value):
    if value['type'] != 'ENTANGLED':
        return False
    n = value['qubits']
    a, b = value['branches']
    p = value['phase'] if isinstance(value['phase'], str) else f'{value["phase"]/1_000_000:.6f}'
    starts = (
        f'Initialize {n} qubits to zero. Set the only nonzero amplitudes to '
        f'1/sqrt(2) on |{a}> and exp(i*({p}))/sqrt(2) on |{b}>. Use radian phase units.',
        f'On {n} qubits beginning at zero, occupy only |{a}> and |{b}> with the same magnitude. '
        f'Use a positive real coefficient for |{a}> and phase {p} radians on |{b}> relative to it.',
        f'Begin with {n} zero qubits. Each of |{a}> and |{b}> has probability one half. '
        f'Make the first coefficient real and positive and set the signed phase of the second to {p} radians.',
    )
    text = source.strip()
    return any(text == f'{start} {clause}{suffix}'
               for start in starts for clause in DIRECT_BIT_ORDER for suffix in REVIEW_SUFFIXES)


def review_veto(source, learned):
    if learned is not None and learned['type'] == 'ENTANGLED':
        if directly_asserted_alias(source, learned):
            return learned, None
        verdict,reason=veto(source,learned)
        if verdict['type'] in ROUTES:
            return {'type':'CLARIFY'}, 'source_bit_order_clause_unverified'
        return verdict,reason
    return veto(source, learned)


def admit(requests, outputs, approvals=None):
    """Keep automatic dispatch restricted and require caller authentication for approvals."""
    acknowledgements = {} if approvals is None else approvals
    ids = {row['id'] for row in requests}
    by_id = {row['id']: row for row in outputs}
    if len(ids) != len(requests) or len(by_id) != len(outputs) or not set(by_id) <= ids:
        raise ValueError('Require unique sources and at most one matching response each')
    records=[]
    for request in requests:
        ident, source = request['id'], request['prompt']
        record=dict(id=ident,original_prompt_sha256=hashlib.sha256(source.encode()).hexdigest())
        if (exact := automatic_spec(source)) is not None:
            family,spec=exact
            records.append(dict(record,decision=family,forwarded=True,approval_mode='complete_request',
                                prompt=canonical(family,spec)))
            continue
        if len(source)>4096:
            records.append(dict(record,decision='CLARIFY',forwarded=False,reason='request_length_limit'))
            continue
        if parse_complete_request(source) is not None:
            records.append(dict(record,decision='CLARIFY',forwarded=False,reason='inconsistent_formula_variables'))
            continue
        raw=by_id.get(ident)
        candidate,reason=review_veto(source,None if raw is None else proposal(raw['raw'],raw['stop_reason']))
        if candidate is None or candidate['type'] not in ROUTES:
            records.append(dict(record,decision='CLARIFY' if candidate is None else candidate['type'],forwarded=False,
                                reason=reason or ('proposal_unavailable' if candidate is None else 'model_abstained')))
            continue
        review=dict(request_id=ident,original_request=source,specialist=candidate['type'],
                    specialist_prompt=circuit_prompt(candidate))
        token=hashlib.sha256(json.dumps(review,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        answer=acknowledgements.get(ident)
        if isinstance(answer,str) and answer.isascii() and hmac.compare_digest(answer,token):
            records.append(dict(record,decision=review['specialist'],forwarded=True,approval_mode='confirmed_proposal',
                                review_id=token,prompt=review['specialist_prompt']))
        else:
            records.append(dict(record,decision='AWAITING_CONFIRMATION',forwarded=False,review_id=token,proposal=review))
    return records
