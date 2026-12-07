"""Additional checks for explicit restrictions on normalized dispatch."""

import re

from model.specialist_router import dispatch_for
from model.specialist_router_checked import (
    ENT_PHASES, PHASE, WHOLE_KET, canonical, checked_spec,
)

EXTRA_ACTION = re.compile(
    r'\b(?:append|apply|add|follow (?:it|that) with|finish with)\s+(?:(?:an?|the)\s+)?'
    r'(?:[xyzhs]|r[xyz]|c[xyz]|cnot|swap|hadamard|rotation|phase gate)\b|'
    r'\b(?:measure|reset|read out)\s+(?:the|both|either|it|q\d|q\[|all|every|each)\b|'
    r'\b(?:use|allocate|include|add)\s+(?:(?:an?|one|two|\d+)\s+)?'
    r'(?:ancilla(?:ry)?(?: qubit)?s?|extra qubits?|classical (?:bits?|registers?))\b',
    re.I,
)
OTHER_OUTPUT = re.compile(
    r'\bopenqasm\s+3(?:\.\d+)?\b|'
    r'\b(?:qiskit(?:\s+python)?|cirq|quil|qir|pennylane|statevector|gate\s+list)\s+only\b|'
    r'\b(?:deliver|return|provide|output|write|give me)\s+(?:a\s+)?'
    r'(?:qiskit(?:\s+python)?|cirq|quil|qir|pennylane|statevector|gate\s+list)\b', re.I,
)
REVERSED_REAL = re.compile(
    r'\bsin\([^()]+\)\s*(?:on\s+|for\s+)?\|0>\s*(?:\+|and|,)\s*'
    r'cos\([^()]+\)\s*(?:on\s+|for\s+)?\|1>', re.I,
)
NAMED_PHASE = re.compile(
    rf'compared with the first[, ]+the phase on\s+\|([01]{{2,}})>\s+is\s+({PHASE})\s+radians',
    re.I,
)
WRONG_BIT_ORDER = re.compile(
    r'\b(?:q\[?0\]?|qubit\s+0)\s+(?:(?:is|as)\s+)?(?:the\s+)?(?:most significant|leftmost)(?:\s+bit)?\b', re.I,
)
READ_LSB = re.compile(
    r'\bread\s+(?:q\[?0\]?|qubit\s+0)\s+as\s+(?:the\s+)?least significant\s+bit\b', re.I,
)
NEGATION = re.compile(r'\b(?:no|not|never|without|omit|don[’\']t|avoid)\b[^.!?;]*$', re.I)


def asserted(pattern, text):
    for match in pattern.finditer(text):
        prefix = text[max(0, match.start() - 34):match.start()]
        if not NEGATION.search(prefix):
            return True
    return False


def hardened_spec(text, model_decision):
    if asserted(EXTRA_ACTION, text):
        return 'UNSUPPORTED', None, 'additional_circuit_operation_requested'
    if asserted(OTHER_OUTPUT, text):
        return 'UNSUPPORTED', None, 'output_format_outside_scope'
    if REVERSED_REAL.search(text):
        return 'UNSUPPORTED', None, 'explicit_reversal_of_real_amplitudes'
    if re.search(r'\bdegrees?\b|°', text, re.I):
        return 'UNSUPPORTED', None, 'explicit_nonradian_values'
    if asserted(WRONG_BIT_ORDER, text):
        return 'UNSUPPORTED', None, 'explicit_bit_order_outside_scope'

    named_phases = list(NAMED_PHASE.finditer(text))
    if named_phases:
        branches = list(dict.fromkeys(WHOLE_KET.findall(text)))
        if len(named_phases) != 1 or len(branches) != 2:
            return 'CLARIFY', None, 'ordered_phase_owner_not_verified'
        match = named_phases[0]
        branch, phase = match.groups()
        if branch != branches[1] or any(re.search(pattern, text, re.I) for pattern in ENT_PHASES):
            return 'CLARIFY', None, 'ordered_phase_owner_not_verified'
        # Equivalent spelling for one source clause, restricted to the already listed second ket.
        text = f'{text[:match.start()]}relative phase {phase} radians on the second{text[match.end():]}'
    if asserted(READ_LSB, text):
        text = READ_LSB.sub('q0 is least significant', text, count=1)
    return checked_spec(text, model_decision)


def hardened_dispatch(requests, outputs):
    decisions = dispatch_for(requests, outputs)
    results = []
    for source, item in zip(requests, decisions, strict=True):
        label, spec, reason = hardened_spec(source['prompt'], item['decision'])
        row = dict(id=item['id'], model_decision=item['decision'], decision=label,
                   forwarded=spec is not None, reason=reason,
                   original_prompt_sha256=item['original_prompt_sha256'])
        if spec is None:
            row['message'] = ('Please resolve the missing or conflicting state details.' if label == 'CLARIFY'
                              else 'This request falls outside the available specialist scopes.')
        else:
            row.update(prompt=canonical(label, spec), verified_source_values=spec)
        results.append(row)
    return results
