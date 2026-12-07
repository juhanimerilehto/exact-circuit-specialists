"""Offline state specifications/data fixtures, never an inference compiler."""
import ast
import hashlib
import itertools
import json
import math
import operator
import re

import numpy as np

ANCHORS = ('0', 'pi/2', 'pi', '-pi/2')


def phase(text):
    """Evaluate only finite real arithmetic and pi; never Python eval."""
    ops = {ast.Add: operator.add, ast.Sub: operator.sub,
           ast.Mult: operator.mul, ast.Div: operator.truediv}
    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.Name) and node.id == 'pi': return math.pi
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return visit(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](visit(node.left), visit(node.right))
        raise ValueError('Only real phase arithmetic and pi are permitted')
    if len(text) > 64: raise ValueError('Phase expression bound')
    result = float(visit(ast.parse(text, mode='eval').body))
    if not math.isfinite(result): raise ValueError('Finite phase required')
    return result


def validate(spec, admission=True):
    n, a, b, angle = (spec[k] for k in ('n', 'a', 'b', 'phase'))
    if type(n) is not int or not 2 <= n <= 5: raise ValueError('Width 2-5 required')
    if any(not isinstance(x, str) or re.fullmatch('[01]{'+str(n)+'}', x) is None for x in (a, b)):
        raise ValueError('Exact n-bit basis strings required')
    aa, bb = int(a, 2), int(b, 2); mask = aa ^ bb
    if not 2 <= mask.bit_count() <= 5 or aa & ~mask or bb & ~mask:
        raise ValueError('At least two differing wires and zero spectators required')
    value = phase(angle)
    if admission and angle not in ANCHORS:
        if not re.fullmatch(r'-?\d\.\d{6}', angle) or not 0.110001 <= abs(value) <= 2.899999:
            raise ValueError('Declared six-decimal range or exact anchor required')
    return n, aa, bb, value


def canonical(spec):
    n, a, b, angle = validate(spec, admission=False)
    if a & ((a ^ b) & -(a ^ b)): a, b, angle = b, a, -angle
    angle = (angle + math.pi) % (2 * math.pi) - math.pi
    return n, a, b, round(angle, 12)


def key(spec):
    return hashlib.sha256(json.dumps(canonical(spec), separators=(',', ':')).encode()).hexdigest()


def target(spec):
    """Analytic amplitudes, independent of any reference circuit construction."""
    n, a, b, angle = validate(spec, admission=False)
    result = np.zeros(1 << n, complex)
    result[a] = 1 / math.sqrt(2)
    result[b] = np.exp(1j * angle) / math.sqrt(2)
    return result


def distance(actual, expected):
    if actual.shape != expected.shape or not np.isfinite(actual).all(): return float('inf')
    pivot = int(np.argmax(np.abs(expected))); ratio = actual[pivot] / expected[pivot]
    if abs(ratio) < 1e-15: return float('inf')
    return float(np.max(np.abs(actual - expected * ratio / abs(ratio))))


def reference(spec):
    """Training/evaluator-only constructor; a model must generate its own program."""
    n, a, b, _ = validate(spec)
    mask = a ^ b; root = (mask & -mask).bit_length() - 1
    if a & (1 << root): raise ValueError('Stored reference needs canonical branch orientation')
    gates = [f'h q[{root}];']
    gates += [f'cx q[{root}],q[{w}];' for w in range(n) if w != root and mask & (1 << w)]
    gates += [f'x q[{w}];' for w in range(n) if a & (1 << w)]
    if spec['phase'] != '0': gates.append(f'u1({spec["phase"]}) q[{root}];')
    return 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q['+str(n)+'];\n'+'\n'.join(gates)+'\n'


def shapes(n):
    for count in range(2, n + 1):
        for wires in itertools.combinations(range(n), count):
            mask = sum(1 << w for w in wires)
            for bits in range(1 << (count - 1)):
                a = sum(((bits >> i) & 1) << w for i, w in enumerate(wires[1:]))
                yield dict(n=n, a=format(a, '0'+str(n)+'b'), b=format(a ^ mask, '0'+str(n)+'b'))


def features(spec):
    n, a, b, angle = validate(spec)
    active = (a ^ b).bit_count()
    return dict(width=n, active=active, spectators=n-active, phase_kind='anchor' if spec['phase'] in ANCHORS else 'decimal',
                negative=angle < 0, nonuniform_branches=a != 0, noncontiguous=bool((a ^ b) != ((1 << active)-1) << (((a ^ b) & -(a ^ b)).bit_length()-1)))


def negate(text):
    return {'0': '0', 'pi': '-pi', '-pi': 'pi', 'pi/2': '-pi/2', '-pi/2': 'pi/2'}.get(text,
        text[1:] if text.startswith('-') else '-'+text)


def request(spec, style):
    """Eight fixed AI-authored forms; none exposes gates or a circuit scaffold."""
    validate(spec)
    if style not in range(8): raise ValueError('Eight forms only')
    n, a, b, angle = spec['n'], spec['a'], spec['b'], spec['phase']
    if style % 2: a, b, angle = b, a, negate(angle)
    order = '|'+''.join(f'q[{w}]' for w in reversed(range(n)))+'>'
    ends = f'Bits in a printed ket are ordered {order}; q[0] is least significant. '
    ends += ('Use no additional qubits, classical registers, measurements, reset or conditions. '
             'Equality is up to one overall global phase. Return the complete OpenQASM 2.0 program only, with qelib1.inc.')
    forms = (
        f'Start with exactly {n} qubits in the all-zero state. Prepare (|{a}> + exp(i*({angle}))*|{b}>)/sqrt(2). The phase is in radians. ',
        f'On exactly {n} initially zero qubits, the desired normalized state has amplitude 1/sqrt(2) at |{a}> and exp(i*({angle}))/sqrt(2) at |{b}>; all other amplitudes are zero. The phase is in radians. ',
        f'Prepare an equal-weight coherent superposition of |{a}> and |{b}> on exactly {n} qubits, initially all zero. Each branch has magnitude 1/sqrt(2). The second branch has relative phase {angle} radians to the first. Every other amplitude must be zero. ',
        f'Exactly {n} qubits begin at zero. Required state: (|{a}> + exp(i*({angle}))*|{b}>)/sqrt(2). Angles are radians. ',
        f'The register contains exactly {n} qubits, initially all zero. Its final state must have only two occupied basis strings: {a} and {b}. Their amplitudes, in that order, are 1/sqrt(2) and exp(i*({angle}))/sqrt(2). Interpret the phase in radians. ',
        f'Create a phase Bell/GHZ-type state with first branch |{a}> and second branch |{b}>. Give both equal magnitude 1/sqrt(2), with relative phase {angle} radians on the second. All unlisted amplitudes are zero. Use exactly {n} qubits starting at zero. ',
        f'Synthesize a state-preparation circuit for exactly {n} zero-initialized qubits. The target vector is (|{a}> + exp(i*({angle}))*|{b}>)/sqrt(2), with the exponent parameter in radians. ',
        f'Use exactly {n} qubits beginning in the all-zero state. The only nonzero amplitudes are at |{a}> and |{b}>. The amplitude ratio of the second to the first is exp(i*({angle})); both have magnitude 1/sqrt(2). The relative phase is in radians. ',
    )
    return forms[style] + ends


def readback(text):
    """Independent textual field recovery for offline prompt auditing only."""
    widths = set(map(int, re.findall(r'exactly (\d+) (?:initially zero |zero-initialized )?qubits', text, re.I)))
    if len(widths) != 1: raise ValueError('One explicit register width required')
    n = widths.pop()
    branches = re.findall(r'\|([01]+)>', text)
    if not branches:
        match = re.search(r'basis strings: ([01]+) and ([01]+)', text)
        if match: branches = list(match.groups())
    if len(branches) != 2: raise ValueError('Two explicit branches required')
    match = re.search(r'exp\(i\*\(([^()]+)\)\)', text)
    if match: angle = match[1]
    else:
        match = re.search(r'relative phase ([^ ]+) radians', text)
        if not match: raise ValueError('Explicit relative phase required')
        angle = match[1]
    if 'q[0] is least significant' not in text or 'sqrt(2)' not in text or 'zero' not in text:
        raise ValueError('Ordering, normalization and initial state required')
    return dict(n=n, a=branches[0], b=branches[1], phase=angle)
