"""Numerical21 data semantics only; never used to repair model completions."""
import ast
from fractions import Fraction
import hashlib
import json
import math

import numpy as np
from qiskit.quantum_info import Operator
from benchmark.capability import parse_raw
from model.scratch_practical_data_v2 import matrix, behavior_key
from model.scratch_short_data import qasm
from model.scratch_wording_data import operation, PORTABLE, CONVENTIONS, UNITARY, LIMITS

FORMS = ('decimal', 'pi')
PLACES = (8, 10, 12, 14, 16)
SEED = 2121


def angle_value(text):
    """Evaluate the generated data's arithmetic independently of QASM parsing."""
    tree = ast.parse(str(text), mode='eval')
    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id == 'pi':
            return math.pi
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add): return left + right
            if isinstance(node.op, ast.Sub): return left - right
            if isinstance(node.op, ast.Mult): return left * right
            return left / right
        raise ValueError('Outside the declared numerical-data expression grammar')
    value = visit(tree)
    if not math.isfinite(value):
        raise ValueError('Nonfinite data angle')
    return value


def angle(rng, form, places=None):
    sign = '-' if rng.randrange(2) else ''
    if form == 'decimal':
        if places not in PLACES:
            raise ValueError('Declared decimal precision required')
        scale = 10 ** places
        magnitude = rng.randrange(11 * 10 ** (places - 2), 29 * 10 ** (places - 1))
        magnitude = magnitude - magnitude % 10 + rng.randrange(1, 10)
        result = f'{sign}{magnitude // scale}.{magnitude % scale:0{places}d}'
    elif form == 'pi':
        denominator = rng.randrange(2, 128)
        low = math.ceil(.11 * denominator / math.pi)
        high = math.floor(2.9 * denominator / math.pi)
        fraction = Fraction(rng.randrange(low, high + 1), denominator)
        numerator, denominator = fraction.numerator, fraction.denominator
        result = sign + ('' if numerator == 1 else str(numerator) + '*') + f'pi/{denominator}'
    else:
        raise ValueError('Unknown numerical form')
    if not .11 <= abs(angle_value(result)) <= 2.9:
        raise ValueError('Declared angle range differs')
    return result


def specification(rng, n, count, form, places=None):
    if n not in range(1, 6) or count not in (1, 3):
        raise ValueError('Outside the proposed numerical21 scope')
    gates = ('x', 'h', 'rx', 'ry', 'rz') + (('cx',) if n > 1 else ())
    selected = [rng.choice(gates) for _ in range(count)]
    if not any(g in ('rx', 'ry', 'rz') for g in selected):
        selected[rng.randrange(count)] = rng.choice(('rx', 'ry', 'rz'))
    ops = []
    for gate in selected:
        wires = rng.sample(range(n), 2) if gate == 'cx' else [rng.randrange(n)]
        theta = angle(rng, form, places) if gate in ('rx', 'ry', 'rz') else None
        ops.append([gate, wires, theta])
    return dict(n=n, ops=ops, mapping=[], classical=0)


def qualified_target(spec):
    """Complete-program equality on arbitrary inputs, including all spectators."""
    raw = qasm(spec)
    numeric = [(gate, wires, angle_value(theta) if theta is not None else None)
               for gate, wires, theta in spec['ops']]
    expected = matrix(spec['n'], numeric)
    circuit, pure, mapping = parse_raw(raw)
    error = float(np.max(np.abs(expected - Operator(pure).data)))
    if (error > 1e-12 or circuit.num_qubits != spec['n'] or circuit.num_clbits or mapping
            or len(pure.data) != len(spec['ops'])):
        raise ValueError('Independent numerical21 target/profile disagreement')
    return raw, expected, error


def wording(spec, style, heldout=False):
    """Existing request families, with the established 1–5-wire scope."""
    n, ops = spec['n'], spec['ops']
    if n not in range(1, 6) or not 1 <= len(ops) <= 3 or style not in range(4):
        raise ValueError('Outside the declared request family')
    if style == 0:
        steps = '; then '.join(operation(op, True, True) for op in ops)
        intro = ('Please supply one complete OpenQASM 2.0 program with qelib1.inc and no surrounding prose. '
                 if heldout else 'Return only one complete OpenQASM 2.0 program without Markdown or explanation. Use qelib1.inc. ')
        return intro + PORTABLE + CONVENTIONS + f'Exactly {n} qubits are available. Apply in sequence: {steps}. ' + UNITARY + LIMITS
    if style == 1:
        steps = '; '.join(operation(op, True) for op in ops)
        intro = 'Generate OpenQASM 2.0 using qelib1.inc. ' if heldout else 'OpenQASM 2.0 only, qelib1.inc. '
        return intro + f'Exactly {n} qubits; zero-based declaration-order wires; radians. ' + ('Sequence: ' if heldout else 'In order: ') + steps + '. Full unitary up to global phase; idle wires unchanged. ' + LIMITS
    if style == 2:
        steps = '; afterwards '.join(operation(op, alternate=heldout) for op in ops)
        intro = 'The requested action, in chronological order, is: ' if heldout else 'Perform the following sequence: '
        return intro + steps + f'. The complete register has exactly {n} qubits. ' + CONVENTIONS + UNITARY + LIMITS + 'Respond with just the complete OpenQASM 2.0 program using qelib1.inc.'
    steps = ', and then '.join(operation(op, alternate=not heldout) for op in ops)
    intro = (f'Could you write the entire OpenQASM 2.0 circuit for exactly {n} qubits? '
             if heldout else f'I need a complete circuit using exactly {n} qubits. ')
    return intro + f'On an arbitrary input, {steps}. ' + CONVENTIONS + UNITARY + LIMITS + 'Use qelib1.inc and return the complete OpenQASM 2.0 program alone.'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def candidate(rng, n, count, form, places=None):
    spec = specification(rng, n, count, form, places)
    raw, expected, error = qualified_target(spec)
    ident = 'num21-candidate-' + digest(spec)
    row = dict(id=ident, group='num21-behavior-' + behavior_key(n, expected),
               family='numerical_rotation', contract='unitary', numerical_form=form,
               decimal_places=places, gate_count=count, spec=spec, reference=raw,
               source=dict(kind='new-parameters-existing-primitive-semantics', seed=SEED),
               joint_pool='numerical_new')
    return row, expected, error
