"""Evaluator-only reference witness construction. Never used on model answers.

Static copy of capability_build.reference, removing only its final forced
u3/cx transpilation and QASM export. Original frozen helper functions retained.
Native standard gates can therefore provide a shorter complete answer witness.
"""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import StatePreparation
from .capability_build import apply_ops, qft, mark, xor, increment

SOURCE_REFERENCE_AST_SHA256 = 'fafdeb97c8601478815611604081c1321f6a6f4ff22f28581967db12e65e9469'

def construct_reference(s):
    n, kind = (s['n'], s['kind'])
    c = QuantumCircuit(n, s.get('classical', 0))
    wires = s.get('wires', [])
    if kind in ('sequence', 'inverse'):
        apply_ops(c, s['ops'])
        if kind == 'inverse':
            c = c.inverse()
    elif kind == 'controlled':
        for q, v in zip(wires[:-1], s['values']):
            if not v:
                c.x(q)
        if s['gate'] == 'x':
            c.mcx(wires[:-1], wires[-1])
        else:
            getattr(c, 'crz' if s['gate'] == 'rz' else 'cp')(s['angle'], *wires)
        for q, v in zip(wires[:-1], s['values']):
            if not v:
                c.x(q)
    elif kind == 'product':
        for q, (theta, phi) in enumerate(s['angles']):
            c.ry(theta, q)
            c.p(phi, q)
    elif kind == 'bell':
        c.h(wires[0])
        for q in wires[1:]:
            c.cx(wires[0], q)
        c.p(s['phase'], wires[0])
        for q, bit in enumerate(s['bits']):
            if bit:
                c.x(q)
    elif kind == 'graph':
        for q in range(n):
            c.h(q)
        for a, b in s['edges']:
            c.cz(a, b)
    elif kind == 'w':
        v = np.zeros(1 << len(wires), complex)
        for j in range(len(wires)):
            v[1 << j] = 1 / np.sqrt(len(wires))
        c.append(StatePreparation(v), wires)
        for j, q in enumerate(wires):
            c.p(j * s['phase'], q)
    elif kind == 'fourier':
        qft(c, wires, s['inverse'])
    elif kind == 'mark':
        mark(c, s['marked'])
    elif kind == 'parity':
        for q in wires:
            c.z(q)
    elif kind == 'xor':
        xor(c, wires, s['truth'])
    elif kind == 'addition':
        block = QuantumCircuit(n)
        for _ in range(abs(s['amount'])):
            increment(block, wires, s.get('control'))
        c.compose(block.inverse() if s['amount'] < 0 else block, inplace=True)
    elif kind == 'grover':
        mark(c, s['marked'])
        for q in range(n):
            c.h(q)
        mark(c, 0)
        for q in range(n):
            c.h(q)
    elif kind in ('bv', 'dj'):
        if kind == 'bv':
            c.x(wires[-1])
        for q in wires:
            c.h(q)
        xor(c, wires, s['truth'])
        for q in wires[:-1]:
            c.h(q)
    elif kind == 'qpe':
        for j, q in enumerate(wires[:-1]):
            c.h(q)
            c.cp(s['angle'] * 2 ** j, q, wires[-1])
        qft(c, wires[:-1], True)
    elif kind == 'qaoa':
        for a, b in s['edges']:
            c.cx(a, b)
            c.rz(2 * s['gamma'], b)
            c.cx(a, b)
        for q in range(n):
            c.rx(2 * s['beta'], q)
    elif kind == 'pauli':
        for q, letter in zip(wires, s['letters']):
            if letter == 'Y':
                c.sdg(q)
            if letter in 'XY':
                c.h(q)
        for q in wires[:-1]:
            c.cx(q, wires[-1])
        c.rz(s['angle'], wires[-1])
        for q in reversed(wires[:-1]):
            c.cx(q, wires[-1])
        for q, letter in zip(wires, s['letters']):
            if letter in 'XY':
                c.h(q)
            if letter == 'Y':
                c.s(q)
    elif kind == 'encoder':
        if s['variant'] == 'decode':
            for q in wires:
                c.h(q)
        c.cx(wires[0], wires[1])
        c.cx(wires[0], wires[2])
        if s['variant'] == 'phase':
            for q in wires:
                c.h(q)
    elif kind == 'syndrome':
        for pair, anc in zip(s['pairs'], wires):
            for q in pair:
                c.cx(q, anc)
    elif kind == 'conjugate':
        block = QuantumCircuit(n)
        qft(block, wires) if s['basis'] == 'fourier' else apply_ops(block, s['ops'])
        c.compose(block, inplace=True)
        c.rz(s['angle'], s['target'])
        c.compose(block.inverse(), inplace=True)
    elif kind == 'readout':
        apply_ops(c, s['ops'])
        for q, bit in s['mapping']:
            c.measure(q, bit)
    else:
        raise ValueError(kind)
    return c
