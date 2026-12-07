"""Reproducible pre-model construction of the fixed capability-v1 release.

Gold circuits are synthesized here only for evaluator validation. Model input
exports contain only id and prompt, never these specifications or circuits.
"""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import random
import zipfile

import numpy as np
from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import Operator, Statevector

from . import capability_math as math

VERSION = "circuit-capability-v1"
CELLS = {
    "single_qubit": ["x_rotation", "y_rotation", "z_rotation", "ordered_local"],
    "controlled": ["conditional_not", "conditional_phase", "conditional_rz", "toffoli"],
    "product_states": ["basis", "real_product", "equatorial_product", "bloch_product"],
    "entanglement": ["bell", "ghz", "graph", "phased_w"],
    "fourier": ["forward", "inverse", "forward_reordered", "inverse_reordered"],
    "oracles": ["marked_phase", "parity_phase", "affine_xor", "truth_table_xor"],
    "arithmetic": ["increment", "constant_add", "constant_subtract", "controlled_add"],
    "algorithms": ["bernstein_vazirani_block", "grover_iteration", "deutsch_jozsa_block", "phase_estimation_block"],
    "variational": ["rotation_entangler", "qaoa_layer", "pauli_evolution", "inverse_ansatz"],
    "error_correction": ["bit_encoder", "phase_encoder", "phase_decoder", "parity_syndrome"],
    "measurement": ["z_readout", "rotated_readout", "prepared_probabilities", "correlated_probabilities"],
    "composition": ["local_then_entangle", "entangle_then_local", "parity_conjugation", "fourier_conjugation"],
}
ANGLE_TEXT = ["pi/6", "-pi/4", "pi/3", "2*pi/5", "-pi/2", "3*pi/7", "pi/8", "-2*pi/3", "0.37", "-0.61", "1.125", "pi/11"]
ANGLES = [np.pi/6, -np.pi/4, np.pi/3, 2*np.pi/5, -np.pi/2, 3*np.pi/7, np.pi/8, -2*np.pi/3, .37, -.61, 1.125, np.pi/11]
PROFILE = (
    'Return only one complete OpenQASM 2.0 program, without Markdown or prose. '
    'Use include "qelib1.inc" and the portable gates U, CX, u1, u2, u3, id, x, y, z, h, s, sdg, t, tdg, '
    'rx, ry, rz, cx, cy, cz, ch, ccx, crz, cu1, cu3; barrier and terminal measure are also allowed. '
    'Decompose other gates into this set. Do not define custom gates, reset, use classical conditions or add ancillas. '
    'Qubit and classical-bit numbers mean declaration order, starting at zero; register names are your choice. '
    'Angles are radians, R_a(t)=exp(-i*t*Pauli_a/2), and phase(t)=diag(1,exp(i*t)). '
)


def angle(rng):
    i = rng.randrange(len(ANGLES))
    return float(ANGLES[i]), ANGLE_TEXT[i]


def ops_text(ops):
    names = {"cx": "controlled-NOT", "cz": "controlled-Z", "p": "phase"}
    chunks = []
    for name, wires, theta in ops:
        param = f"({theta:.16g})" if name in ("rx", "ry", "rz", "p") else ""
        chunks.append(f"{names.get(name, name.upper())}{param} on ordered qubits {wires}")
    return "; then ".join(chunks)


def make_case(family, sub, j):
    seed = int.from_bytes(hashlib.sha256(f"{VERSION}/{family}/{sub}/{j}".encode()).digest()[:8], "big")
    rng = random.Random(seed)
    lower = 1 if family in ("single_qubit", "product_states") else 2
    if family in ("error_correction", "algorithms") or sub in ("ghz", "phased_w", "toffoli", "truth_table_xor"):
        lower = 3
    n = lower + j % (6 - lower)
    order = rng.sample(list(range(n)), n)
    a, at = angle(rng)
    b, bt = angle(rng)
    s = dict(n=n)
    contract = "unitary"
    if family == "single_qubit":
        if sub == "ordered_local":
            ops = [["h", [order[0]], 0], ["rz", [order[-1]], a], ["ry", [order[0]], b]]
        else:
            ops = [["r" + sub[0], [order[0]], a]]
        s.update(kind="sequence", ops=ops)
        text = "Apply, in this order: " + ops_text(ops) + "."
    elif family == "controlled":
        width = 3 if sub == "toffoli" else 2
        wires = order[:width]
        values = [rng.randrange(2) for _ in wires[:-1]]
        gate = "rz" if sub == "conditional_rz" else ("phase" if sub == "conditional_phase" else "x")
        s.update(kind="controlled", wires=wires, values=values, gate=gate, angle=a)
        text = f"Apply {'X' if gate == 'x' else gate+'('+at+')'} to qubit {wires[-1]} if and only if the ordered control qubits {wires[:-1]} have bit values {values}. Act as identity otherwise."
    elif family == "product_states":
        contract = "state"
        angles = []
        for _ in range(n):
            theta = float(rng.choice([0, np.pi])) if sub == "basis" else (np.pi / 2 if sub == "equatorial_product" else angle(rng)[0])
            phi = 0 if sub in ("basis", "real_product") else angle(rng)[0]
            angles.append([theta, phi])
        s.update(kind="product", angles=angles)
        text = "From all-zero input, prepare a tensor product. For each qubit j its state is cos(theta_j/2)|0> + exp(i*phi_j)*sin(theta_j/2)|1>. The ordered (theta_j,phi_j) pairs for j=0 upward are " + repr(angles) + "."
    elif family == "entanglement":
        contract = "state"
        if sub in ("bell", "ghz"):
            wires = order[:2] if sub == "bell" else order[:rng.randint(3, n)]
            bits = [0] * n
            # Complementary branches on active wires, fixed spectator values.
            for q in range(n):
                bits[q] = rng.randrange(2)
            x = sum(bit << q for q, bit in enumerate(bits))
            y = x ^ sum(1 << q for q in wires)
            s.update(kind="bell", wires=wires, bits=bits, phase=a)
            text = f"From all-zero input, prepare (|{x:0{n}b}> + exp(i*({at}))*|{y:0{n}b}>)/sqrt(2). In these kets the leftmost bit is qubit {n-1} and the rightmost is qubit 0."
        elif sub == "graph":
            edges = [[i, k] for i in range(n) for k in range(i+1, n) if rng.random() < .6]
            if not edges:
                edges = [[order[0], order[1]]]
            s.update(kind="graph", edges=edges)
            text = f"From zero, prepare the graph state for edge list {edges}: start every qubit in |+>, then give a minus sign to each computational-basis amplitude for every listed edge whose two endpoint bits are both 1."
        else:
            wires = order[:rng.randint(3, n)]
            s.update(kind="w", wires=wires, phase=a)
            text = f"From zero, prepare an equal-weight single-excitation superposition over ordered qubits {wires}. The term with the 1 on the j-th listed qubit has amplitude exp(i*j*({at}))/sqrt({len(wires)}), with j starting at 0. Every other qubit stays 0."
    elif family == "fourier":
        k = rng.randint(2, n)
        wires = sorted(order[:k])
        if "reordered" in sub:
            wires = wires[1:] + wires[:1]
        inverse = sub.startswith("inverse")
        s.update(kind="fourier", wires=wires, inverse=inverse)
        sign = "-" if inverse else "+"
        text = f"Apply the {'inverse ' if inverse else ''}quantum Fourier transform on ordered qubits {wires}. The first listed wire is the least significant bit of x and y. Precisely, |x> maps to sum_y exp({sign}2*pi*i*x*y/{1<<k})|y>/sqrt({1<<k}). Include the output bit reversal implicit in this mathematical transform."
    elif family == "oracles":
        if sub == "marked_phase":
            marked = rng.randrange(1 << n)
            s.update(kind="mark", marked=marked)
            text = f"Implement a phase oracle that multiplies only basis ket |{marked:0{n}b}> by -1 and fixes every other basis ket. The ket is written from qubit {n-1} on the left to qubit 0 on the right. Do not prepare a superposition first."
        elif sub == "parity_phase":
            wires = order[:rng.randint(1, n)]
            s.update(kind="parity", wires=wires)
            text = f"Multiply each basis vector by (-1) raised to the parity of its bits on qubits {wires}; preserve every bit."
        else:
            k = min(n - 1, 3) if sub == "affine_xor" else 2
            wires = order[:k + 1]
            mask, bias = rng.randrange(1, 1 << k), rng.randrange(2)
            truth = [((x & mask).bit_count() % 2) ^ bias for x in range(1 << k)] if sub == "affine_xor" else rng.choice([[0, 0, 0, 1], [1, 1, 1, 0], [0, 1, 1, 1], [1, 0, 1, 1]])
            s.update(kind="xor", wires=wires, truth=truth)
            text = f"Implement the reversible oracle |x,y> -> |x,y XOR f(x)> using input qubits {wires[:-1]} (first is least significant) and output qubit {wires[-1]}. In increasing integer x order the truth table f is {truth}. Preserve inputs and all spectators."
    elif family == "arithmetic":
        controlled = sub == "controlled_add"
        if controlled and n == 2:
            n = 3
            order = rng.sample(list(range(n)), n)
            s["n"] = n
        k = min(3, n - int(controlled))
        wires = order[:k]
        amount = 1 if sub == "increment" else rng.choice([2, 3, 5]) % (1 << k)
        if sub == "constant_subtract":
            amount = -amount
        s.update(kind="addition", wires=wires, amount=amount)
        condition = ""
        if controlled:
            s["control"] = order[k]
            condition = f" only when control qubit {order[k]} is 1 (identity when it is 0); preserve the control"
        text = f"On ordered qubits {wires}, with the first wire the least significant bit, implement |x> -> |(x + ({amount})) mod {1<<k}>" + condition + ". This is coherent modular arithmetic, without initialization, measurement, discarded carries or extra work qubits."
    elif family == "algorithms":
        if sub == "grover_iteration":
            marked = rng.randrange(1 << n)
            s.update(kind="grover", marked=marked)
            text = f"Implement one coherent Grover iteration G=(2|s><s|-I)O on all qubits, where |s> is the uniform superposition and O flips only |{marked:0{n}b}> (bit order n-1 to 0). Do not include initial state preparation or measurement."
        else:
            k = min(3, n - 1)
            wires = order[:k+1]
            if sub == "phase_estimation_block":
                s.update(kind="qpe", wires=wires, angle=a)
                text = f"Implement the coherent phase-estimation block with count wires {wires[:-1]} in least-significant-first order and target {wires[-1]}. Apply Hadamards to the count register; then controlled U^(2^j) from its j-th wire, for U=diag(1,exp(i*({at}))) on the target; finally apply the mathematical inverse QFT to the count register, including its output ordering. Do not initialize or measure the target."
            else:
                mask = rng.randrange(1, 1 << k)
                truth = [((x & mask).bit_count() % 2) for x in range(1 << k)]
                if sub == "deutsch_jozsa_block":
                    # Both balanced and constant oracle instances, with exact truth table.
                    bias = rng.randrange(2)
                    truth = [x ^ bias for x in truth] if j % 2 else [bias] * (1 << k)
                    s.update(kind="dj", wires=wires, truth=truth)
                    text = f"Implement this Deutsch-Jozsa coherent block on input wires {wires[:-1]} and answer wire {wires[-1]}: Hadamards on all listed wires, then the reversible XOR oracle for truth table {truth} (input order least-significant-first), then Hadamards only on the inputs. No initial X, initialization or measurement is part of this block."
                else:
                    s.update(kind="bv", wires=wires, truth=truth)
                    text = f"Implement this Bernstein-Vazirani coherent block with input wires {wires[:-1]} and answer wire {wires[-1]}: X then H on the answer; H on every input; the XOR oracle with secret integer {mask} in least-significant-first input order (f(x)=parity(x AND {mask})); then H on every input. No final measurement."
    elif family == "variational":
        if sub in ("rotation_entangler", "inverse_ansatz"):
            ops = [["ry", [q], a * (i+1)] for i, q in enumerate(order)] + [["cx", [order[i], order[i+1]], 0] for i in range(n-1)] + [["rz", [q], b] for q in order]
            s.update(kind="inverse" if sub == "inverse_ansatz" else "sequence", ops=ops)
            text = ("Implement the inverse of the entire following block: " if sub == "inverse_ansatz" else "Apply this entire block in order: ") + ops_text(ops) + "."
        elif sub == "qaoa_layer":
            edges = [[order[i], order[i+1]] for i in range(n-1)]
            s.update(kind="qaoa", edges=edges, gamma=a, beta=b)
            text = f"Apply a single QAOA layer U=exp(-i*({bt})*sum_j X_j) exp(-i*({at})*sum_edges Z_a Z_b), with edges {edges} and mixer over every qubit. The right-hand cost factor acts first. Do not include an initial |+> preparation."
        else:
            wires = order[:rng.randint(2, n)]
            letters = ''.join(rng.choice("XYZ") for _ in wires)
            s.update(kind="pauli", wires=wires, letters=letters, angle=a)
            text = f"Implement exp(-i*({at})*P/2), where the Pauli letters {letters} act respectively on ordered qubits {wires}, and P is identity on all other qubits."
    elif family == "error_correction":
        if sub == "parity_syndrome":
            n = 5
            s["n"] = n
            order = rng.sample(list(range(n)), n)
            data, wires = order[:3], order[3:]
            pairs = [[data[0], data[1]], [data[1], data[2]]]
            s.update(kind="syndrome", wires=wires, pairs=pairs)
            text = f"Implement coherent bit-parity syndrome extraction, without measuring: XOR the parity of data qubits {pairs[0]} into ancilla qubit {wires[0]}, and the parity of data qubits {pairs[1]} into ancilla {wires[1]}. Preserve data and the original ancilla values by XOR, for arbitrary input."
        else:
            wires = order[:3]
            variant = {"bit_encoder": "bit", "phase_encoder": "phase", "phase_decoder": "decode"}[sub]
            s.update(kind="encoder", wires=wires, variant=variant)
            base = f"CNOT from data qubit {wires[0]} to each of qubits {wires[1:]}"
            text = {"bit": "Implement the coherent three-qubit bit-flip repetition encoder: " + base + ".", "phase": "Implement the coherent phase-flip repetition encoder: " + base + f", followed by H on all three listed wires {wires}.", "decode": f"Implement the inverse phase-flip repetition encoder: H on each of wires {wires}, followed by " + base + "."}[variant]
            text += " Require this full operation on arbitrary input, rather than only the codeword for |0>."
    elif family == "measurement":
        classical = n
        qlist = order[:rng.randint(1, n)]
        slots = rng.sample(list(range(classical)), len(qlist))
        mapping = list(zip(qlist, slots))
        mode = "measurement" if sub in ("z_readout", "rotated_readout") else "probabilities"
        ops = []
        if sub == "rotated_readout":
            ops = [["ry", [q], a] for q in qlist] + [["rz", [qlist[0]], b], ["h", [qlist[0]], 0]]
        elif sub == "prepared_probabilities":
            ops = [["ry", [q], a * (i+1)] for i, q in enumerate(range(n))]
        elif sub == "correlated_probabilities":
            ops = [["h", [order[0]], 0]] + [["cx", [order[0], q], 0] for q in order[1:]] + [["ry", [order[-1]], a]]
        s.update(kind="readout", mode=mode, ops=ops, mapping=mapping, classical=classical)
        contract = mode
        prefix = "For arbitrary quantum input, implement this terminal readout channel" if mode == "measurement" else "From all-zero input, produce the classical outcome distribution of this procedure"
        text = prefix + ": " + (ops_text(ops) + "; then " if ops else "") + f"measure with ordered (qubit, classical-bit) pairs {mapping}. Declare exactly {classical} classical bits, initially zero; unmeasured classical bits remain zero. The listed terminal wire-to-bit mapping is required. Only the classical readout is observable; no post-measurement quantum state is specified."
    elif family == "composition":
        if sub in ("local_then_entangle", "entangle_then_local"):
            local = [["ry", [order[0]], a], ["rz", [order[1]], b]]
            ent = [["cx", [order[0], order[1]], 0], ["cz", [order[-1], order[0]], 0]] if n > 2 else [["cx", [order[0], order[1]], 0]]
            ops = local + ent if sub == "local_then_entangle" else ent + local
            s.update(kind="sequence", ops=ops)
            text = "Implement the ordered composition: " + ops_text(ops) + "."
        else:
            wires = order[:rng.randint(2, n)]
            s.update(kind="conjugate", wires=wires, target=wires[-1], angle=a)
            if sub == "fourier_conjugation":
                s["basis"] = "fourier"
                text = f"On ordered wires {wires} (least-significant-first), apply the mathematical forward QFT, then RZ({at}) on physical qubit {wires[-1]}, then the mathematical inverse QFT on the same ordered wires. Both Fourier transforms include their output ordering."
            else:
                s.update(basis="parity", ops=[["cx", [q, wires[-1]], 0] for q in wires[:-1]])
                text = f"Compute the XOR parity of wires {wires[:-1]} into wire {wires[-1]} by CNOTs; apply RZ({at}) to wire {wires[-1]}; uncompute exactly those CNOTs. Preserve arbitrary coherent inputs."
    else:
        raise ValueError(family)
    n = s["n"]
    finish = f" Use exactly {n} qubits."
    if contract == "unitary":
        finish += " Match the entire operation on arbitrary quantum inputs, up to one global phase; all unmentioned qubits are identity. No classical bits or measurements."
    elif contract == "state":
        finish += " Match the specified pure state up to global phase. No classical bits or measurements."
    return s, contract, PROFILE + text + finish


def apply_ops(c, ops):
    for name, wires, theta in ops:
        if name in ("rx", "ry", "rz", "p"):
            getattr(c, name)(theta, *wires)
        else:
            getattr(c, name)(*wires)


def qft(c, wires, inverse=False):
    block = QuantumCircuit(c.num_qubits)
    for j in reversed(range(len(wires))):
        block.h(wires[j])
        for i in reversed(range(j)):
            block.cp(np.pi / 2 ** (j-i), wires[i], wires[j])
    for j in range(len(wires)//2):
        block.swap(wires[j], wires[-j-1])
    c.compose(block.inverse() if inverse else block, inplace=True)


def mark(c, marked):
    wires = list(range(c.num_qubits))
    zeros = [q for q in wires if not ((marked >> q) & 1)]
    for q in zeros:
        c.x(q)
    c.h(wires[-1])
    c.mcx(wires[:-1], wires[-1])
    c.h(wires[-1])
    for q in zeros:
        c.x(q)


def xor(c, wires, truth):
    inputs, t = wires[:-1], wires[-1]
    for x, value in enumerate(truth):
        if value:
            zeros = [q for j, q in enumerate(inputs) if not ((x >> j) & 1)]
            for q in zeros:
                c.x(q)
            c.mcx(inputs, t)
            for q in zeros:
                c.x(q)


def increment(c, wires, control=None):
    extra = [] if control is None else [control]
    for j in reversed(range(len(wires))):
        controls = extra + wires[:j]
        c.mcx(controls, wires[j]) if controls else c.x(wires[j])


def reference(s):
    n, kind = s["n"], s["kind"]
    c = QuantumCircuit(n, s.get("classical", 0))
    wires = s.get("wires", [])
    if kind in ("sequence", "inverse"):
        apply_ops(c, s["ops"])
        if kind == "inverse":
            c = c.inverse()
    elif kind == "controlled":
        for q, v in zip(wires[:-1], s["values"]):
            if not v:
                c.x(q)
        if s["gate"] == "x":
            c.mcx(wires[:-1], wires[-1])
        else:
            getattr(c, "crz" if s["gate"] == "rz" else "cp")(s["angle"], *wires)
        for q, v in zip(wires[:-1], s["values"]):
            if not v:
                c.x(q)
    elif kind == "product":
        for q, (theta, phi) in enumerate(s["angles"]):
            c.ry(theta, q)
            c.p(phi, q)
    elif kind == "bell":
        c.h(wires[0])
        for q in wires[1:]:
            c.cx(wires[0], q)
        c.p(s["phase"], wires[0])
        for q, bit in enumerate(s["bits"]):
            if bit:
                c.x(q)
    elif kind == "graph":
        for q in range(n):
            c.h(q)
        for a, b in s["edges"]:
            c.cz(a, b)
    elif kind == "w":
        # Different construction: real W preparation by a state-synthesis
        # library, then explicit relative phase gates. Oracle is analytic.
        v = np.zeros(1 << len(wires), complex)
        for j in range(len(wires)):
            v[1 << j] = 1 / np.sqrt(len(wires))
        c.append(StatePreparation(v), wires)
        for j, q in enumerate(wires):
            c.p(j * s["phase"], q)
    elif kind == "fourier":
        qft(c, wires, s["inverse"])
    elif kind == "mark":
        mark(c, s["marked"])
    elif kind == "parity":
        for q in wires:
            c.z(q)
    elif kind == "xor":
        xor(c, wires, s["truth"])
    elif kind == "addition":
        block = QuantumCircuit(n)
        for _ in range(abs(s["amount"])):
            increment(block, wires, s.get("control"))
        c.compose(block.inverse() if s["amount"] < 0 else block, inplace=True)
    elif kind == "grover":
        mark(c, s["marked"])
        for q in range(n):
            c.h(q)
        mark(c, 0)
        for q in range(n):
            c.h(q)
    elif kind in ("bv", "dj"):
        if kind == "bv":
            c.x(wires[-1])
        for q in wires:
            c.h(q)
        xor(c, wires, s["truth"])
        for q in wires[:-1]:
            c.h(q)
    elif kind == "qpe":
        for j, q in enumerate(wires[:-1]):
            c.h(q)
            c.cp(s["angle"] * 2**j, q, wires[-1])
        qft(c, wires[:-1], True)
    elif kind == "qaoa":
        for a, b in s["edges"]:
            c.cx(a, b)
            c.rz(2*s["gamma"], b)
            c.cx(a, b)
        for q in range(n):
            c.rx(2*s["beta"], q)
    elif kind == "pauli":
        for q, letter in zip(wires, s["letters"]):
            if letter == "Y":
                c.sdg(q)
            if letter in "XY":
                c.h(q)
        for q in wires[:-1]:
            c.cx(q, wires[-1])
        c.rz(s["angle"], wires[-1])
        for q in reversed(wires[:-1]):
            c.cx(q, wires[-1])
        for q, letter in zip(wires, s["letters"]):
            if letter in "XY":
                c.h(q)
            if letter == "Y":
                c.s(q)
    elif kind == "encoder":
        if s["variant"] == "decode":
            for q in wires:
                c.h(q)
        c.cx(wires[0], wires[1])
        c.cx(wires[0], wires[2])
        if s["variant"] == "phase":
            for q in wires:
                c.h(q)
    elif kind == "syndrome":
        for pair, anc in zip(s["pairs"], wires):
            for q in pair:
                c.cx(q, anc)
    elif kind == "conjugate":
        block = QuantumCircuit(n)
        qft(block, wires) if s["basis"] == "fourier" else apply_ops(block, s["ops"])
        c.compose(block, inplace=True)
        c.rz(s["angle"], s["target"])
        c.compose(block.inverse(), inplace=True)
    elif kind == "readout":
        apply_ops(c, s["ops"])
        for q, bit in s["mapping"]:
            c.measure(q, bit)
    else:
        raise ValueError(kind)
    # Gold creation only. Candidate answers are NEVER transpiled or repaired.
    c = transpile(c, basis_gates=["u3", "cx"], optimization_level=0, seed_transpiler=0, qubits_initially_zero=False)
    return qasm2.dumps(c) + "\n", c


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def write_jsonl(path, rows):
    path.write_text(''.join(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n' for row in rows), encoding="utf-8", newline="\n")


def build(output):
    if output.exists():
        raise ValueError("Release output must be new; never overwrite a frozen release")
    rows, targets, seen, skips = [], {}, {}, Counter()
    for family, subs in CELLS.items():
        for sub in subs:
            accepted = 0
            for j in range(4096):
                s, contract, prompt = make_case(family, sub, j)
                expected = math.target(s)
                key = (s["n"], contract, tuple(sorted(map(tuple, s.get("mapping", [])))))
                if any(math.distance(a, expected, phase=contract in ("unitary", "state")) < 1e-7 for a in seen.get(key, [])):
                    skips[f"{family}/{sub}"] += 1
                    continue
                raw, circuit = reference(s)
                pure = circuit.remove_final_measurements(inplace=False) if s["kind"] == "readout" else circuit
                if contract == "unitary":
                    actual = Operator(pure).data
                elif contract == "state":
                    actual = Statevector.from_instruction(pure).data
                elif contract == "measurement":
                    actual = math.readout_effects(Operator(pure).data, s["mapping"], s["classical"])
                else:
                    actual = math.readout_probabilities(Statevector.from_instruction(pure).data, s["mapping"], s["classical"])
                error = math.distance(expected, actual, phase=contract in ("unitary", "state"))
                if error > 1e-10:
                    raise AssertionError((family, sub, j, error, s))
                if len(circuit.data) > 512:
                    raise AssertionError("Reference exceeds declared resource budget")
                id_ = f"cc1-{len(rows)+1:04d}"
                group = hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest()
                rows.append(dict(id=id_, group=group, family=family, subskill=sub, contract=contract, prompt=prompt, spec=s, circuit=raw, reference_operations=len(circuit.data), reference_depth=circuit.depth(), construction_index=j))
                targets[id_] = expected
                seen.setdefault(key, []).append(expected)
                accepted += 1
                if accepted == 8:
                    break
            else:
                raise AssertionError("Candidate space exhausted: " + family + "/" + sub)
    output.mkdir(parents=True)
    write_jsonl(output / "tasks.jsonl", rows)
    write_jsonl(output / "prompts.jsonl", [dict(id=r["id"], prompt=r["prompt"]) for r in rows])
    write_json(output / "training-exclusion.json", [dict(id=r['id'],group=r['group'],normalized_prompt_sha256=hashlib.sha256(' '.join(r['prompt'].split()).casefold().encode()).hexdigest()) for r in rows])
    # Fixed ZIP timestamps and NPY encoding make the binary oracle reproducible.
    with zipfile.ZipFile(output / "targets.npz", "x", compression=zipfile.ZIP_DEFLATED) as z:
        for id_, arr in targets.items():
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.asarray(arr, dtype=np.complex128), allow_pickle=False)
            z.writestr(zipfile.ZipInfo(id_ + ".npy", date_time=(1980, 1, 1, 0, 0, 0)), buf.getvalue())
    write_json(output / "construction.json", dict(version=VERSION, problems=len(rows), capability_areas=len(CELLS), cells=48, per_cell=8, families=dict(Counter(r['family'] for r in rows)), contracts=dict(Counter(r['contract'] for r in rows)), widths=dict(Counter(str(r['spec']['n']) for r in rows)), max_reference_operations=max(r['reference_operations'] for r in rows), max_prompt_utf8_bytes=max(len(r['prompt'].encode()) for r in rows), deduplicated_before_model_outputs=dict(skips), model_calls=0, independent_human_review=False, references_verified_by="Qiskit circuit versus separate NumPy specification oracle"))
    print(json.dumps(dict(problems=len(rows), output=str(output), model_calls=0)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    build(p.parse_args().output)


if __name__ == "__main__":
    main()
