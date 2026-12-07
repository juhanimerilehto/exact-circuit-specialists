"""Explicit bounded OpenQASM 2 contracts; no diagnostic match counts as proof."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import re

import numpy as np
from qiskit import qasm2
from qiskit.quantum_info import Statevector

VERSION = "qasm2-contract-v1"
TOL = 1e-8
ALLOWED = frozenset("id x y z h s sdg t tdg rx ry rz u1 u2 u3 u p cx cy cz ch swap ccx cswap crz cu1 cu3 barrier measure".split())
CONTRACTS = {"state", "unitary", "terminal_measurement"}


@dataclass(frozen=True)
class Verdict:
    status: str
    reason: str
    distance: float | None = None

    @property
    def passed(self):
        return self.status == "verified_pass"


def parse(text, max_qubits=10):
    if not isinstance(text, str) or len(text.encode()) > 65536:
        raise ValueError("QASM exceeds byte limit")
    includes = re.findall(r'\binclude\s+"([^"]+)"', text)
    if any(x != "qelib1.inc" for x in includes):
        raise ValueError("External include refused")
    if re.search(r"\b(gate|opaque|if|reset)\b", re.sub(r"//[^\n]*", "", text)):
        raise ValueError("Custom, dynamic, or reset circuit unsupported")
    # Pre-parser register bound prevents huge declarations from allocating.
    regs = re.findall(r"\bqreg\s+\w+\s*\[\s*(\d+)\s*\]", text)
    classical = re.findall(r"\bcreg\s+\w+\s*\[\s*(\d+)\s*\]", text)
    if not regs or sum(map(int, regs)) > max_qubits or sum(map(int, classical)) > max_qubits:
        raise ValueError("Unsupported qubit width")
    c = qasm2.loads(text, include_path=())
    if not 1 <= c.num_qubits <= max_qubits or c.num_clbits > max_qubits or len(c.data) > 512:
        raise ValueError("Circuit resource limit exceeded")
    measured = False
    mapping = []
    pure = c.copy_empty_like()
    for inst in c.data:
        op = inst.operation
        if op.name not in ALLOWED or getattr(op, "condition", None) is not None:
            raise ValueError("Unsupported instruction: " + op.name)
        if any(not np.isfinite(float(p)) for p in op.params):
            raise ValueError("Nonfinite angle")
        if op.name == "measure":
            measured = True
            mapping.append((c.find_bit(inst.qubits[0]).index, c.find_bit(inst.clbits[0]).index))
        elif op.name != "barrier":
            if measured:
                raise ValueError("Gate after measurement")
            pure.append(op, inst.qubits, inst.clbits)
    if len({q for q, _ in mapping}) != len(mapping) or len({b for _, b in mapping}) != len(mapping):
        raise ValueError("Repeated/overwritten terminal measurement unsupported")
    return c, pure, (tuple(sorted(mapping)), tuple(r.size for r in c.cregs))


def phase_for(reference, candidate):
    pivot = int(np.flatnonzero(np.abs(reference) > 1e-7)[0])
    z = candidate[pivot] / reference[pivot]
    return z / abs(z) if abs(z) > 1e-15 else complex(1)


def compare(reference, candidate, contract, max_qubits=10):
    if contract not in CONTRACTS:
        return Verdict("unsupported", "Unknown contract")
    try:
        rc, r, rm = parse(reference, max_qubits)
    except Exception as e:
        return Verdict("invalid_reference", str(e))
    try:
        cc, c, cm = parse(candidate, max_qubits)
    except Exception as e:
        return Verdict("invalid_candidate", str(e))
    if rc.num_qubits != cc.num_qubits:
        return Verdict("verified_fail", "Register width differs")
    if contract == "terminal_measurement":
        if not rm[0]:
            return Verdict("invalid_reference", "Measurement contract has no measurement")
        if rm != cm:
            return Verdict("verified_fail", "Measurement map/register widths differ")
    elif rm[0] or cm[0] or rc.num_clbits or cc.num_clbits:
        return Verdict("verified_fail", "Nonunitary/classical output forbidden by contract")
    n = r.num_qubits
    if contract == "unitary" and n > max_qubits:
        return Verdict("unsupported", "Full proof exceeds width cap")
    count = (1 << n) if contract == "unitary" else 1
    phase = None
    worst = 0.0
    # All basis columns through width cap, with a single consistent phase.
    # State/column implementations use the same amplitude error, not overlap.
    try:
        for basis in range(count):
            a = Statevector.from_int(basis, 1 << n).evolve(r).data
            b = Statevector.from_int(basis, 1 << n).evolve(c).data
            if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
                return Verdict("verified_fail", "Nonfinite simulation")
            if phase is None:
                phase = phase_for(a, b)
            error = float(np.max(np.abs(b - phase * a)))
            worst = max(worst, error)
            if worst > TOL:
                return Verdict("verified_fail", "Amplitude difference exceeds tolerance", worst)
    except Exception as e:
        return Verdict("unsupported", "Simulation error: " + str(e))
    return Verdict("verified_pass", "Complete contract verified", worst)


def target_vector(qasm, contract):
    """Small source-audit signatures; equality still requires compare()."""
    c, pure, mapping = parse(qasm, max_qubits=5)
    if contract == "unitary":
        from qiskit.quantum_info import Operator
        data = Operator(pure).data.ravel()
    else:
        data = Statevector.from_instruction(pure).data
    pivot = int(np.flatnonzero(np.abs(data) > 1e-7)[0])
    data = data / (data[pivot] / abs(data[pivot]))
    return c.num_qubits, mapping if contract == "terminal_measurement" else (), data


def equivalent_signatures(a, b):
    if a[0:2] != b[0:2] or a[2].shape != b[2].shape:
        return False
    # Canonical pivots can change near a threshold. A shared phase comparison
    # must remain authoritative, rather than equality of rounded fingerprints.
    phase = phase_for(a[2], b[2])
    return float(np.max(np.abs(b[2] - phase * a[2]))) < 1e-7
