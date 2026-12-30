"""Exact input contract and independent target amplitudes."""
from dataclasses import dataclass
import math
import re
import numpy as np

NAME = "entangled-pairs"
PARTITIONS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))
MIXING = tuple(range(1, 10))
PHASES = tuple(range(-9, 0)) + MIXING
PAIR = re.compile(r"Pair \(([0-3]),([0-3])\): t=([1-9])\*pi/10, p=(-?[1-9])\*pi/10\.")


@dataclass(frozen=True)
class Spec:
    partner: int  # Wire paired with q[0]. The other two wires form the second pair.
    t1: int
    p1: int
    t2: int
    p2: int

    def __post_init__(self):
        if (any(type(x) is not int for x in (self.partner, self.t1, self.p1, self.t2, self.p2))
                or not 1 <= self.partner <= 3
                or self.t1 not in MIXING or self.t2 not in MIXING
                or self.p1 not in PHASES or self.p2 not in PHASES):
            raise ValueError("Outside the two-pair contract")


def width(spec):
    return 4


def _pairs(spec):
    first, second = PARTITIONS[spec.partner - 1]
    return ((*first, spec.t1, spec.p1), (*second, spec.t2, spec.p2))


def render(spec, view):
    if view == "exact":
        assignments = " ".join(f"Pair ({a},{b}): t={t}*pi/10, p={p}*pi/10."
                               for a, b, t, p in _pairs(spec))
        return ("From four zero qubits prepare a product of two entangled pairs. "
                "Each pair has state cos(t/2)|00> + exp(i*p)sin(t/2)|11>. "
                f"Angles in radians. {assignments} Return only complete OpenQASM 2.0 "
                "with qelib1.inc. No extra wires, classical bits or measurements.")
    raise ValueError("Expected exact wording")


def parse(prompt):
    """Require the exact request, including both disjoint wire pairs."""
    if not isinstance(prompt, str) or len(prompt) > 512:
        raise ValueError("Invalid pair request")
    fields = PAIR.findall(prompt)
    if len(fields) != 2:
        raise ValueError("Expected two pair assignments")
    (_, partner, t1, p1), (_, _, t2, p2) = fields
    spec = Spec(int(partner), int(t1), int(p1), int(t2), int(p2))
    if render(spec, "exact") != prompt:
        raise ValueError("Noncanonical pair request")
    return spec


def target(spec):
    """Four occupied computational basis states in little-endian wire order."""
    def amplitudes(t, p):
        return math.cos(t * math.pi / 20), math.sin(t * math.pi / 20) * np.exp(1j * p * math.pi / 10)

    a, b = amplitudes(spec.t1, spec.p1)
    c, d = amplitudes(spec.t2, spec.p2)
    mask = 1 | (1 << spec.partner)
    state = np.zeros(16, dtype=complex)
    state[0], state[mask], state[15 ^ mask], state[15] = a*c, b*c, a*d, b*d
    return state
