"""Exact input contract and independent target amplitudes."""
from dataclasses import dataclass
import math
import re
import numpy as np

NAME = "affine-plane"
RULES = ("0", "x", "y", "x XOR y", "1", "x XOR 1", "y XOR 1", "x XOR y XOR 1")
PHASES = tuple(range(-7, 0)) + tuple(range(1, 8))
ANGLES = re.compile(r"a=(-?[1-7])\*pi/8, b=(-?[1-7])\*pi/8, c=(-?[1-7])\*pi/8")


@dataclass(frozen=True)
class Spec:
    rules: tuple[int, ...]  # Values of wires 2 through n-1 as functions of wires 0 and 1.
    a: int
    b: int
    c: int

    def __post_init__(self):
        if (not isinstance(self.rules, tuple) or not 1 <= len(self.rules) <= 3
                or any(type(r) is not int or r not in range(8) for r in self.rules)
                or self.rules[-1] in (0, 4)
                or any(type(k) is not int or k not in PHASES for k in (self.a, self.b, self.c))):
            raise ValueError("Outside the four-label affine contract")


def width(spec):
    return 2 + len(spec.rules)


def _labels(rules):
    # Read each truth table at index x+2*y. This is separate from gate construction.
    truth = (0b0000, 0b1010, 0b1100, 0b0110, 0b1111, 0b0101, 0b0011, 0b1001)
    return tuple(j + sum(((truth[r] >> j) & 1) << q for q, r in enumerate(rules, 2))
                 for j in range(4))


def render(spec, view):
    n = width(spec)
    if view == "exact":
        bits = ", ".join(f"q[{q}]={RULES[r]}" for q, r in enumerate(spec.rules, 2))
        return (f"From {n} zero qubits prepare four terms, one for each pair of bits x,y. "
                "Each amplitude is exp(i*(a*x+b*y+c*x*y))/2. "
                f"In radians, a={spec.a}*pi/8, b={spec.b}*pi/8, c={spec.c}*pi/8. "
                f"Bits: q[0]=x, q[1]=y, {bits}. Return only full OpenQASM 2.0 "
                "with qelib1.inc. No extra wires, classical bits or measurements.")
    raise ValueError("Expected exact wording")


def parse(prompt):
    """Accept only the canonical pivot convention and exact wire assignments."""
    if not isinstance(prompt, str) or len(prompt) > 512:
        raise ValueError("Invalid affine request")
    angles = ANGLES.search(prompt)
    if angles is None:
        raise ValueError("Expected three signed phase coefficients")
    rules = tuple(RULES.index(r) for r in re.findall(r"q\[[234]\]=([^.,]+)", prompt))
    spec = Spec(rules, *map(int, angles.groups()))
    if render(spec, "exact") != prompt:
        raise ValueError("Noncanonical affine request")
    return spec


def target(spec):
    """Direct complex amplitudes indexed by the four truth-table labels."""
    state = np.zeros(1 << width(spec), dtype=complex)
    phases = np.array([0, spec.a, spec.b, spec.a + spec.b + spec.c])
    state[list(_labels(spec.rules))] = np.exp(1j * math.pi * phases / 8) / 2
    return state
