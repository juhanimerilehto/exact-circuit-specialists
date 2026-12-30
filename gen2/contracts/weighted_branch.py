"""Exact input contract and independent target amplitudes."""
from dataclasses import dataclass
import math
import re
import numpy as np

NAME = "weighted-branch"
ANGLES = (1, 2, 3, 4, 5, 7, 8, 9, 10, 11)


@dataclass(frozen=True)
class Spec:
    n: int
    a: int
    b: int
    k: int

    def __post_init__(self):
        if (any(type(x) is not int for x in (self.n, self.a, self.b, self.k))
                or not 3 <= self.n <= 5 or not 0 <= self.a < self.b < 1 << self.n
                or (self.a ^ self.b).bit_count() < 2 or self.k not in ANGLES):
            raise ValueError("Outside the weighted two-branch contract")


def width(spec):
    return spec.n


def render(spec, view):
    a, b = (f"{value:0{spec.n}b}" for value in (spec.a, spec.b))
    if view == "exact":
        return (f"From exactly {spec.n} zero qubits prepare cos(theta/2)|{a}> + sin(theta/2)|{b}> "
                f"with theta={spec.k}*pi/12 radians. The rightmost bit is q[0]. "
                "Return only a complete OpenQASM 2.0 program with qelib1.inc. "
                "Use no extra wires, classical bits or measurements.")
    raise ValueError("Expected exact wording")


def parse(prompt):
    """Accept only the byte-for-byte canonical English form."""
    if not isinstance(prompt, str) or len(prompt) > 512:
        raise ValueError("Invalid weighted-branch request")
    fields = re.search(
        r"([3-5]) zero qubits prepare cos\(theta/2\)\|([01]{3,5})> "
        r"\+ sin\(theta/2\)\|([01]{3,5})> with theta=([0-9]{1,2})\*pi/12", prompt)
    if fields is None:
        raise ValueError("Expected an exact weighted-branch request")
    n, a, b, k = fields.groups()
    spec = Spec(int(n), int(a, 2), int(b, 2), int(k))
    if render(spec, "exact") != prompt:
        raise ValueError("Noncanonical weighted-branch request")
    return spec


def target(spec):
    state = np.zeros(1 << spec.n, dtype=complex)
    half_angle = spec.k * math.pi / 24
    state[spec.a], state[spec.b] = math.cos(half_angle), math.sin(half_angle)
    return state
