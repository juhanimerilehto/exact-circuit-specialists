"""Exact input contract and independent target amplitudes."""
from dataclasses import dataclass
import itertools
import math
import re
import numpy as np

NAME = "weight-two"
_MAGNITUDES = range(10, 301)  # Hundredths of a radian.


@dataclass(frozen=True)
class Spec:
    phases: tuple[int, ...]  # Wires 1 through n-1 in declaration order.

    def __post_init__(self):
        if (type(self.phases) is not tuple or len(self.phases) not in (3, 4)
                or any(type(p) is not int or abs(p) not in _MAGNITUDES for p in self.phases)):
            raise ValueError("Expected three or four bounded signed phases")


def width(spec):
    return 1 + len(spec.phases)


def render(spec, view):
    n = width(spec)
    m = math.comb(n, 2)
    if view == "exact":
        values = ", ".join(f"p[{q}]={p / 100:.2f}" for q, p in enumerate(spec.phases, 1))
        return (f"From {n} zero qubits prepare a state of Hamming weight two. Number wires from 0 "
                f"in declaration order. For each pair j<k the amplitude with just wires j and k "
                f"set is exp(i*(p[j]+p[k]))/sqrt({m}). "
                f"All other amplitudes are zero. Phases in radians are p[0]=0, {values}. "
                "Return only complete OpenQASM 2.0 with qelib1.inc, no extra wires, classical "
                "bits or measurements.")
    raise ValueError("Expected exact wording")


def parse(prompt):
    if not isinstance(prompt, str) or len(prompt) > 512:
        raise ValueError("Expected bounded text")
    fields = re.findall(r"p\[[1-4]\]=(-?[0-3]\.[0-9]{2})", prompt)
    spec = Spec(tuple(int(p.replace(".", "")) for p in fields))
    if render(spec, "exact") != prompt:
        raise ValueError("Noncanonical weight-two request")
    return spec


def target(spec):
    """Little-endian pair amplitudes, fixing the redundant common phase by p[0]=0."""
    phases = (0, *spec.phases)
    n = width(spec)
    state = np.zeros(1 << n, dtype=complex)
    for j, k in itertools.combinations(range(n), 2):
        state[(1 << j) | (1 << k)] = np.exp(1j * (phases[j] + phases[k]) / 100) / math.sqrt(math.comb(n, 2))
    return state
