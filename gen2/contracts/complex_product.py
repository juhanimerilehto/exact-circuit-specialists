"""Exact input contract and independent target amplitudes."""
from dataclasses import dataclass
import math
import re
import numpy as np

NAME = "complex-product"
_POLAR = (*range(100, 1501), *range(1640, 3041))
_AZIMUTH = range(100, 3001)


@dataclass(frozen=True)
class Spec:
    # Ascending wire order. Each factor has a positive real coefficient on |0>.
    angles: tuple[tuple[int, int], ...]

    def __post_init__(self):
        if type(self.angles) is not tuple or len(self.angles) not in (2, 3):
            raise ValueError("Expected two or three factors")
        for pair in self.angles:
            if (type(pair) is not tuple or len(pair) != 2 or any(type(x) is not int for x in pair)
                    or pair[0] not in _POLAR or abs(pair[1]) not in _AZIMUTH):
                raise ValueError("Angles outside the complex product contract")


def width(spec):
    return len(spec.angles)


def render(spec, view):
    pairs = [(f"{theta / 1000:.3f}", f"{phi / 1000:.3f}") for theta, phi in spec.angles]
    if view == "exact":
        values = ", ".join(f"q[{q}]=({t},{p})" for q, (t, p) in enumerate(pairs))
        return (f"From exactly {width(spec)} zero qubits prepare independent states "
                "cos(theta/2)|0> + exp(i*phi)sin(theta/2)|1>. The least significant bit is q[0]. "
                f"The (theta,phi) pairs in radians are {values}. Return only complete "
                "OpenQASM 2.0 with qelib1.inc, no extra wires, classical bits or measurements.")
    raise ValueError("Expected exact wording")


def parse(prompt):
    """Read only the canonical request, with no rounding or normalization."""
    if not isinstance(prompt, str) or len(prompt) > 512:
        raise ValueError("Expected bounded text")
    fields = re.findall(r"q\[[0-2]\]=\(([0-3]\.[0-9]{3}),(-?[0-3]\.[0-9]{3})\)", prompt)
    spec = Spec(tuple((int(t.replace(".", "")), int(p.replace(".", ""))) for t, p in fields))
    if render(spec, "exact") != prompt:
        raise ValueError("Noncanonical complex product request")
    return spec


def target(spec):
    # Qiskit basis order is q[n-1] ... q[0].
    state = np.array([1.0 + 0j])
    for theta, phi in reversed(spec.angles):
        factor = [math.cos(theta / 2000), np.exp(1j * phi / 1000) * math.sin(theta / 2000)]
        state = np.kron(state, factor)
    return state
