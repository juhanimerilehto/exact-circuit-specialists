"""Exact input contract and independent target amplitudes."""
from dataclasses import dataclass
import math
import re
import numpy as np

NAME = "single-excitation"
_POLAR = range(4, 30)  # Tenths of a radian, strictly between zero and pi.
_PHASE = range(1, 31)


@dataclass(frozen=True)
class Spec:
    # One (polar angle, phase difference) pair per adjacent pair of sites.
    angles: tuple[tuple[int, int], ...]

    def __post_init__(self):
        if type(self.angles) is not tuple or not 2 <= len(self.angles) <= 4:
            raise ValueError("Expected two to four pairs")
        for pair in self.angles:
            if (type(pair) is not tuple or len(pair) != 2 or any(type(x) is not int for x in pair)
                    or pair[0] not in _POLAR or abs(pair[1]) not in _PHASE):
                raise ValueError("Angles outside the single-excitation contract")


def width(spec):
    return len(spec.angles) + 1


def render(spec, view):
    values = ", ".join(f"({t / 10:.1f},{p / 10:.1f})" for t, p in spec.angles)
    n = width(spec)
    if view == "exact":
        return (f"From {n} zero qubits prepare one excitation. A[j] is the amplitude with only "
                f"q[j] set. R[0]=1. For j from 0 to {n-2}, A[j]=R[j]*cos(t[j]/2) and "
                f"R[j+1]=R[j]*sin(t[j]/2)*exp(i*p[j]). A[{n-1}]=R[{n-1}]. "
                f"The (t,p) pairs in radians by increasing j are {values}. Return only complete "
                "OpenQASM 2.0 with qelib1.inc, no extra wires, classical bits or measurements.")
    raise ValueError("Expected exact wording")


def parse(prompt):
    if not isinstance(prompt, str) or len(prompt) > 512:
        raise ValueError("Expected bounded text")
    fields = re.findall(r"\(([0-2]\.[0-9]),(-?[0-3]\.[0-9])\)", prompt)
    spec = Spec(tuple((int(t.replace(".", "")), int(p.replace(".", ""))) for t, p in fields))
    if render(spec, "exact") != prompt:
        raise ValueError("Noncanonical single-excitation request")
    return spec


def target(spec):
    """Evaluate the magnitude products and cumulative phases in little-endian basis order."""
    state = np.zeros(1 << width(spec), dtype=complex)
    magnitude, phase = 1.0, 0
    for j, (t, p) in enumerate(spec.angles):
        state[1 << j] = magnitude * math.cos(t / 20) * np.exp(1j * phase / 10)
        magnitude *= math.sin(t / 20)
        phase += p
    state[1 << (width(spec) - 1)] = magnitude * np.exp(1j * phase / 10)
    return state
