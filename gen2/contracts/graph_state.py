"""Exact input contract and independent target amplitudes."""
import itertools
import re
from dataclasses import dataclass
import numpy as np

NAME = "signed-graph"
PAIRS = tuple(itertools.combinations(range(5), 2))
PROMPT = ("Prepare a graph state on five zero-initialized qubits numbered 0 to 4. "
          "Undirected edges: {}. Vertices with negative stabilizer eigenvalue: {}. "
          "All other eigenvalues are positive. Return complete OpenQASM 2.0 with "
          "qelib1.inc and no measurements or extra wires.")


@dataclass(frozen=True)
class Graph:
    edges: tuple[tuple[int, int], ...]
    negative: tuple[int, ...]

    def __post_init__(self):
        if not (3 <= len(self.edges) <= 7 and self.edges == tuple(sorted(set(self.edges)))
                and set(self.edges) <= set(PAIRS)
                and self.negative == tuple(sorted(set(self.negative)))
                and set(self.negative) <= set(range(5))):
            raise ValueError("Invalid edges or signs")


def width(spec):
    return 5


def render(spec, view):
    edges = " ".join(f"({a},{b})" for a, b in spec.edges)
    signs = ", ".join(map(str, spec.negative)) or "none"
    if view == "exact":
        return PROMPT.format(edges, signs)
    raise ValueError("Expected exact wording")


def parse(prompt):
    """Exact contract only. Never canonicalize or repair a request."""
    if not isinstance(prompt, str) or len(prompt) > 512:
        raise ValueError("Expected bounded text")
    match = re.fullmatch(re.escape(PROMPT).replace(r"\{\}", "(.+?)"), prompt)
    if not match:
        raise ValueError("Unknown graph request")
    edges = tuple((int(i), int(j)) for i, j in re.findall(r"\(([0-4]),([0-4])\)", match[1]))
    signs = tuple(map(int, re.findall(r"[0-4]", match[2])))
    spec = Graph(edges, signs)
    if render(spec, "exact") != prompt:
        raise ValueError("Noncanonical graph request")
    return spec


def target(spec):
    # Little-endian quadratic phase polynomial evaluated on all basis labels.
    bits = (np.arange(32)[:, None] >> np.arange(5)) & 1
    phase = bits[:, spec.negative].sum(axis=1)
    for i, j in spec.edges:
        phase += bits[:, i] * bits[:, j]
    return (1 - 2 * (phase % 2)).astype(complex) / np.sqrt(32)
