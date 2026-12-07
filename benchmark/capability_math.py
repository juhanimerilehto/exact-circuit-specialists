"""Specification oracles, independent of Qiskit and reference circuit synthesis.

Little-endian physical indices; a local ordered wire list is least-significant
first. These routines never read a model answer or turn one into a circuit.
"""
import numpy as np

I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]], complex)
Z = np.diag([1, -1]).astype(complex)
H = np.array([[1, 1], [1, -1]], complex) / np.sqrt(2)


def rotation(axis, theta):
    p = {"x": X, "y": Y, "z": Z}[axis]
    return np.cos(theta / 2) * I - 1j * np.sin(theta / 2) * p


def embed(n, wires, local):
    """Index-based embedding, not a simulator-library gate implementation."""
    d = 1 << n
    out = np.zeros((d, d), complex)
    mask = sum(1 << q for q in wires)
    for col in range(d):
        a = sum(((col >> q) & 1) << k for k, q in enumerate(wires))
        for b in range(1 << len(wires)):
            row = (col & ~mask) | sum(((b >> k) & 1) << q for k, q in enumerate(wires))
            out[row, col] = local[b, a]
    return out


def permutation(n, transform):
    out = np.zeros((1 << n, 1 << n), complex)
    for x in range(1 << n):
        out[transform(x), x] = 1
    assert np.allclose(out.conj().T @ out, np.eye(1 << n))
    return out


def controlled(n, controls, target, gate, values=None):
    values = [1] * len(controls) if values is None else values
    out = np.eye(1 << n, dtype=complex)
    for col in range(1 << n):
        if all(((col >> c) & 1) == v for c, v in zip(controls, values)):
            out[:, col] = 0
            for bit in (0, 1):
                row = (col & ~(1 << target)) | (bit << target)
                out[row, col] = gate[bit, (col >> target) & 1]
    return out


def fourier(k, inverse=False):
    a = np.arange(1 << k)
    return np.exp(((-1 if inverse else 1) * 2j * np.pi / (1 << k)) * np.outer(a, a)) / np.sqrt(1 << k)


def phase_mark(n, marked):
    diagonal = np.ones(1 << n, complex)
    diagonal[marked] = -1
    return np.diag(diagonal)


def addition(n, wires, amount, control=None):
    mask = sum(1 << q for q in wires)
    def transform(x):
        if control is not None and not ((x >> control) & 1):
            return x
        a = sum(((x >> q) & 1) << i for i, q in enumerate(wires))
        b = (a + amount) % (1 << len(wires))
        return (x & ~mask) | sum(((b >> i) & 1) << q for i, q in enumerate(wires))
    return permutation(n, transform)


def xor_truth(n, inputs, target, truth):
    def transform(x):
        a = sum(((x >> q) & 1) << i for i, q in enumerate(inputs))
        return x ^ (int(truth[a]) << target)
    return permutation(n, transform)


def sequence(n, ops):
    out = np.eye(1 << n, dtype=complex)
    for op in ops:
        name, wires, angle = op
        if name in ("rx", "ry", "rz"):
            m = embed(n, wires, rotation(name[-1], angle))
        elif name == "p":
            m = embed(n, wires, np.diag([1, np.exp(1j * angle)]))
        elif name in ("x", "h", "z"):
            m = embed(n, wires, {"x": X, "h": H, "z": Z}[name])
        elif name == "cx":
            m = controlled(n, wires[:-1], wires[-1], X)
        elif name == "cz":
            m = controlled(n, wires[:-1], wires[-1], Z)
        else:
            raise ValueError(name)
        out = m @ out
    return out


def pauli(n, wires, letters):
    local = np.ones((1, 1), complex)
    for letter in reversed(letters):
        local = np.kron(local, {"X": X, "Y": Y, "Z": Z}[letter])
    return embed(n, wires, local)


def target(s):
    n, kind = s["n"], s["kind"]
    wires = s.get("wires", [])
    if kind == "sequence":
        return sequence(n, s["ops"])
    if kind == "controlled":
        gate = X if s["gate"] == "x" else (rotation("z", s["angle"]) if s["gate"] == "rz" else np.diag([1, np.exp(1j * s["angle"])]))
        return controlled(n, wires[:-1], wires[-1], gate, s["values"])
    if kind == "product":
        state = np.ones(1, complex)
        for theta, phi in reversed(s["angles"]):
            state = np.kron(state, [np.cos(theta / 2), np.exp(1j * phi) * np.sin(theta / 2)])
        return state
    if kind == "bell":
        v = np.zeros(1 << n, complex)
        a = sum(bit << q for bit, q in zip(s["bits"], range(n)))
        b = a ^ sum(1 << q for q in wires)
        v[a] = 1 / np.sqrt(2)
        v[b] = np.exp(1j * s["phase"]) / np.sqrt(2)
        return v
    if kind == "graph":
        v = np.ones(1 << n, complex) / np.sqrt(1 << n)
        for x in range(1 << n):
            v[x] *= (-1) ** sum(((x >> a) & 1) * ((x >> b) & 1) for a, b in s["edges"])
        return v
    if kind == "w":
        v = np.zeros(1 << n, complex)
        for j, q in enumerate(wires):
            v[1 << q] = np.exp(1j * j * s["phase"]) / np.sqrt(len(wires))
        return v
    if kind == "fourier":
        return embed(n, wires, fourier(len(wires), s["inverse"]))
    if kind == "mark":
        return phase_mark(n, s["marked"])
    if kind == "parity":
        return np.diag([(-1) ** sum((x >> q) & 1 for q in wires) for x in range(1 << n)]).astype(complex)
    if kind == "xor":
        return xor_truth(n, wires[:-1], wires[-1], s["truth"])
    if kind == "addition":
        return addition(n, wires, s["amount"], s.get("control"))
    if kind == "bv":
        oracle = xor_truth(n, wires[:-1], wires[-1], s["truth"])
        layer = sequence(n, [["h", [q], 0] for q in wires[:-1]])
        prep = sequence(n, [["x", [wires[-1]], 0], ["h", [wires[-1]], 0]])
        return layer @ oracle @ layer @ prep
    if kind == "grover":
        plus = np.ones(1 << n, complex) / np.sqrt(1 << n)
        return (2 * np.outer(plus, plus.conj()) - np.eye(1 << n)) @ phase_mark(n, s["marked"])
    if kind == "dj":
        layer = sequence(n, [["h", [q], 0] for q in wires])
        after = sequence(n, [["h", [q], 0] for q in wires[:-1]])
        return after @ xor_truth(n, wires[:-1], wires[-1], s["truth"]) @ layer
    if kind == "qpe":
        count, t = wires[:-1], wires[-1]
        layer = sequence(n, [["h", [q], 0] for q in count])
        diagonal = [np.exp(1j * s["angle"] * ((x >> t) & 1) * sum(((x >> q) & 1) << j for j, q in enumerate(count))) for x in range(1 << n)]
        return embed(n, count, fourier(len(count), True)) @ np.diag(diagonal) @ layer
    if kind == "qaoa":
        cost = np.diag([np.exp(-1j * s["gamma"] * sum((-1) ** (((x >> a) & 1) + ((x >> b) & 1)) for a, b in s["edges"])) for x in range(1 << n)])
        mixer = sequence(n, [["rx", [q], 2 * s["beta"]] for q in range(n)])
        return mixer @ cost
    if kind == "pauli":
        return np.cos(s["angle"] / 2) * np.eye(1 << n) - 1j * np.sin(s["angle"] / 2) * pauli(n, wires, s["letters"])
    if kind == "inverse":
        return sequence(n, s["ops"]).conj().T
    if kind == "encoder":
        d, a, b = wires
        base = permutation(n, lambda x: x ^ ((((x >> d) & 1) << a) | (((x >> d) & 1) << b)))
        if s["variant"] == "phase":
            return sequence(n, [["h", [q], 0] for q in wires]) @ base
        if s["variant"] == "decode":
            return base.conj().T @ sequence(n, [["h", [q], 0] for q in wires])
        return base
    if kind == "syndrome":
        def transform(x):
            out = x
            for (a, b), anc in zip(s["pairs"], wires):
                out ^= ((((x >> a) ^ (x >> b)) & 1) << anc)
            return out
        return permutation(n, transform)
    if kind == "conjugate":
        if s["basis"] == "fourier":
            base = embed(n, wires, fourier(len(wires)))
        else:
            base = sequence(n, s["ops"])
        middle = embed(n, [s["target"]], rotation("z", s["angle"]))
        return base.conj().T @ middle @ base
    if kind == "readout":
        u = sequence(n, s["ops"])
        if s["mode"] == "probabilities":
            return readout_probabilities(u[:, 0], s["mapping"], s["classical"])
        return readout_effects(u, s["mapping"], s["classical"])
    raise ValueError(kind)


def outcome(x, mapping):
    return sum(((x >> q) & 1) << c for q, c in mapping)


def readout_probabilities(state, mapping, classical):
    probs = np.zeros(1 << classical)
    for x, value in enumerate(state):
        probs[outcome(x, mapping)] += abs(value) ** 2
    return probs


def readout_effects(unitary, mapping, classical):
    effects = np.zeros((1 << classical, unitary.shape[0], unitary.shape[1]), complex)
    for x in range(unitary.shape[0]):
        effects[outcome(x, mapping)] += np.outer(unitary[x].conj(), unitary[x])
    return effects


def distance(a, b, phase=True):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or not np.isfinite(b).all():
        return float("inf")
    p = 1
    if phase:
        pivot = int(np.argmax(np.abs(a)))
        ratio = b.ravel()[pivot] / a.ravel()[pivot]
        if abs(ratio) > 1e-15:
            p = ratio / abs(ratio)
    return float(np.max(np.abs(b - p * a)))
