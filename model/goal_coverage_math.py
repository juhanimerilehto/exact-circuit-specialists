"""Independent numerical specifications for a source-only coverage audit.

Never imports benchmark targets, parses references, or constructs model answers.
The proposed stronger operation views are qualified separately from state views.
"""
import hashlib
import math
import numpy as np

H = np.array([[1, 1], [1, -1]], complex) / math.sqrt(2)
X = np.array([[0, 1], [1, 0]], complex)


def embed(local, wires, n):
    """First listed wire is local LSB; all other wires are spectators."""
    wires = list(wires)
    if len(set(wires)) != len(wires) or any(not 0 <= w < n for w in wires):
        raise ValueError('Distinct in-range wires required')
    size = 1 << len(wires)
    if np.shape(local) != (size, size):
        raise ValueError('Local matrix shape differs')
    result = np.zeros((1 << n, 1 << n), complex)
    mask = sum(1 << w for w in wires)
    for column in range(1 << n):
        small = sum(((column >> w) & 1) << k for k, w in enumerate(wires))
        for row in range(size):
            large = (column & ~mask) | sum(((row >> k) & 1) << w for k, w in enumerate(wires))
            result[large, column] = local[row, small]
    return result


def tensor(locals_):
    result = np.ones((1, 1), complex)
    for local in reversed(locals_):
        result = np.kron(result, local)
    return result


def ry(theta):
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return np.array([[c, -s], [s, c]], complex)


def rx(theta):
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], complex)


def rz(theta):
    return np.diag([np.exp(-.5j * theta), np.exp(.5j * theta)])


def xor_matrix(n, control, target):
    result = np.zeros((1 << n, 1 << n), complex)
    for column in range(1 << n):
        row = column ^ (1 << target) if (column >> control) & 1 else column
        result[row, column] = 1
    return result


def distance(actual, desired):
    actual, desired = np.asarray(actual), np.asarray(desired)
    if actual.shape != desired.shape or not np.isfinite(actual).all() or not np.isfinite(desired).all():
        return float('inf')
    pivot = np.unravel_index(int(np.argmax(np.abs(desired))), desired.shape)
    ratio = actual[pivot] / desired[pivot]
    if abs(ratio) < 1e-15:
        return float('inf')
    return float(np.max(np.abs(actual - desired * ratio / abs(ratio))))


def fingerprint(value):
    """Phase-normalized 1e-9 quantization; a diversity estimate, not an overlap proof."""
    value = np.asarray(value, complex)
    flat = value.reshape(-1)
    pivot = next(i for i, x in enumerate(flat) if abs(x) > 1e-9)
    normalized = value / (flat[pivot] / abs(flat[pivot]))
    packed = np.stack((normalized.real, normalized.imag), axis=-1)
    integers = np.rint(packed / 1e-9).astype('<i8')
    return hashlib.sha256(str(value.shape).encode() + integers.tobytes()).hexdigest()


def expected(spec):
    """Return independently specified state and optional stronger complete operation."""
    n = spec['n_qubits']
    if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 5:
        raise ValueError('Audit is restricted to 1–5 qubits')
    size, family = 1 << n, spec['family']
    unitary = None
    state = None
    if family == 'product_state':
        theta, phi = spec['ry_angles'], spec['rz_angles']
        if len(theta) != n or len(phi) != n:
            raise ValueError('Parameter array width differs')
        unitary = tensor([rz(p) @ ry(t) for t, p in zip(theta, phi)])
        state = np.ones(1, complex)
        for t, p in reversed(list(zip(theta, phi))):
            state = np.kron(state, [math.cos(t / 2), np.exp(1j * p) * math.sin(t / 2)])
    elif family == 'qft_qpe':
        if spec['transform'] not in ('QFT', 'IQFT'):
            raise ValueError('Unqualified Fourier variant')
        sign = 1 if spec['transform'] == 'QFT' else -1
        indices = np.arange(size)
        fourier = np.exp(sign * 2j * np.pi * np.outer(indices, indices) / size) / math.sqrt(size)
        if not spec['do_swaps']:
            permutation = [int(format(x, f'0{n}b')[::-1], 2) for x in range(size)]
            fourier = fourier[permutation, :]
        angles = spec['prep_angles']
        if len(angles) != n:
            raise ValueError('Fourier preparation width differs')
        unitary = fourier @ tensor([ry(a) for a in angles])
    elif family == 'variational':
        if spec['ansatz'] != 'ry-layers-with-linear-cx-entanglers':
            raise ValueError('Unqualified ansatz')
        if len(spec['angles']) != spec['layers'] or any(len(a) != n for a in spec['angles']):
            raise ValueError('Ansatz shape differs')
        entangler = np.eye(size, dtype=complex)
        for i in range(n - 1):
            entangler = xor_matrix(n, i, i + 1) @ entangler
        unitary = np.eye(size, dtype=complex)
        for angles in spec['angles']:
            unitary = entangler @ tensor([ry(a) for a in angles]) @ unitary
    elif family == 'qaoa':
        if len(spec['gammas']) != spec['layers'] or len(spec['betas']) != spec['layers']:
            raise ValueError('QAOA layer counts differ')
        energies = np.zeros(size)
        for i, j, coefficient in spec['couplings']:
            if i == j or not 0 <= i < n or not 0 <= j < n:
                raise ValueError('Distinct in-range cost wires required')
            energies += coefficient * np.array([(-1) ** (((x >> i) & 1) + ((x >> j) & 1)) for x in range(size)])
        unitary = tensor([H] * n)
        for gamma, beta in zip(spec['gammas'], spec['betas']):
            unitary = tensor([rx(2 * beta)] * n) @ np.diag(np.exp(-1j * gamma * energies)) @ unitary
    elif family in ('oracle', 'search'):
        data = spec.get('n_data_qubits', n)
        work = spec.get('n_work_qubits', n - data)
        if data + work != n:
            raise ValueError('Data/work widths differ')
        marked = int(spec['marked_bitstring'], 2)
        if len(spec['marked_bitstring']) != data:
            raise ValueError('Marked basis string width differs')
        d = 1 << data
        phase = np.eye(d, dtype=complex)
        phase[marked, marked] = -1
        operation = phase @ tensor([H] * data)
        if family == 'search':
            reflection = 2 * np.ones((d, d), complex) / d - np.eye(d)
            operation = np.linalg.matrix_power(reflection @ phase, spec['iterations']) @ tensor([H] * data)
            angle = math.asin(1 / math.sqrt(d))
            amplitudes = np.full(d, math.cos((2 * spec['iterations'] + 1) * angle) / math.sqrt(d - 1), complex)
            amplitudes[marked] = math.sin((2 * spec['iterations'] + 1) * angle)
            state = np.zeros(size, complex)
            state[:d] = amplitudes
        unitary = np.kron(np.eye(1 << work), operation)
    elif family == 'bernstein_vazirani':
        data = spec['data_qubits']
        secret = spec['secret_value']
        if n != data + 1 or not 0 <= secret < (1 << data):
            raise ValueError('BV specification width differs')
        oracle = np.zeros((size, size), complex)
        for x in range(size):
            parity = ((x & ((1 << data) - 1)) & secret).bit_count() % 2
            oracle[x ^ (parity << data), x] = 1
        walsh = tensor([H] * data + [np.eye(2)])
        prep = tensor([H] * data + [H @ X])
        unitary = walsh @ oracle @ prep
        state = np.zeros(size, complex)
        state[secret], state[secret + (1 << data)] = 1 / math.sqrt(2), -1 / math.sqrt(2)
    elif family == 'qft_adder':
        width, a, b = spec['register_width'], spec['a'], spec['b']
        modulus = 1 << width
        if n != 2 * width or not 0 <= a < modulus or not 0 <= b < modulus:
            raise ValueError('Only explicit equal-width addition is qualified')
        unitary = np.zeros((size, size), complex)
        for x in range(size):
            prepared = x ^ a ^ (b << width)
            left, right = prepared % modulus, prepared // modulus
            unitary[left + (((left + right) % modulus) << width), x] = 1
        state = np.zeros(size, complex)
        state[a + (((a + b) % modulus) << width)] = 1
    elif family == 'state_basis':
        bits = spec['bitstring']
        if len(bits) != n or set(bits) - {'0', '1'}:
            raise ValueError('Complete basis string required')
        mask = int(bits, 2)
        unitary = np.eye(size, dtype=complex)[np.arange(size) ^ mask, :]
    elif family == 'entanglement':
        kind = spec.get('state', 'GHZ' if spec.get('topology') == 'star' else None)
        state = np.zeros(size, complex)
        if kind == 'GHZ':
            state[0] = state[-1] = 1 / math.sqrt(2)
        elif kind == 'W':
            state[[1 << i for i in range(n)]] = 1 / math.sqrt(n)
        elif kind == 'cluster':
            phases = np.ones(size)
            for i, j in spec['edges']:
                phases *= np.array([(-1) ** (((x >> i) & 1) * ((x >> j) & 1)) for x in range(size)])
            unitary = np.diag(phases) @ tensor([H] * n)
            state = phases / math.sqrt(size)
        else:
            raise ValueError('Unqualified entangled-state specification')
    elif family == 'qec':
        code = spec['code']
        if code == 'phase-flip-encode':
            data = spec['data_qubits']
            if len(data) != 3 or sorted(data + spec['idle_qubits']) != list(range(n)):
                raise ValueError('Explicit three-data-wire partition required')
            unitary = xor_matrix(n, data[0], data[2]) @ xor_matrix(n, data[0], data[1])
            for wire in data:
                unitary = embed(H, [wire], n) @ unitary
        elif code in ('bit_flip', 'repetition', 'phase_flip'):
            logical, theta = spec['logical'], spec.get('theta')
            coefficients = {'0': (1, 0), '1': (0, 1), '+': (1 / math.sqrt(2), 1 / math.sqrt(2)), '-': (1 / math.sqrt(2), -1 / math.sqrt(2))}
            if theta is not None:
                alpha, beta = math.cos(theta / 2), math.sin(theta / 2)
            elif logical in coefficients:
                alpha, beta = coefficients[logical]
            else:
                raise ValueError('Unqualified logical state')
            state = np.zeros(size, complex)
            state[0], state[-1] = alpha, beta
            if code == 'phase_flip':
                state = tensor([H] * n) @ state
        else:
            raise ValueError('Unqualified QEC variant')
    else:
        raise ValueError('No independent goal specification for family ' + str(family))
    if state is None:
        state = unitary[:, 0].copy()
    if not np.isfinite(state).all() or abs(np.linalg.norm(state) - 1) > 1e-10:
        raise ValueError('Desired state is not finite and normalized')
    return state, unitary


def goal_prompt(spec, contract):
    """A candidate mathematical view, from numerical source specs only."""
    if contract not in ('state', 'unitary'):
        raise ValueError('Coherent contracts only')
    n, family = spec['n_qubits'], spec['family']
    if family == 'product_state':
        values = '; '.join(f'wire {i}: theta={t}, phi={p}' for i, (t, p) in enumerate(zip(spec['ry_angles'], spec['rz_angles'])))
        if contract == 'state':
            body = 'The factor on each wire is cos(theta/2)|0> + exp(i*phi)*sin(theta/2)|1>, with ' + values + '.'
        else:
            body = 'On each wire implement exp(-i*phi*Z/2) exp(-i*theta*Y/2), with ' + values + '.'
    elif family == 'qft_qpe':
        sign = '+' if spec['transform'] == 'QFT' else '-'
        body = (f'First rotate wire i about Y by angles[i] radians, angles={spec["prep_angles"]}. '
                f'Then apply |x> -> sum_y exp({sign}2*pi*i*x*y/N)|y>/sqrt(N), N=2^{n}, x,y=0..N-1.')
        if not spec['do_swaps']:
            body += ' Reverse the output bit positions after this transform.'
    elif family == 'variational':
        body = (f'There are {spec["layers"]} chronological layers, with angle rows {spec["angles"]}. '
                'In layer l first apply exp(-i*angles[l][i]*Y_i/2) on each wire. '
                f'Then, for i=0..{n-2} in increasing order, transform basis bits by x[i+1] <- x[i+1] XOR x[i].')
    elif family == 'qaoa':
        body = (f'First apply the Walsh transform |x> -> sum_y (-1)^(x dot y)|y>/sqrt(2^{n}). '
                f'Then apply {spec["layers"]} chronological layers: exp(-i*gamma[l]*H_C) followed by '
                'exp(-i*beta[l]*sum_i X_i). '
                f'H_C=sum_(i,j,J) J*Z_i*Z_j with (i,j,J)={spec["couplings"]}; '
                f'gamma={spec["gammas"]}, beta={spec["betas"]}. The bit dot product is modulo two.')
    elif family in ('oracle', 'search'):
        data = spec.get('n_data_qubits', n)
        marked = spec['marked_bitstring']
        body = (f'The data register is wires 0..{data-1}; remaining wires are idle. '
                f'On data first apply |x> -> sum_y (-1)^(x dot y)|y>/sqrt(2^{data}), with bit dot product modulo two. ')
        if family == 'oracle':
            body += f'Then negate the amplitude of data basis string {marked} and preserve every other data basis amplitude.'
        else:
            body += (f'Perform {spec["iterations"]} repetitions of: negate only data basis string {marked}; '
                     f'then apply 2|s><s|-I, where |s>=sum_x |x>/sqrt(2^{data}).')
    elif family == 'bernstein_vazirani':
        data, secret = spec['data_qubits'], spec['secret_value']
        body = (f'Data wires are 0..{data-1} and work wire is {data}. First flip the work bit and apply '
                'its Hadamard, and apply the Walsh transform to data. '
                f'Then map |x,y> to |x,y XOR parity(x AND {secret})>. Finally apply the Walsh transform to data again. '
                'Walsh maps |x> to sum_z (-1)^(x dot z)|z>/sqrt(N), with bit dot product modulo two and N the data dimension.')
    elif family == 'qft_adder':
        width, a, b = spec['register_width'], spec['a'], spec['b']
        if contract == 'state':
            body = f'Prepare |{a}> in the low {width} wires and |{(a+b) % (1<<width)}> in the high {width} wires.'
        else:
            body = (f'The low and high registers each have {width} wires. First XOR their basis values '
                    f'with constants {a} and {b}, respectively. Then map |x,y> to |x,(x+y) mod {1<<width}>.')
    elif family == 'state_basis':
        body = (f'Prepare computational basis string {spec["bitstring"]}.' if contract == 'state' else
                f'Map every basis integer x to x XOR {int(spec["bitstring"],2)}.')
    elif family == 'entanglement':
        kind = spec.get('state', 'GHZ' if spec.get('topology') == 'star' else None)
        if kind == 'GHZ' and contract == 'state':
            body = 'Prepare (|0...0>+|1...1>)/sqrt(2), with positive real amplitudes.'
        elif kind == 'W' and contract == 'state':
            body = f'Prepare the equal positive superposition of all {n} basis strings containing exactly one 1.'
        elif kind == 'cluster':
            body = (f'Apply the Walsh transform to the complete register, then multiply the amplitude '
                    f'of basis string x by (-1)^sum_(i,j) x[i]*x[j], edges={spec["edges"]}. '
                    'Walsh maps |x> to sum_y (-1)^(x dot y)|y>/sqrt(N), with bit dot product modulo two and N the register dimension.')
        else:
            raise ValueError('No independently specified full operation for this state-only request')
    elif family == 'qec':
        if spec['code'] == 'phase-flip-encode':
            a, b, c = spec['data_qubits']
            body = (f'On basis bits first set x[{b}] <- x[{b}] XOR x[{a}], then x[{c}] <- x[{c}] XOR x[{a}]. '
                    f'Then apply the Hadamard transform on wires {a}, {b}, {c}. Other wires are idle.')
        elif contract == 'state':
            theta = spec.get('theta')
            body = (f'Prepare cos({theta}/2)|0...0>+sin({theta}/2)|1...1>.' if theta is not None else
                    f'Prepare the repetition-code image of logical state |{spec["logical"]}>: '
                    '|0> maps to |0...0>, |1> to |1...1>, with linear extension to |+> and |->.')
            if spec['code'] == 'phase_flip':
                body += ' Apply a Hadamard to every wire afterwards.'
        else:
            raise ValueError('No independently specified operation on arbitrary ancilla inputs')
    else:
        raise ValueError('No goal rendering for this family')
    start = f'Use exactly {n} qubits. '
    if contract == 'state':
        start += 'Start from all-zero input. '
    end = (' Qubit zero is the least significant bit; basis strings use the highest wire on the left. '
           'Angles are radians. Match ' + ('the prepared state' if contract == 'state' else 'the entire operation on every input') +
           ' up to one overall global phase. Use no extra qubits, classical registers, measurements, reset or conditions. '
           'Return only complete OpenQASM 2.0 using qelib1.inc.')
    return start + body + end
