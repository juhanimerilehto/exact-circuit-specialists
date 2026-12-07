"""Training-data labels only. Never imported by generation or scoring adapters."""
import math


def compact_target(spec):
    n = spec['n_qubits']
    if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= 5:
        raise ValueError('Only audited 1–5-qubit specifications')
    gates = []
    if spec['family'] == 'qft_qpe':
        if spec['transform'] not in ('QFT', 'IQFT') or len(spec['prep_angles']) != n or spec['do_swaps'] is not True:
            raise ValueError('Qualified Fourier variant and complete preparation required')
        gates += [f'ry({angle!r}) q[{i}];' for i, angle in enumerate(spec['prep_angles'])]

        def swaps():
            for i in range(n // 2):
                j = n - 1 - i
                gates.extend([f'cx q[{i}],q[{j}];', f'cx q[{j}],q[{i}];', f'cx q[{i}],q[{j}];'])

        if spec['transform'] == 'QFT':
            for j in reversed(range(n)):
                gates.append(f'h q[{j}];')
                for k in reversed(range(j)):
                    gates.append(f'cu1(pi/{1 << (j-k)}) q[{j}],q[{k}];')
            if spec['do_swaps']:
                swaps()
        else:
            if spec['do_swaps']:
                swaps()
            for j in range(n):
                for k in range(j):
                    gates.append(f'cu1(-pi/{1 << (j-k)}) q[{j}],q[{k}];')
                gates.append(f'h q[{j}];')
    elif spec['family'] == 'qft_adder':
        if n != 4 or spec['register_width'] != 2 or not 0 <= spec['a'] < 4 or not 0 <= spec['b'] < 4:
            raise ValueError('Only independently qualified two-bit addition')
        mask = spec['a'] | (spec['b'] << 2)
        gates += [f'x q[{i}];' for i in range(4) if (mask >> i) & 1]
        # Compute the carry before changing the low output bit; a is preserved.
        gates += ['ccx q[0],q[2],q[3];', 'cx q[1],q[3];', 'cx q[0],q[2];']
    else:
        raise ValueError('No compact-label transformation for this family')
    return 'OPENQASM 2.0;\ninclude "qelib1.inc";\n' + f'qreg q[{n}];\n' + '\n'.join(gates) + '\n'


def qaoa_expression_target(spec):
    """Concrete numeric constant expressions; no unresolved symbols or inference hook."""
    n = spec['n_qubits']
    if spec['family'] != 'qaoa' or type(n) is not int or not 1 <= n <= 5 or spec['layers'] != 1:
        raise ValueError('Only audited one-layer QAOA specifications')
    if len(spec['gammas']) != 1 or len(spec['betas']) != 1:
        raise ValueError('Complete one-layer parameters required')
    gamma, beta = spec['gammas'][0], spec['betas'][0]
    if not math.isfinite(gamma) or not math.isfinite(beta):
        raise ValueError('Finite numeric parameters required')
    gates = [f'h q[{i}];' for i in range(n)]
    for i, j, weight in spec['couplings']:
        if type(i) is not int or type(j) is not int or i == j or not 0 <= i < n or not 0 <= j < n or not math.isfinite(weight):
            raise ValueError('Finite coefficient and distinct cost wires required')
        gates += [f'cx q[{i}],q[{j}];', f'rz(2*({gamma!r})*({weight!r})) q[{j}];', f'cx q[{i}],q[{j}];']
    gates += [f'rx(2*({beta!r})) q[{i}];' for i in range(n)]
    return 'OPENQASM 2.0;\ninclude "qelib1.inc";\n' + f'qreg q[{n}];\n' + '\n'.join(gates) + '\n'
