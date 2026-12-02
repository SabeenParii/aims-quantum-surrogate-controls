"""Pauli-path bound on the Fourier degree of every feature of Q and Q0 (fourth-round review, M4).
Heisenberg picture: each Pauli string is propagated backward through the circuit. A CNOT maps a string to one string;
a generic single-qubit rotation V maps a non-identity Pauli to any of X, Y, Z; the encoding R_X(pi s) adds one unit of
frequency to a qubit that carries Y or Z and none to I or X. Only strings of I and Z have a nonzero expectation in |0>.
The bound for a feature is the largest number of frequency units over all paths that end in such a string.
Compared with the exact Fourier degree for 20 random parameter sets."""
import itertools
import numpy as np
import fastq

NQ, NL = 5, 3
RING = [(q, (q + 1) % NQ) for q in range(NQ)]          # CNOT(1,2), ..., CNOT(5,1), 0-based
LAB = {(0, 0): 'I', (1, 0): 'X', (1, 1): 'Y', (0, 1): 'Z'}
INV = {v: k for k, v in LAB.items()}


def cnot(p, c, t):
    x = [INV[a][0] for a in p]; z = [INV[a][1] for a in p]
    x[t] ^= x[c]; z[c] ^= z[t]
    return tuple(LAB[(x[i], z[i])] for i in range(NQ))


def bound(label, q, entangle=True):
    start = tuple(label if i == q else 'I' for i in range(NQ))
    S = {start: 0}
    for _ in range(NL):
        if entangle:
            for c, t in reversed(RING):
                S2 = {}
                for p, d in S.items():
                    p2 = cnot(p, c, t); S2[p2] = max(S2.get(p2, -1), d)
                S = S2
        for r in range(NQ):                                # generic rotation V on qubit r
            S2 = {}
            for p, d in S.items():
                opts = ['I'] if p[r] == 'I' else ['X', 'Y', 'Z']
                for a in opts:
                    p2 = p[:r] + (a,) + p[r + 1:]; S2[p2] = max(S2.get(p2, -1), d)
            S = S2
        for r in range(NQ):                                # encoding R_X on qubit r
            S2 = {}
            for p, d in S.items():
                if p[r] in ('Y', 'Z'):
                    for a in ('Y', 'Z'):
                        p2 = p[:r] + (a,) + p[r + 1:]; S2[p2] = max(S2.get(p2, -1), d + 1)
                else:
                    S2[p] = max(S2.get(p, -1), d)
            S = S2
    ok = [d for p, d in S.items() if all(a in ('I', 'Z') for a in p)]
    return max(ok) if ok else 0


def exact_degrees(entangle, seeds=20, N=64):
    s = 2 * np.arange(N) / N
    D = []
    for seed in range(seeds):
        th = np.random.default_rng(1000 + seed).uniform(0, 2 * np.pi, 45)
        f, _ = fastq.feats_grad(s, th, None, entangle)
        C = np.fft.rfft(f, axis=0) / N
        D.append([int(np.max(np.where(np.abs(C[:, j]) > 1e-10)[0])) for j in range(15)])
    return np.array(D)


if __name__ == '__main__':
    for ent in (True, False):
        B = [bound(l, q, ent) for l in 'XYZ' for q in range(NQ)]
        D = exact_degrees(ent)
        print('Q' if ent else 'Q0')
        print(' bound     ', B)
        print(' max exact ', D.max(0).tolist())
        print(' min exact ', D.min(0).tolist())
        print(' attained in all 20 sets:', bool((D == np.array(B)).all()))
