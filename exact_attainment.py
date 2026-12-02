"""Post hoc check 4 of posthoc_r7_plan.txt: exact evaluation of the highest Fourier coefficient of every feature of Q and Q0
at one parameter vector with rational half-angle cosines and sines. Features are Laurent polynomials in w = exp(i pi s / 2)
with Gaussian-rational coefficients; frequency k pi in s is the power w^(2k). Writes results_r7_exact.json."""
import json
from fractions import Fraction as F
import numpy as np
import fastq
import pauli_path_bound as PB

NQ, NL, D = 5, 3, 32


def cm(a, b): return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])
def ca(a, b): return (a[0] + b[0], a[1] + b[1])
ZERO = (F(0), F(0))


def padd(p, q):
    r = dict(p)
    for k, v in q.items():
        r[k] = ca(r.get(k, ZERO), v)
    return {k: v for k, v in r.items() if v != ZERO}


def pmul(p, q):
    r = {}
    for i, a in p.items():
        for j, b in q.items():
            r[i + j] = ca(r.get(i + j, ZERO), cm(a, b))
    return {k: v for k, v in r.items() if v != ZERO}


def pconj(p): return {-k: (v[0], -v[1]) for k, v in p.items()}
def const(c): return {0: c} if c != ZERO else {}


def apply(psi, U, q):
    """U: 2x2 matrix of Laurent polynomials; qubit 0 is the most significant bit."""
    out = [None] * D
    sh = NQ - 1 - q
    for i in range(D):
        if (i >> sh) & 1:
            continue
        j = i | (1 << sh)
        a, b = psi[i], psi[j]
        out[i] = padd(pmul(U[0][0], a), pmul(U[0][1], b))
        out[j] = padd(pmul(U[1][0], a), pmul(U[1][1], b))
    return out


half = F(1, 2)
ENC = [[{1: (half, F(0)), -1: (half, F(0))}, {1: (-half, F(0)), -1: (half, F(0))}],
       [{1: (-half, F(0)), -1: (half, F(0))}, {1: (half, F(0)), -1: (half, F(0))}]]


def cs(t):  # rational cos and sin of a half angle from t = tan(angle / 4)
    return (1 - t * t) / (1 + t * t), 2 * t / (1 + t * t)


def rz(t):
    c, s = cs(t); return [[const((c, -s)), {}], [{}, const((c, s))]]


def ry(t):
    c, s = cs(t); return [[const((c, F(0))), const((-s, F(0)))], [const((s, F(0))), const((c, F(0)))]]


def mm(A, B):
    return [[padd(pmul(A[i][0], B[0][j]), pmul(A[i][1], B[1][j])) for j in range(2)] for i in range(2)]


def features(T, entangle):
    psi = [{} for _ in range(D)]; psi[0] = {0: (F(1), F(0))}
    for l in range(NL):
        for q in range(NQ):
            k = (l * NQ + q) * 3
            psi = apply(psi, ENC, q)
            psi = apply(psi, mm(rz(T[k + 2]), mm(ry(T[k + 1]), rz(T[k]))), q)
        if entangle:
            psi = [psi[i] for i in fastq.PERM]
    out = []
    for P in 'XYZ':
        for q in range(NQ):
            sh = NQ - 1 - q
            Ppsi = [None] * D
            for i in range(D):
                j = i ^ (1 << sh); bit = (i >> sh) & 1
                if P == 'X':
                    Ppsi[i] = psi[j]
                elif P == 'Y':   # Y|0> = i|1>, Y|1> = -i|0>
                    c = (F(0), F(-1)) if bit == 0 else (F(0), F(1))
                    Ppsi[i] = pmul(const(c), psi[j])
                else:
                    Ppsi[i] = psi[i] if bit == 0 else {k: (-v[0], -v[1]) for k, v in psi[i].items()}
            f = {}
            for i in range(D):
                f = padd(f, pmul(pconj(psi[i]), Ppsi[i]))
            out.append(f)
    return out


if __name__ == '__main__':
    rng = np.random.default_rng(np.random.SeedSequence(20261209))
    T = [F(int(rng.integers(1, 9)), int(rng.integers(2, 11))) for _ in range(45)]
    # numerical cross-check: the rational half-angle cosines give angles theta = 2 * atan2(sin, cos) of the half angle
    th = np.array([2 * np.arctan2(float(cs(t)[1]), float(cs(t)[0])) for t in T])
    s = np.linspace(0, 2, 41)
    res = {}
    for ent, name in ((True, 'Q'), (False, 'Q0')):
        Fs = features(T, ent)
        num, _ = fastq.feats_grad(s, th, None, ent)
        rows = []
        for j, f in enumerate(Fs):
            lab, q = 'XYZ'[j // NQ], j % NQ
            bound = PB.bound(lab, q, ent)
            top = max(abs(k) for k in f) // 2 if f else 0
            c = f.get(2 * bound, ZERO)
            w = np.exp(1j * np.pi * s / 2)
            val = np.real(sum((float(v[0]) + 1j * float(v[1])) * w ** k for k, v in f.items()))
            rows.append(dict(feature=f'{lab}{q + 1}', bound=bound, highest_power_half=top, coef_re=str(c[0]), coef_im=str(c[1]),
                             coef_abs=float(abs(complex(float(c[0]), float(c[1])))), nonzero=c != ZERO,
                             max_numeric_dev=float(np.max(np.abs(val - num[:, j])))))
        res[name] = rows
        print(name, 'all leading coefficients nonzero:', all(r['nonzero'] for r in rows),
              'degree equals bound:', all(r['highest_power_half'] == r['bound'] for r in rows),
              'max deviation from float circuit:', max(r['max_numeric_dev'] for r in rows),
              'smallest |coef|:', min(r['coef_abs'] for r in rows))
    json.dump(dict(half_angle_tangent_quarter=[str(t) for t in T], **res), open('results_r7_exact.json', 'w'), indent=1)
