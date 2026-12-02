"""Circuit Q with trainable input scaling (post hoc, fifth-round review M5b): the encoding of layer l on qubit q is
R_X(w_lq * pi * s). Parameters: the 45 angles of Q followed by the 15 scales w (initialised at 1). Analytic gradient."""
import numpy as np
from fastq import NQ, NL, D, PX, PY, PZ, PERM, INV, ap, rot3, drot3, feats_exact


def encU_w(tau, w):
    c, s = np.cos(np.pi * w * tau / 2), np.sin(np.pi * w * tau / 2)
    U = np.zeros((len(tau), 2, 2), complex); U[:, 0, 0] = c; U[:, 1, 1] = c; U[:, 0, 1] = -1j * s; U[:, 1, 0] = -1j * s
    return U


def feats_grad(tau, p, gfeat=None, entangle=True):
    th, w = p[:45], p[45:]
    B = len(tau)
    psi = np.zeros((B, D), complex); psi[:, 0] = 1
    for l in range(NL):
        for q in range(NQ):
            k = (l * NQ + q) * 3
            psi = ap(psi, encU_w(tau, w[l * NQ + q]), q); psi = ap(psi, rot3(*th[k:k + 3]), q)
        if entangle: psi = psi[:, PERM]
    f = feats_exact(psi)
    if gfeat is None: return f, None
    lam = np.zeros_like(psi)
    for j, P in enumerate((PX, PY, PZ)):
        for q in range(NQ):
            lam += gfeat[:, j * NQ + q][:, None] * ap(psi, P, q)
    g = np.zeros_like(p)
    for l in reversed(range(NL)):
        if entangle: psi = psi[:, INV]; lam = lam[:, INV]
        for q in reversed(range(NQ)):
            k = (l * NQ + q) * 3
            V = rot3(*th[k:k + 3]); Vd = np.conj(V).T
            psi = ap(psi, Vd, q)
            s_l = lam.reshape(B, 2 ** q, 2, 2 ** (NQ - 1 - q)); s_p = psi.reshape(B, 2 ** q, 2, 2 ** (NQ - 1 - q))
            M = np.einsum('bijk,bilk->jl', np.conj(s_l), s_p)
            for i, dV in enumerate(drot3(*th[k:k + 3])):
                g[k + i] += 2 * np.real(np.sum(M * dV))
            lam = ap(lam, Vd, q)
            # psi, lam: state and adjoint just after the encoding gate; d/dphi E = -i/2 X E, phi = w pi s
            Xpsi = ap(psi, -0.5j * PX, q)
            g[45 + l * NQ + q] += np.sum(np.pi * tau * 2 * np.real(np.sum(np.conj(lam) * Xpsi, 1)))
            Ed = np.conj(np.swapaxes(encU_w(tau, w[l * NQ + q]), 1, 2))
            psi = ap(psi, Ed, q); lam = ap(lam, Ed, q)
    return f, g


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    p = np.concatenate([rng.uniform(0, 2 * np.pi, 45), rng.uniform(0.5, 1.5, 15)])
    tau = rng.uniform(0, 1, 7); gf = rng.normal(size=(7, 15))
    f, g = feats_grad(tau, p, gf)
    eps = 1e-6; num = np.zeros_like(p)
    for i in range(len(p)):
        e = np.zeros_like(p); e[i] = eps
        num[i] = (np.sum(gf * feats_grad(tau, p + e)[0]) - np.sum(gf * feats_grad(tau, p - e)[0])) / (2 * eps)
    print('max abs gradient error', np.abs(num - g).max())
    import fastq
    f0, _ = fastq.feats_grad(tau, p[:45]); f1, _ = feats_grad(tau, np.concatenate([p[:45], np.ones(15)]))
    print('equals Q at w = 1:', np.abs(f0 - f1).max())
