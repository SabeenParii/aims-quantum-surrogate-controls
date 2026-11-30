"""Fast flat-state version of the circuit in hqnn.py (same circuit, same features), with fused RZ-RY-RZ gates."""
import numpy as np
NQ, NL = 5, 3
D = 2 ** NQ
PX = np.array([[0, 1], [1, 0]], complex); PY = np.array([[0, -1j], [1j, 0]], complex); PZ = np.array([[1, 0], [0, -1]], complex)

def _perm_cnot(c, t):
    idx = np.arange(D)
    bits = (idx[:, None] >> (NQ - 1 - np.arange(NQ))) & 1   # qubit 0 = most significant, as in hqnn.py
    flip = bits[:, c] == 1
    j = idx ^ (flip.astype(int) << (NQ - 1 - t))
    return j
RING = None
def ring_perm():
    p = np.arange(D)
    for q in range(NQ):
        pc = _perm_cnot(q, (q + 1) % NQ)
        p = p[pc]   # state_new = state[p]
    return p
PERM = ring_perm(); INV = np.argsort(PERM)

def ap(psi, U, q):
    """psi (B,32); U (2,2) or (B,2,2)."""
    B = psi.shape[0]
    s = psi.reshape(B, 2 ** q, 2, 2 ** (NQ - 1 - q))
    s = np.einsum('bijk,lj->bilk', s, U) if U.ndim == 2 else np.einsum('bijk,blj->bilk', s, U)
    return s.reshape(B, D)

def rz(t): return np.array([[np.exp(-0.5j * t), 0], [0, np.exp(0.5j * t)]])
def ry(t): c, s = np.cos(t / 2), np.sin(t / 2); return np.array([[c, -s], [s, c]], complex)
def rot3(a, b, c): return rz(c) @ ry(b) @ rz(a)
def drot3(a, b, c):
    dz = lambda t: -0.5j * PZ @ rz(t); dy = lambda t: -0.5j * PY @ ry(t)
    return [rz(c) @ ry(b) @ dz(a), rz(c) @ dy(b) @ rz(a), dz(c) @ ry(b) @ rz(a)]

def encU(tau):
    c, s = np.cos(np.pi * tau / 2), np.sin(np.pi * tau / 2)
    U = np.zeros((len(tau), 2, 2), complex); U[:, 0, 0] = c; U[:, 1, 1] = c; U[:, 0, 1] = -1j * s; U[:, 1, 0] = -1j * s
    return U

def feats_grad(tau, th, gfeat=None, entangle=True):
    B = len(tau); E = encU(tau); Ed = np.conj(np.swapaxes(E, 1, 2))
    psi = np.zeros((B, D), complex); psi[:, 0] = 1
    for l in range(NL):
        for q in range(NQ):
            k = (l * NQ + q) * 3
            psi = ap(psi, E, q); psi = ap(psi, rot3(*th[k:k + 3]), q)
        if entangle: psi = psi[:, PERM]
    f = feats_exact(psi)
    if gfeat is None: return f, None
    lam = np.zeros_like(psi)
    for j, P in enumerate((PX, PY, PZ)):
        for q in range(NQ):
            lam += gfeat[:, j * NQ + q][:, None] * ap(psi, P, q)
    g = np.zeros_like(th)
    for l in reversed(range(NL)):
        if entangle: psi = psi[:, INV]; lam = lam[:, INV]
        for q in reversed(range(NQ)):
            k = (l * NQ + q) * 3
            V = rot3(*th[k:k + 3]); Vd = np.conj(V).T
            psi = ap(psi, Vd, q)                       # state before the fused gate
            s_l = lam.reshape(B, 2 ** q, 2, 2 ** (NQ - 1 - q)); s_p = psi.reshape(B, 2 ** q, 2, 2 ** (NQ - 1 - q))
            M = np.einsum('bijk,bilk->jl', np.conj(s_l), s_p)   # M[j,l] = sum conj(lam_j) psi_l
            for i, dV in enumerate(drot3(*th[k:k + 3])):
                g[k + i] += 2 * np.real(np.sum(M * dV))
            lam = ap(lam, Vd, q)
            psi = ap(psi, Ed, q); lam = ap(lam, Ed, q)
    return f, g

def feats_exact(psi):
    B = psi.shape[0]; out = np.zeros((B, 15))
    for j, P in enumerate((PX, PY, PZ)):
        for q in range(NQ):
            out[:, j * NQ + q] = np.real(np.sum(np.conj(psi) * ap(psi, P, q), 1))
    return out
