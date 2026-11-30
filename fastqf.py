"""Circuit QF of protocol amendment 1 (Alrajhi and Ullah, Eqs. 5.14-5.19): per layer, encoding RY(w_q tau) then
RZ(w_q tau/2) with w = pi (0.70, 1.35, 2.00, 2.65, 3.30); trainable RX, RY, RZ (RX first); CNOT ring. Adjoint gradients."""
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
def rx(t): c, s = np.cos(t / 2), np.sin(t / 2); return np.array([[c, -1j * s], [-1j * s, c]])
W = np.pi * np.array([0.70, 1.35, 2.00, 2.65, 3.30])
def rot3(a, b, c): return rz(c) @ ry(b) @ rx(a)
def drot3(a, b, c):
    dz = lambda t: -0.5j * PZ @ rz(t); dy = lambda t: -0.5j * PY @ ry(t); dx = lambda t: -0.5j * PX @ rx(t)
    return [rz(c) @ ry(b) @ dx(a), rz(c) @ dy(b) @ rx(a), dz(c) @ ry(b) @ rx(a)]

def encU(tau):
    """Per-qubit encoding unitaries, shape (NQ, B, 2, 2): RZ(w tau / 2) @ RY(w tau)."""
    out = []
    for q in range(NQ):
        a, b = W[q] * tau, W[q] * tau / 2
        c, s = np.cos(a / 2), np.sin(a / 2)
        Y = np.zeros((len(tau), 2, 2), complex); Y[:, 0, 0] = c; Y[:, 0, 1] = -s; Y[:, 1, 0] = s; Y[:, 1, 1] = c
        Z = np.zeros((len(tau), 2, 2), complex); Z[:, 0, 0] = np.exp(-0.5j * b); Z[:, 1, 1] = np.exp(0.5j * b)
        out.append(np.einsum('bij,bjk->bik', Z, Y))
    return out

def feats_grad(tau, th, gfeat=None, entangle=True):
    B = len(tau); E = encU(tau); Ed = [np.conj(np.swapaxes(e, 1, 2)) for e in E]
    psi = np.zeros((B, D), complex); psi[:, 0] = 1
    for l in range(NL):
        for q in range(NQ):
            k = (l * NQ + q) * 3
            psi = ap(psi, E[q], q); psi = ap(psi, rot3(*th[k:k + 3]), q)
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
            psi = ap(psi, Ed[q], q); lam = ap(lam, Ed[q], q)
    return f, g

def feats_exact(psi):
    B = psi.shape[0]; out = np.zeros((B, 15))
    for j, P in enumerate((PX, PY, PZ)):
        for q in range(NQ):
            out[:, j * NQ + q] = np.real(np.sum(np.conj(psi) * ap(psi, P, q), 1))
    return out
