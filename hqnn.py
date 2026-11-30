"""Hybrid quantum-classical surrogates and parameter-matched classical controls, in plain numpy.

Feature maps (all map a scalar normalized time tau in [0, 1] to 15 features, and all have 45 trainable parameters):
  Q   5-qubit circuit, 3 layers; each layer: RX(pi*tau) on every qubit (data re-uploading), RZ-RY-RZ per qubit
      (3 trainable angles), CNOT ring 0->1->2->3->4->0. Features: <X_q>, <Y_q>, <Z_q> for q = 0..4.
  Q0  the same circuit without the CNOT ring (no entangling gates).
  TR  trigonometric layer: f_j = a_j cos(w_j tau + p_j), j = 1..15.
  D   dense tanh layer:    f_j = a_j tanh(w_j tau + b_j), j = 1..15.
Head (shared): 15 -> 24 (tanh) -> 24 (tanh) -> 5 (sigmoid). 1109 parameters; total 1154 for every model.

Circuit gradients use the adjoint method; all gradients are checked against finite differences in check_grads().
"""
import numpy as np

NQ, NL = 5, 3
I2 = np.eye(2, dtype=complex)
PX = np.array([[0, 1], [1, 0]], dtype=complex)
PY = np.array([[0, -1j], [1j, 0]], dtype=complex)
PZ = np.array([[1, 0], [0, -1]], dtype=complex)
GEN = {'x': PX, 'y': PY, 'z': PZ}


def rot(axis, th):
    """exp(-i th P/2) for a batch of angles th (shape (B,)) or a scalar; returns (B,2,2) or (2,2)."""
    th = np.asarray(th, dtype=float)
    c, s = np.cos(th / 2), np.sin(th / 2)
    P = GEN[axis]
    return c[..., None, None] * I2 - 1j * s[..., None, None] * P


def apply1(psi, U, q):
    """Apply a single-qubit gate U ((2,2) or (B,2,2)) to qubit q of psi with shape (B, 2,2,2,2,2)."""
    psi = np.moveaxis(psi, q + 1, -1)
    if U.ndim == 2:
        psi = psi @ U.T
    else:
        psi = np.einsum('b...j,bij->b...i', psi, U)
    return np.moveaxis(psi, -1, q + 1)


def cnot(psi, c, t):
    psi = psi.copy()
    idx = [slice(None)] * (NQ + 1)
    idx[c + 1] = 1
    sub = psi[tuple(idx)]
    tt = t if t < c else t - 1
    psi[tuple(idx)] = np.flip(sub, axis=tt + 1)
    return psi


def ops_list(entangle):
    ops = []
    for l in range(NL):
        for q in range(NQ):
            ops.append(('enc', q, None))
        for q in range(NQ):
            k = (l * NQ + q) * 3
            ops += [('z', q, k), ('y', q, k + 1), ('z', q, k + 2)]
        if entangle:
            for q in range(NQ):
                ops.append(('cnot', q, (q + 1) % NQ))
    return ops


def circuit_forward(tau, theta, entangle=True):
    B = len(tau)
    psi = np.zeros((B,) + (2,) * NQ, dtype=complex)
    psi[(slice(None),) + (0,) * NQ] = 1.0
    enc = rot('x', np.pi * tau)
    for kind, q, k in ops_list(entangle):
        if kind == 'enc':
            psi = apply1(psi, enc, q)
        elif kind == 'cnot':
            psi = cnot(psi, q, k)
        else:
            psi = apply1(psi, rot(kind, theta[k]), q)
    return psi


def expect(psi):
    feats = []
    for P in (PX, PY, PZ):
        for q in range(NQ):
            v = apply1(psi, P, q)
            feats.append(np.real(np.sum(np.conj(psi) * v, axis=tuple(range(1, NQ + 1)))))
    return np.stack(feats, axis=1)  # (B, 15): X0..X4, Y0..Y4, Z0..Z4


def circuit_features_and_grad(tau, theta, gfeat=None, entangle=True):
    """Features (B,15); if gfeat (dL/dfeatures, (B,15)) is given, also dL/dtheta via the adjoint method."""
    psi = circuit_forward(tau, theta, entangle)
    f = expect(psi)
    if gfeat is None:
        return f, None
    lam = np.zeros_like(psi)
    for j, P in enumerate((PX, PY, PZ)):
        for q in range(NQ):
            lam = lam + gfeat[:, j * NQ + q].reshape((-1,) + (1,) * NQ) * apply1(psi, P, q)
    # lam = sum_k g_k O_k psi ; dL/dtheta_i = 2 Re <lam_i| dU_i psi_{i-1}> = Im <lam_i| G psi_i>
    grad = np.zeros_like(theta)
    enc_dag = np.conj(np.swapaxes(rot('x', np.pi * tau), -1, -2))
    for kind, q, k in reversed(ops_list(entangle)):
        if kind == 'enc':
            psi = apply1(psi, enc_dag, q)
            lam = apply1(lam, enc_dag, q)
        elif kind == 'cnot':
            psi = cnot(psi, q, k)
            lam = cnot(lam, q, k)
        else:
            Gpsi = apply1(psi, GEN[kind], q)
            grad[k] += np.sum(np.imag(np.conj(lam) * Gpsi)) * 2 / 2  # Im<lam|G psi>
            Ud = np.conj(rot(kind, theta[k])).T
            psi = apply1(psi, Ud, q)
            lam = apply1(lam, Ud, q)
    return f, grad


# ---------------------------------------------------------------- classical feature maps
def trig_features(tau, p, gfeat=None):
    a, w, ph = p[:15], p[15:30], p[30:45]
    z = np.outer(tau, w) + ph
    f = a * np.cos(z)
    if gfeat is None:
        return f, None
    ga = np.sum(gfeat * np.cos(z), 0)
    gz = gfeat * (-a * np.sin(z))
    return f, np.concatenate([ga, np.sum(gz * tau[:, None], 0), np.sum(gz, 0)])


def dense_features(tau, p, gfeat=None):
    a, w, b = p[:15], p[15:30], p[30:45]
    z = np.outer(tau, w) + b
    t = np.tanh(z)
    f = a * t
    if gfeat is None:
        return f, None
    ga = np.sum(gfeat * t, 0)
    gz = gfeat * a * (1 - t ** 2)
    return f, np.concatenate([ga, np.sum(gz * tau[:, None], 0), np.sum(gz, 0)])


def features(model, tau, p, gfeat=None):
    if model == 'Q':
        return circuit_features_and_grad(tau, p, gfeat, True)
    if model == 'Q0':
        return circuit_features_and_grad(tau, p, gfeat, False)
    if model == 'TR':
        return trig_features(tau, p, gfeat)
    if model == 'D':
        return dense_features(tau, p, gfeat)
    raise ValueError(model)


def init_feature_params(model, rng):
    if model in ('Q', 'Q0'):
        return rng.uniform(0, 2 * np.pi, 45)
    if model == 'TR':
        return np.concatenate([np.ones(15), rng.uniform(0, 3 * np.pi, 15), rng.uniform(0, 2 * np.pi, 15)])
    if model == 'D':
        return np.concatenate([np.ones(15), rng.normal(0, 3.0, 15), rng.normal(0, 1.0, 15)])


# ---------------------------------------------------------------- head
SIZES = [(15, 24), (24, 24), (24, 5)]


def init_head(rng):
    ps = []
    for i, o in SIZES:
        lim = np.sqrt(6 / (i + o))
        ps.append(rng.uniform(-lim, lim, (i, o)))
        ps.append(np.zeros(o))
    return ps


def head_forward(f, H):
    W1, b1, W2, b2, W3, b3 = H
    h1 = np.tanh(f @ W1 + b1)
    h2 = np.tanh(h1 @ W2 + b2)
    y = 1 / (1 + np.exp(-(h2 @ W3 + b3)))
    return y, (f, h1, h2, y)


def head_backward(gy, cache, H):
    W1, b1, W2, b2, W3, b3 = H
    f, h1, h2, y = cache
    gz3 = gy * y * (1 - y)
    gW3, gb3 = h2.T @ gz3, gz3.sum(0)
    gz2 = (gz3 @ W3.T) * (1 - h2 ** 2)
    gW2, gb2 = h1.T @ gz2, gz2.sum(0)
    gz1 = (gz2 @ W2.T) * (1 - h1 ** 2)
    gW1, gb1 = f.T @ gz1, gz1.sum(0)
    gf = gz1 @ W1.T
    return [gW1, gb1, gW2, gb2, gW3, gb3], gf


def n_params(model):
    return 45 + sum(i * o + o for i, o in SIZES)


# ---------------------------------------------------------------- loss and gradient
def loss_and_grad(model, p, H, tau, Y, tau0, y0, lam_ic=10.0, need_grad=True):
    t_all = np.concatenate([tau, [tau0]])
    f, _ = features(model, t_all, p)
    yhat, cache = head_forward(f, H)
    n = len(tau)
    r = yhat[:n] - Y
    r0 = yhat[n] - y0
    L = np.mean(r ** 2) + lam_ic * np.mean(r0 ** 2)
    if not need_grad:
        return L, None, None
    gy = np.zeros_like(yhat)
    gy[:n] = 2 * r / r.size
    gy[n] = lam_ic * 2 * r0 / r0.size
    gH, gf = head_backward(gy, cache, H)
    _, gp = features(model, t_all, p, gf)
    return L, gp, gH


def predict(model, p, H, tau):
    f, _ = features(model, tau, p)
    return head_forward(f, H)[0]


def check_grads(seed=0):
    rng = np.random.default_rng(seed)
    tau = rng.uniform(0, 1, 7)
    Y = rng.uniform(0.1, 0.9, (7, 5))
    out = {}
    for m in ('Q', 'Q0', 'TR', 'D'):
        p = init_feature_params(m, rng)
        H = init_head(rng)
        L, gp, gH = loss_and_grad(m, p, H, tau, Y, 0.0, Y[0])
        eps = 1e-6
        num = np.zeros_like(p)
        for i in range(len(p)):
            pp, pm = p.copy(), p.copy()
            pp[i] += eps
            pm[i] -= eps
            num[i] = (loss_and_grad(m, pp, H, tau, Y, 0.0, Y[0], need_grad=False)[0]
                      - loss_and_grad(m, pm, H, tau, Y, 0.0, Y[0], need_grad=False)[0]) / (2 * eps)
        Hp = [h.copy() for h in H]
        Hp[0][3, 5] += eps
        Hm = [h.copy() for h in H]
        Hm[0][3, 5] -= eps
        numH = (loss_and_grad(m, p, Hp, tau, Y, 0.0, Y[0], need_grad=False)[0]
                - loss_and_grad(m, p, Hm, tau, Y, 0.0, Y[0], need_grad=False)[0]) / (2 * eps)
        out[m] = (float(np.max(np.abs(num - gp)) / (np.max(np.abs(num)) + 1e-12)), float(abs(numH - gH[0][3, 5])))
    return out


if __name__ == '__main__':
    print(check_grads())
    print({m: n_params(m) for m in ('Q', 'Q0', 'TR', 'D')})
