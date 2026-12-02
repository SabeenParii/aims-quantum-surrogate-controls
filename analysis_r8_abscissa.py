"""Spectral abscissa of the second-moment operator L(M) = A M + M A^T + sigma^2 diag(diag(M)) on symmetric 5x5 matrices,
of its block for X, B, C, R and of the cross block; supports Corollary 2.2. Writes results_r8_abscissa.json."""
import json
import numpy as np
import experiment as X
p = X.PAR
A = np.array([[-(p['f1'] + p['b2']), 0, 0, 0, 0],
              [p['b2'], -(p['f2'] + p['b1'] + p['t1'] + p['m1']), 0, p['p1'], 0],
              [0, p['b1'], -(p['f3'] + p['t2'] + p['m2']), p['p2'], 0],
              [p['f1'], p['f2'], p['f3'], -(p['p1'] + p['p2'] + p['t3']), 0],
              [0, p['t1'], p['t2'], p['t3'], -p['m3']]])


def op(Am, sigma):
    n = Am.shape[0]; I = np.eye(n)
    L = np.kron(Am, I) + np.kron(I, Am)          # vec(A M + M A^T) for row-major vec
    D = np.zeros((n * n, n * n))
    for i in range(n):
        D[i * n + i, i * n + i] = sigma ** 2
    return L + D


out = {}
for sigma in (0.1, 0.3):
    full = np.max(np.linalg.eigvals(op(A, sigma)).real)
    blk4 = np.max(np.linalg.eigvals(op(A[:4, :4], sigma)).real)
    cross = np.max(np.linalg.eigvals(A[:4, :4]).real) - p['m3']
    out[f'sigma={sigma}'] = dict(abscissa_full=float(full), abscissa_XBCR=float(blk4), abscissa_cross=float(cross), E_block=sigma ** 2 - 2 * p['m3'])
json.dump(out, open('results_r8_abscissa.json', 'w'), indent=1); print(json.dumps(out, indent=1))
print('eigs A', np.sort(np.linalg.eigvals(A).real))
