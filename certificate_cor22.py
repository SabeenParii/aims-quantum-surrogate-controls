"""Exact certificate for Corollary 2.2 (no floating-point step in the proof).
Both diagonal blocks of the homogeneous second-moment system are Metzler matrices (nonnegative off-diagonal entries).
For a Metzler matrix K and a vector w > 0 with w^T K <= c w^T entrywise, the spectral abscissa of K is at most c
(Collatz-Wielandt bound applied to K + tI). Block 2: w = 1 gives the column sums of A4 - mu3 I. Block 1: the 16 x 16
operator vec(M) -> vec(A4 M + M A4^T + sigma^2 diag(M)); w is a rational vector found numerically and then verified
in exact rational arithmetic. Writes results_r11_certificate.txt."""
from fractions import Fraction as Fr
import numpy as np

P = dict(b1='0.01', b2='0.034', f1='0.03', f2='0.4', f3='0.01', p1='0.03', p2='0.3', t1='0.03', t2='0.1', t3='0.2',
         m1='0.0256', m2='0.0256', m3='0.0256')
p = {k: Fr(v) for k, v in P.items()}
sig2 = Fr(9, 100)
A4 = [[-(p['f1'] + p['b2']), 0, 0, 0],
      [p['b2'], -(p['f2'] + p['b1'] + p['t1'] + p['m1']), 0, p['p1']],
      [0, p['b1'], -(p['f3'] + p['t2'] + p['m2']), p['p2']],
      [p['f1'], p['f2'], p['f3'], -(p['p1'] + p['p2'] + p['t3'])]]
n = 4
# block 2: A4 - mu3 I, w = 1
col = [sum(A4[i][j] for i in range(n)) - p['m3'] for j in range(n)]
c2 = max(col)
# block 1: K acting on vec(M), index (i, j) -> 4 i + j
K = [[Fr(0)] * 16 for _ in range(16)]
for i in range(n):
    for j in range(n):
        r = 4 * i + j
        for k in range(n):
            K[r][4 * k + j] += A4[i][k]
            K[r][4 * i + k] += A4[j][k]
        if i == j:
            K[r][r] += sig2
assert all(K[a][b] >= 0 for a in range(16) for b in range(16) if a != b)
Kf = np.array([[float(x) for x in row] for row in K])
ev, V = np.linalg.eig(Kf.T)
k = np.argmax(ev.real); w = np.abs(V[:, k].real); w = w / w.max() + 1e-3
wq = [Fr(x).limit_denominator(10 ** 6) for x in w]
assert all(x > 0 for x in wq)
ratios = [sum(wq[a] * K[a][b] for a in range(16)) / wq[b] for b in range(16)]
c1 = max(ratios)
out = (f"Block 2 (A4 - mu3 I): column sums {[float(x) for x in col]}, bound {float(c2):.4f}\n"
       f"Block 1 (16 x 16): numerical abscissa {ev.real.max():.6f}; exact certificate bound {float(c1):.6f}\n"
       f"Both below sigma^2 - 2 mu3 = {float(sig2 - 2 * p['m3']):.4f}: {c1 < sig2 - 2 * p['m3'] and c2 < sig2 - 2 * p['m3']}\n"
       f"w = {[str(x) for x in wq]}\n")
open('results_r11_certificate.txt', 'w').write(out); print(out)
