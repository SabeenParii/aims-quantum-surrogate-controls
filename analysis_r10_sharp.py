"""Check 3 of posthoc_r10_plan.txt: sharpness of Proposition 3.4(ii) by linear programming. Writes results_r10_sharp.csv."""
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from numpy.polynomial import chebyshev as C

SSTAR = 0.7
grid = np.linspace(0, SSTAR, 2001)


def basis(x, d):
    return np.column_stack([np.ones_like(x)] + [f(np.pi * k * x) for k in range(1, d + 1) for f in (np.cos, np.sin)])


rho = np.sin(np.pi * (1 - SSTAR / 2) / 2) / np.sin(np.pi * SSTAR / 4)
rows = []
for d in (1, 2, 3, 5):
    B = basis(grid, d); c = basis(np.array([1.0]), d)[0]
    r = linprog(-c, A_ub=np.vstack([B, -B]), b_ub=np.ones(2 * len(grid)), bounds=[(None, None)] * B.shape[1], method='highs')
    bound = C.chebval(rho, [0] * (2 * d) + [1])
    rows.append(dict(degree=d, lp_max=-r.fun, chebyshev_bound=bound, ratio=-r.fun / bound, status=r.status))
T = pd.DataFrame(rows); T.to_csv('results_r10_sharp.csv', index=False); print(T.to_string(index=False))
