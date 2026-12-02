"""Exact first and second moments of the stochastic model (sixth review). For dx = (A x + l) dt + sigma diag(x) dW with
independent Wiener processes, m = E[x] and M = E[x x^T] solve m' = A m + l and
M' = A M + M A^T + l m^T + m l^T + sigma^2 diag(diag(M)). Solved with LSODA (rtol 1e-11) from the initial state of the
article. Writes results_review6_moments.json."""
import json
import numpy as np
from scipy.integrate import solve_ivp
import experiment as X

p = X.PAR
A = np.array([[-(p['f1'] + p['b2']), 0, 0, 0, 0],
              [p['b2'], -(p['f2'] + p['b1'] + p['t1'] + p['m1']), 0, p['p1'], 0],
              [0, p['b1'], -(p['f3'] + p['t2'] + p['m2']), p['p2'], 0],
              [p['f1'], p['f2'], p['f3'], -(p['p1'] + p['p2'] + p['t3']), 0],
              [0, p['t1'], p['t2'], p['t3'], -p['m3']]])
l = np.array([p['L1'], p['L2'], p['L3'], 0, 0])
assert np.allclose(A @ X.Y0 + l, X.drift(X.Y0))
out = {}
for sigma in (0.1, 0.3):
    def f(t, z):
        m, M = z[:5], z[5:].reshape(5, 5)
        dM = A @ M + M @ A.T + np.outer(l, m) + np.outer(m, l) + sigma ** 2 * np.diag(np.diag(M))
        return np.concatenate([A @ m + l, dM.ravel()])
    z0 = np.concatenate([X.Y0, np.outer(X.Y0, X.Y0).ravel()])
    sol = solve_ivp(f, (0, 100), z0, t_eval=[25, 50, 75, 100], method='LSODA', rtol=1e-11, atol=1e-6)
    m, M = sol.y[:5, -1], sol.y[5:, -1].reshape(5, 5)
    var = np.diag(M) - m ** 2
    # growth rate of E[E^2] at late times: d log M_EE / dt
    late = solve_ivp(f, (0, 400), z0, t_eval=[300, 400], method='LSODA', rtol=1e-11, atol=1e-6)
    MEE = late.y[5 + 24]
    out[f'sigma={sigma}'] = dict(mean_E100=float(m[4]), sd_E100=float(np.sqrt(var[4])), cv_E100=float(np.sqrt(var[4]) / m[4]),
                                 cv_all100=(np.sqrt(var) / m).tolist(), rate_EE_late=float(np.log(MEE[1] / MEE[0]) / 100),
                                 sigma2_minus_2mu3=sigma ** 2 - 2 * p['m3'],
                                 eig_second_moment=float(np.max(np.linalg.eigvals(np.kron(A, np.eye(5)) + np.kron(np.eye(5), A)).real)))
json.dump(out, open('results_review6_moments.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
