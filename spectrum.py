"""Exact Fourier degree of every feature of Q and Q0 (inputs pi*s, period 2 in s), random parameters."""
import numpy as np, fastq
N = 64
s = 2 * np.arange(N) / N
res = {}
for ent in (True, False):
    degs = []
    for seed in range(5):
        th = np.random.default_rng(seed).uniform(0, 2 * np.pi, 45)
        f, _ = fastq.feats_grad(s, th, None, ent)
        C = np.fft.rfft(f, axis=0) / N
        deg = [int(np.max(np.where(np.abs(C[:, j]) > 1e-10)[0])) for j in range(15)]
        degs.append(deg)
    degs = np.array(degs)
    res['Q' if ent else 'Q0'] = degs
    print('Q' if ent else 'Q0', 'min', degs.min(), 'max', degs.max(), 'per feature max', degs.max(0))
