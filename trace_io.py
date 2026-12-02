# csv parser

import numpy as np


def load(path, N=100000, n_samples=200):
    ct = np.empty((N, 16), np.uint8)
    tr = np.empty((N, n_samples), np.float32)
    rows = 0

    with open(path) as f:
        for i, line in enumerate(f):
            if i >= N:
                break
            parts = line.rstrip("\n").split(",")
            h = parts[0]
            ct[i] = [int(h[2 * j : 2 * j + 2], 16) for j in range(16)]
            tr[i] = np.asarray(parts[1 : 1 + n_samples], np.float32)
            rows = i + 1

    return ct[:rows], tr[:rows]


ct, tr = load("Round10_traces.csv")

print("ciphertexts :", ct.shape, ct.dtype)
print("traces      :", tr.shape, tr.dtype)
print("row 0 ct    :", ct[0].tobytes().hex())
print("row 0 samples[:5]:", tr[0, :5])

# output:

# ciphertexts : (100000, 16) uint8
# traces      : (100000, 200) float32
# row 0 ct    : e6567b07c14ffa75e98d96699ee5e5be
# row 0 samples[:5]: [-0.00195312 -0.00683594 -0.00488281 -0.01171875 -0.00195312]
