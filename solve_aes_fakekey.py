import sys
import numpy as np
from aes import INV_SBOX, HW, HD, SR
from trace_io import load

WINDOW = 66  # random number, since peak falls off after 50-55 sample point.


def _byte_peaks(ct, tr, window=WINDOW):
    tc = tr[:, :window] - tr[:, :window].mean(0)
    tn = np.sqrt((tc**2).sum(0)) + 1e-12
    kr = np.arange(256, dtype=np.uint16)
    out = np.empty((16, 256))
    for i in range(16):
        ci = ct[:, i].astype(np.uint16)[:, None]
        part = ct[:, SR[i]][:, None]
        H = HD(INV_SBOX[ci ^ kr], part)
        Hc = H - H.mean(0)
        Hn = np.sqrt((Hc**2).sum(0)) + 1e-12
        out[i] = np.abs((Hc.T @ tc) / np.outer(Hn, tn)).max(1)
    return out


def recover_fake_key(ct, tr, window=WINDOW):
    peaks = _byte_peaks(ct, tr, window)
    return bytes(int(peaks[i].argmax()) for i in range(16))


def guessing_entropy(ct, tr, key, pts, window=WINDOW):
    ge = np.empty(len(pts))
    for j, n in enumerate(pts):
        peaks = _byte_peaks(ct[:n], tr[:n], window)
        ge[j] = np.mean([(peaks[i] > peaks[i, key[i]]).sum() for i in range(16)])
    return ge


def _ge_at(ct, tr, key, n, window=WINDOW):
    peaks = _byte_peaks(ct[:n], tr[:n], window)
    return float(np.mean([(peaks[i] > peaks[i, key[i]]).sum() for i in range(16)]))


def find_ntge(ct, tr, key, lo=100, hi=5000, coarse=100, window=WINDOW):
    last_nz = lo
    for n in range(lo, hi + 1, coarse):
        if _ge_at(ct, tr, key, n, window) > 0:
            last_nz = n
    max_nz = last_nz
    for n in range(last_nz, min(last_nz + coarse, hi) + 1):
        if _ge_at(ct, tr, key, n, window) > 0:
            max_nz = n
    return max_nz + 1


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "Round10_traces.csv"
    ct, tr = load(path)
    key = recover_fake_key(ct, tr)
    print("Fake RK10:", key.hex())

    pts = [100, 200, 500, 1000, 1500, 2000, 2500, 3000, 4000, 5000]
    ge = guessing_entropy(ct, tr, key, pts)
    print("GE(N):", {n: round(float(g), 3) for n, g in zip(pts, ge)})
    print("NTGE (GE -> 0):", find_ntge(ct, tr, key), "traces")
