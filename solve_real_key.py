import sys
import numpy as np
from aes import HW, SBOX, RCON
from trace_io import load
from solve_aes_fakekey import recover_fake_key

POI = (48, 49, 50)  # leak samples carrying HW(V_fake)


def recover_real_key(ct, tr, fake, poi=POI):
    C = ct.astype(np.int64)
    fk = np.frombuffer(fake, np.uint8).astype(np.int64)
    cols = list(poi)
    tcp = tr[:, cols] - tr[:, cols].mean(0)
    tnp = np.sqrt((tcp**2).sum(0)) + 1e-12

    hwc = HW[C].sum(1)
    hwc = hwc - hwc.mean()
    pc = hwc @ tcp
    polarity = float(np.sign(pc[np.abs(pc).argmax()]))  # +1 if power rises with HW

    # greedy maximisation of signed corr(HW(V_fake))
    def obj(K):
        h = HW[C ^ fk ^ K].sum(1)
        h = h - h.mean()
        hn = np.sqrt((h**2).sum()) + 1e-12
        return polarity * float(((h @ tcp) / (hn * tnp)).sum())

    K = np.zeros(16, np.int64)
    cur = obj(K)
    improved = True
    while improved:
        improved = False
        for i in range(16):
            for b in range(8):
                K[i] ^= 1 << b
                v = obj(K)
                if v > cur + 1e-9:
                    cur = v
                    improved = True
                else:
                    K[i] ^= 1 << b
    return bytes(int(x) for x in K)


def byte_confidence(ct, tr, fake, real, sample=49):
    C = ct.astype(np.int64)
    fk = np.frombuffer(fake, np.uint8)
    rk = np.frombuffer(real, np.uint8)
    t = tr[:, sample] - tr[:, sample].mean()
    tn = np.sqrt((t**2).sum()) + 1e-12
    conf = np.empty(16)
    print("byte  RK  |corr|")
    for i in range(16):
        h = HW[C[:, i] ^ int(fk[i] ^ rk[i])]
        h = h - h.mean()
        conf[i] = abs(float((h @ t) / ((np.sqrt((h**2).sum()) + 1e-12) * tn)))
        print("%2d   %02x  %.4f" % (i, rk[i], conf[i]))
    return conf


def inverse_key_schedule(rk10):
    sub = lambda w: [int(SBOX[x]) for x in w]
    rot = lambda w: w[1:] + w[:1]
    W = {40 + j: list(rk10[4 * j : 4 * j + 4]) for j in range(4)}
    for i in range(43, 3, -1):
        if i % 4 == 0:
            t = sub(rot(W[i - 1]))
            t[0] ^= RCON[i // 4 - 1]
        else:
            t = W[i - 1]
        W[i - 4] = [W[i][j] ^ t[j] for j in range(4)]
    return bytes(W[0] + W[1] + W[2] + W[3])


def _expand_check(master):
    sub = lambda w: [int(SBOX[x]) for x in w]
    rot = lambda w: w[1:] + w[:1]
    W = [list(master[4 * j : 4 * j + 4]) for j in range(4)]
    for i in range(4, 44):
        t = W[i - 1][:]
        if i % 4 == 0:
            t = sub(rot(t))
            t[0] ^= RCON[i // 4 - 1]
        W.append([W[i - 4][j] ^ t[j] for j in range(4)])
    return bytes(sum(W[40:44], []))


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "Round10_traces.csv"
    ct, tr = load(path)
    fake = recover_fake_key(ct, tr)
    real = recover_real_key(ct, tr, fake)
    master = inverse_key_schedule(real)
    byte_confidence(ct, tr, fake, real)
    print("Fake   RK10:", fake.hex())
    print("Actual RK10:", real.hex())
    print("Master key :", master.hex())
    assert _expand_check(master) == real, "key-schedule inversion failed"
    print("schedule check: master -> RK10 OK")
