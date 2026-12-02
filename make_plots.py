import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from aes import INV_SBOX, HW, HD, SR
from trace_io import load
from solve_aes_fakekey import recover_fake_key, guessing_entropy, find_ntge
from solve_real_key import recover_real_key

W = 66


def corr_block(models, tc, tn):
    Hc = models - models.mean(0)
    Hn = np.sqrt((Hc**2).sum(0)) + 1e-12
    return (Hc.T @ tc) / np.outer(Hn, tn)


ct, tr = load("Round10_traces.csv")
FAKE = recover_fake_key(ct, tr)
REAL = recover_real_key(ct, tr, FAKE)

print("Fake RK10:", FAKE.hex())
print("Real RK10:", REAL.hex())

n = min(40000, len(ct))
C = ct[:n].astype(np.uint16)
kr = np.arange(256, dtype=np.uint16)
tc = tr[:n, :W] - tr[:n, :W].mean(0)
tn = np.sqrt((tc**2).sum(0)) + 1e-12

# Fig 1: fake-key CPA (HD model)
fig, ax = plt.subplots(4, 4, figsize=(15, 10))
fig.suptitle("Fake round-10 key - CPA HW(InvSBox[C_i XOR k] XOR C[SR_i])", fontsize=13)

for i in range(16):
    H = HD(INV_SBOX[C[:, i : i + 1] ^ kr], ct[:n, SR[i]][:, None])
    M = np.abs(corr_block(H, tc, tn))
    w = FAKE[i]
    a = ax[i // 4, i % 4]

    a.plot(M.T, color="0.8", lw=0.25)
    a.plot(M[w], color="crimson", lw=1.4)

    s = M[w].argmax()
    a.set_title("b%d k=%02x |r|=%.3f@%d" % (i, w, M[w, s], s), fontsize=8)
    a.tick_params(labelsize=6)

fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig("./assets/fake_key_cpa.png", dpi=300)

# Fig 2: real-key linear leak (signed correlation)
Delta = [FAKE[i] ^ REAL[i] for i in range(16)]
fig, ax = plt.subplots(4, 4, figsize=(15, 10))
fig.suptitle(
    "Real round-10 key - signed corr HW(C_i XOR delta)=HW(V_fake); "
    "RK10=FakeKey XOR delta",
    fontsize=12,
)

for i in range(16):
    H = HW[C[:, i : i + 1] ^ kr]
    M = corr_block(H, tc, tn)
    w = Delta[i]
    a = ax[i // 4, i % 4]

    a.plot(M.T, color="0.82", lw=0.25)
    a.plot(M[w], color="navy", lw=1.5)

    s = np.abs(M[w]).argmax()
    a.set_title("b%d RK=%02x r=%+.3f@%d" % (i, REAL[i], M[w, s], s), fontsize=8)
    a.tick_params(labelsize=6)

fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig("./assets/real_key_cpa.png", dpi=300)

# Fig 3: guessing entropy vs number of traces
pts = [100, 200, 500, 1000, 1500, 2000, 2500, 3000, 4000, 5000]
ge = guessing_entropy(ct, tr, FAKE, pts)
N = find_ntge(ct, tr, FAKE)

plt.figure(figsize=(7, 4.3))
plt.plot(pts, ge, "o-", color="crimson")
plt.axhline(0, color="0.6", lw=0.8)

if N is not None:
    plt.axvline(N, ls="--", color="navy", lw=1, label="NTGE = %d traces" % N)
    plt.legend()

plt.xscale("log")
plt.xlabel("# traces")
plt.ylabel("guessing entropy (mean rank)")
plt.grid(alpha=0.3)
plt.title("Fake-key guessing entropy collapsing to 0")
plt.tight_layout()
plt.savefig("./assets/ge_vs_traces.png", dpi=300)

# Fig 4: real-key aggregate leak vs number of traces
Cf = ct.astype(np.int64)
K = np.frombuffer(REAL, np.uint8).astype(np.int64)
fk = np.frombuffer(FAKE, np.uint8).astype(np.int64)

pts = [2000, 5000, 10000, 20000, 40000, 70000, min(100000, len(ct))]
cr = []

for m in pts:
    t = tr[:m, 49] - tr[:m, 49].mean()
    h = HW[Cf[:m] ^ fk ^ K].sum(1)
    h = h - h.mean()

    cr.append(abs(float((h @ t) / (np.sqrt((h**2).sum()) * np.sqrt((t**2).sum())))))

plt.figure(figsize=(7, 4.3))
plt.plot(pts, cr, "s-", color="navy")
plt.xscale("log")
plt.xlabel("# traces")
plt.ylabel("|corr(HW(V_fake))| @ sample 49")
plt.grid(alpha=0.3)
plt.title("Real key: linear leak vs #traces")
plt.tight_layout()
plt.savefig("./assets/real_convergence.png", dpi=300)

print("figures written")
