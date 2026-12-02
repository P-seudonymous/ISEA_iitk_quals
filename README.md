# AES-128 Key Recovery

My round 1 submission for IIT Kanpur's Innovation Challenge 2026.
Recovery of the fake round-10 key, the actual round-10 key, and the AES-128 master key from power traces of an AES-128 FPGA protected by a fake-key countermeasure on its final round.

## Files

| File | Purpose |
|------|---------|
| `pseudonymous_round1_report.pdf` | Submission report (IEEE format): methodology, figures, results, limitations, mitigations |
| `Round10_traces.csv` | Provided dataset: 100,000 rows, column 0 = 16-byte ciphertext (hex), columns 1–200 = power samples |
| `aes.py` | AES tables (S-box/InvS-box, ShiftRows maps, Rcon) + Hamming-weight / Hamming-distance helpers |
| `trace_io.py` | Parse the CSV into ciphertexts + power traces |
| `analyze_traces.py` | Trace exploration (mean, variance, raw, overlay); locates the leakage window → `trace_analysis.png` |
| `solve_aes_fakekey.py` | Fake round-10 key via last-round HD CPA; guessing entropy / NTGE |
| `solve_real_key.py` | Actual round-10 key via the `HW(V_fake)` linear leak; master key via inverse key schedule |
| `make_plots.py` | Result figures: fake-key CPA, real-key CPA, GE/NTGE, real-key convergence |
| `assets/` | Generated figures (created on first run) |

`aes.py` and `trace_io.py` are shared helpers imported by the rest. Solvers only
compute and print; plotting lives in `analyze_traces.py` and `make_plots.py`.

## Requirements

Python 3, NumPy, Matplotlib. Place `Round10_traces.csv` (100,000 rows; column 0 =
16-byte ciphertext hex, columns 1–200 = 200 power samples) in this directory.

```
pip install numpy matplotlib
```

## Run

```
python3 analyze_traces.py    Round10_traces.csv   # leakage window + trace_analysis.png
python3 solve_aes_fakekey.py Round10_traces.csv   # fake key + GE table + NTGE
python3 solve_real_key.py    Round10_traces.csv   # actual key + master key (schedule-checked)
python3 make_plots.py        Round10_traces.csv   # result figures
```

## Results

| Quantity | Value |
|----------|-------|
| Fake round-10 key   | `91dec068e3face4599ce38f420863a30` |
| Actual round-10 key | `d404008021200a000000d8307040a0b0` |
| Master key          | `6c085e099494582d4d63370cf05e96ba` |

- Fake key: guessing entropy collapses to 0 at **NTGE = 2000** traces.
- Actual key: validated by `corr(HW(V_fake)) = 0.158` (vs 0.014 random); the
  master key is verified by re-expanding it to the recovered round-10 key.

## Method (summary)

The final round adds a **fake key** in place of RK10, then a LUT restores the
correct ciphertext. Both the latched value `V_fake = SR(Sbox(S9)) ⊕ FakeKey` and
the ciphertext `C = SR(Sbox(S9)) ⊕ RK10` share the same data term, so the LUT is
forced to be a constant per-byte XOR:

```
C = V_fake ⊕ Δ,   Δ = FakeKey ⊕ RK10_real   ⇒   RK10_real = FakeKey ⊕ Δ
```

1. **Fake key** — last-round CPA, HD model `HW(InvSbox[C_i⊕k] ⊕ C[SR_i])`
   (forward-ShiftRows partner recovers all 16 bytes).
2. **Actual key** — RK10 never passes an S-box in the final stage, so it leaks
   only linearly through `HW(V_fake) = HW(C⊕Δ)`. Fix the Hamming-weight polarity
   from the ciphertext bus, then recover Δ by maximising
   `corr(HW(C⊕Δ), trace)`.
3. **Master key** — invert the AES-128 key schedule from RK10.

See the report for full methodology, figures, limitations, and mitigations.

## Note

The real-key linear leak is weak and bit-non-uniform; at 100k traces most bytes
are high-confidence but a few bits sit near the noise floor, so the master key is
exact only if those best-estimate bits are correct.
