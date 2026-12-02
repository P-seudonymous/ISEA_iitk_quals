import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from trace_io import load

ZOOM = 200  # given sample points per trace
OVERLAY = 30  # number of raw traces to overlay


def main(path="Round10_traces.csv"):
    ct, tr = load(path)
    S = tr.shape[1]
    mean = tr.mean(0)
    var = tr.var(0)

    top = np.argsort(var)[::-1][:12]
    active = np.where(var > 0.20 * var.max())[0]
    print("traces:", tr.shape)
    print("top-variance samples:", sorted(int(s) for s in top))
    print(
        "active window (var > 20%% of max): samples %d..%d"
        % (active.min(), active.max())
    )
    print("dominant leakage sample:", int(var.argmax()))

    fig, ax = plt.subplots(2, 3, figsize=(15, 7))
    ax[0, 0].plot(mean, color="navy")
    ax[0, 0].set_title("Mean trace")
    ax[0, 1].plot(var, color="crimson")
    ax[0, 1].set_title("Variance trace")
    ax[0, 2].plot(tr[0], color="0.3", lw=0.6)
    ax[0, 2].set_title("Single raw trace (full)")
    ax[1, 0].plot(tr[0, :ZOOM], color="0.3", lw=0.9)
    ax[1, 0].set_title("Single raw trace (first %d samples)" % ZOOM)
    ax[1, 1].plot(tr[:OVERLAY].T, lw=0.4, alpha=0.6)
    ax[1, 1].set_title("%d raw traces overlaid" % OVERLAY)
    ax[1, 2].plot(var[:ZOOM], color="crimson")
    ax[1, 2].set_title("Variance (first %d samples)" % ZOOM)
    for a in ax.flat:
        if a.has_data():
            a.set_xlabel("sample")
            a.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig("./assets/trace_analysis.png", dpi=300)
    print("wrote trace_analysis.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "Round10_traces.csv")
