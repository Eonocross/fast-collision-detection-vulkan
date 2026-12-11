#!/usr/bin/env python3
"""Fig. kscaling: Top-K list maintenance cost vs K (bench/topk, #107).

Reads the committed timing samples of bench/topk (two passes per GPU) and pools them exactly as
bench/topk/analyze_topk.py does (median ns per candidate over both passes). The crossover K drawn in
each panel is computed with analyze_topk.py's own verdict rule, then checked against the values
printed in Table tab:kscaling (paper/sections/06_evaluation.tex); the script stops if they differ.

  python3 paper/figures/src/plot_kscaling.py            # writes paper/figures/kscaling.pdf
  python3 paper/figures/src/plot_kscaling.py --png out.png
"""

import argparse
import importlib.util
import os
import sys

sys.dont_write_bytecode = True  # keep paper/figures/src free of __pycache__
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)

import figstyle  # noqa: E402

spec = importlib.util.spec_from_file_location("analyze_topk", os.path.join(REPO, "bench", "topk", "analyze_topk.py"))
at = importlib.util.module_from_spec(spec)
spec.loader.exec_module(at)

DEVICES = [("m5", "Apple M5 (Metal)"), ("t4", "Tesla T4 (CUDA)")]
WORKLOADS = [("st-knn VT", "STNC-Hash, VT queries"), ("st-knn EE", "STNC-Hash, EE queries"),
             ("meshlet Top-M", "STNC-Meshlet, per-meshlet Top-M")]
# Crossover K "vs best" as printed in Table tab:kscaling (06_evaluation.tex): M5 and T4 columns.
TABLE_CROSSOVER = {
    ("m5", "st-knn VT"): "64", ("m5", "st-knn EE"): "32", ("m5", "meshlet Top-M"): "4",
    ("t4", "st-knn VT"): "4", ("t4", "st-knn EE"): "32", ("t4", "meshlet Top-M"): "4",
}


def series(d, ks):
    """Pooled medians (ns per candidate) for the plotted lines, plus the crossover K."""
    med = lambda v, k: at.med([r[1] for r in d[(v, k)]])  # noqa: E731
    out = {"scalar": [], "bitonic": [], "a": [], "floor": [], "scalar_names": [], "bitonic_names": []}
    verdicts = {}
    for k in ks:
        sc, bt = at.best(d, k, at.SCALAR), at.best(d, k, at.BITONIC)
        out["scalar"].append(med(sc, k))
        out["bitonic"].append(med(bt, k))
        out["a"].append(med("a", k))
        out["floor"].append(med("null", k))
        out["scalar_names"].append(sc)
        out["bitonic_names"].append(bt)
        verdicts[k] = at.verdict(d[(bt, k)], d[(sc, k)])[0]
    return out, at.crossover(verdicts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "paper", "figures", "kscaling.pdf"))
    ap.add_argument("--png", default=None, help="also write a PNG preview")
    args = ap.parse_args()

    figstyle.apply()
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter, ScalarFormatter

    ks = at.KS
    fig, axes = plt.subplots(len(DEVICES), len(WORKLOADS), figsize=(figstyle.TEXT_IN, 3.05),
                             sharex=True, sharey="row")
    mismatches = []
    for i, (dev, dev_name) in enumerate(DEVICES):
        paths = [os.path.join(REPO, "bench", "topk", "results", dev, f"samples_pass{p}.csv") for p in (1, 2)]
        s, _ = at.load(paths)
        for j, (w, w_name) in enumerate(WORKLOADS):
            ax = axes[i][j]
            sr, cross = series(s[w], ks)
            if cross != TABLE_CROSSOVER[(dev, w)]:
                mismatches.append(f"{dev} {w}: data {cross} vs table {TABLE_CROSSOVER[(dev, w)]}")
            kx = float(cross)
            ax.axvspan(kx / 1.19, 64 * 1.19, color=figstyle.ORANGE, alpha=0.09, lw=0, zorder=0)
            ax.plot(ks, sr["floor"], color=figstyle.GRAY, ls=":", lw=1.0, zorder=2, label="No-list floor (one thread per query)")
            ax.plot(ks, sr["a"], color=figstyle.AQUA, ls="--", marker="s", ms=3, lw=1.0, zorder=3,
                    label="(a) nested-branch StTop4 shape")
            ax.plot(ks, sr["scalar"], color=figstyle.BLUE, marker="o", zorder=4, label="Best scalar: (a), (a2) or (b)")
            ax.plot(ks, sr["bitonic"], color=figstyle.ORANGE, marker="^", ms=4, zorder=5,
                    label="Best bitonic: 32, 16 or min($K$, 32) lanes")
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.xaxis.set_major_locator(FixedLocator(ks))
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xlim(4 / 1.19, 64 * 1.19)
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0,)))
            ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(2, 5)))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.grid(True, which="major", axis="both")
            ax.text(0.035 if kx > 4 else 0.97, 0.95, f"bitonic wins from $K = {cross}$", transform=ax.transAxes,
                    ha="left" if kx > 4 else "right", va="top", fontsize=6.3, color=figstyle.INK,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
            if i == 0:
                ax.set_title(w_name, pad=3)
            if j == 0:
                ax.set_ylabel(f"{dev_name}\nns per candidate")
            if i == len(DEVICES) - 1:
                ax.set_xlabel("$K$ (list length)")
    for ax in axes[0]:
        ax.set_ylim(0.05, 60)
    for ax in axes[1]:
        lo = min(l.get_ydata().min() for l in ax.get_lines())
        hi = max(l.get_ydata().max() for l in ax.get_lines())
        ax.set_ylim(lo / 1.6, hi * 3.0)
    if mismatches:
        sys.exit("crossover differs from Table tab:kscaling:\n  " + "\n  ".join(mismatches))
    handles, labels = axes[0][0].get_legend_handles_labels()
    order = [2, 3, 1, 0]
    fig.legend([handles[o] for o in order], [labels[o] for o in order], loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, 1.045), handlelength=2.6, columnspacing=1.6)
    fig.tight_layout(h_pad=0.6, w_pad=0.8)
    fig.savefig(args.out, metadata={"CreationDate": None})  # reproducible bytes
    if args.png:
        fig.savefig(args.png, dpi=1600 / figstyle.TEXT_IN)
    print(f"wrote {args.out}" + (f" and {args.png}" if args.png else ""))


if __name__ == "__main__":
    main()
