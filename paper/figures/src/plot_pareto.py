#!/usr/bin/env python3
"""Fig. pareto: Suite v3 speed vs. recall frontier on Apple M5 and Tesla T4.

The numbers are parsed from Table tab:pareto in paper/sections/06_evaluation.tex, so the figure always
shows exactly what the table prints: Sum GPU ms over the 13 scenes (M5 and T4 columns) against
Avg EE Top-4 recall. Where the table gives one range for both GPUs (e.g. 97.5--97.6), the marker sits
at the middle of the range and a vertical tick spans it.

  python3 paper/figures/src/plot_pareto.py              # writes paper/figures/pareto_frontier.pdf
  python3 paper/figures/src/plot_pareto.py --png out.png
"""

import argparse
import os
import re
import sys

sys.dont_write_bytecode = True  # keep paper/figures/src free of __pycache__
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)

import figstyle  # noqa: E402

TEX = os.path.join(REPO, "paper", "sections", "06_evaluation.tex")
METHODS = {  # code name in the table -> (legend name, colour, marker)
    "bvh8": ("BVH8 baseline (bvh8)", figstyle.BLUE, "s"),
    "st-knn": ("STNC-Hash (st-knn)", figstyle.ORANGE, "o"),
    "meshlet-knn": ("STNC-Meshlet (meshlet-knn)", figstyle.AQUA, "^"),
}


def parse_table(path):
    """Rows of tab:pareto: method, config, M5 ms, T4 ms, EE Top-4 (lo, hi)."""
    tex = open(path).read()
    start = tex.index(r"\label{tab:pareto}")
    body = tex[start:tex.index(r"\bottomrule", start)]
    rows = []
    for line in body.splitlines():
        cells = [c.strip() for c in line.rstrip().rstrip("\\").split("&")]
        if len(cells) != 8 or "Tier" not in cells[1] or r"\code{" not in cells[0]:
            continue  # header and rule lines
        method = re.search(r"\\code\{([^}]*)\}", cells[0]).group(1)
        config = re.search(r"\\code\{([^}]*)\}", cells[2]).group(1)
        m5 = float(re.search(r"[\d.]+", cells[3]).group(0))
        t4 = float(re.search(r"[\d.]+", cells[4]).group(0))
        ee = cells[7].split("/")[1]
        vals = [float(v) for v in re.findall(r"\d+\.\d+", ee)]
        rows.append({"method": method, "config": config, "m5": m5, "t4": t4, "ee": (min(vals), max(vals))})
    if len(rows) != 6:
        sys.exit(f"expected 6 rows in tab:pareto, parsed {len(rows)}")
    return rows


def front(points):
    """Pareto front for (lower ms, higher recall): points sorted by ms, kept if recall beats all faster ones."""
    out, best = [], -1.0
    for x, y in sorted(points):
        if y > best:
            out.append((x, y))
            best = y
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "paper", "figures", "pareto_frontier.pdf"))
    ap.add_argument("--png", default=None, help="also write a PNG preview")
    args = ap.parse_args()

    figstyle.apply()
    import matplotlib.pyplot as plt

    rows = parse_table(TEX)
    devices = [("m5", "Apple M5 (Metal)"), ("t4", "Tesla T4 (CUDA)")]
    fig, axes = plt.subplots(2, 1, figsize=(figstyle.COLUMN_IN, 3.55), sharex=True, sharey=True)
    # Label placement (dx, dy in points, ha) per config: up-left of each point, where the post-step front never runs.
    place = {
        "exact, s=1": (-5, -1, "right"), "amort, s=2": (0, -8.5, "center"), "hash s=2": (-5, 2, "right"),
        "fast, s=6": (-5, 3, "right"), "s=6, high": (-5, 2, "right"), "s=6": (-5, 3, "right"),
    }
    place_t4 = {"fast, s=6": (5, -5, "left")}
    for ax, (dev, dev_name) in zip(axes, devices):
        pts = [(r[dev], sum(r["ee"]) / 2) for r in rows]
        fr = front(pts)
        fx = [fr[0][0]] + [p[0] for p in fr]
        fy = [97.0] + [p[1] for p in fr]
        ax.step(fx + [6.3], fy + [fy[-1]], where="post", color=figstyle.GRAY, lw=0.8, ls="-", zorder=1)
        for r in rows:
            name, col, mk = METHODS[r["method"]]
            y = sum(r["ee"]) / 2
            on = (r[dev], y) in fr
            if r["ee"][1] > r["ee"][0]:
                ax.vlines(r[dev], r["ee"][0], r["ee"][1], color=col, lw=1.0, zorder=3)
            ax.plot(r[dev], y, marker=mk, ms=5, ls="none", zorder=4, mec=col, mew=1.0,
                    mfc=col if on else "white", label=name)
            dx, dy, ha = (place_t4 if dev == "t4" else {}).get(r["config"], place[r["config"]])
            ax.annotate(r["config"], (r[dev], y), xytext=(dx, dy), textcoords="offset points", ha=ha,
                        va="center", fontsize=6.3, color=figstyle.INK)
        ax.text(0.98, 0.06, dev_name, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5,
                color=figstyle.INK)
        ax.set_ylabel("Avg EE Top-4 recall (%)")
        ax.set_ylim(97.2, 100.3)
        ax.set_xlim(2.6, 6.1)
        ax.set_yticks([97.5, 98.0, 98.5, 99.0, 99.5, 100.0])
    axes[-1].set_xlabel("Sum GPU ms per step, 13 Suite v3 scenes")
    handles, labels = axes[0].get_legend_handles_labels()
    seen, h2, l2 = set(), [], []
    for h, l in zip(handles, labels):
        if l not in seen:
            seen.add(l)
            h2.append(h)
            l2.append(l)
    from matplotlib.lines import Line2D
    h2.append(Line2D([], [], color=figstyle.GRAY, lw=0.8))
    l2.append("Pareto front (filled: on the front)")
    fig.legend(h2, l2, loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.075), handlelength=1.8,
               columnspacing=1.0, handletextpad=0.5)
    fig.tight_layout(h_pad=0.5)
    fig.savefig(args.out, metadata={"CreationDate": None})  # reproducible bytes
    if args.png:
        fig.savefig(args.png, dpi=1600 / figstyle.COLUMN_IN)
    for dev, _ in devices:
        fr = front([(r[dev], sum(r["ee"]) / 2) for r in rows])
        names = [f"{r['method']} {r['config']}" for p in fr for r in rows if (r[dev], sum(r["ee"]) / 2) == p]
        print(f"{dev} front: " + " -> ".join(names))
    print(f"wrote {args.out}" + (f" and {args.png}" if args.png else ""))


if __name__ == "__main__":
    main()
