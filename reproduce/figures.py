"""Render the four scientific figures and export the five tables from archived data."""

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import noisy_figure
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Arc
from tables import ROOT, tables

from ising_entanglement import from_mask

OUT = ROOT / "out"
TEAL = "#087967"
NAVY = "#263b5d"
ORANGE = "#b64b22"
GRAY = "#a7b4c5"


def save(fig, i):
    fig.savefig(
        OUT / f"fig{i}.pdf", bbox_inches="tight", metadata={"CreationDate": None}
    )
    fig.savefig(OUT / f"fig{i}.png", bbox_inches="tight", dpi=150)
    plt.close(fig)


def matching():
    """Fig. 1. Actually permute the Majorana endpoints on the eight-site chain."""
    pairs = [(i, i + 1) for i in range(0, 16, 2)]
    fig, ax = plt.subplots(figsize=(7.1, 4.2))
    ax.axvspan(-0.6, 7.5, color="#f1f6fa")
    ax.axvline(7.5, color=ORANGE, ls="--", lw=1)
    for i in range(8):
        ax.text(2 * i + 0.5, 0.95, f"Site {i + 1}", ha="center", fontsize=9)
    records = []
    for r in range(5):
        y = -1.45 * r
        if r:
            perm = list(range(16))
            if r > 1:
                for j in range(r - 1, 8 - r + 1):
                    perm[2 * j], perm[2 * j + 1] = perm[2 * j + 1], perm[2 * j]

            def drift(v):
                return v if v in (0, 15) else v + (1 if v % 2 else -1)

            pairs = [tuple(sorted((drift(perm[a]), drift(perm[b])))) for a, b in pairs]
        crossed = 0
        for a, b in pairs:
            across = a < 8 <= b
            crossed += across
            records.append((r, a, b, across))
            ax.add_patch(
                Arc(
                    ((a + b) / 2, y),
                    b - a,
                    0.38 + 0.125 * (b - a),
                    theta1=0,
                    theta2=180,
                    color=ORANGE if across else NAVY,
                    lw=1.6,
                )
            )
        assert crossed == 2 * r
        ax.scatter(range(16), [y] * 16, c=NAVY, s=13, zorder=3)
        ax.text(-1, y, f"{r} layers" if r != 1 else "1 layer", ha="right", va="center")
        ax.text(16, y, f"{r} ebit" + ("s" if r != 1 else ""), color=TEAL, va="center")
    ax.set(xlim=(-3.8, 18.3), ylim=(-6.4, 1.45))
    ax.axis("off")
    ax.legend(
        handles=[
            Line2D([], [], color=c, label=l)
            for c, l in [(NAVY, "Local pair"), (ORANGE, "Pair crossing the cut")]
        ],
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.02),
        frameon=False,
    )
    pd.DataFrame(
        records, columns=["layer", "majorana_0", "majorana_1", "crosses"]
    ).to_csv(OUT / "fig1_matching.csv", index=False)
    save(fig, 1)


def trees():
    d = pd.read_csv(ROOT / "data/trees/tree_schedules.csv")
    d["a"] = d["mask"] % 64
    d["b"] = d["mask"] // 64
    mat = (
        d.pivot(index="a", columns="b", values="depth_for_4")
        .sort_index()
        .sort_index(axis=1)
    )
    assert mat.shape == (16, 16) and (mat == 2).to_numpy().sum() == 64
    mat.to_csv(OUT / "fig2_depth.csv")
    fig = plt.figure(figsize=(8.1, 4.8), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1.5, 1))
    ax = fig.add_subplot(grid[:, 0])
    ax.imshow(mat, cmap=ListedColormap([TEAL, "#e0e6ef"]), vmin=2, vmax=3)
    ax.set_xticks(range(16), mat.columns, fontsize=8)
    ax.set_yticks(range(16), mat.index, fontsize=8)
    ax.set(xlabel="Tree mask on B", ylabel="Tree mask on A")
    ax.set_title("Minimum depth for four ebits", loc="left")
    for i, j in np.ndindex(16, 16):
        val = mat.iloc[i, j]
        ax.text(
            j,
            i,
            str(val),
            ha="center",
            va="center",
            color="white" if val == 2 else NAVY,
            fontsize=7,
        )
    for i, mask in enumerate((845, 2665)):
        g = from_mask(mask)
        ax = fig.add_subplot(grid[i, 1])
        # Two examples with the same physical interface. Keep all edges visible.
        pos = {3: (-1, 0.65), 4: (-1, -0.65), 6: (1, 0.65), 5: (1, -0.65)}
        if mask == 845:
            pos.update(
                {1: (-2.6, -0.65), 2: (-2.6, 0.65), 7: (2.6, 0.65), 8: (2.6, -0.65)}
            )
        else:
            pos.update(
                {1: (-3.8, 0.65), 2: (-2.4, 0.65), 7: (2.4, 0.65), 8: (3.8, 0.65)}
            )
        ax.axvline(0, color=GRAY, lw=1, ls="--")
        for u, v in g.edges:
            ax.plot(*zip(pos[u], pos[v]), color=ORANGE if u <= 4 < v else NAVY, lw=2)
        for j, (x, y) in pos.items():
            ax.scatter(x, y, s=310, color=TEAL if j in (3, 4, 5, 6) else NAVY, zorder=3)
            ax.text(x, y, str(j), ha="center", va="center", color="white", zorder=4)
        depth = int(d.loc[d["mask"] == mask, "depth_for_4"].item())
        ax.set_title(f"Mask {mask}   ·   {depth} layers", fontsize=11)
        ax.set(xlim=(-4.5, 4.5), ylim=(-1.6, 1.6))
        ax.set_aspect("equal")
        ax.axis("off")
    save(fig, 2)


def growth(d):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.25), layout="constrained")
    for ax, key, y, title in zip(
        axes,
        ["E20", "g"],
        [3.7, 0.05],
        [r"Entropy at $2t_0$ (ebits)", r"Growth (ebits / $t_0$)"],
    ):
        for depth, color, marker in [(2, TEAL, "o"), (3, NAVY, "^")]:
            a = d[d.depth == depth]
            ax.scatter(
                [int(label[1:]) for label in a.index],
                a[key],
                c=color,
                marker=marker,
                label=f"{depth} layers",
                s=28,
            )
        ax.axhline(y, color=ORANGE, ls="--", lw=1, label=f"Threshold {y}")
        ax.set(xlim=(0, 22), xticks=[1, 5, 10, 15, 21], xlabel="Representative index")
        ax.set_title(title, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
    for label, dx, dy in [("O08", 0, 7), ("O16", -9, 7), ("O17", 10, 16)]:
        axes[0].annotate(
            label,
            (int(label[1:]), d.loc[label, "E20"]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    axes[1].set_yscale("log")
    axes[1].legend(frameon=False, fontsize=8, loc="center right")
    save(fig, 3)


if __name__ == "__main__":
    t4 = tables(OUT)
    matching()
    trees()
    growth(t4)
    noisy_figure.render(
        noisy_figure.audit(pd.read_csv(noisy_figure.INPUT / "mixed.csv"))
    )
    print("Figures 1–4 and Tables I–V written to", OUT)
