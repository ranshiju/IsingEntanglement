"""Audit the mixed-state sweep, classify matched interfaces and render Fig. 4."""

from itertools import combinations, product
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "data"
M = ROOT / "out"
INPUT = O / "noise"
TOL = 1.0e-10


def orbits(masks):
    """Preserve the two crossing edges as a set, and the cut up to exchange."""
    edges = list(combinations(range(4), 2)) + list(combinations(range(4, 8), 2))
    maps = []
    for bits in product((0, 1), repeat=4):
        p = list(range(8))
        for bit, swaps in zip(
            bits,
            [[(0, 1)], [(6, 7)], [(2, 3), (4, 5)], [(0, 7), (1, 6), (2, 5), (3, 4)]],
        ):
            if bit:
                for a, b in swaps:
                    p[a], p[b] = p[b], p[a]
        assert {tuple(sorted((p[a], p[b]))) for a, b in [(2, 5), (3, 4)]} == {
            (2, 5),
            (3, 4),
        }
        maps.append([edges.index(tuple(sorted((p[i], p[j])))) for i, j in edges])
    assert len(set(map(tuple, maps))) == 16
    canon = {
        m: min(sum(1 << table[j] for j in range(12) if (1 << j) & m) for table in maps)
        for m in masks
    }
    reps = pd.read_csv(O / "controls" / "stage2c_full_scored.csv")
    rep = {canon[m]: tag for m, tag in zip(reps["mask"], reps.label)}
    result = pd.DataFrame({"mask": list(canon), "canonical": list(canon.values())})
    result["VEEF_sample"] = result.canonical.map(rep)
    assert len(rep) == 21 and result.canonical.nunique() == 27
    result.to_csv(M / "paired_orbits.csv", index=False)
    return result


def audit(d):
    graphs = pd.read_csv(O / "trees/tree_tree_topology.csv")
    assert len(d) == 256 * 202 and not d.duplicated(["mask", "axis", "m", "x"]).any()
    assert set(d["mask"]) == set(graphs.internal_mask)
    assert (d.k == d["mask"].map(graphs.set_index("internal_mask").E2_bin_max)).all()
    d = d.merge(orbits(d["mask"].unique()), on="mask", validate="many_to_one")
    by_orbit = d.groupby(["axis", "m", "x", "canonical"]).best
    assert (by_orbit.max() - by_orbit.min()).max() < TOL
    assert (d.best + TOL >= d.interface_only).all()
    v = pd.read_csv(INPUT / "validation.csv")
    mat = pd.read_csv(INPUT / "matched.csv")
    assert len(v) == 216 and v.error.max() < 1.0e-11
    assert len(mat) == 2048 and (mat.direct - mat.best).abs().max() < 1.0e-11
    checks = mat[mat.test != "prep"].merge(
        d, on=["mask", "m", "x"], suffixes=("_verify", "")
    )
    assert len(checks) == 1280 and (checks.direct - checks.best).abs().max() < TOL
    mat.groupby(["test", "m", "x", "first", "k"]).best.agg(["min", "max"]).to_csv(
        M / "matched_summary.csv"
    )
    rows = []
    for axis in ("m", "x"):
        for val, g in d[d.axis == axis].groupby(axis):
            assert len(g) == 256
            first = g["first"].iloc[0]
            assert ((g["first"] - first).abs() < TOL).all()
            b = g.groupby("k").best.agg(["min", "max"])
            top = g[g.best >= g.best.max() - TOL]
            r = {
                "axis": axis,
                "parameter": val,
                "first": first,
                "winners": "|".join(map(str, sorted(top.k.unique()))),
                "best_masks": "|".join(map(str, top["mask"])),
                "improved": (g.best > first + TOL).sum(),
                "interior_help": (g.best > g.interface_only + TOL).sum(),
                "min_gap": min(b.loc[i + 1, "min"] - b.loc[i, "max"] for i in (2, 3)),
            }
            for k in (2, 3, 4):
                for key in ("min", "max"):
                    r[f"{key}{k}"] = b.loc[k, key]
            rows.append(r)
    summary = pd.DataFrame(rows)
    summary.to_csv(M / "summary.csv", index=False)
    return summary


def render(summary):
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "axes.linewidth": 0.7,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
        }
    )
    colors = {2: "#A33D19", 3: "#147966", 4: "#3749A0"}
    styles = {2: "-", 3: (0, (5, 1.5)), 4: (0, (2, 1))}
    fig, ax = plt.subplots(
        2, 2, figsize=(7.05, 4.65), gridspec_kw={"height_ratios": [1.2, 1]}
    )
    fig.subplots_adjust(
        left=0.103, right=0.976, top=0.830, bottom=0.104, wspace=0.26, hspace=0.36
    )
    for col, axis in enumerate(("m", "x")):
        s = summary[summary.axis == axis]
        t = s.parameter.to_numpy()
        a, b = ax[:, col]
        for k in (2, 3, 4):
            hi = s[f"max{k}"].to_numpy()
            lo = s[f"min{k}"].to_numpy()
            a.fill_between(t, lo, hi, alpha=0.17, fc=colors[k], lw=0)
            a.plot(t, hi, lw=1.4, ls=styles[k], color=colors[k])
            b.plot(t, hi - s.max4, lw=1.5, ls=styles[k], color=colors[k])
        a.plot(t, s["first"], color="#313336", ls=(0, (6, 2, 1, 2)), lw=1.15)
        a.set(xlim=(0, 1), ylim=(-0.08, 4.16), yticks=range(5))
        a.set_title(
            ["(a)  Initial mixing", "(b)  Local dephasing"][col],
            loc="left",
            fontsize=9.2,
            pad=5,
        )
        b.set_title(
            [
                "(c)  Class maxima at low polarization",
                "(d)  Class maxima under dephasing",
            ][col],
            loc="left",
            fontsize=8.7,
            pad=5,
        )
        b.set_xlim(*[(0.15, 0.40), (0.40, 0.65)][col])
        b.set_ylim(*[(-0.085, 0.07), (-0.095, 0.05)][col])
        b.xaxis.set_major_locator(MultipleLocator(0.05))
        b.yaxis.set_major_locator(MultipleLocator(0.04))
        for p in (a, b):
            p.set_axisbelow(True)
            p.spines[["top", "right"]].set_visible(False)
            p.grid(axis="y", lw=0.5, color="#D9DEE5")
            p.tick_params(length=3, pad=3)
        b.set_xlabel(
            [
                r"Initial polarization $\eta$  ($\gamma=0$)",
                r"Dephasing $\gamma t_0$  ($\eta=1$)",
            ][col]
        )
    ax[0, 0].set_ylabel(r"Logarithmic negativity")
    ax[1, 0].set_ylabel(r"$M_k-M_4$")
    handles = [
        Line2D([], [], ls=styles[k], lw=1.6, color=colors[k], label=rf"$k={k}$")
        for k in (2, 3, 4)
    ]
    handles.append(
        Line2D(
            [], [], color="#313336", ls=(0, (6, 2, 1, 2)), lw=1.15, label="One layer"
        )
    )
    fig.legend(
        handles=handles,
        ncol=4,
        loc="upper center",
        frameon=False,
        bbox_to_anchor=(0.53, 1.002),
    )
    fig.savefig(M / "fig4.pdf", metadata={"CreationDate": None})
    fig.savefig(M / "fig4.png", dpi=142)
    plt.close(fig)


if __name__ == "__main__":
    M.mkdir(exist_ok=True)
    render(audit(pd.read_csv(INPUT / "mixed.csv")))
