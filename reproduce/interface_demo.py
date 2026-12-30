"""Render the two-layer comparison from the checked network masks."""

from collections import Counter
from csv import DictReader
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

from ising_entanglement import entropy, from_mask, interface, optimal_two_layer

here = Path(__file__).resolve().parent
data = here.parent / "data/trees/tree_schedules.csv"
with data.open() as f:
    schedules = {int(row["mask"]): row for row in DictReader(f)}
assert Counter(row["E2_max"] for row in schedules.values()) == {
    "2": 22,
    "3": 170,
    "4": 64,
}
cases = [
    (2665, "Same bond", (3, 4, 5)),
    (2281, "Different bonds", (3, 4, 5)),
    (876, "Both bonds", (3, 4, 5, 6)),
]

navy, green, orange, purple = "#172E4A", "#00695F", "#D25117", "#7A3ABC"
grey, line = "#415875", "#D7E1EB"
fig, ax = plt.subplots(figsize=(13.2, 5.65))
fig.subplots_adjust(0, 0, 1, 1)
ax.set(xlim=(0, 13.2), ylim=(0, 5.65))
ax.axis("off")


def label(x, y, text, size=13, color=navy, bold=False, ha="center"):
    ax.text(
        x,
        y,
        text,
        ha=ha,
        va="center",
        fontsize=size,
        color=color,
        fontweight="bold" if bold else "normal",
        zorder=5,
    )


def band(y, color):
    ax.add_patch(
        FancyBboxPatch(
            (0.11, y - 0.32),
            12.98,
            0.64,
            boxstyle="round,pad=0,rounding_size=0.09",
            fc=color,
            ec="none",
        )
    )


label(6.6, 5.26, "How much entanglement can the second Ising layer add?", 20, bold=True)
label(
    6.6,
    4.83,
    "All three networks generate exactly 2 ebits in the first layer through the same two bonds.",
    13.6,
    grey,
)
ax.plot([0.15, 13.05], [4.51, 4.51], color=line, lw=1)
label(0.32, 4.16, "Interior connections", 12.5, bold=True, ha="left")
ax.plot([0.34, 0.72], [3.59, 3.59], color=orange, lw=3.4)
label(0.88, 3.59, "Crossing bond", 12, grey, ha="left")
ax.add_patch(Circle((0.53, 3.02), 0.133, fc="white", ec=purple, lw=2.1))
label(0.88, 3.02, "Pulsed site", 12, grey, ha="left")
band(2.13, "#EBF1F8")
band(0.89, "#DDF3EC")
label(0.32, 2.13, "Layer 1", 14, navy, True, "left")
label(0.32, 1.52, r"Pulse  $R_x(\pi/2)$", 14, purple, True, "left")
label(0.32, 0.89, "Max. gain in layer 2", 13.5, green, True, "left")
label(0.32, 0.29, "Total after two layers", 12.2, grey, False, "left")
for x in (3.05, 6.4, 9.75):
    ax.plot([x, x], [0.12, 4.4], color=line, lw=0.9)

for j, (mask, title, kick) in enumerate(cases):
    g = from_mask(mask)
    first = entropy(g)
    total = entropy(g, [kick])
    assert g.crossing == ((3, 6), (4, 5)) and first == 2
    assert total == j + 2 == optimal_two_layer(g)[0] == int(schedules[mask]["E2_max"])
    print(mask, interface(g), first, kick, total - first, total)
    c = 4.725 + 3.35 * j
    label(c, 4.16, title, 14, bold=True)
    pos = {
        s: (c + x, y)
        for s, x, y in zip(
            [2, 3, 6, 7, 1, 4, 5, 8],
            [-1.19, -0.43, 0.43, 1.19] * 2,
            [3.64] * 4 + [2.88] * 4,
        )
    }
    ax.plot([c, c], [2.57, 3.95], ls=(0, (3, 3)), lw=1.1, color="#97a6b7")
    for edge in g.edges:
        u, v = edge
        x, y = zip(pos[u], pos[v])
        ax.plot(x, y, lw=3.2, color=orange if edge in g.crossing else navy)
    for s, (x, y) in pos.items():
        if s in kick:
            ax.add_patch(Circle((x, y), 0.233, fc="white", ec=purple, lw=2.2, zorder=3))
        ax.add_patch(
            Circle(
                (x, y),
                0.172,
                fc=green if s in (3, 4, 5, 6) else navy,
                ec="none",
                zorder=4,
            )
        )
        label(x, y, str(s), 11, "white", True)
    gain = total - first
    label(c, 2.13, f"{first} ebits", 15, bold=True)
    label(c, 1.52, "Sites " + ", ".join(map(str, kick)), 13, purple)
    label(c, 0.89, f"+{gain} ebit" + ("" if gain == 1 else "s"), 19, green, True)
    label(c, 0.29, f"{total} ebits", 13, grey)

out = Path("out")
out.mkdir(exist_ok=True)
for name, dpi in (("reuse.png", 160), ("reuse.pdf", 160)):
    fig.savefig(out / name, dpi=dpi, facecolor="white")
