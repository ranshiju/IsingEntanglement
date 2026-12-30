"""Rebuild Tables I–V directly from stored scan and optimizer outputs."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "controls"


def read(name):
    return pd.read_csv(DATA / (name + ".csv"))


def crossings():
    samples = read("brackets")
    assert len(samples) == 70
    rows = []
    for m in ("5", "10", "20", "40", "80", "160", "VEEF"):
        a = samples[samples.M == m].sort_values("step")
        np.testing.assert_array_equal(a.step, range(10))
        np.testing.assert_allclose(a.hi - a.lo, 0.05 / 2**a.step, atol=1.0e-10)
        assert ((a.E_lo < 3.99) & (a.E_hi >= 3.99)).all()
        t = a.lo + (a.hi - a.lo) * (3.99 - a.E_lo) / (a.E_hi - a.E_lo)
        rows.append((m, t.iloc[0], t.iloc[-1], a.hi.iloc[-1], a.E_hi.iloc[-1]))
    result = pd.DataFrame(rows, columns=["M", "coarse", "fine", "T_hi", "E_hi"])
    np.testing.assert_allclose(
        result.fine[:6], read("budget").final_root, atol=3e-8, rtol=0
    )
    return result


def tables(out):
    out.mkdir(parents=True, exist_ok=True)

    def indexed(name):
        rows = read(name).set_index("label").sort_index()
        assert rows.index.is_unique
        return rows

    a = indexed("stage2_T2.0t0_summary")
    b = pd.concat(
        [indexed("stage2b_T2.4t0_summary"), indexed("stage2c_T2.4t0_summary")],
        verify_integrity=True,
    ).sort_index()
    assert len(a) == 21 and a["mask"].equals(b["mask"])
    t2 = a[["Lstar", "E_best", "E_mean", "E_std"]]
    t3 = indexed("stage2_refined_T2.0t0")[["E_best", "E_std"]].copy()
    t3 = t3.rename(columns={"E_best": "E16", "E_std": "sigma16"})
    t3.insert(0, "E8", a.E_best.reindex(t3.index))
    t4 = pd.DataFrame(
        {
            "depth": a.Lstar,
            "E20": a.E_best,
            "E24": b.E_best,
            "g": (b.E_best - a.E_best) / 0.4,
        }
    )
    reference = indexed("stage2c_full_scored")
    np.testing.assert_allclose(t4.g, reference.g, atol=5.01e-7, rtol=0)
    assert (np.where(t4.g > 0.05, 3, 2) == t4.depth).all()
    assert ((t4.E20 > 3.7) != (t4.depth == 2)).sum() == 3
    t5 = read("lambda_robustness_summary").pivot(
        index="label", columns="lambda", values="E_best"
    )
    t5["range"] = t5.max(axis=1) - t5.min(axis=1)
    for num, table in zip(("I", "II", "III", "IV", "V"), (crossings(), t2, t3, t4, t5)):
        table.to_csv(out / f"table_{num}.csv", index=num != "I", float_format="%.12g")
    return t4


if __name__ == "__main__":
    tables(ROOT / "out")
    print(crossings().to_string(index=False))
