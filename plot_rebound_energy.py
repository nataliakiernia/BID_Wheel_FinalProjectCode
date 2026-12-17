"""Run with: python plot_rebound_energy.py rebound.zip"""

import argparse
import csv
import io
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ttest_ind

TIME = "Time from first contact (s)"
HEIGHT = "Blue height above rest (mm)"
# Third crest times identified on each blue-marker trace (seconds).
# Solid trial 3 has a missing frame immediately before its observed third crest.
DESIGNS = {
    "f_ellipsoid": (0.32240, (0.367, 0.384, 0.384)),
    "solid": (0.30730, (0.350, 0.367, 0.350)),
}
LABELS = ["Filled ellipsoid", "Solid TPU"]
COLORS = ["#b64b22", "#23658b"]
TITLES = ["Peak 1 → 2", "Peak 2 → 3", "Peak 1 → 2 minus peak 2 → 3"]


def read_peak_heights(archive, design, trial, third_time):
    filename = f"rebound/{design}_t{trial}_rebound.csv"
    with archive.open(filename) as raw:
        rows = list(csv.DictReader(io.StringIO(raw.read().decode("utf-8-sig"))))
    first, = (row for row in rows if row["Event"] == "First rebound")
    second, = (row for row in rows if row["Event"] == "Second rebound")
    third, = (row for row in rows if row[HEIGHT] and abs(float(row[TIME]) - third_time) < 0.0005)
    if not float(first[TIME]) < float(second[TIME]) < float(third[TIME]):
        raise ValueError(f"Peak times out of order in {filename}")
    return np.array([float(row[HEIGHT]) for row in (first, second, third)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()

    results = []
    with ZipFile(args.archive) as archive:
        for design, (mass_kg, third_times) in DESIGNS.items():
            heights_mm = np.array([
                read_peak_heights(archive, design, trial, time)
                for trial, time in enumerate(third_times, start=1)
            ])
            # The millimeter-to-meter and joule-to-millijoule factors cancel.
            drops_mj = -np.diff(heights_mm, axis=1) * mass_kg * 9.81
            results.append(np.column_stack((drops_mj, drops_mj[:, 0] - drops_mj[:, 1])))

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 4.2), sharey=True, layout="constrained")
    fig.suptitle("Mass-adjusted rebound energy decrease", fontsize=17, fontweight="bold")
    tests = [
        ttest_ind(results[0][:, column], results[1][:, column],
                  equal_var=True, alternative="two-sided")
        for column in range(len(TITLES))
    ]
    raw_p = np.array([test.pvalue for test in tests])
    order = np.argsort(raw_p)
    holm_p = np.empty_like(raw_p)
    holm_p[order] = np.minimum(1, np.maximum.accumulate(raw_p[order] * np.arange(len(tests), 0, -1)))

    for column, (axis, title, test) in enumerate(zip(axes, TITLES, tests)):
        for position, (values, color) in enumerate(zip(results, COLORS)):
            drops = values[:, column]
            axis.scatter(position + np.array([-0.10, 0, 0.10]), drops,
                         color=color, s=36, alpha=0.83, zorder=3)
            axis.hlines(drops.mean(), position - 0.22, position + 0.22,
                        color="#17212b", linewidth=2.2, zorder=4)

        axis.set_title(title, fontsize=11, fontweight="bold")
        axis.set_xticks([0, 1], LABELS)
        axis.set_xlim(-0.48, 1.48)
        axis.set_ylim(0, 200)
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.23)
        axis.spines[["top", "right"]].set_visible(False)
        axis.text(0.5, 0.98, f"Unadjusted p = {test.pvalue:.3f}",
                  transform=axis.transAxes, ha="center", va="top", fontsize=9)
        filled, solid = (values[:, column] for values in results)
        ci = test.confidence_interval()
        print(f"{title}: filled={filled.mean():.2f}, solid={solid.mean():.2f} mJ, "
              f"difference={filled.mean() - solid.mean():.2f} mJ "
              f"(95% CI {ci.low:.2f} to {ci.high:.2f}), "
              f"t({test.df:g})={test.statistic:.3f}, p={test.pvalue:.4f}, "
              f"Holm p={holm_p[column]:.4f}")

    axes[0].set_ylabel("Estimated energy decrease (mJ)")
    fig.supxlabel("Dots show individual drops. Horizontal bars show design means.", fontsize=10)
    fig.savefig("rebound_energy_comparison.png", dpi=300)


if __name__ == "__main__":
    main()
