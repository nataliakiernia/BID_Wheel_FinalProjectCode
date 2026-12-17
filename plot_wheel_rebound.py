"""Run with: python plot_wheel_rebound.py rebound.zip"""

import argparse
import csv
import io
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np

DESIGNS = [
    ("e_ellipsoid", "Empty ellipsoid", "#0072b2", "--"),
    ("e_hec", "E HEC", "#00815c", "--"),
    ("e_vec", "E VEC", "#8056a6", "--"),
    ("f_ellipsoid", "Filled ellipsoid", "#d55e00", "-"),
    ("f_hec", "F HEC", "#448b9c", "-"),
    ("f_vec", "F VEC", "#bf5992", "-"),
    ("solid", "Solid baseline", "#313943", ":"),
]
TRIAL_STYLES = [("#0072b2", "-"), ("#d55e00", "--"), ("#00815c", "-.")]
TIME_LIMIT = 0.9


def read_trial(archive, filename):
    with archive.open(filename) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig") as stream:
        samples = [
            (float(row["Time from first contact (s)"]), float(row["Blue height above rest (mm)"]))
            for row in csv.DictReader(stream)
            if row["Blue height above rest (mm)"].strip()
        ]
    time, height = np.asarray(samples).T
    if len(time) < 2 or not np.isfinite(samples).all() or np.any(np.diff(time) <= 0):
        raise ValueError(f"Invalid rebound samples in {filename}")
    return time, height


def style_axis(axis):
    axis.axhline(0, color="#65717d", linewidth=0.8, zorder=0)
    axis.set_xlim(0, TIME_LIMIT)
    axis.set_xticks(np.arange(0, TIME_LIMIT + 0.01, 0.1))
    axis.grid(axis="y", alpha=0.22)
    axis.spines[["top", "right"]].set_visible(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="ZIP containing the 21 rebound CSVs")
    args = parser.parse_args()

    overview, mean_axis = plt.subplots(figsize=(10, 5.2), layout="constrained")
    panels, axes = plt.subplots(3, 3, figsize=(11.5, 7.6), sharey=True, layout="constrained")

    with ZipFile(args.archive) as archive:
        filenames = {Path(name).name: name for name in archive.namelist() if name.endswith(".csv")}
        for axis, (key, label, color, linestyle) in zip(axes.flat, DESIGNS):
            trials = [
                read_trial(archive, filenames[f"{key}_t{number}_rebound.csv"])
                for number in range(1, 4)
            ]
            # Interpolate only within the time interval observed in every trial.
            start = max(time[0] for time, _ in trials)
            stop = min(TIME_LIMIT, *(time[-1] for time, _ in trials))
            grid = np.linspace(start, stop, int(np.ceil((stop - start) * 240)) + 1)
            heights = np.array([np.interp(grid, time, height) for time, height in trials])
            mean = heights.mean(axis=0)
            sd = heights.std(axis=0, ddof=1)
            mean_axis.fill_between(grid, mean - sd, mean + sd, color=color, alpha=0.13, linewidth=0)
            mean_axis.plot(grid, mean, color=color, linestyle=linestyle,
                           linewidth=2.4 if key == "f_ellipsoid" else 1.7, label=label)

            for number, ((time, height), (trial_color, trial_style)) in enumerate(
                zip(trials, TRIAL_STYLES), start=1
            ):
                # Keep the next measured point so the trace reaches the plot boundary.
                last = np.searchsorted(time, TIME_LIMIT, side="right") + 1
                axis.plot(time[:last], height[:last], color=trial_color,
                          linestyle=trial_style, linewidth=1.6, label=f"Trial {number}")
            axis.set_title(label, loc="left", fontsize=11, fontweight="bold")
            style_axis(axis)
            axis.set_xticks([0, 0.3, 0.6, 0.9])

    style_axis(mean_axis)
    mean_axis.set_title("Wheel rebound after first contact", loc="left", fontweight="bold")
    mean_axis.set_xlabel("Time from first contact (s)")
    mean_axis.set_ylabel("Blue rim-side marker height above rest (mm)")
    mean_axis.legend(title="Mean ± 1 SD · 3 trials", loc="upper right")

    axes.flat[7].set_axis_off()
    axes.flat[8].set_axis_off()
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[7].legend(handles, labels, loc="center", frameon=False)
    panels.suptitle("Wheel rebound by trial", fontsize=16, fontweight="bold")
    panels.supxlabel("Time from first contact (s)")
    panels.supylabel("Blue rim-side marker height above rest (mm)")
    overview.savefig("wheel_rebound_zoomed.png", dpi=300)
    panels.savefig("wheel_rebound_by_trial.png", dpi=300)


if __name__ == "__main__":
    main()
