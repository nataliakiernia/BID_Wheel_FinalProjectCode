"""Run with: python test_rebound_peaks.py rebound.zip."""

import argparse
import csv
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.stats import ttest_ind

HEIGHT = "Blue height above rest (mm)"
TIME = "Time from first contact (s)"
# Observed crest times (seconds), rounded to the nearest millisecond.
# Solid trial 3 has a missing frame immediately before the observed crest.
THIRD_PEAK_TIMES = {
    "f_ellipsoid": (0.367, 0.384, 0.384),
    "solid": (0.350, 0.367, 0.350),
}


def read_peaks(archive, design, trial, third_peak_time):
    filename = f"rebound/{design}_t{trial}_rebound.csv"
    with archive.open(filename) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))

    second, = (row for row in rows if row["Event"] == "Second rebound")
    third, = (
        row for row in rows
        if row[HEIGHT] and abs(float(row[TIME]) - third_peak_time) < 0.0005
    )
    if float(third[TIME]) <= float(second[TIME]):
        raise ValueError(f"Third peak must follow second peak in {filename}")
    return float(second[HEIGHT]), float(third[HEIGHT])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()

    results = {}
    with ZipFile(args.archive) as archive:
        for design, peak_times in THIRD_PEAK_TIMES.items():
            measurements = []
            for trial, peak_time in enumerate(peak_times, start=1):
                second, third = read_peaks(archive, design, trial, peak_time)
                drop = second - third
                percent = 100 * drop / second
                measurements.append((third, drop, percent))
                print(f"{design} trial {trial}: second={second:.3f} mm, "
                      f"third={third:.3f} mm, drop={percent:.2f}%")
            results[design] = np.asarray(measurements)

    for column, metric in enumerate(("Third peak (mm)", "Absolute drop (mm)", "Percentage drop (%)")):
        filled = results["f_ellipsoid"][:, column]
        solid = results["solid"][:, column]
        # Equal variances select the independent, pooled Student's t-test.
        test = ttest_ind(filled, solid, equal_var=True, alternative="two-sided")
        ci = test.confidence_interval()
        print(f"{metric}: filled={filled.mean():.3f}, solid={solid.mean():.3f}, "
              f"t({test.df:g})={test.statistic:.4f}, p={test.pvalue:.5f}, "
              f"95% CI for the difference=[{ci.low:.3f}, {ci.high:.3f}]")


if __name__ == "__main__":
    main()
