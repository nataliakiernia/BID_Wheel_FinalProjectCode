import csv
import numpy as np
import matplotlib.pyplot as plt

ORDER = ["ellipsoid_empty", "hor_cyl_empty", 
         "ver_cyl_empty", "ellipsoid_filled", 
         "hor_cyl_filled", "ver_cyl_filled", 
         "solid"]

trials = []
peaks = []
with open("C:/Users/Amelia/Downloads/peaks.csv", newline="") as f:
    reader = csv.reader(f)
    next(reader)                      # skip the header row
    for row in reader:
        trials.append(row[0])
        peaks.append(abs(float(row[1])))

fig, ax = plt.subplots(figsize=(10, 5))

for x, name in enumerate(ORDER):
    vals = [p for t, p in zip(trials, peaks) if t.rsplit("_", 1)[0] == name]
    if not vals:
        continue

    ax.scatter([x] * len(vals), vals, color="#4a8bb0", zorder=2)
    ax.errorbar(x, np.mean(vals), yerr=np.std(vals, ddof=1), fmt="D",
                color="#1f3a52", capsize=5, zorder=3)

ax.set_xticks(range(len(ORDER)))
ax.set_xticklabels(ORDER, rotation=30, ha="right")
ax.set_ylabel("peak |acceleration| (m/s²)")
ax.set_title("Peak acceleration per structure\nDots = trials, diamonds = mean ± SD")
fig.tight_layout()
plt.show()