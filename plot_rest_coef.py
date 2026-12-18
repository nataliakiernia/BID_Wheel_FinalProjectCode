import csv
import numpy as np
import matplotlib.pyplot as plt

drop_h = 245.0

DESIGNS = ["Ellipsoid", "E HEC", "E VEC", "F Ellipsoid", "F HEC", "F VEC", "Solid"]
DOT_COLOR = "#4a8bb0"
BAR_COLOR = "#1f3a52"

def load_trials(path):
    trials = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["status"].strip() != "OK":
                continue
            h1 = float(r["first_rebound_mm"])
            h2 = float(r["second_rebound_mm"])
            e1 = np.sqrt(h1 / drop_h)
            e2 = np.sqrt(h2 / h1)
            trials.append({"design": r["design"], "trial": int(r["trial"]),
                           "e1": e1, "e2": e2, "e_comb": np.sqrt(e1 * e2)})
    return trials

def save_csv(trials):
    with open("C:/Users/Amelia/Downloads/restitution_per_trial.csv", "w", newline="") as f:
        fields = ["design", "trial", "e1", "e2", "e_comb"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for t in trials:
            w.writerow({k: round(t[k], 4) if isinstance(t[k], float) else t[k] for k in fields})


def plot(trials):
    panels = [("e1", "e₁ (drop contact)"),
              ("e2", "e₂ (first rebound)"),
              ("e_comb", "Combined e")]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), sharey=True)
    for ax, (key, title) in zip(axes, panels):
        ax.grid(axis="y", color="#e8e8e8", zorder=0)
        for x, d in enumerate(DESIGNS):
            vals = np.array([t[key] for t in trials if t["design"] == d])
            n = len(vals)
            ax.scatter([x] * n, vals, s=50, color=DOT_COLOR, alpha=0.85, zorder=2)
            ax.errorbar(x, vals.mean(), yerr=vals.std(ddof=1), fmt="D",
                        color=BAR_COLOR, ms=5, elinewidth=1.5,
                        capsize=5, capthick=1.5, zorder=3)
        ax.set_xticks(range(len(DESIGNS)))
        ax.set_xticklabels(DESIGNS, rotation=30, ha="right")
        ax.set_title(title)

    axes[0].set_ylabel("coefficient of restitution")
    fig.suptitle("Coefficient of restitution per trial\n"
                 "Dots show trials · Diamonds and bars show mean ± sample SD",
                 fontsize=14)
    fig.savefig("C:/Users/Amelia/Downloads/restitution_comparison.png", dpi=200)
    plt.show()


def main():
    trials = load_trials("C:/Users/Amelia/Downloads/wheel_trials_trial_metrics.csv")
    save_csv(trials)
    plot(trials)


if __name__ == "__main__":
    main()