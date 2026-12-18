import matplotlib.pyplot as plt
import numpy as np
import csv


g = 9.81

n = int(input("Number of files: "))

results = []

for i in range(n):

	trial = input("File name: ")
	filename = "C:/Users/Amelia/Downloads/" + trial + ".txt"

	data = np.genfromtxt(filename, delimiter=',', skip_header=1)
	time = (data[:, 0] - data[0, 0]) * 1e-6
	a_z = data[:, 3] - g

	peak_i = np.argmax(np.abs(a_z))
	peak = a_z[peak_i]
	results.append({"trial": trial, "max_peak": peak})

	a_z = data[:,3] - g
	
	fig, ax = plt.subplots(figsize=(8, 5))
	line, = ax.plot(time, a_z, label=trial)
	ax.plot(time[peak_i], peak, "o", color=line.get_color())
	ax.annotate(f"max a: {peak:.1f}", (time[peak_i], peak),
            textcoords="offset points", xytext=(8, 8))
	ax.set_title(trial)
	ax.set_xlabel("time (s)")
	ax.set_ylabel("a_z - g (m/s²)")
	ax.margins(x=0.05, y=0.15)
	ax.legend(loc="upper right")
	fig.tight_layout()
	fig.savefig("C:/Users/Amelia/Downloads/" + trial + ".png", dpi=300, bbox_inches="tight")
	plt.close(fig)

	if i % 3 == 0:
		group_fig, group_ax = plt.subplots(figsize=(8, 5))
		group_name = trial[:-2]
		group_num = i // 3 + 1

	line, = group_ax.plot(time, a_z, label=trial)
	group_ax.plot(time[peak_i], peak, "o", color=line.get_color())
	group_ax.annotate(f"{peak:.1f}", (time[peak_i], peak),
	                  textcoords="offset points", xytext=(8, 8))

	if i % 3 == 2 or i == n - 1:
		group_ax.set_title(group_name)
		group_ax.set_xlabel("time (s)")
		group_ax.set_ylabel("a_z - g (m/s²)")
		group_ax.margins(x=0.05, y=0.15)
		group_ax.legend(loc="upper right")
		group_fig.tight_layout()
		group_fig.savefig("C:/Users/Amelia/Downloads/group_" + str(group_num) + ".png",
		                  dpi=300, bbox_inches="tight")
		plt.close(group_fig)

with open("C:/Users/Amelia/Downloads/" + "peaks.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["trial", "max_peak"])
    writer.writeheader()
    writer.writerows(results)
	


