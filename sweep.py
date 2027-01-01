"""Compare both chaos measures across release angles and save a figure.

Run with: python sweep.py  (takes a few minutes)
"""

import matplotlib.pyplot as plt
import numpy as np

from lyapunov import largest_exponent, peak_growth_rate
from pendulum import Pendulum

angles = np.arange(5, 175.5, 1.0)
p = Pendulum()
peak = peak_growth_rate(p, angles)
exponent = largest_exponent(p, angles)

np.savetxt("figures/sweep.csv", np.column_stack([angles, peak, exponent]),
           delimiter=",", fmt="%.4f", comments="",
           header="release_angle_deg,peak_growth_rate_per_s,largest_exponent_per_s")

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(angles, peak, ".", color="0.65", label="Peak growth rate (paper)")
ax.plot(angles, exponent, color="#d1246b", label="Largest Lyapunov exponent")
ax.axhline(0, color="0.8", lw=1, zorder=0)
ax.set(xlabel="Release angle of the upper rod [deg]", ylabel="Rate [1/s]", ylim=(-0.3, None))
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figures/sweep.png", dpi=160)
