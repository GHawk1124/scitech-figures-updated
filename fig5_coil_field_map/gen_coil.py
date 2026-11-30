# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "magpylib>=5",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
# ]
# ///
"""Generate 3D visualizations of the YBCO pancake coil using magpylib."""

import magpylib as magpy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(parents=True, exist_ok=True)

# --- Coil geometry ---
# Tape/insulation/turn count match ybco/parameters.py. The inner radius is set
# so the coil gives the paper's baseline dipole, m = I * sum(pi r_i^2) = 4,200 A*m^2
# at 800 A (equivalent to n = 20, r_coil = 0.289 m). The old 20 mm inner radius
# gave only ~211 A*m^2.
TAPE_WIDTH = 4e-3     # 4 mm radial
INSULATION = 0.05e-3  # 50 um
N_TURNS = 20
I_COIL = 800.0        # A (max safe at 77 K)
TARGET_DIPOLE = 4200.0  # A*m^2


def _turn_radii(r_inner):
    return r_inner + np.arange(N_TURNS) * (TAPE_WIDTH + INSULATION) + TAPE_WIDTH / 2


_lo, _hi = 0.0, 2.0
for _ in range(80):  # bisection for r_inner
    _mid = 0.5 * (_lo + _hi)
    if I_COIL * np.sum(np.pi * _turn_radii(_mid) ** 2) < TARGET_DIPOLE:
        _lo = _mid
    else:
        _hi = _mid
R_INNER = 0.5 * (_lo + _hi)

# Build pancake coil as concentric current loops
coil_loops = []
for i in range(N_TURNS):
    r_center = R_INNER + i * (TAPE_WIDTH + INSULATION) + TAPE_WIDTH / 2
    loop = magpy.current.Circle(
        current=I_COIL,
        diameter=2 * r_center,  # magpylib >= 5 is SI: metres in, tesla out
    )
    coil_loops.append(loop)

coil = magpy.Collection(*coil_loops)
r_outer_mm = (R_INNER + N_TURNS * (TAPE_WIDTH + INSULATION)) * 1e3

# Dipole moment m = I * sum(pi r_i^2), reported so it can be checked against the paper
r_centers = np.array([R_INNER + i * (TAPE_WIDTH + INSULATION) + TAPE_WIDTH / 2 for i in range(N_TURNS)])
dipole = I_COIL * np.sum(np.pi * r_centers**2)
print(f"Turn radii: {r_centers[0]*1e3:.1f}-{r_centers[-1]*1e3:.1f} mm, "
      f"dipole moment = {dipole:.1f} A*m^2")

# --- Figure 1: Field map with streamlines ---
print("Generating field map...")

# Even point counts keep grid nodes off the z = 0 winding plane (field is singular on a wire)
r_range = np.linspace(-450, 450, 160)
z_range = np.linspace(-300, 300, 108)
R_grid, Z_grid = np.meshgrid(r_range, z_range)

points = np.column_stack([R_grid.ravel(), np.zeros(R_grid.size), Z_grid.ravel()]) * 1e-3  # mm -> m
B = coil.getB(points) * 1e3  # T -> mT
Bx = B[:, 0].reshape(R_grid.shape)
Bz = B[:, 2].reshape(R_grid.shape)
B_mag = np.sqrt(Bx**2 + Bz**2)

fig2, ax2 = plt.subplots(figsize=(10, 7))
B_mag_log = np.log10(B_mag + 1e-10)
levels = np.linspace(B_mag_log.min(), B_mag_log.max(), 30)
cf = ax2.contourf(R_grid, Z_grid, B_mag_log, levels=levels, cmap="inferno")

ax2.streamplot(r_range, z_range, Bx, Bz, color="white", linewidth=0.8,
               density=1.5, arrowsize=1.2, arrowstyle="->")

for i in range(N_TURNS):
    r_center = R_INNER + i * (TAPE_WIDTH + INSULATION) + TAPE_WIDTH / 2
    r_mm = r_center * 1e3
    ax2.plot(r_mm, 0, "s", color="#00ff88", markersize=4, markeredgecolor="white", markeredgewidth=0.5)
    ax2.plot(-r_mm, 0, "s", color="#00ff88", markersize=4, markeredgecolor="white", markeredgewidth=0.5)

fig2.colorbar(cf, ax=ax2, label="log$_{10}$|B| (mT)", shrink=0.85)
ax2.set_xlabel("r (mm)", fontsize=12)
ax2.set_ylabel("z (mm)", fontsize=12)
ax2.set_title("YBCO Pancake Coil Magnetic Field (I = 800 A, 20 turns)",
              fontsize=13, fontweight="bold")
ax2.set_aspect("equal")
fig2.tight_layout()
fig2.savefig(OUT / "coil_field_map.png", dpi=200, bbox_inches="tight", facecolor="white")
plt.close(fig2)
print(f"  Saved: {OUT / 'coil_field_map.png'}")

# --- Figure 2: 3D coil (perspective only) ---
print("Generating 3D geometry...")

theta = np.linspace(0, 2 * np.pi, 100)
colors = plt.cm.coolwarm(np.linspace(0, 1, N_TURNS))

fig3, ax_3d = plt.subplots(figsize=(8, 7), subplot_kw={"projection": "3d"})

for i in range(N_TURNS):
    r_center = R_INNER + i * (TAPE_WIDTH + INSULATION) + TAPE_WIDTH / 2
    r_mm = r_center * 1e3
    x = r_mm * np.cos(theta)
    y = r_mm * np.sin(theta)
    z = np.zeros_like(theta)
    ax_3d.plot(x, y, z, color=colors[i], linewidth=2.5, alpha=0.9)

# Tape width bands for a few turns
for i in [0, 9, 19]:
    r_center = R_INNER + i * (TAPE_WIDTH + INSULATION) + TAPE_WIDTH / 2
    r_inner_t = (r_center - TAPE_WIDTH / 2) * 1e3
    r_outer_t = (r_center + TAPE_WIDTH / 2) * 1e3
    for r_t in [r_inner_t, r_outer_t]:
        ax_3d.plot(r_t * np.cos(theta), r_t * np.sin(theta),
                   np.zeros_like(theta), color=colors[i], linewidth=0.5, alpha=0.3)

ax_3d.plot([0, 0], [0, 0], [-40, 40], "k--", linewidth=0.8, alpha=0.4)
ax_3d.set_xlabel("x (mm)")
ax_3d.set_ylabel("y (mm)")
ax_3d.set_zlabel("z (mm)")
ax_3d.view_init(elev=55, azim=35)
lim = r_outer_mm * 1.1
ax_3d.set_xlim(-lim, lim)
ax_3d.set_ylim(-lim, lim)
ax_3d.set_zlim(-40, 40)

fig3.suptitle("YBCO 20-Turn Pancake Coil\n"
              f"r_inner = {R_INNER*1e3:.0f} mm, r_outer = {r_outer_mm:.0f} mm, tape = {TAPE_WIDTH*1e3:.0f} mm",
              fontsize=13, fontweight="bold")
fig3.tight_layout()
fig3.savefig(OUT / "coil_3d_geometry.png", dpi=200, bbox_inches="tight", facecolor="white")
plt.close(fig3)
print(f"  Saved: {OUT / 'coil_3d_geometry.png'}")

print("\nCoil visualizations complete.")
