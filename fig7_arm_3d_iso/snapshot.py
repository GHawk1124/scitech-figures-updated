# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "gymnasium>=0.29.1,<2",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
# ]
# ///
"""Capture a single high-res frame of the baseline IK pose from the actual env.

Uses the same IK solver and renderer as `mag-detumble baseline`, but:
- Runs headless (Agg backend)
- Saves a single high-DPI snapshot after IK solve + a few sim steps
- Adds rotation arrows on the tumbling satellite
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from mag_detumble.parameters import DetumbleConfig, keep_out_radius, dipole_field
from mag_detumble.env import DetumbleEnv

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(parents=True, exist_ok=True)

# Create env (no render_mode so it doesn't try to plt.ion())
config = DetumbleConfig(dt=1.0, max_steps=50)
env = DetumbleEnv(config=config)
env.reset(seed=42)

# Give it a visible tumble
env.sat_omega = np.array([2.0, -1.5, 1.2])

# --- Solve IK: baseline aiming (same as cli.py baseline) ---
sat = env.sat_pos
direction = sat / (np.linalg.norm(sat) + 1e-9)
best_dot = -1.0
best_q = env.q.copy()

for d in np.linspace(env.keep_out_radius, 2.0, 80):
    for dz in np.linspace(-0.5, 0.5, 40):
        tgt = sat - direction * d + np.array([0.0, 0.0, dz])
        if tgt[2] < 0:
            continue
        q = env._inverse_kinematics(tgt, elbow_up=True)
        env.q = q
        _, _, p2, p3 = env._joint_points()
        ll = p3 - p2
        ll_n = ll / (np.linalg.norm(ll) + 1e-9)
        ts = (sat - p3)
        ts_d = np.linalg.norm(ts)
        ts_n = ts / (ts_d + 1e-9)
        dot = np.dot(ll_n, ts_n)
        if dot > best_dot and ts_d >= env.keep_out_radius - 0.01:
            best_dot = dot
            best_q = q.copy()

env.q = best_q
env.elbow_up = True  # prevent step() from switching to elbow-down config

# Run a few steps with zero action so the satellite rotates visibly
for _ in range(3):
    env.step(np.zeros(3, dtype=np.float32))

# --- Now render manually at high quality ---
base, p1, p2, p3 = env._joint_points()
last_seg = p3 - p2
last_link_dir = last_seg / np.linalg.norm(last_seg)
boom_pos = env._forward_kinematics(env.q)
aim_err = np.degrees(np.arccos(np.clip(best_dot, -1, 1)))

print(f"Boom position: {boom_pos}")
print(f"Distance to sat: {np.linalg.norm(sat - boom_pos):.3f} m")
print(f"Aim error: {aim_err:.2f} deg")
print(f"Satellite omega: {env.sat_omega}")

fig = plt.figure(figsize=(14, 8))
ax = fig.add_subplot(111, projection="3d")

# --- Robot arm ---
joints = [base, p1, p2, p3]
xs = [j[0] for j in joints]
ys = [j[1] for j in joints]
zs = [j[2] for j in joints]
ax.plot(xs, ys, zs, "k-", linewidth=4, solid_capstyle="round", zorder=5)
for j in joints[:-1]:
    ax.scatter(*j, c="#f39c12", s=100, zorder=6, edgecolors="black", linewidths=0.8)
ax.scatter(*p3, c="#e74c3c", s=160, zorder=7, edgecolors="black", linewidths=1.0,
           label="HTS Coil End-Effector")

# Joint range arcs
env.ax3d = ax
env._draw_joint_arcs(base, p1, p2)

# --- Coil ring at end-effector ---
coil_radius = 0.08
n_coil = 40
coil_theta = np.linspace(0, 2 * np.pi, n_coil)
circle = np.column_stack([
    coil_radius * np.cos(coil_theta),
    coil_radius * np.sin(coil_theta),
    np.zeros(n_coil),
])
R_coil = env._rotation_from_z_to(last_link_dir)
rotated = (R_coil @ circle.T).T + p3[np.newaxis, :]
ax.plot(rotated[:, 0], rotated[:, 1], rotated[:, 2], color="red", linewidth=2.5)

# Second ring (larger, fainter)
circle2 = np.column_stack([
    0.12 * np.cos(coil_theta), 0.12 * np.sin(coil_theta), np.zeros(n_coil),
])
rotated2 = (R_coil @ circle2.T).T + p3[np.newaxis, :]
ax.plot(rotated2[:, 0], rotated2[:, 1], rotated2[:, 2], color="red", linewidth=1.5, alpha=0.5)

# --- Aim ray: extend last link direction through sat COM ---
ray_len = float(np.linalg.norm(sat - p3)) * 1.4
ray_end = p3 + last_link_dir * ray_len
ax.plot([p3[0], ray_end[0]], [p3[1], ray_end[1]], [p3[2], ray_end[2]],
        "r--", linewidth=1.5, alpha=0.6, label="Dipole Aim Ray")

# Verification line: thick green line from coil tip to sat COM
ax.plot([p3[0], sat[0]], [p3[1], sat[1]], [p3[2], sat[2]],
        color="limegreen", linewidth=2.5, alpha=0.7, linestyle=":", label="Coil-to-COM")

# Dipole arrow
arrow_len = 0.35
ax.quiver(p3[0], p3[1], p3[2],
          last_link_dir[0]*arrow_len, last_link_dir[1]*arrow_len, last_link_dir[2]*arrow_len,
          color="#2980b9", arrow_length_ratio=0.25, linewidth=3.0, label="Magnetic Dipole")

# Mark satellite COM
ax.scatter(*sat, c="limegreen", s=60, zorder=8, edgecolors="black", linewidths=0.8,
           marker="+", label="Target COM")

# --- Satellite cylinder (using actual rotation matrix) ---
cfg = config
n_cyl = 30
theta_cyl = np.linspace(0, 2 * np.pi, n_cyl)
z_cyl_vals = np.array([-cfg.sat_height / 2.0, cfg.sat_height / 2.0])
theta_grid, z_grid = np.meshgrid(theta_cyl, z_cyl_vals)
x_grid = cfg.sat_radius * np.cos(theta_grid)
y_grid = cfg.sat_radius * np.sin(theta_grid)

R_sat = env.sat_rotation
for i in range(z_grid.shape[0]):
    for j in range(z_grid.shape[1]):
        pt = R_sat @ np.array([x_grid[i, j], y_grid[i, j], z_grid[i, j]])
        x_grid[i, j] = pt[0] + sat[0]
        y_grid[i, j] = pt[1] + sat[1]
        z_grid[i, j] = pt[2] + sat[2]
ax.plot_surface(x_grid, y_grid, z_grid, color="royalblue", alpha=0.5)

# End caps
for sign in (-1.0, 1.0):
    cap_x = cfg.sat_radius * np.cos(theta_cyl)
    cap_y = cfg.sat_radius * np.sin(theta_cyl)
    cap_z = np.full_like(theta_cyl, sign * cfg.sat_height / 2.0)
    for k in range(len(theta_cyl)):
        pt = R_sat @ np.array([cap_x[k], cap_y[k], cap_z[k]])
        cap_x[k] = pt[0] + sat[0]
        cap_y[k] = pt[1] + sat[1]
        cap_z[k] = pt[2] + sat[2]
    ax.plot(cap_x, cap_y, cap_z, color="royalblue", alpha=0.6)

# --- Keep-out sphere ---
n_sphere = 16
u_s = np.linspace(0, 2 * np.pi, n_sphere)
v_s = np.linspace(0, np.pi, n_sphere)
ko = env.keep_out_radius
sx = ko * np.outer(np.cos(u_s), np.sin(v_s)) + sat[0]
sy = ko * np.outer(np.sin(u_s), np.sin(v_s)) + sat[1]
sz = ko * np.outer(np.ones_like(u_s), np.cos(v_s)) + sat[2]
ax.plot_surface(sx, sy, sz, color="red", alpha=0.04)
# Equatorial ring
ax.plot(sat[0] + ko * np.cos(u_s), sat[1] + ko * np.sin(u_s),
        np.full_like(u_s, sat[2]),
        color="red", linewidth=1.0, alpha=0.4, linestyle="--",
        label=f"Keep-out (r={ko:.2f} m)")

# --- Rotation arrows around satellite ---
def rotation_arc(center, radius, axis_vec, n=50, arc_frac=0.65):
    axis = axis_vec / np.linalg.norm(axis_vec)
    if abs(axis[0]) < 0.9:
        perp1 = np.cross(axis, [1, 0, 0])
    else:
        perp1 = np.cross(axis, [0, 1, 0])
    perp1 /= np.linalg.norm(perp1)
    perp2 = np.cross(axis, perp1)
    perp2 /= np.linalg.norm(perp2)
    angles = np.linspace(0, 2 * np.pi * arc_frac, n)
    return np.array([center + radius * (np.cos(a) * perp1 + np.sin(a) * perp2) for a in angles])

omega = env.sat_omega
omega_mag = np.linalg.norm(omega)
omega_hat = omega / (omega_mag + 1e-9)

for idx, (axis, color, lbl) in enumerate([
    ([1, 0, 0], "#e74c3c", "$\\omega_x$"),
    ([0, 1, 0], "#27ae60", "$\\omega_y$"),
    ([0, 0, 1], "#3498db", "$\\omega_z$"),
]):
    arc_r = cfg.sat_radius + 0.20 + idx * 0.10
    pts = rotation_arc(sat, arc_r, np.array(axis, dtype=float))
    ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=color, linewidth=2.5, alpha=0.85)
    # Arrowhead
    tip = pts[-1]
    d = pts[-1] - pts[-3]
    d = d / (np.linalg.norm(d) + 1e-9) * 0.10
    ax.quiver(tip[0], tip[1], tip[2], d[0], d[1], d[2],
              color=color, arrow_length_ratio=0.5, linewidth=2.5)

# Combined omega vector
ax.quiver(sat[0], sat[1], sat[2],
          omega_hat[0]*0.5, omega_hat[1]*0.5, omega_hat[2]*0.5,
          color="#8e44ad", arrow_length_ratio=0.2, linewidth=3,
          label=f"$\\vec{{\\omega}}$ = [{omega[0]:.1f}, {omega[1]:.1f}, {omega[2]:.1f}] rad/s")

# --- B-field info ---
B = dipole_field(env.dipole_vec, boom_pos, sat, min_distance=env.keep_out_radius)
B_mag_mT = np.linalg.norm(B) * 1e3

# --- Labels ---
ax.text(0, 0, -0.25, "Spacecraft\nBus", ha="center", fontsize=9, color="#2c3e50")
ax.text(sat[0], sat[1], sat[2] + ko + 0.15,
        "Tumbling Target", ha="center", fontsize=10, fontweight="bold", color="#555")

# Info text box
info_text = (
    f"Distance: {np.linalg.norm(sat - boom_pos):.2f} m\n"
    f"Aim error: {aim_err:.1f}$^\\circ$\n"
    f"|B| at target: {B_mag_mT:.3f} mT\n"
    f"Dipole: 4,200 A$\\cdot$m$^2$"
)
ax.text2D(0.02, 0.02, info_text, transform=ax.transAxes, fontsize=9,
          verticalalignment="bottom", fontfamily="monospace",
          bbox=dict(boxstyle="round,pad=0.4", facecolor="wheat", alpha=0.8))

# --- Formatting ---
ax.set_xlabel("X (m)", fontsize=10)
ax.set_ylabel("Y (m)", fontsize=10)
ax.set_zlabel("Z (m)", fontsize=10)
ax.set_title("Magnetic Detumbling: Baseline IK Pose (Coil Aimed at Target COM)",
             fontsize=12, fontweight="bold", pad=12)

ax.view_init(elev=30, azim=-60)
ax.set_xlim([-0.5, 3.0])
ax.set_ylim([-1.5, 1.5])
ax.set_zlim([-0.1, 2.5])

ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
fig.tight_layout()
fig.savefig(OUT / "arm_3d_iso.png", dpi=250, bbox_inches="tight", facecolor="white")
plt.close()
print(f"\nSaved: {OUT / 'arm_3d_iso.png'}")
