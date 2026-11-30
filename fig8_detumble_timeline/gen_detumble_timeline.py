# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
# ]
# ///
"""Generate a physics-informed detumble timeline figure for the presentation."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(parents=True, exist_ok=True)

MASS_KG = 100.0
BUS_RADIUS_M = 0.35
BUS_HEIGHT_M = 0.80
DIPOLE_MOMENT_A_M2 = 4200.0
KEEP_OUT_M = 0.89
MAGNETIC_TENSOR = np.diag([1.0e6, 0.9e6, 0.35e6])
INITIAL_OMEGA_DEG_S = np.array([15.0, -11.0, 9.0])
SETTLING_THRESHOLD_RAD_S = 5.0 / 60.0
SETTLING_DWELL_S = 60.0
SIM_DURATION_S = 3600.0
DT_S = 0.5


def cylinder_inertia(mass_kg: float, radius_m: float, height_m: float) -> np.ndarray:
    i_xy = (mass_kg / 12.0) * (height_m**2 + 3.0 * radius_m**2)
    i_z = 0.5 * mass_kg * radius_m**2
    return np.diag([i_xy, i_xy, i_z])


INERTIA = cylinder_inertia(MASS_KG, BUS_RADIUS_M, BUS_HEIGHT_M)
INERTIA_INV = np.linalg.inv(INERTIA)
RADIAL_AXIS = np.array([1.0, 0.0, 0.0])


def dipole_field_on_axis(moment_a_m2: float, distance_m: float) -> float:
    mu0_over_4pi = 1e-7
    return mu0_over_4pi * 2.0 * moment_a_m2 / distance_m**3


def operating_profile(time_s: float) -> tuple[float, float]:
    close_fraction = min(1.0, time_s / 480.0)
    standoff_m = 2.3 + (1.8 - 2.3) * close_fraction

    align_fraction = min(1.0, time_s / 300.0)
    alignment = 0.72 + (0.94 - 0.72) * align_fraction
    return standoff_m, alignment


def commanded_field_direction(omega_rad_s: np.ndarray, alignment: float) -> np.ndarray:
    omega_norm = np.linalg.norm(omega_rad_s)
    if omega_norm < 1e-12:
        return np.array([0.0, 1.0, 0.0])

    omega_hat = omega_rad_s / omega_norm

    optimal_dir = RADIAL_AXIS - np.dot(RADIAL_AXIS, omega_hat) * omega_hat
    if np.linalg.norm(optimal_dir) < 1e-9:
        optimal_dir = np.array([0.0, 1.0, 0.0])
    optimal_dir /= np.linalg.norm(optimal_dir)

    residual_dir = RADIAL_AXIS - np.dot(RADIAL_AXIS, optimal_dir) * optimal_dir
    if np.linalg.norm(residual_dir) < 1e-9:
        residual_dir = np.array([0.0, 0.0, 1.0])
    residual_dir /= np.linalg.norm(residual_dir)

    field_dir = alignment * optimal_dir + np.sqrt(max(0.0, 1.0 - alignment**2)) * residual_dir
    return field_dir / np.linalg.norm(field_dir)


def detumble_dynamics(time_s: float, omega_rad_s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    standoff_m, alignment = operating_profile(time_s)
    field_mag_t = dipole_field_on_axis(DIPOLE_MOMENT_A_M2, standoff_m)
    field_dir = commanded_field_direction(omega_rad_s, alignment)
    magnetic_field_t = field_mag_t * field_dir

    torque_nm = np.cross(MAGNETIC_TENSOR @ np.cross(omega_rad_s, magnetic_field_t), magnetic_field_t)
    gyroscopic_term = np.cross(omega_rad_s, INERTIA @ omega_rad_s)
    omega_dot = INERTIA_INV @ (torque_nm - gyroscopic_term)
    return omega_dot, torque_nm, magnetic_field_t, standoff_m, alignment


def rk4_step(time_s: float, omega_rad_s: np.ndarray, dt_s: float) -> np.ndarray:
    k1, _, _, _, _ = detumble_dynamics(time_s, omega_rad_s)
    k2, _, _, _, _ = detumble_dynamics(time_s + 0.5 * dt_s, omega_rad_s + 0.5 * dt_s * k1)
    k3, _, _, _, _ = detumble_dynamics(time_s + 0.5 * dt_s, omega_rad_s + 0.5 * dt_s * k2)
    k4, _, _, _, _ = detumble_dynamics(time_s + dt_s, omega_rad_s + dt_s * k3)
    return omega_rad_s + (dt_s / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def trailing_window_max(values: np.ndarray, window_samples: int) -> np.ndarray:
    out = np.empty_like(values)
    for idx in range(len(values)):
        start = max(0, idx - window_samples + 1)
        out[idx] = np.max(values[start : idx + 1])
    return out


def first_settled_index(omega_mag_rad_s: np.ndarray, threshold_rad_s: float, window_samples: int) -> int | None:
    dwell_trace = trailing_window_max(omega_mag_rad_s, window_samples)
    for idx in range(window_samples - 1, len(dwell_trace)):
        if dwell_trace[idx] <= threshold_rad_s:
            return idx
    return None


def simulate_detumble() -> dict[str, np.ndarray]:
    time_s = np.arange(0.0, SIM_DURATION_S + DT_S, DT_S)
    omega_rad_s = np.deg2rad(INITIAL_OMEGA_DEG_S.copy())

    omega_history = np.zeros((len(time_s), 3))
    field_history_t = np.zeros((len(time_s), 3))
    torque_history_nm = np.zeros((len(time_s), 3))
    standoff_history_m = np.zeros(len(time_s))
    alignment_history = np.zeros(len(time_s))

    for idx, time_now_s in enumerate(time_s):
        omega_history[idx] = omega_rad_s
        _, torque_nm, magnetic_field_t, standoff_m, alignment = detumble_dynamics(time_now_s, omega_rad_s)
        field_history_t[idx] = magnetic_field_t
        torque_history_nm[idx] = torque_nm
        standoff_history_m[idx] = standoff_m
        alignment_history[idx] = alignment
        omega_rad_s = rk4_step(time_now_s, omega_rad_s, DT_S)

    return {
        "time_s": time_s,
        "omega_rad_s": omega_history,
        "field_t": field_history_t,
        "torque_nm": torque_history_nm,
        "standoff_m": standoff_history_m,
        "alignment": alignment_history,
    }


def main() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#9aa4b2",
            "axes.labelcolor": "#1f2937",
            "xtick.color": "#475569",
            "ytick.color": "#475569",
            "grid.color": "#cbd5e1",
            "grid.linewidth": 0.8,
            "font.size": 10.5,
        }
    )

    sim = simulate_detumble()
    time_s = sim["time_s"]
    time_min = time_s / 60.0
    omega_rad_s = sim["omega_rad_s"]
    omega_deg_s = np.rad2deg(omega_rad_s)
    omega_mag_rad_s = np.linalg.norm(omega_rad_s, axis=1)
    omega_mag_deg_s = np.rad2deg(omega_mag_rad_s)
    dwell_samples = int(SETTLING_DWELL_S / DT_S)
    dwell_trace_deg_s = np.rad2deg(trailing_window_max(omega_mag_rad_s, dwell_samples))
    settle_idx = first_settled_index(omega_mag_rad_s, SETTLING_THRESHOLD_RAD_S, dwell_samples)
    field_mag_mt = np.linalg.norm(sim["field_t"], axis=1) * 1e3
    rotational_energy_j = 0.5 * np.einsum("ni,ij,nj->n", omega_rad_s, INERTIA, omega_rad_s)

    settle_time_min = None if settle_idx is None else time_min[settle_idx]
    settle_window_start_min = None if settle_idx is None else time_min[settle_idx - dwell_samples + 1]
    settle_threshold_deg_s = np.rad2deg(SETTLING_THRESHOLD_RAD_S)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10.6, 8.1), sharex=True)
    fig.subplots_adjust(left=0.10, right=0.96, top=0.92, bottom=0.22, hspace=0.16)

    component_colors = ["#d62728", "#2ca02c", "#1f77b4"]
    component_labels = [r"$\omega_x$", r"$\omega_y$", r"$\omega_z$"]
    for idx, (color, label) in enumerate(zip(component_colors, component_labels)):
        ax1.plot(time_min, omega_deg_s[:, idx], color=color, linewidth=2.0, label=label)
    ax1.axhline(0.0, color="#94a3b8", linewidth=1.0)
    ax1.grid(True, alpha=0.5)
    ax1.set_ylabel("Body Rate\n(deg/s)")
    ax1.set_title("Magnetic Detumble Timeline", fontsize=14, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", ncol=3, frameon=False)

    ax2.axhspan(0.0, settle_threshold_deg_s, color="#dcfce7", alpha=0.82, zorder=0)
    ax2.plot(time_min, omega_mag_deg_s, color="#111827", linewidth=2.8, label=r"$|\omega|$")
    ax2.plot(
        time_min,
        dwell_trace_deg_s,
        color="#10b981",
        linestyle="--",
        linewidth=2.0,
        label="Trailing 60 s max",
    )
    ax2.axhline(
        settle_threshold_deg_s,
        color="#ef4444",
        linestyle="--",
        linewidth=1.6,
        label="Settling threshold",
    )

    if settle_idx is not None:
        ax2.axvspan(settle_window_start_min, settle_time_min, color="#fde68a", alpha=0.28, zorder=0)
        ax2.axvspan(settle_time_min, time_min[-1], color="#bbf7d0", alpha=0.20, zorder=0)
        ax2.axvline(settle_time_min, color="#047857", linestyle="--", linewidth=1.6)
        ax2.annotate(
            f"criteria met at {settle_time_min:.1f} min",
            xy=(settle_time_min, settle_threshold_deg_s),
            xytext=(settle_time_min + 3.0, settle_threshold_deg_s + 3.4),
            fontsize=10.0,
            color="#065f46",
            arrowprops=dict(arrowstyle="->", color="#065f46", linewidth=1.1),
        )

    ax2.grid(True, alpha=0.5)
    ax2.set_ylabel(r"$|\omega|$" + "\n(deg/s)")
    ax2.legend(loc="upper right", frameon=False)

    ax3.plot(time_min, rotational_energy_j, color="#8e44ad", linewidth=2.3)
    ax3.grid(True, alpha=0.5)
    ax3.set_ylabel(r"$E_{rot}$" + "\n(J)")
    ax3.set_xlabel("Time Since Brake Onset (min)")

    inertia_diag = np.diag(INERTIA)
    assumptions_text = "\n".join(
        [
            "100 kg conductive bus",
            f"I = diag({inertia_diag[0]:.2f}, {inertia_diag[1]:.2f}, {inertia_diag[2]:.2f}) kg m^2",
            f"|omega0| = {np.linalg.norm(INITIAL_OMEGA_DEG_S):.1f} deg/s",
            f"stand-off = 2.3 -> 1.8 m,  B = {field_mag_mt[0]:.3f} -> {field_mag_mt.max():.3f} mT",
            "M_eff = diag(1.00, 0.90, 0.35) x 10^6 S m^4",
            f"keep-out = {KEEP_OUT_M:.2f} m",
            f"settling: trailing 60 s max(|omega|) < 5 rad/min ({settle_threshold_deg_s:.2f} deg/s)",
        ]
    )
    fig.text(
        0.11,
        0.035,
        assumptions_text,
        ha="left",
        va="bottom",
        fontsize=8.7,
        family="monospace",
        color="#1f2937",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#e7d9bd", edgecolor="#7b6f57", alpha=0.96),
    )

    ax1.set_xlim(0.0, time_min[-1])
    ax1.set_ylim(np.min(omega_deg_s) * 1.08, np.max(omega_deg_s) * 1.08)
    ax2.set_ylim(0.0, max(omega_mag_deg_s[0] * 1.08, 12.0))
    ax3.set_ylim(bottom=0.0)

    fig.savefig(OUT / "detumble_timeline.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    if settle_time_min is None:
        settle_msg = "settling criterion not reached"
    else:
        settle_msg = f"settling criterion reached at {settle_time_min:.1f} min"
    print(f"Saved: {OUT / 'detumble_timeline.png'} ({settle_msg})")


if __name__ == "__main__":
    main()
