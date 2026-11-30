from __future__ import annotations

import csv
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from ybco_model.materials import (
    C_p_copper_python,
    C_p_ybco_python,
    J_c_python,
    k_copper_python,
    k_ybco_python,
    rho_copper_python,
)
from ybco_model.parameters import SimulationParams

logger = logging.getLogger(__name__)


# Homogenized tape properties (Python callables, mirrors materials.py UFL)
def _rhoCp_tape(T: float, params: SimulationParams) -> float:
    """Homogenized volumetric heat capacity [J/m^3/K]."""
    g = params.geometry
    m = params.material
    t_ybco = g.ybco_thickness
    t_cu = g.copper_stabilizer_thickness
    t_total = g.tape_thickness
    t_hast = t_total - t_ybco - t_cu

    rho_cp_ybco = m.rho_m_ybco * C_p_ybco_python(T)
    rho_cp_cu = m.rho_m_copper * C_p_copper_python(T)
    rho_cp_hast = m.rho_m_hastelloy * m.C_p_hastelloy

    return (rho_cp_ybco * t_ybco + rho_cp_cu * t_cu + rho_cp_hast * t_hast) / t_total


def _k_tape(T: float, params: SimulationParams) -> float:
    """Homogenized tape thermal conductivity [W/m/K]."""
    g = params.geometry
    m = params.material
    t_ybco = g.ybco_thickness
    t_cu = g.copper_stabilizer_thickness
    t_total = g.tape_thickness
    t_hast = t_total - t_ybco - t_cu

    k_y = k_ybco_python(T)
    k_c = k_copper_python(T)
    k_h = m.k_hastelloy

    return (k_y * t_ybco + k_c * t_cu + k_h * t_hast) / t_total


# Self-field estimate
def self_field_B(I: float, params: SimulationParams) -> np.ndarray:
    """Estimate magnetic field at each turn [T].

    Combines solenoid background field with local self-field contribution.

    Returns:
        Array of shape (n_turns,) with B magnitude at each turn center.
    """
    g = params.geometry
    m = params.material
    n = g.n_turns

    # Solenoid approximation: B_bg = mu_0 * N * I / L_coil
    # L_coil = coil radial extent (winding pack width)
    L_coil = g.r_outer - g.r_inner
    B_bg = m.mu_0 * n * I / max(L_coil, 1e-6)

    # Local contribution at each turn: mu_0 * I / (2*pi*r_i)
    r_centers = g.tape_centers_r
    B_local = np.array([m.mu_0 * I / (2.0 * math.pi * r) for r in r_centers])

    # Combine: inner turns see stronger field (B_bg + B_local),
    # outer turns weaker (B_bg only, B_local decays with r)
    return B_bg + B_local


# E-J power law resistivity
def _rho_ej(
    T: float, B: float, J: float, n_value: float, params: SimulationParams
) -> float:
    """E-J power law resistivity [Ohm*m].

    rho = (E_c / J_c) * |J/J_c|^(n-1), floored at rho_floor = E_c / J_c0.
    Capped at copper resistivity (normal state bound).
    """
    m = params.material
    Jc = J_c_python(T, B, m)
    rho_floor = m.E_c / m.J_c0

    if Jc < 1.0:
        # Above T_c: fully normal
        return rho_copper_python(T)

    J_ratio = abs(J) / Jc
    rho = (m.E_c / Jc) * J_ratio ** (n_value - 1.0)
    rho = max(rho, rho_floor)

    # Cap at copper resistivity (normal-state bound)
    rho_cu = rho_copper_python(T)
    return min(rho, rho_cu)


# ODE right-hand side
def rhs(
    t: float,
    T_vec: np.ndarray,
    params: SimulationParams,
    n_value: float,
) -> np.ndarray:
    """Compute dT/dt for each turn.

    Args:
        t: Current time [s].
        T_vec: Temperature of each turn [K], shape (n_turns,).
        params: Simulation parameters.
        n_value: Current E-J power law exponent (may be ramped).

    Returns:
        dT/dt for each turn [K/s], shape (n_turns,).
    """
    g = params.geometry
    m = params.material
    env = params.environment
    n = g.n_turns

    # Transport current with linear ramp
    I = params.I_transport * min(t / params.t_ramp, 1.0)

    # Current density in homogenized tape (same as FEA: J = I / A_tape)
    A_tape = g.tape_width * g.tape_thickness
    J = I / A_tape

    # Magnetic field at each turn
    B = self_field_B(I, params)

    # Tape geometry for surface/volume ratios
    tape_pitch = g.tape_width + g.insulation_thickness
    # Approximate tape perimeter per unit azimuthal length (2D cross-section)
    # The tape is a thin rectangle: width x thickness
    # For a single tape, cooling surface = outer perimeter * 2*pi*r (azimuthal)
    # Volume = width * thickness * 2*pi*r
    # S/V ratio for radiation: only outermost/innermost turns radiate
    # For simplicity: radiation from top+bottom faces of each tape
    S_over_V_rad = 2.0 / g.tape_thickness  # top + bottom faces

    # Contact cooling: only innermost turn contacts the cold finger
    S_over_V_contact = 1.0 / g.tape_thickness  # one face

    dTdt = np.zeros(n)

    for i in range(n):
        Ti = T_vec[i]

        # --- Joule heating ---
        rho = _rho_ej(Ti, B[i], J, n_value, params)
        Q_joule = rho * J**2  # [W/m^3]

        # --- Radiation cooling ---
        # Only outermost turn (last) and innermost turn (first) have
        # exposed surfaces for radiation. Interior turns are shielded.
        if i == 0 or i == n - 1:
            Q_rad = (
                env.emissivity * env.sigma_sb * (Ti**4 - env.T_env**4) * S_over_V_rad
            )
        else:
            Q_rad = 0.0

        # --- Contact cooling (cold finger on innermost turn only) ---
        if i == 0:
            Q_contact = env.h_contact * (Ti - env.T_sink) * S_over_V_contact
        else:
            Q_contact = 0.0

        # --- Inter-turn conduction ---
        # k_eff * (T_{i-1} + T_{i+1} - 2*T_i) / delta^2
        k_eff = _k_tape(Ti, params)
        Q_coupling = 0.0
        if i > 0:
            Q_coupling += k_eff * (T_vec[i - 1] - Ti) / tape_pitch**2
        if i < n - 1:
            Q_coupling += k_eff * (T_vec[i + 1] - Ti) / tape_pitch**2

        # --- Energy balance ---
        rhoCp = _rhoCp_tape(Ti, params)
        dTdt[i] = (Q_joule - Q_rad - Q_contact + Q_coupling) / rhoCp

    return dTdt


# Quench detection events for solve_ivp
def _make_quench_event(params: SimulationParams):
    """Create a terminal event that fires when any turn exceeds T_c."""

    def event(t, T_vec):
        return params.material.T_c - np.max(T_vec)

    event.terminal = True
    event.direction = -1
    return event


# Main driver
@dataclass
class AnalyticalResult:
    """Results from the analytical (lumped) simulation."""

    t: np.ndarray  # Time points [s]
    T: np.ndarray  # Temperature array, shape (n_turns, n_times)
    T_max: np.ndarray  # Max temperature across turns at each time
    Q_joule: np.ndarray  # Total Joule heating [W/m^3] per turn at each time
    V_normal: np.ndarray  # Normal-zone voltage estimate at each time
    I: np.ndarray  # Transport current at each time
    quench_detected: bool
    quench_time: float | None
    quench_reason: str


def run_analytical(params: SimulationParams) -> AnalyticalResult:
    """Run the lumped analytical model.

    Solves the per-turn thermal ODE system using scipy's solve_ivp (BDF method
    for stiff E-J power law).
    """
    g = params.geometry
    m = params.material
    n = g.n_turns

    logger.info("Starting analytical (lumped) model")
    logger.info(
        "  %d turns, I=%.1f A, t_end=%.3f s", n, params.I_transport, params.t_end
    )

    # N-value ramping: ramp from n_ramp_start to n_value over t_ramp_n seconds
    # Map the n_ramp_steps to a time duration (use same dt as FEA initial)
    t_ramp_n = params.n_ramp_steps * params.dt  # time over which n ramps

    def n_value_at(t: float) -> float:
        if t < t_ramp_n:
            frac = t / t_ramp_n
            return params.n_ramp_start + frac * (m.n_value - params.n_ramp_start)
        return m.n_value

    # Wrap RHS with n-value ramping
    def rhs_wrapper(t, T_vec):
        return rhs(t, T_vec, params, n_value_at(t))

    # Initial conditions: all turns at T_init
    T0 = np.full(n, params.environment.T_init)

    # Dense output times for CSV
    t_eval = np.linspace(
        0, params.t_end, min(5000, max(1000, int(params.t_end / params.dt)))
    )

    # Solve
    quench_event = _make_quench_event(params)
    sol = solve_ivp(
        rhs_wrapper,
        (0.0, params.t_end),
        T0,
        method="BDF",
        t_eval=t_eval,
        events=quench_event,
        rtol=1e-6,
        atol=1e-8,
        max_step=params.dt_max,
    )

    if not sol.success and sol.status != 1:  # status=1 means terminated by event
        logger.warning("solve_ivp failed: %s", sol.message)

    t_out = sol.t
    T_out = sol.y  # shape (n_turns, n_times)
    T_max_out = np.max(T_out, axis=0)
    n_times = len(t_out)

    # Compute derived quantities at each output time
    Q_joule_out = np.zeros((n, n_times))
    V_normal_out = np.zeros(n_times)
    I_out = np.zeros(n_times)

    for k in range(n_times):
        tk = t_out[k]
        nv = n_value_at(tk)
        Ik = params.I_transport * min(tk / params.t_ramp, 1.0)
        I_out[k] = Ik

        A_tape = g.tape_width * g.tape_thickness
        Jk = Ik / A_tape
        Bk = self_field_B(Ik, params)

        V_total = 0.0
        for i in range(n):
            Ti = T_out[i, k]
            rho = _rho_ej(Ti, Bk[i], Jk, nv, params)
            Q_joule_out[i, k] = rho * Jk**2

            # Voltage contribution: V = E * l = rho * J * (2*pi*r_i)
            r_i = g.tape_centers_r[i]
            V_total += rho * Jk * 2.0 * math.pi * r_i

        V_normal_out[k] = V_total

    # Quench detection
    quench_detected = len(sol.t_events[0]) > 0
    quench_time = float(sol.t_events[0][0]) if quench_detected else None
    quench_reason = f"T_max exceeded T_c={m.T_c} K" if quench_detected else ""

    # Also check dT/dt criterion (post-hoc)
    if not quench_detected and n_times > 1:
        for k in range(1, n_times):
            dt_k = t_out[k] - t_out[k - 1]
            if dt_k > 0:
                dTdt_max = np.max(np.abs(T_out[:, k] - T_out[:, k - 1]) / dt_k)
                if (
                    dTdt_max > params.quench_dTdt_threshold
                    and T_max_out[k] > params.environment.T_init + 5.0
                ):
                    quench_detected = True
                    quench_time = float(t_out[k])
                    quench_reason = f"dT/dt_max={dTdt_max:.1f} K/s exceeded threshold"
                    break

    logger.info("Analytical model completed: %d time points", n_times)
    if quench_detected:
        logger.info("  QUENCH at t=%.4e s: %s", quench_time, quench_reason)
    else:
        logger.info("  No quench. Final T_max=%.2f K", T_max_out[-1])

    return AnalyticalResult(
        t=t_out,
        T=T_out,
        T_max=T_max_out,
        Q_joule=Q_joule_out,
        V_normal=V_normal_out,
        I=I_out,
        quench_detected=quench_detected,
        quench_time=quench_time,
        quench_reason=quench_reason,
    )


# Output
def write_results(
    result: AnalyticalResult, output_dir: str, params: SimulationParams
) -> None:
    """Write analytical results to CSV and summary file."""
    output_path = Path(output_dir)
    os.makedirs(output_path, exist_ok=True)

    # Timeseries CSV (same columns as FEA for comparison)
    csv_path = output_path / "timeseries.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["t", "dt", "T_max", "dTdt_max", "V_normal", "I_measured", "I_target"]
        )
        for k in range(len(result.t)):
            dt_k = result.t[k] - result.t[k - 1] if k > 0 else 0.0
            dTdt_max = 0.0
            if k > 0 and dt_k > 0:
                dTdt_max = float(
                    np.max(np.abs(result.T[:, k] - result.T[:, k - 1]) / dt_k)
                )
            writer.writerow(
                [
                    f"{result.t[k]:.6e}",
                    f"{dt_k:.6e}",
                    f"{result.T_max[k]:.4f}",
                    f"{dTdt_max:.4f}",
                    f"{result.V_normal[k]:.6e}",
                    f"{result.I[k]:.4f}",
                    f"{result.I[k]:.4f}",  # I_measured = I_target (no penalty constraint)
                ]
            )
    logger.info("Timeseries written to %s (%d rows)", csv_path, len(result.t))

    # Per-turn temperature CSV
    turn_csv_path = output_path / "turn_temperatures.csv"
    with open(turn_csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["t"] + [f"T_turn_{i}" for i in range(result.T.shape[0])]
        writer.writerow(header)
        for k in range(len(result.t)):
            row = [f"{result.t[k]:.6e}"] + [
                f"{result.T[i, k]:.4f}" for i in range(result.T.shape[0])
            ]
            writer.writerow(row)
    logger.info("Per-turn temperatures written to %s", turn_csv_path)

    # Summary
    summary_path = output_path / "analytical_summary.txt"
    with open(summary_path, "w") as f:
        f.write("YBCO Pancake Coil - Analytical (Lumped) Model Summary\n")
        f.write("=" * 55 + "\n\n")
        f.write(f"Transport current: {params.I_transport:.1f} A\n")
        f.write(f"N turns: {params.geometry.n_turns}\n")
        f.write(f"Initial temperature: {params.environment.T_init:.1f} K\n")
        f.write(f"T_c: {params.material.T_c:.1f} K\n")
        f.write(f"N-value: {params.material.n_value:.1f}\n\n")
        f.write(f"Simulation end time: {result.t[-1]:.4e} s\n")
        f.write(f"Output time points: {len(result.t)}\n\n")
        if result.quench_detected:
            f.write("QUENCH DETECTED\n")
            f.write(f"  Time: {result.quench_time:.4e} s\n")
            f.write(f"  Reason: {result.quench_reason}\n")
        else:
            f.write("No quench detected.\n")
        f.write(f"  Final T_max: {result.T_max[-1]:.2f} K\n")
        f.write(f"  Final V_normal: {result.V_normal[-1]:.4e} V\n")
    logger.info("Summary written to %s", summary_path)


# Plotting
def plot_analytical(result: AnalyticalResult, output_dir: str, params: SimulationParams) -> None:
    """Generate plots matching the FEA postprocess style."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path = Path(output_dir)
    t_ms = result.t * 1e3

    # --- 4-panel timeseries (mirrors postprocess.plot_timeseries) ---
    fig, axes = plt.subplots(4, 1, figsize=(8, 10), sharex=True)

    # Panel 1: T_max
    ax = axes[0]
    ax.plot(t_ms, result.T_max, "r-", linewidth=1.5)
    ax.axhline(
        params.material.T_c, color="k", linestyle="--", linewidth=0.8,
        label=f"$T_c$ = {params.material.T_c:.0f} K",
    )
    ax.set_ylabel("$T_{\\mathrm{max}}$ [K]")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 2: V_normal
    ax = axes[1]
    ax.plot(t_ms, result.V_normal * 1e3, "b-", linewidth=1.5)
    V_th = params.quench_voltage_threshold
    ax.axhline(
        V_th * 1e3, color="k", linestyle="--", linewidth=0.8,
        label=f"$V_{{th}}$ = {V_th*1e3:.1f} mV",
    )
    ax.set_ylabel("$V_{\\mathrm{normal}}$ [mV]")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 3: Transport current
    ax = axes[2]
    ax.plot(t_ms, result.I, "g-", linewidth=1.5, label="Current")
    ax.set_ylabel("$I$ [A]")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 4: dT/dt
    ax = axes[3]
    dTdt_max = np.zeros(len(result.t))
    for k in range(1, len(result.t)):
        dt_k = result.t[k] - result.t[k - 1]
        if dt_k > 0:
            dTdt_max[k] = float(
                np.max(np.abs(result.T[:, k] - result.T[:, k - 1]) / dt_k)
            )
    ax.plot(t_ms, dTdt_max, "m-", linewidth=1.5)
    ax.set_ylabel("$\\mathrm{d}T/\\mathrm{d}t_{\\mathrm{max}}$ [K/s]")
    ax.set_xlabel("Time [ms]")
    ax.grid(True, alpha=0.3)

    if result.quench_detected and result.quench_time is not None:
        for a in axes:
            a.axvline(
                result.quench_time * 1e3, color="red", linestyle=":", linewidth=1.0, alpha=0.7,
            )

    fig.suptitle("Analytical Model — Time Series", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path / "timeseries.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info("Time-series plot saved to %s", output_path / "timeseries.png")

    # --- Per-turn temperature evolution ---
    fig, ax = plt.subplots(figsize=(8, 5))
    n_turns = result.T.shape[0]
    cmap = plt.get_cmap("coolwarm", n_turns)
    for i in range(n_turns):
        ax.plot(t_ms, result.T[i, :], color=cmap(i), linewidth=0.8, label=f"Turn {i}")
    ax.axhline(params.material.T_c, color="k", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Time [ms]")
    ax.set_ylabel("Temperature [K]")
    ax.set_title("Per-Turn Temperature Evolution")
    ax.grid(True, alpha=0.3)
    if n_turns <= 10:
        ax.legend(fontsize=7, ncol=2)
    else:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, n_turns - 1))
        fig.colorbar(sm, ax=ax, label="Turn index")
    fig.tight_layout()
    fig.savefig(output_path / "turn_temperatures.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info("Per-turn plot saved to %s", output_path / "turn_temperatures.png")
