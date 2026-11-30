# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "scipy>=1.11",
# ]
# ///
"""Fig. 6: maximum safe YBCO coil current vs. operating temperature.

Re-implementation of the `sweep_temperature` / `plot_sweep` path from
~/dev/ybco/src/ybco/sweep.py, using the same analytical per-turn thermal ODE
model (ybco_model/, copied from the ybco repo), with:
  * a fine current grid (default 50 A steps) scanned upward until quench,
  * a high ceiling (default 6000 A) so no temperature is clipped,
  * a legend separating the max-safe-current curve from J_c(T)/J_c(77 K),
  * extra right-hand margin so point labels don't collide with the twin axis.

Critical-current basis (--jc-basis):
  ybco  (default, corrected) J_c0 = 3e10 A/m^2 is taken as the 77 K, 0 T value in
        the 1 um YBCO layer, as the ybco/parameters.py comment states. The model
        compares the whole-tape current density I/(w*t_tape) against J_c, so J_c is
        converted to an engineering value: J_c0 * (t_ybco/t_tape) / (1 - 77/T_c).
        This gives I_c(77 K, 0 T) = 120 A for a 4 mm tape, a realistic value.
  tape  (original) J_c0 used as-is against the whole-tape current density, with
        the (1 - T/T_c) factor applied from 0 K. This gives I_c(77 K, 0 T) = 1,960 A,
        about 16x a real 4 mm tape. This reproduces the figure in the draft paper.

Usage:
  uv run gen_quench_boundary.py                         # corrected J_c, coil as modelled
  uv run gen_quench_boundary.py --full-scale            # corrected J_c, m = 4,200 A*m^2 coil
  uv run gen_quench_boundary.py --jc-basis tape ...     # original (draft-paper) J_c basis
"""

from __future__ import annotations

import argparse
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ybco_model.analytical import run_analytical  # noqa: E402
from ybco_model.parameters import CoilGeometry, MaterialParams, SimulationParams, SpaceEnvironment  # noqa: E402

OUT = Path(__file__).resolve().parent / "output"
T_C = 92.0
MARGIN_K = 2.0  # same "2 K margin" safety criterion as sweep.py


def dipole_moment(geom: CoilGeometry, current: float) -> float:
    r = np.asarray(geom.tape_centers_r)
    return float(current * np.sum(np.pi * r**2))


def full_scale_r_inner(target_m: float = 4200.0, current: float = 800.0, n_turns: int = 20) -> float:
    """Inner radius at which the 20-turn pancake reaches target_m at `current` (bisection)."""
    lo, hi = 0.0, 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if dipole_moment(CoilGeometry(r_inner=mid, n_turns=n_turns), current) < target_m:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def material_for(jc_basis: str) -> MaterialParams:
    base = MaterialParams()
    if jc_basis == "tape":
        return base
    g = CoilGeometry()
    jc0_eng = base.J_c0 * (g.ybco_thickness / g.tape_thickness) / (1.0 - 77.0 / base.T_c)
    return MaterialParams(J_c0=jc0_eng)


def is_safe(T0: float, current: float, r_inner: float, t_end: float, jc_basis: str) -> bool:
    params = SimulationParams(
        material=material_for(jc_basis),
        geometry=CoilGeometry(r_inner=r_inner, n_turns=20),
        environment=SpaceEnvironment(T_init=T0, h_contact=0.0),
        I_transport=float(current),
        t_end=t_end,
        dt=1e-3,
        dt_max=0.01,
    )
    r = run_analytical(params)
    return (not r.quench_detected) and float(r.T_max[-1]) < T_C - MARGIN_K


def scan_temperature(args: tuple) -> tuple[float, float, float | None]:
    """Step current upward from `step` until the first unsafe point. Returns (T0, I_safe, I_quench)."""
    T0, step, ceiling, r_inner, t_end, jc_basis = args
    last_safe = 0.0
    for current in np.arange(step, ceiling + step / 2, step):
        if is_safe(T0, current, r_inner, t_end, jc_basis):
            last_safe = float(current)
        else:
            return T0, last_safe, float(current)
    return T0, last_safe, None  # never quenched below ceiling


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jc-basis", choices=["ybco", "tape"], default="ybco",
                    help="critical-current basis (see module docstring); default ybco (corrected)")
    ap.add_argument("--step", type=float, default=None,
                    help="current increment [A] (default 50 for tape basis, 5 for ybco basis)")
    ap.add_argument("--ceiling", type=float, default=6000.0, help="highest current tried [A] (default 6000)")
    ap.add_argument("--temps", type=float, nargs="+", default=[20, 30, 40, 50, 60, 77])
    ap.add_argument("--t-end", type=float, default=5.0, help="simulated hold time per run [s] (sweep.py used 5)")
    ap.add_argument("--full-scale", action="store_true",
                    help="use the r_inner that gives 4,200 A*m^2 at 800 A instead of the modelled 20 mm")
    args = ap.parse_args()
    if args.step is None:
        args.step = 50.0 if args.jc_basis == "tape" else 5.0
    logging.basicConfig(level=logging.WARNING)

    r_inner = full_scale_r_inner() if args.full_scale else CoilGeometry().r_inner
    geom = CoilGeometry(r_inner=r_inner, n_turns=20)
    m800 = dipole_moment(geom, 800.0)
    tag = ("full_scale" if args.full_scale else "as_modelled") + f"_jc-{args.jc_basis}"
    print(f"J_c basis: {args.jc_basis}")
    print(f"Geometry: r_inner = {geom.r_inner*1e3:.1f} mm, r_outer = {geom.r_outer*1e3:.1f} mm, "
          f"20 turns, m(800 A) = {m800:,.0f} A*m^2")

    jobs = [(float(T0), args.step, args.ceiling, r_inner, args.t_end, args.jc_basis) for T0 in args.temps]
    with ProcessPoolExecutor() as ex:
        results = sorted(ex.map(scan_temperature, jobs))

    temps = np.array([r[0] for r in results])
    i_safe = np.array([r[1] for r in results])

    OUT.mkdir(parents=True, exist_ok=True)
    table = OUT / f"quench_boundary_{tag}.txt"
    with table.open("w") as f:
        f.write(f"# r_inner = {geom.r_inner*1e3:.2f} mm, r_outer = {geom.r_outer*1e3:.2f} mm, "
                f"m(800 A) = {m800:.1f} A*m^2, J_c basis = {args.jc_basis}, step = {args.step:g} A, "
                f"t_end = {args.t_end:g} s\n")
        f.write("# T_init[K]  max_safe_I[A]  first_unsafe_I[A]\n")
        for T0, Is, Iq in results:
            f.write(f"{T0:10.1f}  {Is:13.0f}  {('>' + format(args.ceiling, '.0f')) if Iq is None else format(Iq, '.0f'):>17}\n")
    print(table.read_text())

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(7.5, 5))
    h1, = ax.plot(temps, i_safe, "ko-", linewidth=2, markersize=7, label="Max safe current")
    for T0, Imax in zip(temps, i_safe):
        ax.annotate(f"{Imax:,.0f} A", (T0, Imax), textcoords="offset points",
                    xytext=(7, 5), fontsize=9)
    ax.set_xlabel("Operating Temperature [K]")
    ax.set_ylabel("Maximum Safe Current [A]")
    ax.set_title(f"Quench Boundary vs. Operating Temperature ({MARGIN_K:.0f} K margin)")
    ax.grid(True, alpha=0.3)
    span = temps.max() - temps.min()
    ax.set_xlim(temps.min() - 0.05 * span, temps.max() + 0.15 * span)  # room for the 77 K label
    ax.set_ylim(0, i_safe.max() * 1.15)

    ax2 = ax.twinx()
    T_ref = np.linspace(temps.min(), temps.max(), 200)
    jc_ratio = np.maximum(0.0, 1.0 - T_ref / T_C) / (1.0 - 77.0 / T_C)
    h2, = ax2.plot(T_ref, jc_ratio, "b--", alpha=0.5, linewidth=1.2,
                   label=r"$J_c(T)/J_c(77\,\mathrm{K})$")
    ax2.set_ylabel(r"$J_c(T)/J_c(77\,\mathrm{K})$", color="blue", alpha=0.7)
    ax2.tick_params(axis="y", labelcolor="blue")
    ax2.set_ylim(0, jc_ratio.max() * 1.15)

    ax.legend(handles=[h1, h2], loc="upper right", fontsize=9, framealpha=0.9)
    fig.tight_layout()
    png = OUT / f"quench_boundary_{tag}.png"
    fig.savefig(png, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {png}")


if __name__ == "__main__":
    main()
