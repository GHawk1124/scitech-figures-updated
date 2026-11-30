"""Plain-Python material properties extracted verbatim from ybco/materials.py (UFL/dolfinx versions dropped)."""

from __future__ import annotations

from ybco_model.parameters import MaterialParams

def J_c_python(T: float, B: float, params: MaterialParams) -> float:
    """Python callable version of J_c for post-processing."""
    temp_factor = max(0.0, 1.0 - T / params.T_c)
    field_factor = (params.B_0 / (params.B_0 + abs(B))) ** params.alpha
    return params.J_c0 * temp_factor * field_factor


def rho_copper_python(T: float) -> float:
    """Python callable copper resistivity [Ohm·m]."""
    return 1.55e-10 + (1.55e-8 - 1.55e-10) * T / 273.0


def C_p_ybco_python(T: float) -> float:
    """Python callable YBCO specific heat [J/kg/K]."""
    if T < 40.0:
        return max(0.5 * (T / 10.0) ** 3, 0.1)
    elif T < 85.0:
        return 50.0 + 2.5 * (T - 40.0)
    elif T < 95.0:
        return 160.0 + 20.0 * (T - 85.0)
    else:
        return 200.0


def k_ybco_python(T: float) -> float:
    """Python callable YBCO thermal conductivity [W/m/K]."""
    k_base = 3.0
    k_peak_val = 12.0
    if T < 10.0:
        return k_base
    elif T < 45.0:
        return max(k_base + k_peak_val * (T - 10.0) / 35.0, k_base)
    elif T < 100.0:
        return max(k_base + k_peak_val * (100.0 - T) / 55.0, k_base)
    else:
        return k_base


def C_p_copper_python(T: float) -> float:
    """Python callable copper specific heat [J/kg/K]."""
    if T < 30.0:
        return max(0.1 * T**2, 0.1)
    elif T < 100.0:
        return 95.0 + (250.0 - 95.0) * (T - 30.0) / 70.0
    else:
        return 250.0 + 0.65 * (T - 100.0)


def k_copper_python(T: float) -> float:
    """Python callable copper thermal conductivity [W/m/K]."""
    if T < 20.0:
        return max(100.0 * T, 1.0)
    elif T < 77.0:
        return 2000.0 - (2000.0 - 550.0) * (T - 20.0) / 57.0
    elif T < 300.0:
        return 550.0 - (550.0 - 400.0) * (T - 77.0) / 223.0
    else:
        return 400.0

