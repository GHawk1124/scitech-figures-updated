"""Physical parameters, geometry, and environment constants for YBCO pancake coil simulation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class CoilGeometry:
    """Geometry of the pancake coil cross-section in the r-z plane."""

    r_inner: float = 0.020  # Inner winding radius [m]
    tape_width: float = 0.004  # Tape width in radial direction [m]
    tape_thickness: float = 1e-4  # Total tape thickness (YBCO+substrate+stabilizer) [m]
    ybco_thickness: float = 1e-6  # YBCO superconductor layer thickness [m]
    copper_stabilizer_thickness: float = 2e-5  # Copper stabilizer thickness [m]
    hastelloy_thickness: float = 5e-5  # Hastelloy substrate thickness [m]
    insulation_thickness: float = 5e-5  # Turn-to-turn insulation [m]
    n_turns: int = 20  # Number of turns in the pancake

    # Copper lead dimensions
    lead_width: float = 0.004  # Radial extent of copper leads [m]
    lead_thickness: float = 5e-4  # Axial extent of copper leads [m]

    # Air domain extent (multiple of coil outer radius)
    air_factor: float = 5.0
    r_min_air: float = 1e-3  # Minimum r for air domain to avoid axis singularity [m]

    @property
    def r_outer(self) -> float:
        """Outer winding radius [m]."""
        return self.r_inner + self.n_turns * (self.tape_width + self.insulation_thickness) - self.insulation_thickness

    @property
    def tape_centers_r(self) -> list[float]:
        """Radial center positions of each tape turn."""
        return [
            self.r_inner + i * (self.tape_width + self.insulation_thickness) + self.tape_width / 2
            for i in range(self.n_turns)
        ]


@dataclass(frozen=True)
class MaterialParams:
    """YBCO and conductor material parameters."""

    # Critical properties
    T_c: float = 92.0  # Critical temperature [K]
    J_c0: float = 3e10  # Critical current density at 0T, 77K [A/m^2]
    B_0: float = 0.1  # Kim model characteristic field [T]
    alpha: float = 0.7  # Kim model field exponent
    n_value: float = 25.0  # E-J power law exponent (sharp transition)
    E_c: float = 1e-4  # Critical electric field criterion [V/m] (= 1 μV/cm)

    # Mass densities [kg/m^3]
    rho_m_ybco: float = 6300.0
    rho_m_copper: float = 8960.0
    rho_m_hastelloy: float = 8890.0
    rho_m_insulation: float = 1400.0

    # Hastelloy thermal properties (simplified, T-independent)
    C_p_hastelloy: float = 450.0  # Specific heat [J/kg/K]
    k_hastelloy: float = 10.0  # Thermal conductivity [W/m/K]

    # Copper RRR (residual resistivity ratio) — affects low-T thermal/electrical properties
    copper_rrr: float = 100.0

    # Electromagnetic
    mu_0: float = 4e-7 * math.pi  # Vacuum permeability [H/m]

    # Resistivity of non-SC regions [Ohm·m]
    rho_insulation: float = 1e10  # Effectively infinite
    rho_air: float = 1e10  # Effectively infinite


@dataclass(frozen=True)
class SpaceEnvironment:
    """Space thermal environment parameters."""

    T_env: float = 4.0  # Deep space background temperature [K]
    T_init: float = 77.0  # Initial coil temperature [K] (LN2 pre-cool or cryo)
    emissivity: float = 0.3  # Coil housing surface emissivity
    sigma_sb: float = 5.67e-8  # Stefan-Boltzmann constant [W/m^2/K^4]

    # Conductive heat sink (cold finger / cryocooler)
    h_contact: float = 50.0  # Contact conductance [W/m^2/K]
    T_sink: float = 30.0  # Heat sink temperature [K]


@dataclass(frozen=True)
class SimulationParams:
    """Top-level simulation configuration."""

    geometry: CoilGeometry = field(default_factory=CoilGeometry)
    material: MaterialParams = field(default_factory=MaterialParams)
    environment: SpaceEnvironment = field(default_factory=SpaceEnvironment)

    # Transport current
    I_transport: float = 100.0  # Operating transport current [A]
    t_ramp: float = 0.01  # Current ramp time [s]

    # Time stepping
    dt: float = 1e-4  # Initial timestep [s]
    dt_min: float = 1e-6  # Minimum timestep near quench [s]
    dt_max: float = 1e-3  # Maximum timestep [s]
    t_end: float = 1.0  # Simulation end time [s]

    # Solver
    n_ramp_start: float = 5.0  # Initial n-value for ramping strategy
    n_ramp_steps: int = 20  # Steps to ramp n from n_ramp_start to material.n_value

    # Coupling
    max_sub_iterations: int = 5  # Max staggered sub-iterations per timestep
    sub_iteration_tol: float = 1e-3  # Temperature convergence tolerance for sub-iterations [K]

    # Quench detection
    quench_T_threshold: float = 92.0  # Temperature threshold [K] (= T_c)
    quench_dTdt_threshold: float = 1e4  # dT/dt threshold [K/s]
    quench_voltage_threshold: float = 1e-3  # Normal zone voltage threshold [V]

    # Mesh
    mesh_size_hts: float = 2e-5  # Element size in HTS tapes [m]
    mesh_size_air: float = 1e-3  # Element size in far-field air [m]

    # Output
    output_dir: str = "results"
    output_every: int = 10  # Write XDMF every N timesteps
