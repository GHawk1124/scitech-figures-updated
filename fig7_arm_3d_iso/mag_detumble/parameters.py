from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# --- Constants ---
MU0_OVER_4PI = 1e-7  # T*m/A


def _default_sat_position() -> np.ndarray:
    return np.array([2.2, 0.0, 1.0], dtype=np.float64)


def _default_sat_inertia_diag() -> np.ndarray:
    return np.array([0.9, 0.8, 1.1], dtype=np.float64)


def _default_sat_mag_suscept_diag() -> np.ndarray:
    return np.array([3000.0, 3000.0, 2500.0], dtype=np.float64)


def _default_link_lengths() -> np.ndarray:
    return np.array([0.8, 0.9, 0.9], dtype=np.float64)


def _default_joint_limits() -> np.ndarray:
    return np.array(
        [
            [-np.pi, np.pi],
            [-np.pi / 2.0, np.pi / 2.0],
            [-np.pi / 2.0, np.pi / 2.0],
        ],
        dtype=np.float64,
    )


def _default_home_q() -> np.ndarray:
    # q0=π/2 rotates the arm 90° away from the satellite (which is near azimuth=0)
    # so the arm starts clearly outside the keep-out sphere
    return np.array([np.pi / 2, 0.35, -0.7], dtype=np.float64)


def _default_magnet_dipole() -> np.ndarray:
    return np.array([0.0, 0.0, 4200.0], dtype=np.float64)


@dataclass
class DetumbleConfig:
    """All tunable parameters for the magnetic detumbling environment."""

    # Satellite
    sat_position: np.ndarray = field(default_factory=_default_sat_position)
    sat_inertia_diag: np.ndarray = field(default_factory=_default_sat_inertia_diag)
    sat_mag_suscept_diag: np.ndarray = field(default_factory=_default_sat_mag_suscept_diag)
    initial_omega_range: float = 3.0
    sat_radius: float = 0.25
    sat_height: float = 0.6
    safety_margin: float = 0.5

    # Robot arm
    link_lengths: np.ndarray = field(default_factory=_default_link_lengths)
    joint_limits: np.ndarray = field(default_factory=_default_joint_limits)
    home_q: np.ndarray = field(default_factory=_default_home_q)
    action_scale: float = 0.12

    # Magnet / Coil
    magnet_dipole: np.ndarray = field(default_factory=_default_magnet_dipole)
    coil_turns: int = 200
    coil_area: float = 0.005  # m² (≈8cm diameter loop)
    coil_resistance: float = 2.0  # Ω

    # Simulation
    dt: float = 1.0
    max_steps: int = 2000

    # Reward tuning
    reward_alignment_weight: float = 0.01
    reward_distance_weight: float = 0.001
    termination_omega: float = 0.08


# --- Physics functions ---


def dipole_field(
    dipole: np.ndarray,
    source_pos: np.ndarray,
    target_pos: np.ndarray,
    min_distance: float = 0.0,
) -> np.ndarray:
    """Dipole B-field. B = (mu0/4pi) / r^3 * [3(m . r_hat) r_hat - m]"""
    r_vec = target_pos - source_pos
    r = max(np.linalg.norm(r_vec), min_distance)
    r_hat = r_vec / r
    return (MU0_OVER_4PI / (r**3)) * (3.0 * np.dot(dipole, r_hat) * r_hat - dipole)


def induced_torque(
    omega: np.ndarray, B: np.ndarray, suscept_tensor: np.ndarray
) -> np.ndarray:
    """Eddy-current braking torque. tau = (chi @ (omega x B)) x B"""
    induced_dipole = suscept_tensor @ np.cross(omega, B)
    return np.cross(induced_dipole, B)


def rotational_energy(omega: np.ndarray, inertia: np.ndarray) -> float:
    """Rotational kinetic energy. E = 0.5 * omega^T @ I @ omega"""
    return float(0.5 * omega.T @ inertia @ omega)


def coil_power(dipole_strength: float, turns: int, area: float, resistance: float) -> float:
    """Coil power draw in watts. P = (m / (n * A))^2 * R"""
    current = dipole_strength / (turns * area)
    return current**2 * resistance


def coil_energy(power: float, dt: float) -> float:
    """Energy increment in joules. dE = P * dt"""
    return power * dt


def rodrigues_rotation(omega: np.ndarray, dt: float) -> np.ndarray:
    """Rotation matrix from angular velocity. R = I + sin(a)*K + (1-cos(a))*K^2"""
    theta_vec = omega * dt
    angle = np.linalg.norm(theta_vec)
    if angle <= 1e-12:
        return np.eye(3, dtype=np.float64)
    axis = theta_vec / angle
    K = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def keep_out_radius(sat_radius: float, sat_height: float, safety_margin: float) -> float:
    """Bounding sphere radius. r = sqrt(r_sat^2 + (h/2)^2) + margin"""
    bounding_r = np.sqrt(sat_radius**2 + (sat_height / 2.0) ** 2)
    return bounding_r + safety_margin


def nutation_angle(omega: np.ndarray) -> float:
    """Nutation angle in degrees. alpha = arccos(omega_z / |omega|)"""
    omega_mag = np.linalg.norm(omega)
    return float(np.degrees(np.arccos(np.clip(omega[2] / (omega_mag + 1e-9), -1.0, 1.0))))
