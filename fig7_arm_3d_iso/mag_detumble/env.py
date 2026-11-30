from __future__ import annotations

import gymnasium as gym
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from gymnasium import spaces

from .parameters import (
    DetumbleConfig,
    dipole_field,
    induced_torque,
    rotational_energy,
    coil_power,
    coil_energy,
    rodrigues_rotation,
    keep_out_radius,
    nutation_angle,
)


class DetumbleEnv(gym.Env):
    """Lightweight 3-DOF boom + magnetic detumbling environment."""

    metadata = {"render_modes": ["human"], "render_fps": 10}

    def __init__(self, config: DetumbleConfig | None = None, render_mode: str | None = None):
        super().__init__()
        if render_mode not in (None, "human"):
            raise ValueError(f"Unsupported render_mode: {render_mode}")

        if config is None:
            config = DetumbleConfig()
        self.config = config

        self.render_mode = render_mode
        self.dt = float(config.dt)
        self.max_steps = int(config.max_steps)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        # obs: [sat_omega (3), boom_pos (3), B_at_sat (3)]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(9,), dtype=np.float32
        )

        # Robot arm parameters
        self.link_lengths = config.link_lengths.copy()
        self.joint_limits = config.joint_limits.copy()
        self.home_q = config.home_q.copy()
        self.q = self.home_q.copy()

        # Satellite / magnetic model parameters
        self.sat_pos = config.sat_position.copy()
        self.sat_inertia = np.diag(config.sat_inertia_diag).astype(np.float64)
        self.sat_mag_tensor = np.diag(config.sat_mag_suscept_diag).astype(np.float64)
        self.magnet_strength = float(np.linalg.norm(config.magnet_dipole))

        self.keep_out_radius = keep_out_radius(
            config.sat_radius, config.sat_height, config.safety_margin
        )

        self.elbow_up = False

        self.current_step = 0
        self.sat_omega = np.zeros(3, dtype=np.float64)
        self.sat_rotation = np.eye(3, dtype=np.float64)
        self.prev_energy = 0.0
        self.dipole_vec = np.array([0.0, 0.0, self.magnet_strength])
        self.B_at_sat = np.zeros(3, dtype=np.float64)

        self.history_energy: list[float] = []
        self.history_alpha: list[float] = []
        self.history_coil_power: list[float] = []
        self.cumulative_coil_energy = 0.0

        self.fig = None
        self.ax3d = None
        self.ax_alpha = None
        self.ax_energy = None
        self.ax_coil = None
        self.frame_dir: str | None = None
        self._frame_idx: int = 0

    def print_params(self, label: str = "Environment") -> None:
        """Print key simulation parameters to stdout."""
        cfg = self.config
        omega = self.sat_omega
        omega_mag = float(np.linalg.norm(omega))
        energy = rotational_energy(omega, self.sat_inertia)
        print(f"\n{'=' * 50}")
        print(f"  {label}")
        print(f"{'=' * 50}")
        print(f"  Satellite inertia diag : {cfg.sat_inertia_diag} kg·m²")
        print(f"  Magnetic suscept. diag : {cfg.sat_mag_suscept_diag}")
        print(f"  Satellite position     : {cfg.sat_position} m")
        print(f"  Satellite radius/height: {cfg.sat_radius} / {cfg.sat_height} m")
        print(f"  Keep-out radius        : {self.keep_out_radius:.3f} m")
        print(f"  Initial ω              : [{omega[0]:+.3f}, {omega[1]:+.3f}, {omega[2]:+.3f}] rad/s")
        print(f"  Initial |ω|            : {omega_mag:.3f} rad/s")
        print(f"  Initial rot. energy    : {energy:.3f} J")
        print(f"  Magnet strength        : {self.magnet_strength:.0f} A·m²")
        print(f"  Coil: {cfg.coil_turns} turns, {cfg.coil_area:.4f} m², {cfg.coil_resistance:.1f} Ω")
        coil_current = self.magnet_strength / (cfg.coil_turns * cfg.coil_area)
        print(f"  Coil current (steady)  : {coil_current:.1f} A")
        print(f"  Coil power (steady)    : {coil_current**2 * cfg.coil_resistance:.1f} W")
        print(f"  dt={cfg.dt}s, max_steps={cfg.max_steps}")
        print(f"{'=' * 50}\n")

    def _forward_kinematics(self, q: np.ndarray) -> np.ndarray:
        l1, l2, l3 = self.link_lengths
        x = np.cos(q[0]) * (l2 * np.cos(q[1]) + l3 * np.cos(q[1] + q[2]))
        y = np.sin(q[0]) * (l2 * np.cos(q[1]) + l3 * np.cos(q[1] + q[2]))
        z = l1 + l2 * np.sin(q[1]) + l3 * np.sin(q[1] + q[2])
        return np.array([x, y, z], dtype=np.float64)

    def _inverse_kinematics(self, target_pos: np.ndarray, *, elbow_up: bool = False) -> np.ndarray:
        """Analytical IK for a 3-DOF arm: base azimuth + 2-link planar elbow.

        q0 = atan2(y, x)  — azimuth, solved directly.
        q1, q2 solved via the standard 2R planar cosine-rule formula in the
        vertical (rho, z-l1) plane.

        elbow_up=False (default): elbow-down solution (q2 negative).
        elbow_up=True: elbow-up solution (q2 positive) — last link aims
        more toward targets that are above and forward of the shoulder.
        """
        l1, l2, l3 = self.link_lengths
        lim = self.joint_limits

        x, y, z = target_pos

        # --- q0: base azimuth ---
        rho = np.sqrt(x * x + y * y)
        if rho > 1e-9:
            q0 = np.arctan2(y, x)
        else:
            q0 = self.q[0]  # keep current when directly above base
        q0 = np.clip(q0, lim[0, 0], lim[0, 1])

        # --- q1, q2: 2-link planar IK in the (rho, dz) plane ---
        dz = z - l1
        D = (rho * rho + dz * dz - l2 * l2 - l3 * l3) / (2.0 * l2 * l3)
        D = np.clip(D, -1.0, 1.0)  # clamp to reachable workspace

        sign = 1.0 if elbow_up else -1.0
        q2 = np.arctan2(sign * np.sqrt(1.0 - D * D), D)
        q1 = np.arctan2(dz, rho) - np.arctan2(l3 * np.sin(q2), l2 + l3 * np.cos(q2))

        q1 = np.clip(q1, lim[1, 0], lim[1, 1])
        q2 = np.clip(q2, lim[2, 0], lim[2, 1])

        return np.array([q0, q1, q2], dtype=np.float64)

    def _last_link_dipole(self) -> np.ndarray:
        """Dipole vector along the last link (p2 -> p3), scaled by magnet_strength."""
        _, _, p2, p3 = self._joint_points()
        seg = p3 - p2
        seg_len = np.linalg.norm(seg)
        if seg_len < 1e-9:
            return np.array([0.0, 0.0, self.magnet_strength])
        return (seg / seg_len) * self.magnet_strength

    def _get_obs(self) -> np.ndarray:
        boom_pos = self._forward_kinematics(self.q)
        # B_at_sat is ~1e-3 T; scale by 1e3 so all obs components are O(1)
        return np.concatenate((self.sat_omega, boom_pos, self.B_at_sat * 1e3)).astype(
            np.float32, copy=False
        )

    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.current_step = 0
        self.q = self.home_q.copy()
        omega_range = self.config.initial_omega_range
        self.sat_omega = self.np_random.uniform(-omega_range, omega_range, size=(3,))
        self.sat_rotation = np.eye(3, dtype=np.float64)
        self.prev_energy = rotational_energy(self.sat_omega, self.sat_inertia)
        dipole = self._last_link_dipole()
        self.dipole_vec = dipole
        boom_pos = self._forward_kinematics(self.q)
        self.B_at_sat = dipole_field(dipole, boom_pos, self.sat_pos, min_distance=self.keep_out_radius)
        self.history_energy.clear()
        self.history_alpha.clear()
        self.history_coil_power.clear()
        self.cumulative_coil_energy = 0.0
        return self._get_obs(), {}

    def step(self, action: np.ndarray):
        self.current_step += 1

        action = np.asarray(action, dtype=np.float64)
        action = np.clip(action, self.action_space.low, self.action_space.high)

        # 1) IK update from agent command (enforce keep-out sphere)
        current_pos = self._forward_kinematics(self.q)
        target_pos = current_pos + action * self.config.action_scale
        to_sat = target_pos - self.sat_pos
        dist_to_sat = np.linalg.norm(to_sat)
        if dist_to_sat < self.keep_out_radius:
            target_pos = self.sat_pos + to_sat / (dist_to_sat + 1e-9) * self.keep_out_radius
        self.q = self._inverse_kinematics(target_pos, elbow_up=self.elbow_up)
        boom_pos = self._forward_kinematics(self.q)

        # 2) Magnetic field + induced dipole + torque (dipole follows last link)
        dipole = self._last_link_dipole()
        self.dipole_vec = dipole
        B = dipole_field(dipole, boom_pos, self.sat_pos, min_distance=self.keep_out_radius)
        self.B_at_sat = B

        torque = induced_torque(self.sat_omega, B, self.sat_mag_tensor)
        angular_accel = np.linalg.solve(self.sat_inertia, torque)
        self.sat_omega += angular_accel * self.dt

        # 3) Update satellite rotation via Rodrigues formula
        R_step = rodrigues_rotation(self.sat_omega, self.dt)
        self.sat_rotation = R_step @ self.sat_rotation

        # 4) Metrics + reward
        energy = rotational_energy(self.sat_omega, self.sat_inertia)
        omega_mag = float(np.linalg.norm(self.sat_omega))
        r_vec = self.sat_pos - boom_pos
        distance = float(np.linalg.norm(r_vec))

        energy_decrease = self.prev_energy - energy
        self.prev_energy = energy

        dipole_hat = dipole / (np.linalg.norm(dipole) + 1e-9)
        toward_sat = r_vec / (distance + 1e-9)
        alignment = float(np.dot(dipole_hat, toward_sat))  # [-1, 1]
        reward = (
            energy_decrease
            + self.config.reward_alignment_weight * alignment
            - self.config.reward_distance_weight * distance
        )

        cp = coil_power(
            self.magnet_strength,
            self.config.coil_turns,
            self.config.coil_area,
            self.config.coil_resistance,
        )
        self.cumulative_coil_energy += coil_energy(cp, self.dt)
        self.history_coil_power.append(cp)

        terminated = omega_mag < self.config.termination_omega
        truncated = self.current_step >= self.max_steps

        self.history_energy.append(energy)
        self.history_alpha.append(nutation_angle(self.sat_omega))

        if self.render_mode == "human":
            self.render()

        info = {
            "energy": energy,
            "omega_mag": omega_mag,
            "distance_to_sat": distance,
            "coil_power_W": cp,
            "coil_energy_Wh": self.cumulative_coil_energy / 3600.0,
        }
        return self._get_obs(), reward, terminated, truncated, info

    def _joint_points(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        l1, l2, _l3 = self.link_lengths
        q0, q1, _q2 = self.q
        base = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        p1 = np.array([0.0, 0.0, l1], dtype=np.float64)
        p2 = p1 + np.array(
            [
                l2 * np.cos(q0) * np.cos(q1),
                l2 * np.sin(q0) * np.cos(q1),
                l2 * np.sin(q1),
            ],
            dtype=np.float64,
        )
        p3 = self._forward_kinematics(self.q)
        return base, p1, p2, p3

    @staticmethod
    def _rotation_from_z_to(target: np.ndarray) -> np.ndarray:
        """Return a 3x3 rotation matrix that rotates [0, 0, 1] to *target* direction."""
        t = target / (np.linalg.norm(target) + 1e-12)
        z = np.array([0.0, 0.0, 1.0])
        v = np.cross(z, t)
        c = np.dot(z, t)
        if np.linalg.norm(v) < 1e-9:
            return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
        K = np.array(
            [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
            dtype=np.float64,
        )
        return np.eye(3) + K + K @ K * (1.0 / (1.0 + c))

    def _draw_joint_arcs(
        self,
        base: np.ndarray,
        p1: np.ndarray,
        p2: np.ndarray,
        active_joint: int | None = None,
    ) -> None:
        """Draw range-of-motion arcs at each joint on ax3d."""
        colors = ["tab:orange", "tab:green", "tab:purple"]
        l1, l2, l3 = self.link_lengths
        n_arc = 40
        az = self.q[0]

        for ji in range(3):
            lo, hi = self.joint_limits[ji]
            ts = np.linspace(lo, hi, n_arc)
            color = colors[ji]
            lw = 2.5 if ji == active_joint else 0.9
            alpha = 1.0 if ji == active_joint else 0.30

            if ji == 0:
                # Horizontal circle at shoulder height showing azimuth sweep
                reach_xy = l2 * np.cos(self.q[1]) + l3 * np.cos(self.q[1] + self.q[2])
                arc_r = max(abs(reach_xy), 0.3) * 0.35
                self.ax3d.plot(
                    arc_r * np.cos(ts), arc_r * np.sin(ts),
                    np.full(n_arc, l1),
                    color=color, lw=lw, alpha=alpha,
                )
            elif ji == 1:
                # Arc in the arm's vertical plane centered at p1
                arc_xs = p1[0] + 0.4 * np.cos(az) * np.cos(ts)
                arc_ys = p1[1] + 0.4 * np.sin(az) * np.cos(ts)
                arc_zs = p1[2] + 0.4 * np.sin(ts)
                self.ax3d.plot(arc_xs, arc_ys, arc_zs, color=color, lw=lw, alpha=alpha)
            else:
                # Arc in the arm's vertical plane centered at p2
                arc_xs = p2[0] + 0.35 * np.cos(az) * np.cos(ts)
                arc_ys = p2[1] + 0.35 * np.sin(az) * np.cos(ts)
                arc_zs = p2[2] + 0.35 * np.sin(ts)
                self.ax3d.plot(arc_xs, arc_ys, arc_zs, color=color, lw=lw, alpha=alpha)

    def render(self):
        if self.render_mode != "human":
            return

        if self.fig is None:
            plt.ion()
            self.fig = plt.figure(figsize=(14, 7))
            self.ax3d = self.fig.add_subplot(1, 2, 1, projection="3d")
            self.ax_alpha = self.fig.add_subplot(3, 2, 2)
            self.ax_energy = self.fig.add_subplot(3, 2, 4)
            self.ax_coil = self.fig.add_subplot(3, 2, 6)
            self.fig.tight_layout(pad=2.0)

        self.ax3d.cla()
        self.ax_alpha.cla()
        self.ax_energy.cla()
        self.ax_coil.cla()

        self.ax3d.set_title(f"t = {self.current_step * self.dt:0.1f}s")
        self.ax3d.set_xlim([-1.5, 3.0])
        self.ax3d.set_ylim([-2.0, 2.0])
        self.ax3d.set_zlim([0.0, 3.0])
        self.ax3d.set_xlabel("X [m]")
        self.ax3d.set_ylabel("Y [m]")
        self.ax3d.set_zlabel("Z [m]")

        # --- Robot arm ---
        base, p1, p2, p3 = self._joint_points()
        xs = [base[0], p1[0], p2[0], p3[0]]
        ys = [base[1], p1[1], p2[1], p3[1]]
        zs = [base[2], p1[2], p2[2], p3[2]]
        self.ax3d.plot(xs, ys, zs, "k-o", linewidth=2.5, markersize=5)
        self._draw_joint_arcs(base, p1, p2)

        # --- Satellite as cylinder ---
        cfg = self.config
        n_cyl = 20
        theta_cyl = np.linspace(0, 2 * np.pi, n_cyl)
        z_cyl = np.array([-cfg.sat_height / 2.0, cfg.sat_height / 2.0])
        theta_grid, z_grid = np.meshgrid(theta_cyl, z_cyl)
        x_grid = cfg.sat_radius * np.cos(theta_grid)
        y_grid = cfg.sat_radius * np.sin(theta_grid)

        # Rotate cylinder by sat_rotation then translate to sat_pos
        R = self.sat_rotation
        for i in range(z_grid.shape[0]):
            for j in range(z_grid.shape[1]):
                pt = R @ np.array([x_grid[i, j], y_grid[i, j], z_grid[i, j]])
                x_grid[i, j] = pt[0] + self.sat_pos[0]
                y_grid[i, j] = pt[1] + self.sat_pos[1]
                z_grid[i, j] = pt[2] + self.sat_pos[2]

        self.ax3d.plot_surface(x_grid, y_grid, z_grid, color="royalblue", alpha=0.5)

        # End-caps
        for sign in (-1.0, 1.0):
            cap_x = cfg.sat_radius * np.cos(theta_cyl)
            cap_y = cfg.sat_radius * np.sin(theta_cyl)
            cap_z = np.full_like(theta_cyl, sign * cfg.sat_height / 2.0)
            for k in range(len(theta_cyl)):
                pt = R @ np.array([cap_x[k], cap_y[k], cap_z[k]])
                cap_x[k] = pt[0] + self.sat_pos[0]
                cap_y[k] = pt[1] + self.sat_pos[1]
                cap_z[k] = pt[2] + self.sat_pos[2]
            self.ax3d.plot(cap_x, cap_y, cap_z, color="royalblue", alpha=0.6)

        # --- Keep-out sphere (very transparent) ---
        n_sphere = 12
        u_s = np.linspace(0, 2 * np.pi, n_sphere)
        v_s = np.linspace(0, np.pi, n_sphere)
        sx = self.keep_out_radius * np.outer(np.cos(u_s), np.sin(v_s)) + self.sat_pos[0]
        sy = self.keep_out_radius * np.outer(np.sin(u_s), np.sin(v_s)) + self.sat_pos[1]
        sz = self.keep_out_radius * np.outer(np.ones_like(u_s), np.cos(v_s)) + self.sat_pos[2]
        self.ax3d.plot_surface(sx, sy, sz, color="red", alpha=0.06)

        # --- Coil at end-effector (plane perpendicular to last link p2->p3) ---
        # Compute last-link direction live from the joint points already retrieved above
        last_seg = p3 - p2
        last_seg_len = np.linalg.norm(last_seg)
        last_link_dir = last_seg / last_seg_len if last_seg_len > 1e-9 else np.array([0.0, 0.0, 1.0])

        coil_radius = 0.08
        n_coil = 30
        coil_theta = np.linspace(0, 2 * np.pi, n_coil)
        circle = np.column_stack(
            [coil_radius * np.cos(coil_theta), coil_radius * np.sin(coil_theta), np.zeros(n_coil)]
        )
        # Rotate so the coil normal (Z) aligns with the last-link direction
        R_coil = self._rotation_from_z_to(last_link_dir)
        rotated = (R_coil @ circle.T).T
        coil_pts = rotated + p3[np.newaxis, :]
        self.ax3d.plot(coil_pts[:, 0], coil_pts[:, 1], coil_pts[:, 2], color="red", linewidth=2)

        # --- Aim ray: dashed line from coil tip along last-link direction ---
        ray_len = float(np.linalg.norm(self.sat_pos - p3)) * 1.3
        ray_end = p3 + last_link_dir * ray_len
        self.ax3d.plot(
            [p3[0], ray_end[0]], [p3[1], ray_end[1]], [p3[2], ray_end[2]],
            "r--", linewidth=1.0, alpha=0.5,
        )

        # --- 2D plots ---
        t_axis = np.arange(len(self.history_energy)) * self.dt

        self.ax_alpha.plot(t_axis, self.history_alpha, color="forestgreen")
        self.ax_alpha.set_ylabel("alpha angle [deg]")
        self.ax_alpha.set_xlim([0.0, self.max_steps * self.dt])
        self.ax_alpha.set_ylim([0.0, 180.0])
        self.ax_alpha.grid(True)

        self.ax_energy.plot(t_axis, self.history_energy, color="black")
        self.ax_energy.set_ylabel("Rotational Energy [J]")
        self.ax_energy.set_xlim([0.0, self.max_steps * self.dt])
        self.ax_energy.grid(True)

        cumulative_wh = np.cumsum(self.history_coil_power) * self.dt / 3600.0
        self.ax_coil.plot(t_axis, cumulative_wh, color="tab:red")
        self.ax_coil.set_xlabel("Time [s]")
        self.ax_coil.set_ylabel("Coil Energy [Wh]")
        self.ax_coil.set_xlim([0.0, self.max_steps * self.dt])
        self.ax_coil.grid(True)

        plt.pause(0.001)

        if self.frame_dir is not None:
            self.fig.savefig(
                f"{self.frame_dir}/frame_{self._frame_idx:06d}.png",
                dpi=120, bbox_inches="tight",
            )
            self._frame_idx += 1

    def close(self):
        if self.fig is not None:
            plt.close(self.fig)
            self.fig = None
