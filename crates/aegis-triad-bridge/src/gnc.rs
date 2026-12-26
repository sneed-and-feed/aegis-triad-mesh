//! Deterministic zero-weight 6-DOF HCW terminal RPO GNC physics & audit kernel.
//!
//! Mirrors `stylo/darksnail/gnc_6dof.py` in pure deterministic Rust (no RNG drift, zero neural
//! weights) for both `aegis-mcp-suite` (`stylo_gnc_6dof_audit`) and `aegis-stylo-swarm`.

use serde::{Deserialize, Serialize};

use crate::BridgeError;

pub const EARTH_MU: f64 = 398_600.441_8e9;
pub const DEFAULT_ORBIT_RADIUS_M: f64 = 6_878_000.0;
pub const DEFAULT_MEAN_MOTION: f64 = 0.001_106_783_372_285_542; // sqrt(EARTH_MU / R^3)

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpacecraftConfig6Dof {
    pub mass_kg: f64,
    pub inertia_diag: [f64; 3],
    pub max_thrust_n: f64,
    pub max_torque_nm: f64,
    pub mean_motion: f64,
}

impl Default for SpacecraftConfig6Dof {
    fn default() -> Self {
        Self {
            mass_kg: 250.0,
            inertia_diag: [15.0, 18.0, 12.0],
            max_thrust_n: 85.0,
            max_torque_nm: 6.0,
            mean_motion: (EARTH_MU
                / (DEFAULT_ORBIT_RADIUS_M * DEFAULT_ORBIT_RADIUS_M * DEFAULT_ORBIT_RADIUS_M))
                .sqrt(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GuidanceConfig6Dof {
    pub nav_ratio_tpn: f64,
    pub v_close_max: f64,
    pub v_dock_max: f64,
    pub docking_range_threshold: f64,
    pub damping_kv: f64,
    pub attitude_kp: f64,
    pub attitude_kd: f64,
}

impl Default for GuidanceConfig6Dof {
    fn default() -> Self {
        Self {
            nav_ratio_tpn: 3.5,
            v_close_max: 6.0,
            v_dock_max: 0.02,
            docking_range_threshold: 0.05,
            damping_kv: 1.50,
            attitude_kp: 14.0,
            attitude_kd: 9.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpacecraftState6Dof {
    pub rel_pos: [f64; 3],
    pub rel_vel: [f64; 3],
    pub att_quat: [f64; 4],
    pub att_rate: [f64; 3],
}

impl Default for SpacecraftState6Dof {
    fn default() -> Self {
        Self {
            rel_pos: [0.0, 500.0, 0.0],
            rel_vel: [0.0, -1.5, 0.0],
            att_quat: [1.0, 0.0, 0.0, 0.0],
            att_rate: [0.0, 0.0, 0.0],
        }
    }
}

impl SpacecraftState6Dof {
    pub fn range_m(&self) -> f64 {
        vec3_norm(self.rel_pos)
    }

    pub fn speed_mps(&self) -> f64 {
        vec3_norm(self.rel_vel)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GncStepOutput {
    pub thrust_lvlh: [f64; 3],
    pub torque_body: [f64; 3],
    pub delta_v_mps: f64,
    /// Millinewton-seconds impulse (`||F|| * dt * 1000`) for `mesh-guard` affine lease accounting.
    pub impulse_mns: u64,
    pub range_m: f64,
    pub speed_mps: f64,
    pub quat_norm_residual: f64,
    pub next_state: SpacecraftState6Dof,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GncAuditSummary {
    pub initial_range_m: f64,
    pub final_miss_distance_m: f64,
    pub final_docking_speed_mps: f64,
    pub intercept_success: bool,
    pub docking_contact_time_s: f64,
    pub glints_injected: u32,
    pub glints_rejected: u32,
    pub maneuvers_detected: u32,
    pub total_delta_v_mps: f64,
    pub total_impulse_mns: u64,
    pub final_quat_norm_residual: f64,
    pub steps_executed: usize,
    pub neural_weights: u32,
}

#[inline]
fn vec3_norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

#[inline]
fn vec3_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn vec3_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub fn quaternion_norm(q: [f64; 4]) -> f64 {
    (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt()
}

pub fn quaternion_normalize(q: [f64; 4]) -> [f64; 4] {
    let n = quaternion_norm(q);
    if n < 1.0e-15 || !n.is_finite() {
        [1.0, 0.0, 0.0, 0.0]
    } else {
        [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
    }
}

pub fn quaternion_conjugate(q: [f64; 4]) -> [f64; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

pub fn quaternion_multiply(q1: [f64; 4], q2: [f64; 4]) -> [f64; 4] {
    let [w1, x1, y1, z1] = q1;
    let [w2, x2, y2, z2] = q2;
    [
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ]
}

pub fn quaternion_to_rot_matrix(q: [f64; 4]) -> [[f64; 3]; 3] {
    let [w, x, y, z] = q;
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

pub fn quaternion_from_two_vectors(v_from: [f64; 3], v_to: [f64; 3]) -> [f64; 4] {
    let n1 = vec3_norm(v_from).max(1.0e-15);
    let n2 = vec3_norm(v_to).max(1.0e-15);
    let v1 = [v_from[0] / n1, v_from[1] / n1, v_from[2] / n1];
    let v2 = [v_to[0] / n2, v_to[1] / n2, v_to[2] / n2];
    let dot = vec3_dot(v1, v2);
    if dot >= 0.999_999_999_9 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    if dot <= -0.999_999_999_9 {
        let ortho = if v1[1].abs() > 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let axis = vec3_cross(v1, ortho);
        let na = vec3_norm(axis).max(1.0e-15);
        return [0.0, axis[0] / na, axis[1] / na, axis[2] / na];
    }
    let axis = vec3_cross(v1, v2);
    let s = (2.0 * (1.0 + dot)).sqrt();
    let inv_s = 1.0 / s;
    quaternion_normalize([0.5 * s, axis[0] * inv_s, axis[1] * inv_s, axis[2] * inv_s])
}

/// Zero-weight analytical guidance: True Proportional Navigation + glideslope + quaternion PD.
pub fn gnc_compute_commands(
    state: &SpacecraftState6Dof,
    range_est: f64,
    los_unit_lvlh: [f64; 3],
    guidance: &GuidanceConfig6Dof,
    mass_kg: f64,
) -> ([f64; 3], [f64; 3]) {
    let rho = range_est.max(1.0e-4);
    let los_n = vec3_norm(los_unit_lvlh).max(1.0e-15);
    let r_hat = [
        los_unit_lvlh[0] / los_n,
        los_unit_lvlh[1] / los_n,
        los_unit_lvlh[2] / los_n,
    ];

    let v_des_mag = if rho > 1.0 {
        (0.07 * rho).max(0.12).min(guidance.v_close_max)
    } else {
        (0.010 + 0.08 * rho).max(0.012)
    };
    let v_des = [
        -v_des_mag * r_hat[0],
        -v_des_mag * r_hat[1],
        -v_des_mag * r_hat[2],
    ];

    let spd = vec3_norm(state.rel_vel);
    let cross_rv = vec3_cross(r_hat, state.rel_vel);
    let omega_los = [cross_rv[0] / rho, cross_rv[1] / rho, cross_rv[2] / rho];
    let cross_rw = vec3_cross(r_hat, omega_los);
    let a_tpn = [
        -guidance.nav_ratio_tpn * spd * cross_rw[0],
        -guidance.nav_ratio_tpn * spd * cross_rw[1],
        -guidance.nav_ratio_tpn * spd * cross_rw[2],
    ];
    let a_long = [
        -guidance.damping_kv * (state.rel_vel[0] - v_des[0]),
        -guidance.damping_kv * (state.rel_vel[1] - v_des[1]),
        -guidance.damping_kv * (state.rel_vel[2] - v_des[2]),
    ];
    let thrust = [
        (a_tpn[0] + a_long[0]) * mass_kg,
        (a_tpn[1] + a_long[1]) * mass_kg,
        (a_tpn[2] + a_long[2]) * mass_kg,
    ];

    let q_target = quaternion_from_two_vectors([1.0, 0.0, 0.0], r_hat);
    let mut q_e = quaternion_multiply(q_target, quaternion_conjugate(state.att_quat));
    if q_e[0] < 0.0 {
        q_e = [-q_e[0], -q_e[1], -q_e[2], -q_e[3]];
    }
    let torque = [
        guidance.attitude_kp * q_e[1] - guidance.attitude_kd * state.att_rate[0],
        guidance.attitude_kp * q_e[2] - guidance.attitude_kd * state.att_rate[1],
        guidance.attitude_kp * q_e[3] - guidance.attitude_kd * state.att_rate[2],
    ];
    (thrust, torque)
}

fn state_derivatives(
    pos: [f64; 3],
    vel: [f64; 3],
    q: [f64; 4],
    omega: [f64; 3],
    f_cmd: [f64; 3],
    t_cmd: [f64; 3],
    cfg: &SpacecraftConfig6Dof,
) -> ([f64; 3], [f64; 3], [f64; 4], [f64; 3]) {
    let n = cfg.mean_motion;
    let m = cfg.mass_kg;
    let ax = 2.0 * n * vel[1] + 3.0 * n * n * pos[0] + f_cmd[0] / m;
    let ay = -2.0 * n * vel[0] + f_cmd[1] / m;
    let az = -(n * n) * pos[2] + f_cmd[2] / m;

    let [w, qx, qy, qz] = q;
    let dq = [
        -0.5 * (qx * omega[0] + qy * omega[1] + qz * omega[2]),
        0.5 * (w * omega[0] + qy * omega[2] - qz * omega[1]),
        0.5 * (w * omega[1] - qx * omega[2] + qz * omega[0]),
        0.5 * (w * omega[2] + qx * omega[1] - qy * omega[0]),
    ];

    let j_omega = [
        cfg.inertia_diag[0] * omega[0],
        cfg.inertia_diag[1] * omega[1],
        cfg.inertia_diag[2] * omega[2],
    ];
    let gyro = vec3_cross(omega, j_omega);
    let d_omega = [
        (t_cmd[0] - gyro[0]) / cfg.inertia_diag[0],
        (t_cmd[1] - gyro[1]) / cfg.inertia_diag[1],
        (t_cmd[2] - gyro[2]) / cfg.inertia_diag[2],
    ];
    (vel, [ax, ay, az], dq, d_omega)
}

/// Advances the 6-DOF HCW + rigid-body attitude plant by `dt` via RK4 with S^3 renormalization.
pub fn gnc_step_rk4(
    state: &SpacecraftState6Dof,
    dt: f64,
    thrust_lvlh: [f64; 3],
    torque_body: [f64; 3],
    cfg: &SpacecraftConfig6Dof,
) -> GncStepOutput {
    let f_cmd = [
        thrust_lvlh[0].clamp(-cfg.max_thrust_n, cfg.max_thrust_n),
        thrust_lvlh[1].clamp(-cfg.max_thrust_n, cfg.max_thrust_n),
        thrust_lvlh[2].clamp(-cfg.max_thrust_n, cfg.max_thrust_n),
    ];
    let t_cmd = [
        torque_body[0].clamp(-cfg.max_torque_nm, cfg.max_torque_nm),
        torque_body[1].clamp(-cfg.max_torque_nm, cfg.max_torque_nm),
        torque_body[2].clamp(-cfg.max_torque_nm, cfg.max_torque_nm),
    ];

    let add3 =
        |a: [f64; 3], b: [f64; 3], s: f64| [a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2]];
    let add4 = |a: [f64; 4], b: [f64; 4], s: f64| {
        [
            a[0] + s * b[0],
            a[1] + s * b[1],
            a[2] + s * b[2],
            a[3] + s * b[3],
        ]
    };

    let (k1p, k1v, k1q, k1w) = state_derivatives(
        state.rel_pos,
        state.rel_vel,
        state.att_quat,
        state.att_rate,
        f_cmd,
        t_cmd,
        cfg,
    );
    let (k2p, k2v, k2q, k2w) = state_derivatives(
        add3(state.rel_pos, k1p, 0.5 * dt),
        add3(state.rel_vel, k1v, 0.5 * dt),
        quaternion_normalize(add4(state.att_quat, k1q, 0.5 * dt)),
        add3(state.att_rate, k1w, 0.5 * dt),
        f_cmd,
        t_cmd,
        cfg,
    );
    let (k3p, k3v, k3q, k3w) = state_derivatives(
        add3(state.rel_pos, k2p, 0.5 * dt),
        add3(state.rel_vel, k2v, 0.5 * dt),
        quaternion_normalize(add4(state.att_quat, k2q, 0.5 * dt)),
        add3(state.att_rate, k2w, 0.5 * dt),
        f_cmd,
        t_cmd,
        cfg,
    );
    let (k4p, k4v, k4q, k4w) = state_derivatives(
        add3(state.rel_pos, k3p, dt),
        add3(state.rel_vel, k3v, dt),
        quaternion_normalize(add4(state.att_quat, k3q, dt)),
        add3(state.att_rate, k3w, dt),
        f_cmd,
        t_cmd,
        cfg,
    );

    let rk3 = |a: [f64; 3], k1: [f64; 3], k2: [f64; 3], k3: [f64; 3], k4: [f64; 3]| {
        [
            a[0] + (dt / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]),
            a[1] + (dt / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]),
            a[2] + (dt / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]),
        ]
    };
    let next_pos = rk3(state.rel_pos, k1p, k2p, k3p, k4p);
    let next_vel = rk3(state.rel_vel, k1v, k2v, k3v, k4v);
    let next_quat = quaternion_normalize([
        state.att_quat[0] + (dt / 6.0) * (k1q[0] + 2.0 * k2q[0] + 2.0 * k3q[0] + k4q[0]),
        state.att_quat[1] + (dt / 6.0) * (k1q[1] + 2.0 * k2q[1] + 2.0 * k3q[1] + k4q[1]),
        state.att_quat[2] + (dt / 6.0) * (k1q[2] + 2.0 * k2q[2] + 2.0 * k3q[2] + k4q[2]),
        state.att_quat[3] + (dt / 6.0) * (k1q[3] + 2.0 * k2q[3] + 2.0 * k3q[3] + k4q[3]),
    ]);
    let next_rate = rk3(state.att_rate, k1w, k2w, k3w, k4w);

    let f_mag = vec3_norm(f_cmd);
    let delta_v_mps = (f_mag / cfg.mass_kg) * dt;
    let impulse_mns = (f_mag * dt * 1000.0).round().max(0.0) as u64;
    let next_state = SpacecraftState6Dof {
        rel_pos: next_pos,
        rel_vel: next_vel,
        att_quat: next_quat,
        att_rate: next_rate,
    };

    GncStepOutput {
        thrust_lvlh: f_cmd,
        torque_body: t_cmd,
        delta_v_mps,
        impulse_mns,
        range_m: next_state.range_m(),
        speed_mps: next_state.speed_mps(),
        quat_norm_residual: (quaternion_norm(next_quat) - 1.0).abs(),
        next_state,
    }
}

/// Runs a deterministic closed-loop 6-DOF terminal RPO GNC intercept audit with discrete Morse
/// 1-sample optical glint rejection (`r_k <= 0.35`).
pub fn gnc_run_terminal_audit(
    initial_range_m: f64,
    dt: f64,
    max_duration_s: f64,
    target_impulse_time_s: f64,
    target_impulse_dv: [f64; 3],
    glint_steps: &[usize],
) -> Result<GncAuditSummary, BridgeError> {
    if !initial_range_m.is_finite()
        || initial_range_m <= 0.0
        || !dt.is_finite()
        || dt <= 0.0
        || !max_duration_s.is_finite()
        || max_duration_s <= 0.0
        || !target_impulse_time_s.is_finite()
        || !target_impulse_dv.iter().all(|x| x.is_finite())
    {
        return Err(BridgeError::NonFiniteInput {
            field: "gnc_run_terminal_audit",
        });
    }

    let plant_cfg = SpacecraftConfig6Dof::default();
    let guidance_cfg = GuidanceConfig6Dof::default();
    let init_pos = [0.0, initial_range_m, 0.0];
    let mut state = SpacecraftState6Dof {
        rel_pos: init_pos,
        rel_vel: [0.0, -1.5, 0.0],
        att_quat: quaternion_from_two_vectors([1.0, 0.0, 0.0], init_pos),
        att_rate: [0.0, 0.0, 0.0],
    };

    let total_steps = ((max_duration_s / dt).floor() as usize).min(20_000);
    let mut innov_hist: Vec<[f64; 2]> = Vec::with_capacity(total_steps);
    let mut glints_injected = 0u32;
    let mut glints_rejected = 0u32;
    let mut maneuvers_detected = 0u32;
    let mut total_delta_v_mps = 0.0f64;
    let mut total_impulse_mns = 0u64;
    let mut docking_contact_time_s = max_duration_s;
    let mut steps_executed = 0usize;

    let mut los_est = [0.0, 1.0, 0.0];
    let mut r_est = initial_range_m;

    for step in 0..total_steps {
        let t = step as f64 * dt;
        steps_executed = step + 1;
        let cur_range = state.range_m();
        if cur_range <= guidance_cfg.docking_range_threshold {
            docking_contact_time_s = t;
            break;
        }

        if (t - target_impulse_time_s).abs() < 0.5 * dt {
            state.rel_vel[0] += target_impulse_dv[0];
            state.rel_vel[1] += target_impulse_dv[1];
            state.rel_vel[2] += target_impulse_dv[2];
        }

        // Deterministic optical pinhole camera projection (+X boresight, f = 128 px)
        let r_mat = quaternion_to_rot_matrix(state.att_quat);
        let r_body = [
            r_mat[0][0] * state.rel_pos[0]
                + r_mat[1][0] * state.rel_pos[1]
                + r_mat[2][0] * state.rel_pos[2],
            r_mat[0][1] * state.rel_pos[0]
                + r_mat[1][1] * state.rel_pos[1]
                + r_mat[2][1] * state.rel_pos[2],
            r_mat[0][2] * state.rel_pos[0]
                + r_mat[1][2] * state.rel_pos[1]
                + r_mat[2][2] * state.rel_pos[2],
        ];
        let x_cam = r_body[0].max(1.0e-4);
        let focal = 128.0;
        let mut du = focal * (r_body[1] / x_cam);
        let mut dv = focal * (r_body[2] / x_cam);
        if glint_steps.contains(&step) {
            glints_injected += 1;
            du += 18.0;
            dv += 18.0;
        }
        let los_body_raw = [1.0, du / focal, dv / focal];
        let lb_n = vec3_norm(los_body_raw).max(1.0e-15);
        let lb = [
            los_body_raw[0] / lb_n,
            los_body_raw[1] / lb_n,
            los_body_raw[2] / lb_n,
        ];
        let los_lvlh = [
            r_mat[0][0] * lb[0] + r_mat[0][1] * lb[1] + r_mat[0][2] * lb[2],
            r_mat[1][0] * lb[0] + r_mat[1][1] * lb[1] + r_mat[1][2] * lb[2],
            r_mat[2][0] * lb[0] + r_mat[2][1] * lb[1] + r_mat[2][2] * lb[2],
        ];

        innov_hist.push([du, dv]);
        if innov_hist.len() >= 3 {
            let y_prev = innov_hist[innov_hist.len() - 3];
            let y_curr = innov_hist[innov_hist.len() - 2];
            let y_next = innov_hist[innov_hist.len() - 1];
            let jump = ((y_curr[0] - y_prev[0]).powi(2) + (y_curr[1] - y_prev[1]).powi(2)).sqrt();
            if jump >= 5.0 {
                let ret =
                    ((y_next[0] - y_prev[0]).powi(2) + (y_next[1] - y_prev[1]).powi(2)).sqrt();
                let ratio = ret / jump.max(1.0e-15);
                if ratio <= 0.35 {
                    glints_rejected += 1;
                } else {
                    maneuvers_detected += 1;
                    los_est = los_lvlh;
                    r_est = cur_range;
                }
            } else {
                los_est = los_lvlh;
                r_est = cur_range;
            }
        } else {
            los_est = los_lvlh;
            r_est = cur_range;
        }

        let (thrust, torque) =
            gnc_compute_commands(&state, r_est, los_est, &guidance_cfg, plant_cfg.mass_kg);
        let out = gnc_step_rk4(&state, dt, thrust, torque, &plant_cfg);
        total_delta_v_mps += out.delta_v_mps;
        total_impulse_mns = total_impulse_mns.saturating_add(out.impulse_mns);
        state = out.next_state;
    }

    let final_miss_distance_m = state.range_m();
    let final_docking_speed_mps = state.speed_mps();
    Ok(GncAuditSummary {
        initial_range_m,
        final_miss_distance_m,
        final_docking_speed_mps,
        intercept_success: final_miss_distance_m <= guidance_cfg.docking_range_threshold,
        docking_contact_time_s,
        glints_injected,
        glints_rejected,
        maneuvers_detected,
        total_delta_v_mps,
        total_impulse_mns,
        final_quat_norm_residual: (quaternion_norm(state.att_quat) - 1.0).abs(),
        steps_executed,
        neural_weights: 0,
    })
}
