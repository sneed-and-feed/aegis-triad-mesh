//! Safe bridge over `triad_core_rs` (`TriadUniversalArena`, `894,912 B`, 64-byte aligned).

use std::fmt;

use serde::{Deserialize, Serialize};
use triad_core_rs::{
    MAX_CONTACT_EDGES, MAX_CONTACT_NODES, MAX_TRIAD_STEP_DIM, PATHION_Q88_SATURATING,
    PATHION_Q88_WRAPPING, PathionQ88, ROTOR_DIM, TriadContactEdge, TriadContactNode,
    TriadUniversalArena, pathion_q88_mul_recursive, pathion_q88_mul_safe,
};

use crate::{BridgeError, alloc_zeroed_boxed};

pub const TRIAD_ARENA_BYTES: usize = core::mem::size_of::<TriadUniversalArena>();
pub const TRIAD_ARENA_ALIGN: usize = core::mem::align_of::<TriadUniversalArena>();

const _: () = {
    assert!(TRIAD_ARENA_BYTES == 894_912);
    assert!(TRIAD_ARENA_ALIGN == 64);
};

/// Canonical 3-point discrete Morse gate classification shared across Triad, Stylo, and LOB.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(i32)]
pub enum MorseRegime {
    Nominal = 0,
    PendingImpulse = 1,
    StepManeuver = 2,
    GlintRejected = 3,
}

impl MorseRegime {
    pub fn from_code(code: i32) -> Self {
        match code {
            0 => Self::Nominal,
            1 => Self::PendingImpulse,
            2 => Self::StepManeuver,
            3 => Self::GlintRejected,
            _ => Self::Nominal,
        }
    }

    pub const fn as_code(self) -> i32 {
        self as i32
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nominal => "NOMINAL",
            Self::PendingImpulse => "PENDING_IMPULSE",
            Self::StepManeuver => "STEP_MANEUVER",
            Self::GlintRejected => "GLINT_REJECTED",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TriadTelemetrySnapshot {
    pub arena_bytes: usize,
    pub arena_align: usize,
    pub is_64b_aligned: bool,
    pub step_counter: u32,
    pub max_norm_drift: f32,
    pub max_trace_residual: f32,
    pub total_contact_nodes: u32,
    pub total_contact_edges: u32,
    pub execution_cycles: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SoSkewStepResult {
    pub v_out: Vec<f32>,
    pub norm_before: f32,
    pub norm_after: f32,
    pub radial_drift: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CayleySo16Result {
    pub v_out: [f32; ROTOR_DIM],
    pub radial_drift: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KelvinMandelSo6Result {
    pub m6: Vec<f32>,
    pub c_rot: Vec<f32>,
    pub trace_base: f32,
    pub trace_rot: f32,
    pub trace_residual: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ContactNodeSpec {
    pub id: u32,
    pub color: u32,
    pub x: f32,
    pub y: f32,
    pub theta: f32,
    pub vx: f32,
    pub vy: f32,
    pub omega: f32,
    pub mass: f32,
    pub radius: f32,
    pub is_fixed: bool,
    pub container_id: i32,
}

impl Default for ContactNodeSpec {
    fn default() -> Self {
        Self {
            id: 0,
            color: 0,
            x: 0.0,
            y: 0.0,
            theta: 0.0,
            vx: 0.0,
            vy: 0.0,
            omega: 0.0,
            mass: 1.0,
            radius: 0.5,
            is_fixed: false,
            container_id: -1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ContactEdgeSpec {
    pub u: u32,
    pub v: u32,
    pub normal_x: f32,
    pub normal_y: f32,
    pub contact_distance: f32,
    pub is_active: bool,
    pub edge_type: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MoreauContactResult {
    pub proj_dx: f32,
    pub proj_dy: f32,
    pub clamped: bool,
    pub min_normal_velocity: f32,
    pub active_edges: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MorseGate1DResult {
    pub status_code: i32,
    pub regime: MorseRegime,
    pub v_curr: f32,
    pub total_glints: u32,
    pub total_steps: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PathionMulResult {
    pub product: Vec<i16>,
    pub norm_sq_raw: i64,
    pub recursive_parity_exact: bool,
    pub mode: String,
}

/// Safe heap-backed owner of a 64-byte aligned `TriadUniversalArena` (`894,912 B`).
pub struct TriadEngine {
    arena: Box<TriadUniversalArena>,
}

impl fmt::Debug for TriadEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TriadEngine")
            .field("arena_bytes", &TRIAD_ARENA_BYTES)
            .field("aligned_64b", &self.is_64b_aligned())
            .field("step_counter", &self.arena.step_counter)
            .finish()
    }
}

impl Default for TriadEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl TriadEngine {
    /// Allocates and initializes a 64-byte aligned `TriadUniversalArena` on the heap.
    pub fn new() -> Self {
        // SAFETY: `TriadUniversalArena` is `#[repr(C, align(64))]` of plain numeric fields;
        // zero-initialization followed by `init_defaults()` yields a fully valid state.
        let mut arena = unsafe { alloc_zeroed_boxed::<TriadUniversalArena>() };
        arena.init_defaults();
        Self { arena }
    }

    pub fn reset(&mut self) {
        self.arena.init_defaults();
    }

    pub const fn arena_bytes() -> usize {
        TRIAD_ARENA_BYTES
    }

    pub fn is_64b_aligned(&self) -> bool {
        ((&*self.arena as *const TriadUniversalArena) as usize).is_multiple_of(64)
    }

    pub fn step_counter(&self) -> u32 {
        self.arena.step_counter
    }

    pub fn telemetry(&self) -> TriadTelemetrySnapshot {
        TriadTelemetrySnapshot {
            arena_bytes: TRIAD_ARENA_BYTES,
            arena_align: TRIAD_ARENA_ALIGN,
            is_64b_aligned: self.is_64b_aligned(),
            step_counter: self.arena.step_counter,
            max_norm_drift: self.arena.telemetry.max_norm_drift,
            max_trace_residual: self.arena.telemetry.max_trace_residual,
            total_contact_nodes: self.arena.telemetry.total_contact_nodes,
            total_contact_edges: self.arena.telemetry.total_contact_edges,
            execution_cycles: self.arena.telemetry.execution_cycles,
        }
    }

    /// Operator 1: Skew-Symmetric Bilinear Triad Step in `so(C)` with spherical retraction.
    pub fn so_skew_step(
        &mut self,
        u: &[f32],
        v: &[f32],
        gamma: f32,
    ) -> Result<SoSkewStepResult, BridgeError> {
        if u.is_empty() || u.len() > MAX_TRIAD_STEP_DIM {
            return Err(BridgeError::InvalidDimension {
                field: "u",
                expected: format!("1..={MAX_TRIAD_STEP_DIM}"),
                actual: u.len(),
            });
        }
        if v.len() != u.len() {
            return Err(BridgeError::InvalidDimension {
                field: "v",
                expected: u.len().to_string(),
                actual: v.len(),
            });
        }
        if !gamma.is_finite()
            || !u.iter().all(|x| x.is_finite())
            || !v.iter().all(|x| x.is_finite())
        {
            return Err(BridgeError::NonFiniteInput {
                field: "so_skew_step",
            });
        }

        let norm_before = v
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt() as f32;
        let mut v_out = v.to_vec();
        let rc = self.arena.skew_triad_step_f32(u, &mut v_out, gamma);
        if rc != 0 {
            return Err(BridgeError::KernelError {
                op: "skew_triad_step_f32",
                code: rc,
            });
        }
        let norm_after = v_out
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt() as f32;
        let radial_drift = (norm_after - norm_before).abs();
        Ok(SoSkewStepResult {
            v_out,
            norm_before,
            norm_after,
            radial_drift,
        })
    }

    /// Operator 3a: Exact coordinate-plane Rank-2 Cayley rotor in `SO(16)`.
    pub fn cayley_so16(
        &mut self,
        u_idx: u32,
        v_idx: u32,
        alpha: f32,
        v: &[f32; ROTOR_DIM],
    ) -> Result<CayleySo16Result, BridgeError> {
        if (u_idx as usize) >= ROTOR_DIM || (v_idx as usize) >= ROTOR_DIM || u_idx == v_idx {
            return Err(BridgeError::InvalidInput {
                field: "u_idx/v_idx",
                reason: "indices must be distinct and within 0..16",
            });
        }
        if !alpha.is_finite() || !v.iter().all(|x| x.is_finite()) {
            return Err(BridgeError::NonFiniteInput {
                field: "cayley_so16",
            });
        }
        let mut v_out = *v;
        let rc = self
            .arena
            .cayley_rotor_so16_step_f32(u_idx, v_idx, alpha, &mut v_out);
        if rc != 0 {
            return Err(BridgeError::KernelError {
                op: "cayley_rotor_so16_step_f32",
                code: rc,
            });
        }
        Ok(CayleySo16Result {
            v_out,
            radial_drift: self.arena.last_radial_drift,
        })
    }

    /// Operator 3b: Arbitrary-vector Rank-2 Cayley rotor in `SO(16)`.
    pub fn cayley_so16_vectors(
        &mut self,
        u_vec: &[f32; ROTOR_DIM],
        v_vec: &[f32; ROTOR_DIM],
        alpha: f32,
        v: &[f32; ROTOR_DIM],
    ) -> Result<CayleySo16Result, BridgeError> {
        if !alpha.is_finite()
            || !u_vec.iter().all(|x| x.is_finite())
            || !v_vec.iter().all(|x| x.is_finite())
            || !v.iter().all(|x| x.is_finite())
        {
            return Err(BridgeError::NonFiniteInput {
                field: "cayley_so16_vectors",
            });
        }
        let mut v_out = *v;
        let rc = self
            .arena
            .cayley_rotor_so16_vectors_f32(u_vec, v_vec, alpha, &mut v_out);
        if rc != 0 {
            return Err(BridgeError::KernelError {
                op: "cayley_rotor_so16_vectors_f32",
                code: rc,
            });
        }
        Ok(CayleySo16Result {
            v_out,
            radial_drift: self.arena.last_radial_drift,
        })
    }

    /// Operator 5: `SO(6)` Kelvin-Mandel anisotropic stiffness rotor.
    pub fn kelvin_mandel_so6(
        &mut self,
        r_so3: &[f32; 9],
        c_base: &[f32; 36],
    ) -> Result<KelvinMandelSo6Result, BridgeError> {
        if !r_so3.iter().all(|x| x.is_finite()) || !c_base.iter().all(|x| x.is_finite()) {
            return Err(BridgeError::NonFiniteInput {
                field: "kelvin_mandel_so6",
            });
        }
        let rc = self.arena.kelvin_mandel_so6_rotor_f32(r_so3, c_base);
        if rc != 0 {
            return Err(BridgeError::KernelError {
                op: "kelvin_mandel_so6_rotor_f32",
                code: rc,
            });
        }
        let m6 = self.arena.stiffness_so6_m[..36].to_vec();
        let c_rot = self.arena.stiffness_c_rot[..36].to_vec();
        let trace_base: f32 = (0..6).map(|i| c_base[i * 6 + i]).sum();
        let trace_rot: f32 = (0..6).map(|i| c_rot[i * 6 + i]).sum();
        Ok(KelvinMandelSo6Result {
            m6,
            c_rot,
            trace_base,
            trace_rot,
            trace_residual: self.arena.last_trace_residual,
        })
    }

    /// Operator 6: `SE(2)` cellular sheaf Moreau unilateral non-penetration contact solver.
    pub fn moreau_contact_se2(
        &mut self,
        nodes: &[ContactNodeSpec],
        edges: &[ContactEdgeSpec],
        ego_id: u32,
        dx: f32,
        dy: f32,
    ) -> Result<MoreauContactResult, BridgeError> {
        if nodes.is_empty() || nodes.len() > MAX_CONTACT_NODES {
            return Err(BridgeError::InvalidDimension {
                field: "nodes",
                expected: format!("1..={MAX_CONTACT_NODES}"),
                actual: nodes.len(),
            });
        }
        if edges.len() > MAX_CONTACT_EDGES {
            return Err(BridgeError::InvalidDimension {
                field: "edges",
                expected: format!("0..={MAX_CONTACT_EDGES}"),
                actual: edges.len(),
            });
        }
        if !dx.is_finite() || !dy.is_finite() {
            return Err(BridgeError::NonFiniteInput { field: "dx/dy" });
        }

        for (i, n) in nodes.iter().enumerate() {
            if !(n.x.is_finite()
                && n.y.is_finite()
                && n.theta.is_finite()
                && n.vx.is_finite()
                && n.vy.is_finite()
                && n.omega.is_finite()
                && n.mass.is_finite()
                && n.radius.is_finite())
            {
                return Err(BridgeError::NonFiniteInput { field: "nodes" });
            }
            self.arena.contact_nodes[i] = TriadContactNode {
                id: n.id,
                color: n.color,
                x: n.x,
                y: n.y,
                theta: n.theta,
                vx: n.vx,
                vy: n.vy,
                omega: n.omega,
                mass: n.mass,
                radius: n.radius,
                is_fixed: u32::from(n.is_fixed),
                container_id: n.container_id,
            };
        }
        let mut active_edges = 0usize;
        for (i, e) in edges.iter().enumerate() {
            if !(e.normal_x.is_finite() && e.normal_y.is_finite() && e.contact_distance.is_finite())
            {
                return Err(BridgeError::NonFiniteInput { field: "edges" });
            }
            if e.is_active {
                active_edges += 1;
            }
            self.arena.contact_edges[i] = TriadContactEdge {
                u: e.u,
                v: e.v,
                normal_x: e.normal_x,
                normal_y: e.normal_y,
                contact_distance: e.contact_distance,
                is_active: u32::from(e.is_active),
                edge_type: e.edge_type,
                _pad: 0,
            };
        }
        self.arena.num_nodes = nodes.len() as u32;
        self.arena.num_edges = edges.len() as u32;

        let mut out_dx = 0.0f32;
        let mut out_dy = 0.0f32;
        let rc = self
            .arena
            .contact_sheaf_se2_step_f32(ego_id, dx, dy, &mut out_dx, &mut out_dy);
        if rc != 0 {
            return Err(BridgeError::KernelError {
                op: "contact_sheaf_se2_step_f32",
                code: rc,
            });
        }

        // In `triad_core_rs::contact_sheaf_se2_step_f32`, edge `(u -> v)` carries a unit normal
        // pointing from `u` toward `v`, so the Moreau unilateral non-penetration invariant
        // `delta_v_n >= 0` corresponds to outward separation `-(proj_dx * nx + proj_dy * ny) >= 0`.
        let mut min_normal_velocity = f32::INFINITY;
        for e in edges.iter().filter(|e| e.is_active) {
            let n_len = (e.normal_x * e.normal_x + e.normal_y * e.normal_y).sqrt();
            if n_len <= 1.0e-12 {
                continue;
            }
            let nx = e.normal_x / n_len;
            let ny = e.normal_y / n_len;
            if e.u == ego_id {
                let sep_v = -(out_dx * nx + out_dy * ny);
                if sep_v < min_normal_velocity {
                    min_normal_velocity = sep_v;
                }
            } else if e.v == ego_id {
                let sep_v = out_dx * nx + out_dy * ny;
                if sep_v < min_normal_velocity {
                    min_normal_velocity = sep_v;
                }
            }
        }
        if !min_normal_velocity.is_finite() {
            min_normal_velocity = 0.0;
        }
        let clamped = (out_dx - dx).abs() > 1.0e-6 || (out_dy - dy).abs() > 1.0e-6;

        Ok(MoreauContactResult {
            proj_dx: out_dx,
            proj_dy: out_dy,
            clamped,
            min_normal_velocity,
            active_edges,
        })
    }

    /// Configures 1D discrete Morse gate parameters inside the arena.
    pub fn set_morse_params(
        &mut self,
        variance: f32,
        chi2_threshold: f32,
        tau_ref_ns: u64,
    ) -> Result<(), BridgeError> {
        if !variance.is_finite()
            || variance <= 0.0
            || !chi2_threshold.is_finite()
            || chi2_threshold <= 0.0
        {
            return Err(BridgeError::InvalidInput {
                field: "morse_params",
                reason: "variance and chi2_threshold must be finite positive floats",
            });
        }
        self.arena.morse_state.variance = variance;
        self.arena.morse_state.chi2_threshold = chi2_threshold;
        self.arena.morse_state.tau_ref_ns = tau_ref_ns.max(1);
        Ok(())
    }

    /// Operator 4: 1D 3-point discrete Morse innovation gate step.
    pub fn morse_gate_1d(
        &mut self,
        observation: f32,
        delta_t_ns: u64,
    ) -> Result<MorseGate1DResult, BridgeError> {
        if !observation.is_finite() {
            return Err(BridgeError::NonFiniteInput {
                field: "observation",
            });
        }
        let status = self.arena.morse_gate_step_1d_f32(observation, delta_t_ns);
        if status < 0 {
            return Err(BridgeError::KernelError {
                op: "morse_gate_step_1d_f32",
                code: status,
            });
        }
        Ok(MorseGate1DResult {
            status_code: status,
            regime: MorseRegime::from_code(status),
            v_curr: self.arena.morse_state.v_curr,
            total_glints: self.arena.morse_state.total_glints,
            total_steps: self.arena.morse_state.total_steps,
        })
    }
}

/// 32D Pathion Q8.8 fixed-point Cayley-Dickson multiplication with recursive parity check.
pub fn pathion_q88_mul(a: &[i16; 32], b: &[i16; 32], saturating: bool) -> PathionMulResult {
    let mode_code = if saturating {
        PATHION_Q88_SATURATING
    } else {
        PATHION_Q88_WRAPPING
    };
    let pa = PathionQ88 { lanes: *a };
    let pb = PathionQ88 { lanes: *b };
    let fast = pathion_q88_mul_safe(&pa, &pb, mode_code);
    let rec = pathion_q88_mul_recursive(&pa, &pb, mode_code);
    PathionMulResult {
        product: fast.lanes.to_vec(),
        norm_sq_raw: fast.norm_sq_raw(),
        recursive_parity_exact: fast.lanes == rec.lanes,
        mode: if saturating {
            "saturating".to_string()
        } else {
            "wrapping".to_string()
        },
    }
}
