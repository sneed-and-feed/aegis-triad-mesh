//! `aegis-triad-bridge` — Thin, safe bridge over the three frozen 64-byte aligned
//! `#![no_std]` Triad kernels (`triad_core_rs`, `darksnail_tracker_rs`, `lob_triad_rs`)
//! plus deterministic 6-DOF HCW terminal RPO GNC physics.
//!
//! All vertical crates (`aegis-mcp-suite`, `aegis-lob-sentinel`, `aegis-stylo-swarm`)
//! enforce `#![forbid(unsafe_code)]` and `BTreeMap`/`BTreeSet`-only determinism, delegating
//! heap-allocated 64-byte aligned arena construction strictly to this bridge crate.

pub mod chiral;
pub mod gnc;
pub mod lob;
pub mod stylo;
pub mod triad;

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use chiral::{
    CHIRAL_CELL_ALIGN, CHIRAL_CELL_BYTES, ChiralDyadicArena64, ChiralDyadicCell64, HelicalPhaseT2,
};

pub use gnc::{
    DEFAULT_MEAN_MOTION, DEFAULT_ORBIT_RADIUS_M, EARTH_MU, GncAuditSummary, GncStepOutput,
    GuidanceConfig6Dof, SpacecraftConfig6Dof, SpacecraftState6Dof, gnc_compute_commands,
    gnc_run_terminal_audit, gnc_step_rk4, quaternion_conjugate, quaternion_from_two_vectors,
    quaternion_multiply, quaternion_norm, quaternion_normalize, quaternion_to_rot_matrix,
};
pub use lob::{
    L3Event, LOB_ARENA_ALIGN, LOB_ARENA_BYTES, LobAction, LobEngine, LobSide, LobSnapshot,
};
pub use stylo::{
    CausalClass, StyloTrackerEngine, TRACKER_ARENA_ALIGN, TRACKER_ARENA_BYTES, TrackSnapshot,
    TrackerFrameReport, render_synthetic_y8_frame,
};
pub use triad::{
    CayleySo16Result, ContactEdgeSpec, ContactNodeSpec, KelvinMandelSo6Result, MoreauContactResult,
    MorseGate1DResult, MorseRegime, PathionMulResult, SoSkewStepResult, TRIAD_ARENA_ALIGN,
    TRIAD_ARENA_BYTES, TriadEngine, TriadTelemetrySnapshot, pathion_q88_mul,
};

/// Unified error type returned by `aegis-triad-bridge` safe wrappers.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum BridgeError {
    #[error("non-finite floating-point value in {field}")]
    NonFiniteInput { field: &'static str },
    #[error("invalid dimension for {field}: expected {expected}, got {actual}")]
    InvalidDimension {
        field: &'static str,
        expected: String,
        actual: usize,
    },
    #[error("invalid input for {field}: {reason}")]
    InvalidInput {
        field: &'static str,
        reason: &'static str,
    },
    #[error("underlying Triad kernel returned error code {code} in {op}")]
    KernelError { op: &'static str, code: i32 },
}

/// Combined SRAM footprint and 64-byte alignment telemetry across all three Triad arenas.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArenaTelemetryReport {
    pub triad_arena_bytes: usize,
    pub triad_arena_align: usize,
    pub tracker_arena_bytes: usize,
    pub tracker_arena_align: usize,
    pub lob_arena_bytes: usize,
    pub lob_arena_align: usize,
    pub total_sram_bytes: usize,
    pub all_64b_aligned: bool,
    pub triad_steps: u32,
    pub tracker_frames: u64,
    pub lob_ticks: u64,
}

/// Collects a deterministic SRAM footprint & alignment telemetry report for live arenas.
pub fn collect_arena_telemetry(
    triad: &TriadEngine,
    tracker: &StyloTrackerEngine,
    lob: &LobEngine,
) -> ArenaTelemetryReport {
    ArenaTelemetryReport {
        triad_arena_bytes: TRIAD_ARENA_BYTES,
        triad_arena_align: TRIAD_ARENA_ALIGN,
        tracker_arena_bytes: TRACKER_ARENA_BYTES,
        tracker_arena_align: TRACKER_ARENA_ALIGN,
        lob_arena_bytes: LOB_ARENA_BYTES,
        lob_arena_align: LOB_ARENA_ALIGN,
        total_sram_bytes: TRIAD_ARENA_BYTES + TRACKER_ARENA_BYTES + LOB_ARENA_BYTES,
        all_64b_aligned: triad.is_64b_aligned() && tracker.is_64b_aligned() && lob.is_64b_aligned(),
        triad_steps: triad.step_counter(),
        tracker_frames: tracker.frame_idx(),
        lob_ticks: lob.ticks_processed(),
    }
}

/// Allocates a zero-initialized `Box<T>` directly on the heap respecting `T`'s alignment
/// (64 bytes for Triad arenas) without materializing an ~895 KB stack temporary.
///
/// # Safety
/// Caller guarantees that an all-zero bit pattern is valid for `T` before in-place initialization.
pub(crate) unsafe fn alloc_zeroed_boxed<T>() -> Box<T> {
    let layout = std::alloc::Layout::new::<T>();
    assert!(layout.size() > 0, "cannot allocate zero-sized arena");
    // SAFETY: `layout.size() > 0` and caller guarantees all-zero bytes are a valid bit pattern
    // for `T` (pure C-ABI numeric arrays and scalars), and `Box::from_raw` pairs with the
    // global allocator using the identical `Layout::new::<T>()`.
    unsafe {
        let raw = std::alloc::alloc_zeroed(layout).cast::<T>();
        if raw.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Box::from_raw(raw)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arena_sizes_and_64b_alignment_hold() {
        let triad = TriadEngine::new();
        let tracker = StyloTrackerEngine::new();
        let lob = LobEngine::new();

        let report = collect_arena_telemetry(&triad, &tracker, &lob);
        assert_eq!(report.triad_arena_bytes, 894_912);
        assert_eq!(report.tracker_arena_bytes, 677_952);
        assert_eq!(report.lob_arena_bytes, 254_720);
        assert_eq!(report.total_sram_bytes, 1_827_584);
        assert_eq!(report.triad_arena_align, 64);
        assert_eq!(report.tracker_arena_align, 64);
        assert_eq!(report.lob_arena_align, 64);
        assert!(report.all_64b_aligned);
    }

    #[test]
    fn triad_operators_deterministic_and_accurate() {
        let mut engine_a = TriadEngine::new();
        let mut engine_b = TriadEngine::new();

        // 1. so(C) skew step
        let u = [0.5f32, -0.25, 0.75, 0.125, -0.5, 0.25, 0.1, -0.2];
        let v = [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let r1 = engine_a.so_skew_step(&u, &v, 0.05).unwrap();
        let r2 = engine_b.so_skew_step(&u, &v, 0.05).unwrap();
        assert_eq!(r1, r2);
        assert!(r1.radial_drift <= 1.0e-5, "drift={}", r1.radial_drift);

        // 2. Cayley SO(16)
        let mut v16 = [0.0f32; 16];
        v16[0] = 1.0;
        v16[5] = 0.5;
        let c1 = engine_a.cayley_so16(0, 5, 0.35, &v16).unwrap();
        let c2 = engine_b.cayley_so16(0, 5, 0.35, &v16).unwrap();
        assert_eq!(c1, c2);
        assert!(c1.radial_drift <= 1.0e-5);

        // 3. Kelvin-Mandel SO(6)
        let theta = 0.4f32;
        let r_so3 = [
            theta.cos(),
            -theta.sin(),
            0.0,
            theta.sin(),
            theta.cos(),
            0.0,
            0.0,
            0.0,
            1.0,
        ];
        let mut c_base = [0.0f32; 36];
        for i in 0..6 {
            c_base[i * 6 + i] = 10.0 + i as f32;
        }
        let km1 = engine_a.kelvin_mandel_so6(&r_so3, &c_base).unwrap();
        let km2 = engine_b.kelvin_mandel_so6(&r_so3, &c_base).unwrap();
        assert_eq!(km1, km2);
        assert!(
            km1.trace_residual <= 1.0e-4,
            "trace_residual={}",
            km1.trace_residual
        );

        // 4. Moreau contact SE(2): edge (u=0 -> v=1) normal points from ego toward obstacle (+1, 0).
        //    Ego velocity (2.0, 0.5) has penetrating component +2.0 -> projected to (0.0, 0.5).
        let nodes = vec![
            ContactNodeSpec {
                id: 0,
                x: 0.0,
                y: 0.0,
                mass: 1.0,
                radius: 1.0,
                is_fixed: false,
                ..Default::default()
            },
            ContactNodeSpec {
                id: 1,
                x: 2.0,
                y: 0.0,
                mass: 100.0,
                radius: 1.0,
                is_fixed: true,
                ..Default::default()
            },
        ];
        let edges = vec![ContactEdgeSpec {
            u: 0,
            v: 1,
            normal_x: 1.0,
            normal_y: 0.0,
            contact_distance: 0.0,
            is_active: true,
            edge_type: 0,
        }];
        let mc = engine_a
            .moreau_contact_se2(&nodes, &edges, 0, 2.0, 0.5)
            .unwrap();
        assert!(mc.clamped, "expected clamp, got {:?}", mc);
        assert!(mc.proj_dx <= 1.0e-5, "expected x clamped, got {:?}", mc);
        assert!((mc.proj_dy - 0.5).abs() <= 1.0e-5);
        assert!(mc.min_normal_velocity >= -1.0e-5);

        // 5. Morse 1D gate: nominal -> spike -> return => GlintRejected
        engine_a.reset();
        engine_a
            .set_morse_params(0.01, 10.828, 1_000_000_000)
            .unwrap();
        let s0 = engine_a.morse_gate_1d(10.0, 1_000_000).unwrap();
        assert_eq!(s0.regime, MorseRegime::Nominal);
        let s1 = engine_a.morse_gate_1d(10.0, 1_000_000).unwrap();
        assert_eq!(s1.regime, MorseRegime::Nominal);
        let s2 = engine_a.morse_gate_1d(25.0, 1_000_000).unwrap();
        assert_eq!(s2.regime, MorseRegime::PendingImpulse);
        let s3 = engine_a.morse_gate_1d(10.0, 1_000_000).unwrap();
        assert_eq!(s3.regime, MorseRegime::GlintRejected);
        assert_eq!(s3.total_glints, 1);

        // 6. Pathion Q8.8 mul parity
        let mut a = [0i16; 32];
        let mut b = [0i16; 32];
        a[0] = 256; // 1.0 in Q8.8
        a[3] = 128; // 0.5
        b[0] = 256;
        b[7] = -128;
        let pm = pathion_q88_mul(&a, &b, true);
        assert!(pm.recursive_parity_exact);
        assert_eq!(pm.product[0], 256);
    }

    #[test]
    fn stylo_tracker_and_gnc_deterministic() {
        let mut t1 = StyloTrackerEngine::new();
        let mut t2 = StyloTrackerEngine::new();

        let frames: Vec<Vec<u8>> = (0..6)
            .map(|k| {
                let x = 30.0 + k as f32 * 2.5;
                let y = 50.0 + k as f32 * 1.0;
                render_synthetic_y8_frame(128, 128, &[(x, y, 2.0, 240)])
            })
            .collect();

        let r1 = t1
            .track_sequence_y8(&frames, 128, 128, 1.0 / 240.0)
            .unwrap();
        let r2 = t2
            .track_sequence_y8(&frames, 128, 128, 1.0 / 240.0)
            .unwrap();
        assert_eq!(r1, r2);
        assert!(!r1.last().unwrap().tracks.is_empty());

        let audit = gnc_run_terminal_audit(
            500.0,
            0.05,
            180.0,
            15.0,
            [0.0, 0.25, 0.0],
            &[40, 120, 260, 480],
        )
        .unwrap();
        assert!(
            audit.intercept_success,
            "expected docking <= 0.05m, got {:?}",
            audit
        );
        assert!(audit.final_miss_distance_m <= 0.05);
        assert!(audit.final_quat_norm_residual < 1.0e-12);
        assert!(audit.glints_rejected >= 4);
        assert_eq!(audit.neural_weights, 0);
    }

    #[test]
    fn lob_purification_and_morse_gate_deterministic() {
        let mut l1 = LobEngine::new();
        let mut l2 = LobEngine::new();

        let events = vec![
            L3Event {
                action: LobAction::Add,
                order_id: 1,
                side: LobSide::Bid,
                price: 10_000,
                volume: 500,
                timestamp_ns: 1_000_000,
            },
            L3Event {
                action: LobAction::Add,
                order_id: 2,
                side: LobSide::Ask,
                price: 10_002,
                volume: 400,
                timestamp_ns: 1_100_000,
            },
            // Rapid spoof add + cancel on ask
            L3Event {
                action: LobAction::Add,
                order_id: 99,
                side: LobSide::Ask,
                price: 10_002,
                volume: 5_000,
                timestamp_ns: 1_200_000,
            },
            L3Event {
                action: LobAction::Cancel,
                order_id: 99,
                side: LobSide::Ask,
                price: 10_002,
                volume: 5_000,
                timestamp_ns: 1_250_000,
            },
            // Genuine aggressive execute on ask
            L3Event {
                action: LobAction::Execute,
                order_id: 2,
                side: LobSide::Ask,
                price: 10_002,
                volume: 100,
                timestamp_ns: 2_000_000,
            },
        ];

        let s1 = l1.process_batch(&events).unwrap();
        let s2 = l2.process_batch(&events).unwrap();
        assert_eq!(s1, s2);
        assert_eq!(s1.ticks_processed, 5);
        assert_eq!(s1.best_bid_price, 10_000);
        assert_eq!(s1.best_ask_price, 10_002);
        assert_eq!(s1.total_trades_volume, 100);
        assert!(s1.micro_price > 10_000.0 && s1.micro_price < 10_002.0);

        l1.set_morse_params(0.01, 10.828, 1_000_000_000).unwrap();
        assert_eq!(
            l1.step_morse_gate(10001.0, 1_000_000).unwrap().regime,
            MorseRegime::Nominal
        );
        assert_eq!(
            l1.step_morse_gate(10001.0, 1_000_000).unwrap().regime,
            MorseRegime::Nominal
        );
        assert_eq!(
            l1.step_morse_gate(10050.0, 1_000_000).unwrap().regime,
            MorseRegime::PendingImpulse
        );
        assert_eq!(
            l1.step_morse_gate(10050.0, 1_000_000).unwrap().regime,
            MorseRegime::StepManeuver
        );
    }
}
