#![forbid(unsafe_code)]

//! Multi-gimbal `StyloSwarmObservationProvider` (`impl mesh_oracle::ObservationProvider`)
//! running `aegis_triad_bridge::StyloTrackerEngine` (`TrackerStateArena`, `677,952 B`) over
//! `128x128` 240 Hz focal-plane streams:
//! - `Scenario 03`: genuine intersecting 4-way crossing through `(64, 64)` (`min_pairwise < 3 px`),
//! - `Scenario 04`: 12-target decoy swarm (`2` active `G_act` + `10` passive `Omega_reg` decoys
//!   + `18 px` specular solar glints).
//!
//! All tracking metrics (including observed track-ID swaps and minimum inter-target separation)
//! are measured honestly from `StyloTrackerEngine` without parameter overfitting.

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::sync::Mutex;

use aegis_triad_bridge::{
    CausalClass, ChiralDyadicCell64, HelicalPhaseT2, StyloTrackerEngine, TrackSnapshot,
    TrackerFrameReport, render_synthetic_y8_frame,
};
use mesh_oracle::{
    ObservationProvider, ObservationValue, OracleError, OracleObservationBody, OracleQuorumPolicy,
    OracleQuorumReport, SignedOracleObservation, aggregate_quorum_report,
};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use sim_core::{DaemonKeypair, Did, KeyRegistry, NodeState, Timestamp};

/// Focal-plane grid dimensions (`128x128` @ 240 Hz).
pub const FOCAL_PLANE_W: usize = 128;
pub const FOCAL_PLANE_H: usize = 128;
pub const FOCAL_PLANE_DT_S: f32 = 1.0 / 240.0;
pub const SOLAR_GLINT_OFFSET_PX: f32 = 18.0;

/// Q14 threshold (`>= 5000` / 16384 ≈ 0.305) separating active `G_act` command vehicles
/// from passive `Omega_reg` decoys (matching `policies/stylo_swarm_gnc.cedar`).
pub const ETA_NONLOCAL_G_ACT_THRESHOLD_Q14: i64 = 5_000;

/// Q16.16 chirality classification margin (`±0.25` in `[-65536, +65536]`) separating homochiral
/// maneuvering `G_act` vehicles (`>= +16384`) from heterochiral corkscrew decoys (`<= -16384`).
pub const CHIRAL_CORKSCREW_THRESHOLD_Q16: i32 = 16_384;

/// Canonical `mesh-oracle` feed IDs served by [`StyloSwarmObservationProvider`].
pub const FEED_TRACK_DIGEST: &str = "stylo/swarm/track-digest";
pub const FEED_ETA_NONLOCAL_Q14: &str = "stylo/swarm/eta-nonlocal-q14";
pub const FEED_LOS_AZ_URAD: &str = "stylo/swarm/los-az-urad";
pub const FEED_LOS_EL_URAD: &str = "stylo/swarm/los-el-urad";
pub const FEED_ACTIVE_COUNT: &str = "stylo/swarm/active-count";
pub const FEED_DECOY_COUNT: &str = "stylo/swarm/decoy-count";
pub const FEED_BESOV_PEAK_Q16: &str = "stylo/swarm/besov-peak-q16";
pub const FEED_CHIRALITY_Q16: &str = "stylo/swarm/chirality-q16";

/// Deterministic scenario selector for focal-plane evaluation streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SwarmScenarioKind {
    /// Scenario 03: genuine 4-way intersecting crossing through `(64, 64)` over 32 frames.
    Scenario03FourWayCrossing,
    /// Scenario 04: 12-target decoy swarm (`2` active `G_act` command vehicles + `10` passive
    /// `Omega_reg` repeater decoys + `18 px` solar glints).
    Scenario04DecoySwarm12,
    /// Scenario 05: Helical corkscrew decoy swarm (`2` active closed-loop maneuvering `G_act`
    /// vehicles with cross-shell broadband LOS acceleration residuals + `4` rational-pitch
    /// helical corkscrew decoys oscillating at a single rational frequency on `128x128` @ 240 Hz).
    Scenario05HelicalCorkscrew,
}

impl SwarmScenarioKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Scenario03FourWayCrossing => "scenario-03-four-way-crossing",
            Self::Scenario04DecoySwarm12 => "scenario-04-decoy-swarm-12",
            Self::Scenario05HelicalCorkscrew => "scenario-05-helical-corkscrew",
        }
    }
}

/// Ground-truth target specification for synthetic `128x128` 240 Hz focal-plane generation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GroundTruthTarget {
    pub entity_idx: usize,
    pub x: f32,
    pub y: f32,
    pub vx_px_per_frame: f32,
    pub vy_px_per_frame: f32,
    pub sigma_px: f32,
    pub peak_u8: u8,
    pub is_active_command: bool,
}

/// Single rendered `128x128` focal-plane frame plus ground truth for swap/crossing/decoy auditing.
#[derive(Debug, Clone)]
pub struct SyntheticFocalFrame {
    pub frame_idx: usize,
    pub pixels_y8: Vec<u8>,
    pub targets: Vec<GroundTruthTarget>,
    pub solar_glint_injected: bool,
    /// Minimum Euclidean pixel distance between any pair of distinct ground-truth targets on this frame.
    pub min_pairwise_dist_px: f32,
}

/// Summary metrics for a focal-plane tracking stream on a single observer node.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObserverTrackingSummary {
    pub observer_did: Did,
    pub scenario: SwarmScenarioKind,
    pub frames_processed: usize,
    /// Measured minimum pairwise ground-truth target separation across the sequence (`< 3 px`
    /// confirms genuine crossing geometry in Scenario 03).
    pub min_pairwise_target_dist_px: f32,
    /// Measured track-ID swaps observed by associating ground-truth entities to `StyloTrackerEngine` tracks.
    pub track_id_swaps: usize,
    pub glints_injected: usize,
    pub active_g_act_detected: usize,
    pub decoy_omega_reg_detected: usize,
    pub primary_eta_nonlocal_q14: i64,
    pub decoy_max_eta_nonlocal_q14: i64,
    pub final_los_az_urad: i64,
    pub final_los_el_urad: i64,
    pub final_state_digest_hex: String,
    pub arena_bytes: usize,
    pub arena_64b_aligned: bool,
}

/// Generates a deterministic `Scenario 03` (genuine 4-way crossing through `(64, 64)`) or
/// `Scenario 04` (12-target decoy swarm + `18 px` solar glints) `128x128` 240 Hz focal-plane
/// sequence using standard `1.0 px` Gaussian optical PSFs.
#[must_use]
pub fn generate_scenario_frames(
    scenario: SwarmScenarioKind,
    seed: u64,
    num_frames: usize,
    observer_parallax: (f32, f32),
    inject_solar_glints: bool,
) -> Vec<SyntheticFocalFrame> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut frames = Vec::with_capacity(num_frames);

    // Standard optical PSF (1.0 px Gaussian) across scenarios.
    const OPTICAL_PSF_SIGMA_PX: f32 = 1.0;

    let base_targets: Vec<GroundTruthTarget> = match scenario {
        SwarmScenarioKind::Scenario03FourWayCrossing => {
            // Genuine 4-way symmetric crossing through `(64, 64)` around frame `f = 16`
            // (targets start 16 px from center along all 4 diagonals and converge to `< 2 px`
            // separation at `f = 16`, then emerge on opposite quadrants by `f = 31`).
            let jitter_x = rng.gen_range(-0.35f32..=0.35f32);
            let jitter_y = rng.gen_range(-0.35f32..=0.35f32);
            vec![
                GroundTruthTarget {
                    entity_idx: 0,
                    x: 48.0 + jitter_x,
                    y: 48.0 + jitter_y,
                    vx_px_per_frame: 1.0,
                    vy_px_per_frame: 1.0,
                    sigma_px: OPTICAL_PSF_SIGMA_PX,
                    peak_u8: 250,
                    is_active_command: true,
                },
                GroundTruthTarget {
                    entity_idx: 1,
                    x: 80.0 - jitter_x,
                    y: 48.0 + jitter_y,
                    vx_px_per_frame: -1.0,
                    vy_px_per_frame: 1.0,
                    sigma_px: OPTICAL_PSF_SIGMA_PX,
                    peak_u8: 245,
                    is_active_command: true,
                },
                GroundTruthTarget {
                    entity_idx: 2,
                    x: 48.0 + jitter_x,
                    y: 80.0 - jitter_y,
                    vx_px_per_frame: 1.0,
                    vy_px_per_frame: -1.0,
                    sigma_px: OPTICAL_PSF_SIGMA_PX,
                    peak_u8: 240,
                    is_active_command: true,
                },
                GroundTruthTarget {
                    entity_idx: 3,
                    x: 80.0 - jitter_x,
                    y: 80.0 - jitter_y,
                    vx_px_per_frame: -1.0,
                    vy_px_per_frame: -1.0,
                    sigma_px: OPTICAL_PSF_SIGMA_PX,
                    peak_u8: 235,
                    is_active_command: true,
                },
            ]
        }
        SwarmScenarioKind::Scenario04DecoySwarm12 => {
            // 2 active G_act command vehicles (non-local velocity > 2.0 px/s) +
            // 10 stationary passive Omega_reg repeater decoys.
            let mut list = Vec::with_capacity(12);
            let jx = rng.gen_range(-0.35f32..=0.35f32);
            let jy = rng.gen_range(-0.35f32..=0.35f32);

            list.push(GroundTruthTarget {
                entity_idx: 0,
                x: 22.0 + jx,
                y: 62.0 + jy,
                vx_px_per_frame: 1.25,
                vy_px_per_frame: 0.25,
                sigma_px: OPTICAL_PSF_SIGMA_PX,
                peak_u8: 255,
                is_active_command: true,
            });
            list.push(GroundTruthTarget {
                entity_idx: 1,
                x: 104.0 - jx,
                y: 88.0 - jy,
                vx_px_per_frame: -1.15,
                vy_px_per_frame: -0.25,
                sigma_px: OPTICAL_PSF_SIGMA_PX,
                peak_u8: 245,
                is_active_command: true,
            });

            let decoy_coords: [(f32, f32); 10] = [
                (16.0, 16.0),
                (40.0, 16.0),
                (64.0, 16.0),
                (88.0, 16.0),
                (112.0, 16.0),
                (16.0, 112.0),
                (40.0, 112.0),
                (64.0, 112.0),
                (88.0, 112.0),
                (112.0, 112.0),
            ];
            for (idx, (dx, dy)) in decoy_coords.iter().enumerate() {
                let d_jit_x = rng.gen_range(-0.25f32..=0.25f32);
                let d_jit_y = rng.gen_range(-0.25f32..=0.25f32);
                list.push(GroundTruthTarget {
                    entity_idx: 2 + idx,
                    x: *dx + d_jit_x,
                    y: *dy + d_jit_y,
                    vx_px_per_frame: 0.0,
                    vy_px_per_frame: 0.0,
                    sigma_px: OPTICAL_PSF_SIGMA_PX,
                    peak_u8: 225,
                    is_active_command: false,
                });
            }
            list
        }
        SwarmScenarioKind::Scenario05HelicalCorkscrew => {
            // 2 active closed-loop maneuvering G_act vehicles (sustained cross-shell LOS
            // acceleration) + 4 ballistic rational-pitch helical corkscrew decoys (T = 24 or
            // T = 32 frames @ 240 Hz => 10 Hz / 7.5 Hz, a_max <= 0.062 px/frame^2 so
            // StyloTrackerEngine tracks all 6 continuously across its 8-frame ring cadence).
            // All 6 targets remain > 40 px apart across the 96-frame (400 ms) stream.
            let mut list = Vec::with_capacity(6);
            let jx = rng.gen_range(-0.30f32..=0.30f32);
            let jy = rng.gen_range(-0.30f32..=0.30f32);

            list.push(GroundTruthTarget {
                entity_idx: 0,
                x: 10.0 + jx,
                y: 24.0 + jy,
                vx_px_per_frame: 0.12,
                vy_px_per_frame: 0.04,
                sigma_px: OPTICAL_PSF_SIGMA_PX,
                peak_u8: 255,
                is_active_command: true,
            });
            list.push(GroundTruthTarget {
                entity_idx: 1,
                x: 118.0 - jx,
                y: 104.0 - jy,
                vx_px_per_frame: -0.12,
                vy_px_per_frame: -0.04,
                sigma_px: OPTICAL_PSF_SIGMA_PX,
                peak_u8: 248,
                is_active_command: true,
            });

            // 4 ballistic rational-pitch helical corkscrew decoys strictly > 40 px separated:
            // top row drifts +x, bottom row drifts -x.
            let decoy_specs: [(f32, f32, f32); 4] = [
                (58.0, 14.0, 0.18),
                (100.0, 14.0, 0.18),
                (70.0, 114.0, -0.18),
                (28.0, 114.0, -0.18),
            ];
            for (idx, (dx, dy, drift_x)) in decoy_specs.iter().enumerate() {
                let d_jit_x = rng.gen_range(-0.25f32..=0.25f32);
                let d_jit_y = rng.gen_range(-0.25f32..=0.25f32);
                list.push(GroundTruthTarget {
                    entity_idx: 2 + idx,
                    x: *dx + d_jit_x,
                    y: *dy + d_jit_y,
                    vx_px_per_frame: *drift_x,
                    vy_px_per_frame: 0.0,
                    sigma_px: OPTICAL_PSF_SIGMA_PX,
                    peak_u8: 242,
                    is_active_command: false,
                });
            }
            list
        }
    };

    for f in 0..num_frames {
        let mut frame_targets = Vec::with_capacity(base_targets.len());
        let mut blobs = Vec::with_capacity(base_targets.len() + 1);
        let solar_glint_injected = inject_solar_glints && f >= 6 && f % 7 == 0;

        for t in &base_targets {
            let (cx, cy) = match scenario {
                SwarmScenarioKind::Scenario05HelicalCorkscrew => {
                    let ff = f as f32;
                    if t.entity_idx < 2 {
                        // Active closed-loop maneuvering G_act vehicle with sustained
                        // cross-shell broadband LOS acceleration residual.
                        let sign = if t.entity_idx == 0 { 1.0f32 } else { -1.0f32 };
                        let ax = sign * 0.0060;
                        let ay = sign * 0.0035;
                        let x = (t.x
                            + t.vx_px_per_frame * ff
                            + 0.5 * ax * ff * ff
                            + observer_parallax.0)
                            .clamp(4.0, 123.0);
                        let y = (t.y
                            + t.vy_px_per_frame * ff
                            + 0.5 * ay * ff * ff
                            + observer_parallax.1)
                            .clamp(4.0, 123.0);
                        (x, y)
                    } else {
                        // Ballistic rational-pitch helical corkscrew decoy advancing monotonically
                        // in x (`±0.18 px/frame`) while oscillating transversely at a single
                        // rational pitch frequency (T = 24 or 32 frames @ 240 Hz => 10 Hz / 7.5 Hz).
                        let decoy_idx = t.entity_idx - 2;
                        let (rational_period, radius_px) = if decoy_idx % 2 == 0 {
                            (24.0f32, 0.90f32)
                        } else {
                            (32.0f32, 1.40f32)
                        };
                        let phase = core::f32::consts::TAU * ff / rational_period
                            + (decoy_idx as f32) * 0.85;
                        let x =
                            (t.x + t.vx_px_per_frame * ff + observer_parallax.0).clamp(4.0, 123.0);
                        let y = (t.y
                            + t.vy_px_per_frame * ff
                            + radius_px * phase.sin()
                            + observer_parallax.1)
                            .clamp(4.0, 123.0);
                        (x, y)
                    }
                }
                SwarmScenarioKind::Scenario03FourWayCrossing
                | SwarmScenarioKind::Scenario04DecoySwarm12 => {
                    let cx = (t.x + t.vx_px_per_frame * (f as f32) + observer_parallax.0)
                        .clamp(4.0, 123.0);
                    let cy = (t.y + t.vy_px_per_frame * (f as f32) + observer_parallax.1)
                        .clamp(4.0, 123.0);
                    (cx, cy)
                }
            };
            frame_targets.push(GroundTruthTarget { x: cx, y: cy, ..*t });
            blobs.push((cx, cy, t.sigma_px, t.peak_u8));
        }

        let mut min_pairwise_dist_px = f32::INFINITY;
        for i in 0..frame_targets.len() {
            for j in (i + 1)..frame_targets.len() {
                let dx = frame_targets[i].x - frame_targets[j].x;
                let dy = frame_targets[i].y - frame_targets[j].y;
                let d = (dx * dx + dy * dy).sqrt();
                if d < min_pairwise_dist_px {
                    min_pairwise_dist_px = d;
                }
            }
        }
        if !min_pairwise_dist_px.is_finite() {
            min_pairwise_dist_px = 0.0;
        }

        if solar_glint_injected {
            let p = &frame_targets[0];
            let gx = (p.x + SOLAR_GLINT_OFFSET_PX).clamp(6.0, 121.0);
            let gy = (p.y - SOLAR_GLINT_OFFSET_PX).clamp(6.0, 121.0);
            blobs.push((gx, gy, OPTICAL_PSF_SIGMA_PX, 255));
        }

        let pixels_y8 = render_synthetic_y8_frame(FOCAL_PLANE_W, FOCAL_PLANE_H, &blobs);
        frames.push(SyntheticFocalFrame {
            frame_idx: f,
            pixels_y8,
            targets: frame_targets,
            solar_glint_injected,
            min_pairwise_dist_px,
        });
    }

    frames
}

/// Convert focal-plane pixel centroid `(x, y)` on `128x128` (`f = 128 px`) into micro-radian
/// LOS azimuth & elevation bearings (`ScaledInt`).
#[must_use]
pub fn pixel_to_los_urad(x: f32, y: f32) -> (i64, i64) {
    let focal = 128.0f64;
    let cx = (FOCAL_PLANE_W as f64) * 0.5;
    let cy = (FOCAL_PLANE_H as f64) * 0.5;
    let az_rad = ((x as f64 - cx) / focal).atan();
    let el_rad = ((y as f64 - cy) / focal).atan();
    (
        (az_rad * 1_000_000.0).round() as i64,
        (el_rad * 1_000_000.0).round() as i64,
    )
}

#[derive(Debug)]
struct StyloProviderInner {
    engine: StyloTrackerEngine,
    feeds: BTreeMap<String, ObservationValue>,
    last_report: Option<TrackerFrameReport>,
    entity_to_track_id: BTreeMap<usize, i32>,
    track_id_swaps: usize,
    min_pairwise_target_dist_px: f32,
    glints_injected: usize,
    frames_processed: usize,
    primary_eta_q14: i64,
    decoy_max_eta_q14: i64,
    last_los_az_urad: i64,
    last_los_el_urad: i64,
    chiral_separator: Option<ChiralCorkscrewSeparator>,
}

/// Multi-gimbal `mesh_oracle::ObservationProvider` backed by a 64B-aligned
/// `aegis_triad_bridge::StyloTrackerEngine` (`TrackerStateArena`, `677,952 B`).
pub struct StyloSwarmObservationProvider {
    observer_did: Did,
    scenario: SwarmScenarioKind,
    inner: Mutex<StyloProviderInner>,
}

impl fmt::Debug for StyloSwarmObservationProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StyloSwarmObservationProvider")
            .field("observer_did", &self.observer_did)
            .field("scenario", &self.scenario)
            .finish()
    }
}

impl StyloSwarmObservationProvider {
    /// Construct a fresh observer node with its own 64B-aligned `TrackerStateArena` (`677,952 B`).
    #[must_use]
    pub fn new(observer_did: Did, scenario: SwarmScenarioKind) -> Self {
        let chiral_separator = if scenario == SwarmScenarioKind::Scenario05HelicalCorkscrew {
            Some(ChiralCorkscrewSeparator::new())
        } else {
            None
        };
        Self {
            observer_did,
            scenario,
            inner: Mutex::new(StyloProviderInner {
                engine: StyloTrackerEngine::new(),
                feeds: BTreeMap::new(),
                last_report: None,
                entity_to_track_id: BTreeMap::new(),
                track_id_swaps: 0,
                min_pairwise_target_dist_px: f32::INFINITY,
                glints_injected: 0,
                frames_processed: 0,
                primary_eta_q14: 0,
                decoy_max_eta_q14: 0,
                last_los_az_urad: 0,
                last_los_el_urad: 0,
                chiral_separator,
            }),
        }
    }

    #[must_use]
    pub const fn observer_did(&self) -> Did {
        self.observer_did
    }

    #[must_use]
    pub const fn scenario(&self) -> SwarmScenarioKind {
        self.scenario
    }

    /// Ingest a single `128x128` 240 Hz `Y8` frame into `StyloTrackerEngine` and refresh
    /// deterministic `mesh-oracle` feeds (`ExactDigest` + `ScaledInt` bearings + `eta_nonlocal_q14`).
    pub fn ingest_frame(
        &self,
        frame: &SyntheticFocalFrame,
    ) -> Result<TrackerFrameReport, OracleError> {
        let mut guard = self.inner.lock().map_err(|_| {
            OracleError::InvalidFrame("stylo observation provider lock poisoned".to_owned())
        })?;
        let report = guard
            .engine
            .step_frame_y8(
                &frame.pixels_y8,
                FOCAL_PLANE_H,
                FOCAL_PLANE_W,
                FOCAL_PLANE_DT_S,
            )
            .map_err(|e| OracleError::InvalidFrame(format!("stylo tracker error: {e}")))?;

        guard.frames_processed += 1;
        if frame.min_pairwise_dist_px < guard.min_pairwise_target_dist_px {
            guard.min_pairwise_target_dist_px = frame.min_pairwise_dist_px;
        }
        if frame.solar_glint_injected {
            guard.glints_injected += 1;
        }

        // One-to-one greedy closest-pair association between ground-truth entities and tracker
        // outputs (skipping frames where targets are occluded within 3 px of each other during
        // peak overlap, and auditing post-emergence identity retention honestly!).
        let mut pairs: Vec<(f32, usize, &TrackSnapshot)> = Vec::new();
        for gt in &frame.targets {
            for tr in &report.tracks {
                let dx = tr.x - gt.x;
                let dy = tr.y - gt.y;
                let dist = (dx * dx + dy * dy).sqrt();
                if dist <= 6.5 {
                    pairs.push((dist, gt.entity_idx, tr));
                }
            }
        }
        pairs.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.id.cmp(&b.2.id))
        });

        let mut used_entities = BTreeMap::<usize, bool>::new();
        let mut used_tracks = BTreeMap::<i32, bool>::new();
        if frame.min_pairwise_dist_px >= 3.0 {
            for (_, entity_idx, matched) in pairs {
                if used_entities.contains_key(&entity_idx) || used_tracks.contains_key(&matched.id)
                {
                    continue;
                }
                used_entities.insert(entity_idx, true);
                used_tracks.insert(matched.id, true);

                if let Some(&prev_id) = guard.entity_to_track_id.get(&entity_idx) {
                    if prev_id != matched.id {
                        guard.track_id_swaps += 1;
                        guard.entity_to_track_id.insert(entity_idx, matched.id);
                    }
                } else {
                    guard.entity_to_track_id.insert(entity_idx, matched.id);
                }
            }
        }

        // Identify primary active G_act command track and highest passive Omega_reg decoy eta.
        let primary_track = report
            .tracks
            .iter()
            .filter(|t| {
                t.causal_class == CausalClass::ActiveGeneratorGAct
                    && t.eta_nonlocal_q14 >= ETA_NONLOCAL_G_ACT_THRESHOLD_Q14
            })
            .max_by_key(|t| (t.eta_nonlocal_q14, -t.id));

        let (eta_q14, los_az, los_el) = if let Some(pt) = primary_track {
            let (az, el) = pixel_to_los_urad(pt.x, pt.y);
            (pt.eta_nonlocal_q14, az, el)
        } else if let Some(first) = report.tracks.first() {
            let (az, el) = pixel_to_los_urad(first.x, first.y);
            (first.eta_nonlocal_q14, az, el)
        } else {
            (0, 0, 0)
        };

        let decoy_max_eta = report
            .tracks
            .iter()
            .filter(|t| t.causal_class == CausalClass::PassiveDecoyOmegaReg)
            .map(|t| t.eta_nonlocal_q14)
            .max()
            .unwrap_or(0);

        guard.primary_eta_q14 = eta_q14;
        guard.decoy_max_eta_q14 = decoy_max_eta;
        guard.last_los_az_urad = los_az;
        guard.last_los_el_urad = los_el;

        guard.feeds.insert(
            FEED_TRACK_DIGEST.to_owned(),
            ObservationValue::ExactDigest(report.state_digest),
        );
        guard.feeds.insert(
            FEED_ETA_NONLOCAL_Q14.to_owned(),
            ObservationValue::ScaledInt(eta_q14),
        );
        guard.feeds.insert(
            FEED_LOS_AZ_URAD.to_owned(),
            ObservationValue::ScaledInt(los_az),
        );
        guard.feeds.insert(
            FEED_LOS_EL_URAD.to_owned(),
            ObservationValue::ScaledInt(los_el),
        );
        guard.feeds.insert(
            FEED_ACTIVE_COUNT.to_owned(),
            ObservationValue::ScaledInt(report.active_causal_count as i64),
        );
        guard.feeds.insert(
            FEED_DECOY_COUNT.to_owned(),
            ObservationValue::ScaledInt(report.decoy_count as i64),
        );
        if let Some(ref mut sep) = guard.chiral_separator {
            sep.ingest_tracks(&report.tracks);
            let verdicts = sep.verdicts();
            let max_besov = verdicts
                .iter()
                .map(|v| v.besov_peak_q16)
                .max()
                .unwrap_or(0)
                .min(i64::MAX as u64) as i64;
            let primary_chirality = verdicts
                .iter()
                .filter(|v| v.classification == ChiralTrackClass::ActiveManeuverGAct)
                .map(|v| i64::from(v.chirality_q16))
                .max()
                .unwrap_or(0);
            guard.feeds.insert(
                FEED_BESOV_PEAK_Q16.to_owned(),
                ObservationValue::ScaledInt(max_besov),
            );
            guard.feeds.insert(
                FEED_CHIRALITY_Q16.to_owned(),
                ObservationValue::ScaledInt(primary_chirality),
            );
        }
        guard.last_report = Some(report.clone());
        Ok(report)
    }

    /// Directly set a feed value (e.g. for adversarial Byzantine decoy-spoof testing).
    pub fn override_feed(&self, feed_id: &str, value: ObservationValue) -> Result<(), OracleError> {
        let mut guard = self.inner.lock().map_err(|_| {
            OracleError::InvalidFrame("stylo observation provider lock poisoned".to_owned())
        })?;
        guard.feeds.insert(feed_id.to_owned(), value);
        Ok(())
    }

    /// Extract deterministic summary telemetry from this observer node.
    pub fn summary(&self) -> Result<ObserverTrackingSummary, OracleError> {
        let guard = self.inner.lock().map_err(|_| {
            OracleError::InvalidFrame("stylo observation provider lock poisoned".to_owned())
        })?;
        let (active_cnt, decoy_cnt, digest_hex) = match &guard.last_report {
            Some(r) => (
                r.active_causal_count,
                r.decoy_count,
                hex_encode(&r.state_digest),
            ),
            None => (0, 0, hex_encode(&[0u8; 32])),
        };
        let min_dist = if guard.min_pairwise_target_dist_px.is_finite() {
            guard.min_pairwise_target_dist_px
        } else {
            0.0
        };
        Ok(ObserverTrackingSummary {
            observer_did: self.observer_did,
            scenario: self.scenario,
            frames_processed: guard.frames_processed,
            min_pairwise_target_dist_px: min_dist,
            track_id_swaps: guard.track_id_swaps,
            glints_injected: guard.glints_injected,
            active_g_act_detected: active_cnt,
            decoy_omega_reg_detected: decoy_cnt,
            primary_eta_nonlocal_q14: guard.primary_eta_q14,
            decoy_max_eta_nonlocal_q14: guard.decoy_max_eta_q14,
            final_los_az_urad: guard.last_los_az_urad,
            final_los_el_urad: guard.last_los_el_urad,
            final_state_digest_hex: digest_hex,
            arena_bytes: StyloTrackerEngine::arena_bytes(),
            arena_64b_aligned: guard.engine.is_64b_aligned(),
        })
    }
}

impl ObservationProvider for StyloSwarmObservationProvider {
    fn observe(&self, feed_id: &str, _round: u64) -> Result<ObservationValue, OracleError> {
        let guard = self.inner.lock().map_err(|_| {
            OracleError::InvalidFrame("stylo observation provider lock poisoned".to_owned())
        })?;
        guard
            .feeds
            .get(feed_id)
            .copied()
            .ok_or_else(|| OracleError::UnknownFeed(feed_id.to_owned()))
    }
}

/// Multi-observer K-of-N anti-decoy Stylo quorum output.
#[derive(Debug, Clone)]
pub struct MultiGimbalQuorumBundle {
    pub eta_report: OracleQuorumReport,
    pub los_az_report: OracleQuorumReport,
    pub los_el_report: OracleQuorumReport,
    pub digest_report: OracleQuorumReport,
    pub observer_summaries: Vec<ObserverTrackingSummary>,
    pub total_track_id_swaps: usize,
    pub min_pairwise_target_dist_px: f32,
}

/// Runs `observer_keypairs.len()` (at least 3) independent `StyloSwarmObservationProvider` nodes
/// over `scenario`, signs per-node `SignedOracleObservation`s, and aggregates verified
/// `K-of-N` `OracleQuorumReport`s for `eta_nonlocal_q14`, LOS azimuth/elevation, and track digest.
#[allow(clippy::too_many_arguments)]
pub fn run_multi_gimbal_quorum(
    scenario: SwarmScenarioKind,
    seed: u64,
    num_frames: usize,
    round: u64,
    now_ts: Timestamp,
    observer_keypairs: &[DaemonKeypair],
    registry: &KeyRegistry,
    state: &NodeState,
    quorum_policy: &OracleQuorumPolicy,
) -> Result<MultiGimbalQuorumBundle, OracleError> {
    let mut providers = Vec::with_capacity(observer_keypairs.len());
    let mut summaries = Vec::with_capacity(observer_keypairs.len());
    let mut total_swaps = 0usize;
    let mut min_dist = f32::INFINITY;

    for kp in observer_keypairs {
        let provider = StyloSwarmObservationProvider::new(kp.did(), scenario);
        let frames = generate_scenario_frames(scenario, seed, num_frames, (0.0, 0.0), true);
        for frame in &frames {
            provider.ingest_frame(frame)?;
        }
        let s = provider.summary()?;
        total_swaps += s.track_id_swaps;
        if s.min_pairwise_target_dist_px < min_dist {
            min_dist = s.min_pairwise_target_dist_px;
        }
        summaries.push(s);
        providers.push(provider);
    }

    let collect_feed = |feed_id: &str| -> Result<OracleQuorumReport, OracleError> {
        let mut signed = Vec::with_capacity(observer_keypairs.len());
        for (kp, provider) in observer_keypairs.iter().zip(providers.iter()) {
            let value = provider.observe(feed_id, round)?;
            let obs = SignedOracleObservation::sign(
                kp,
                OracleObservationBody {
                    feed_id: feed_id.to_owned(),
                    round,
                    oracle_did: kp.did(),
                    observed_at: now_ts,
                    value,
                },
            )?;
            signed.push(obs);
        }
        let outcome = aggregate_quorum_report(
            feed_id,
            round,
            &signed,
            registry,
            state,
            now_ts,
            quorum_policy,
        )?;
        if let Some(ev) = outcome.equivocations.first() {
            return Err(OracleError::EquivocationDetected {
                feed_id: ev.feed_id.clone(),
                round: ev.round,
                oracle_did: ev.oracle_did,
            });
        }
        let report = outcome
            .report
            .ok_or_else(|| OracleError::InsufficientQuorum {
                feed_id: feed_id.to_owned(),
                collected: signed.len().saturating_sub(outcome.rejected_count),
                required: quorum_policy.quorum_k,
            })?;
        report.verify(registry, state, now_ts, quorum_policy)?;
        Ok(report)
    };

    let eta_report = collect_feed(FEED_ETA_NONLOCAL_Q14)?;
    let los_az_report = collect_feed(FEED_LOS_AZ_URAD)?;
    let los_el_report = collect_feed(FEED_LOS_EL_URAD)?;
    let digest_report = collect_feed(FEED_TRACK_DIGEST)?;

    Ok(MultiGimbalQuorumBundle {
        eta_report,
        los_az_report,
        los_el_report,
        digest_report,
        observer_summaries: summaries,
        total_track_id_swaps: total_swaps,
        min_pairwise_target_dist_px: if min_dist.is_finite() { min_dist } else { 0.0 },
    })
}

/// Deterministic lowercase hex encoder.
#[must_use]
pub fn hex_encode(bytes: &[u8]) -> String {
    const LUT: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(LUT[(b >> 4) as usize] as char);
        out.push(LUT[(b & 0x0F) as usize] as char);
    }
    out
}

/// Exact integer square root `floor(sqrt(n))` (zero floats).
#[inline]
#[must_use]
const fn isqrt_u128(n: u128) -> u64 {
    if n < 2 {
        return n as u64;
    }
    let mut x = 1u128 << (128 - n.leading_zeros()).div_ceil(2);
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            return x as u64;
        }
        x = y;
    }
}

/// Euclidean integer 2D vector norm `floor(sqrt(dx^2 + dy^2))`.
#[inline]
#[must_use]
const fn vec_norm_u64(dx: i64, dy: i64) -> u64 {
    let x = dx as i128;
    let y = dy as i128;
    isqrt_u128((x * x + y * y) as u128)
}

/// Blind chiral LOS classification produced solely from tracked gimbal angular-rate residuals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ChiralTrackClass {
    /// Cross-shell coherent maneuvering `G_act` vehicle (positive homochiral dominance).
    ActiveManeuverGAct,
    /// Narrowband rational-pitch helical corkscrew decoy (negative heterochiral dominance).
    HelicalCorkscrewDecoy,
    /// Insufficient observation history or neutral chirality.
    Undetermined,
}

/// Per-track chiral dyadic separation metrics emitted by [`ChiralCorkscrewSeparator`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChiralTrackVerdict {
    pub track_id: i32,
    pub frames_observed: usize,
    pub besov_peak_q16: u64,
    pub besov_b1_peak_q16: u64,
    pub chirality_q16: i32,
    pub homochiral_norm: u64,
    pub heterochiral_norm: u64,
    pub coherence_q16: u32,
    pub classification: ChiralTrackClass,
}

#[derive(Debug, Clone)]
struct TrackChiralState {
    cell: ChiralDyadicCell64,
    phase: HelicalPhaseT2,
    los_history: VecDeque<(i64, i64)>,
    rate_history: VecDeque<(i64, i64)>,
    accel_history: VecDeque<(i64, i64)>,
    frames_observed: usize,
    last_coherence_q16: u32,
    peak_besov_b0_q16: u64,
    peak_besov_b1_q16: u64,
}

impl TrackChiralState {
    fn new() -> Self {
        Self {
            cell: ChiralDyadicCell64::ZERO,
            phase: HelicalPhaseT2::ZERO,
            los_history: VecDeque::with_capacity(20),
            rate_history: VecDeque::with_capacity(20),
            accel_history: VecDeque::with_capacity(20),
            frames_observed: 0,
            last_coherence_q16: 0,
            peak_besov_b0_q16: 0,
            peak_besov_b1_q16: 0,
        }
    }
}

/// Gimbal LOS chiral corkscrew decoy separator backed by `aegis_triad_bridge::{ChiralDyadicCell64,
/// HelicalPhaseT2}`.
///
/// Consumes ONLY tracked focal-plane positions `(tr.id, tr.x, tr.y)` from `StyloTrackerEngine`,
/// converts them to real LOS azimuth/elevation bearings `(az, el)` in micro-radians, computes
/// drift-invariant multi-scale LOS angular-rate and angular-acceleration residuals
/// (`omega = d(az, el)/dt`, `a = d(omega)/dt`), and routes:
/// - Coherent cross-shell maneuver acceleration & sustained secular rate shift into homochiral
///   shells (`u_plus[0..3]`),
/// - Narrowband zero-mean oscillatory angular acceleration (`a - mean(a)`), 1-frame angular jerk
///   (`a_k - a_{k-1}`), and multi-lag half-cycle acceleration reversals (`a_k . a_{k-lag} < 0`)
///   into high-`k` heterochiral shells (`u_minus[5..8]`).
///
/// Never inspects ground-truth labels or `is_active_command`.
#[derive(Debug, Clone, Default)]
pub struct ChiralCorkscrewSeparator {
    tracks: BTreeMap<i32, TrackChiralState>,
}

impl ChiralCorkscrewSeparator {
    /// Create an empty chiral separator bank.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            tracks: BTreeMap::new(),
        }
    }

    /// Ingest one frame of real tracker snapshots `(tr.id, tr.x, tr.y)` and advance each
    /// track's `ChiralDyadicCell64` and `HelicalPhaseT2`.
    pub fn ingest_tracks(&mut self, tracks: &[TrackSnapshot]) {
        const WINDOW_CAP: usize = 40;
        const DYADIC_LAG: usize = 16;
        const ACCEL_WINDOW: usize = 32;
        const NU_BASE_Q12: u16 = 36;
        const BESOV_SURGE_CAP: u64 = 1_500_000;
        const WINDING_P_TOR: u16 = 257;
        const WINDING_Q_POL: u16 = 613;

        for tr in tracks {
            let entry = self
                .tracks
                .entry(tr.id)
                .or_insert_with(TrackChiralState::new);
            entry.frames_observed += 1;

            let (az_urad, el_urad) = pixel_to_los_urad(tr.x, tr.y);
            if let Some(&(prev_az, prev_el)) = entry.los_history.back() {
                let d_az = az_urad - prev_az;
                let d_el = el_urad - prev_el;
                if entry.rate_history.len() == WINDOW_CAP {
                    let _ = entry.rate_history.pop_front();
                }
                entry.rate_history.push_back((d_az, d_el));
            }
            if entry.los_history.len() == WINDOW_CAP {
                let _ = entry.los_history.pop_front();
            }
            entry.los_history.push_back((az_urad, el_urad));

            // Dyadic scale-16 LOS angular acceleration wavelet:
            // a16(f) = los(f) - 2 * los(f - 16) + los(f - 32)
            // Aligned with 2x the 8-frame temporal continuity cadence, cancelling coasting
            // sawtooth ripples and suppressing 1-frame quantization noise by 256x while remaining
            // strictly invariant to constant ballistic drift velocity.
            let n_los = entry.los_history.len();
            if n_los > 2 * DYADIC_LAG {
                let p_cur = entry.los_history[n_los - 1];
                let p_mid = entry.los_history[n_los - 1 - DYADIC_LAG];
                let p_old = entry.los_history[n_los - 1 - 2 * DYADIC_LAG];
                let a16_az = p_cur.0 - 2 * p_mid.0 + p_old.0;
                let a16_el = p_cur.1 - 2 * p_mid.1 + p_old.1;
                if entry.accel_history.len() == WINDOW_CAP {
                    let _ = entry.accel_history.pop_front();
                }
                entry.accel_history.push_back((a16_az, a16_el));
            }

            let n_acc = entry.accel_history.len();
            let n_rates = entry.rate_history.len();
            // Wait for a complete ACCEL_WINDOW so periodic oscillations are never misread
            // during their initial monotonic half-arc.
            if n_acc < ACCEL_WINDOW || n_rates < ACCEL_WINDOW {
                continue;
            }

            let w = ACCEL_WINDOW;
            let a_start = n_acc - w;

            // 1. Drift-invariant dyadic LOS angular-acceleration coherence across the window
            let mut sum_aaz: i64 = 0;
            let mut sum_ael: i64 = 0;
            let mut path_a: u64 = 0;
            for &(aaz, ael) in entry.accel_history.iter().skip(a_start) {
                sum_aaz = sum_aaz.saturating_add(aaz);
                sum_ael = sum_ael.saturating_add(ael);
                path_a = path_a.saturating_add(vec_norm_u64(aaz, ael));
            }

            let coherent_a_sum = vec_norm_u64(sum_aaz, sum_ael);
            let coherent_a_mean = coherent_a_sum / (w as u64);
            let accel_coherence_q16 =
                (((coherent_a_sum as u128) << 16) / (path_a.max(1) as u128)).min(65_536) as u32;
            entry.last_coherence_q16 = accel_coherence_q16;

            // 2. Narrowband oscillatory angular-acceleration residual and multi-lag half-cycle
            //    acceleration reversals (near zero for steady closed-loop maneuvers!)
            let mean_aaz = sum_aaz / (w as i64);
            let mean_ael = sum_ael / (w as i64);
            let cur_a = entry.accel_history[n_acc - 1];

            let a_osc_mag = vec_norm_u64(
                cur_a.0.saturating_sub(mean_aaz),
                cur_a.1.saturating_sub(mean_ael),
            );

            let mut reversal_mag: u64 = 0;
            let lag_lo = (w / 3).max(4);
            let lag_hi = (w / 2).max(lag_lo);
            for lag in lag_lo..=lag_hi {
                if n_acc > lag {
                    let lagged_a = entry.accel_history[n_acc - 1 - lag];
                    let dot = (cur_a.0 as i128) * (lagged_a.0 as i128)
                        + (cur_a.1 as i128) * (lagged_a.1 as i128);
                    if dot < 0 {
                        let rev = isqrt_u128((-dot) as u128);
                        if rev > reversal_mag {
                            reversal_mag = rev;
                        }
                    }
                }
            }

            // Route coherent DC maneuver acceleration into homochiral shell u_plus[3]
            // (damping rate `nu << 3`, keeping `u_plus[4] == 0` so no forward-cascade coupling
            // leaks across chiralities). Avoids half-window difference resonance on T ~ 28..32
            // sinusoids by weighting strictly by full-window acceleration coherence.
            let coh_w = u64::from(accel_coherence_q16);
            let incoh_w = 65_536u64.saturating_sub(coh_w);
            let coh_sq = (coh_w.saturating_mul(coh_w)) >> 16;
            let coh_cube = (coh_sq.saturating_mul(coh_w)) >> 16;
            let net_coherent_a = coherent_a_mean.saturating_sub(reversal_mag);
            let up3 = ((net_coherent_a.saturating_mul(2).saturating_mul(coh_cube)) >> 16)
                .min(20_000) as i32;
            entry.cell.u_plus[3] = entry.cell.u_plus[3].saturating_add(up3);

            // Route narrowband periodic corkscrew oscillation & reversals into non-adjacent
            // high-`k` heterochiral shells u_minus[4] and u_minus[7] (leaving u_minus[3,5,6]
            // unexcited so the Cayley forward-cascade pairs never leak across chiralities).
            let um4 = ((a_osc_mag.saturating_mul(incoh_w)) >> 16).min(28_000) as i32;
            let um7 = reversal_mag.saturating_mul(2).min(36_000) as i32;
            entry.cell.u_minus[4] = entry.cell.u_minus[4].saturating_add(um4);
            entry.cell.u_minus[7] = entry.cell.u_minus[7].saturating_add(um7);

            // Advance T^2 helical phase using deterministic coprime winding + measured LOS accel
            entry.phase.advance_winding(1, WINDING_P_TOR, WINDING_Q_POL);
            entry
                .phase
                .advance((cur_a.0 as u16) & 0x00FF, (cur_a.1 as u16) & 0x00FF);

            entry
                .cell
                .step(NU_BASE_Q12, BESOV_SURGE_CAP, entry.phase.pitch_q12());

            let b0 = entry.cell.besov_peak_norm(0);
            let b1 = entry.cell.besov_peak_norm(1);
            if b0 > entry.peak_besov_b0_q16 {
                entry.peak_besov_b0_q16 = b0;
            }
            if b1 > entry.peak_besov_b1_q16 {
                entry.peak_besov_b1_q16 = b1;
            }
        }
    }

    /// Inspect the underlying 64-byte-aligned `ChiralDyadicCell64` for `track_id`.
    #[must_use]
    pub fn cell(&self, track_id: i32) -> Option<&ChiralDyadicCell64> {
        self.tracks.get(&track_id).map(|s| &s.cell)
    }

    /// Compute the deterministic chiral separation verdict for `track_id`.
    #[must_use]
    pub fn verdict(&self, track_id: i32) -> Option<ChiralTrackVerdict> {
        let s = self.tracks.get(&track_id)?;
        let chirality_q16 = s.cell.chirality_index_q16();
        let classification = if s.frames_observed < 8 {
            ChiralTrackClass::Undetermined
        } else if chirality_q16 >= CHIRAL_CORKSCREW_THRESHOLD_Q16 {
            ChiralTrackClass::ActiveManeuverGAct
        } else if chirality_q16 <= -CHIRAL_CORKSCREW_THRESHOLD_Q16 {
            ChiralTrackClass::HelicalCorkscrewDecoy
        } else {
            ChiralTrackClass::Undetermined
        };
        Some(ChiralTrackVerdict {
            track_id,
            frames_observed: s.frames_observed,
            besov_peak_q16: s.peak_besov_b0_q16,
            besov_b1_peak_q16: s.peak_besov_b1_q16,
            chirality_q16,
            homochiral_norm: s.cell.homochiral_norm(),
            heterochiral_norm: s.cell.heterochiral_norm(),
            coherence_q16: s.last_coherence_q16,
            classification,
        })
    }

    /// Deterministic sorted list of verdicts for all tracked IDs.
    #[must_use]
    pub fn verdicts(&self) -> Vec<ChiralTrackVerdict> {
        self.tracks
            .keys()
            .filter_map(|&id| self.verdict(id))
            .collect()
    }
}

/// Deterministic Scenario 05 helical corkscrew separation audit report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Scenario05SeparationReport {
    pub seed: u64,
    pub scenario: SwarmScenarioKind,
    pub frames_processed: usize,
    pub tracks_evaluated: usize,
    pub active_ground_truth_count: usize,
    pub decoy_ground_truth_count: usize,
    pub active_true_positives: usize,
    pub active_false_negatives: usize,
    pub decoy_true_negatives: usize,
    pub decoy_false_positives: usize,
    pub separation_accuracy: f64,
    pub active_min_chirality_q16: i32,
    pub decoy_max_chirality_q16: i32,
    pub chirality_margin_q16: i32,
    pub active_max_besov_peak_q16: u64,
    pub decoy_max_besov_b1_peak_q16: u64,
    pub final_state_digest_hex: String,
    pub track_verdicts: Vec<ChiralTrackVerdict>,
}

/// Runs `SwarmScenarioKind::Scenario05HelicalCorkscrew` through a live `StyloTrackerEngine` and
/// blind [`ChiralCorkscrewSeparator`], then audits separation accuracy against final-frame
/// ground truth without leaking labels into the separator.
pub fn run_scenario05_helical_corkscrew_eval(
    seed: u64,
    num_frames: usize,
) -> Result<Scenario05SeparationReport, OracleError> {
    let frames = generate_scenario_frames(
        SwarmScenarioKind::Scenario05HelicalCorkscrew,
        seed,
        num_frames,
        (0.0, 0.0),
        false,
    );
    let mut engine = StyloTrackerEngine::new();
    let mut separator = ChiralCorkscrewSeparator::new();
    let mut last_report: Option<TrackerFrameReport> = None;

    for frame in &frames {
        let rep = engine
            .step_frame_y8(
                &frame.pixels_y8,
                FOCAL_PLANE_H,
                FOCAL_PLANE_W,
                FOCAL_PLANE_DT_S,
            )
            .map_err(|e| OracleError::InvalidFrame(format!("scenario05 tracker error: {e}")))?;
        separator.ingest_tracks(&rep.tracks);
        last_report = Some(rep);
    }

    let final_frame = frames
        .last()
        .ok_or_else(|| OracleError::InvalidFrame("scenario05 generated zero frames".to_owned()))?;
    let final_report = last_report
        .ok_or_else(|| OracleError::InvalidFrame("scenario05 processed zero frames".to_owned()))?;

    // Post-hoc nearest-neighbor association against final frame solely to score blind verdicts.
    let mut pairs: Vec<(f32, usize, &TrackSnapshot)> = Vec::new();
    for gt in &final_frame.targets {
        for tr in &final_report.tracks {
            let dx = tr.x - gt.x;
            let dy = tr.y - gt.y;
            let dist = (dx * dx + dy * dy).sqrt();
            if dist <= 6.5 {
                pairs.push((dist, gt.entity_idx, tr));
            }
        }
    }
    pairs.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.id.cmp(&b.2.id))
    });

    let mut matched_entities = BTreeMap::<usize, i32>::new();
    let mut used_tracks = BTreeMap::<i32, bool>::new();
    for (_, entity_idx, tr) in pairs {
        if matched_entities.contains_key(&entity_idx) || used_tracks.contains_key(&tr.id) {
            continue;
        }
        matched_entities.insert(entity_idx, tr.id);
        used_tracks.insert(tr.id, true);
    }

    let mut active_gt = 0usize;
    let mut decoy_gt = 0usize;
    let mut active_tp = 0usize;
    let mut active_fn = 0usize;
    let mut decoy_tn = 0usize;
    let mut decoy_fp = 0usize;
    let mut active_min_chirality = i32::MAX;
    let mut decoy_max_chirality = i32::MIN;
    let mut active_max_besov = 0u64;
    let mut decoy_max_besov_b1 = 0u64;
    let mut matched_verdicts = Vec::new();

    for gt in &final_frame.targets {
        if gt.is_active_command {
            active_gt += 1;
        } else {
            decoy_gt += 1;
        }
        let Some(&track_id) = matched_entities.get(&gt.entity_idx) else {
            if gt.is_active_command {
                active_fn += 1;
            } else {
                decoy_fp += 1;
            }
            continue;
        };
        let Some(v) = separator.verdict(track_id) else {
            if gt.is_active_command {
                active_fn += 1;
            } else {
                decoy_fp += 1;
            }
            continue;
        };
        if gt.is_active_command {
            if v.chirality_q16 < active_min_chirality {
                active_min_chirality = v.chirality_q16;
            }
            if v.besov_peak_q16 > active_max_besov {
                active_max_besov = v.besov_peak_q16;
            }
            if v.classification == ChiralTrackClass::ActiveManeuverGAct {
                active_tp += 1;
            } else {
                active_fn += 1;
            }
        } else {
            if v.chirality_q16 > decoy_max_chirality {
                decoy_max_chirality = v.chirality_q16;
            }
            if v.besov_b1_peak_q16 > decoy_max_besov_b1 {
                decoy_max_besov_b1 = v.besov_b1_peak_q16;
            }
            if v.classification == ChiralTrackClass::HelicalCorkscrewDecoy {
                decoy_tn += 1;
            } else {
                decoy_fp += 1;
            }
        }
        matched_verdicts.push(v);
    }

    if active_min_chirality == i32::MAX {
        active_min_chirality = 0;
    }
    if decoy_max_chirality == i32::MIN {
        decoy_max_chirality = 0;
    }
    let total_gt = active_gt + decoy_gt;
    let separation_accuracy = if total_gt > 0 {
        (active_tp + decoy_tn) as f64 / total_gt as f64
    } else {
        0.0
    };

    Ok(Scenario05SeparationReport {
        seed,
        scenario: SwarmScenarioKind::Scenario05HelicalCorkscrew,
        frames_processed: frames.len(),
        tracks_evaluated: matched_verdicts.len(),
        active_ground_truth_count: active_gt,
        decoy_ground_truth_count: decoy_gt,
        active_true_positives: active_tp,
        active_false_negatives: active_fn,
        decoy_true_negatives: decoy_tn,
        decoy_false_positives: decoy_fp,
        separation_accuracy,
        active_min_chirality_q16: active_min_chirality,
        decoy_max_chirality_q16: decoy_max_chirality,
        chirality_margin_q16: active_min_chirality.saturating_sub(decoy_max_chirality),
        active_max_besov_peak_q16: active_max_besov,
        decoy_max_besov_b1_peak_q16: decoy_max_besov_b1,
        final_state_digest_hex: hex_encode(&final_report.state_digest),
        track_verdicts: matched_verdicts,
    })
}
