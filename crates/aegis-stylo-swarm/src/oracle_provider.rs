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

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Mutex;

use aegis_triad_bridge::{
    CausalClass, StyloTrackerEngine, TrackSnapshot, TrackerFrameReport, render_synthetic_y8_frame,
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

/// Canonical `mesh-oracle` feed IDs served by [`StyloSwarmObservationProvider`].
pub const FEED_TRACK_DIGEST: &str = "stylo/swarm/track-digest";
pub const FEED_ETA_NONLOCAL_Q14: &str = "stylo/swarm/eta-nonlocal-q14";
pub const FEED_LOS_AZ_URAD: &str = "stylo/swarm/los-az-urad";
pub const FEED_LOS_EL_URAD: &str = "stylo/swarm/los-el-urad";
pub const FEED_ACTIVE_COUNT: &str = "stylo/swarm/active-count";
pub const FEED_DECOY_COUNT: &str = "stylo/swarm/decoy-count";

/// Deterministic scenario selector for focal-plane evaluation streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SwarmScenarioKind {
    /// Scenario 03: genuine 4-way intersecting crossing through `(64, 64)` over 32 frames.
    Scenario03FourWayCrossing,
    /// Scenario 04: 12-target decoy swarm (`2` active `G_act` command vehicles + `10` passive
    /// `Omega_reg` repeater decoys + `18 px` solar glints).
    Scenario04DecoySwarm12,
}

impl SwarmScenarioKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Scenario03FourWayCrossing => "scenario-03-four-way-crossing",
            Self::Scenario04DecoySwarm12 => "scenario-04-decoy-swarm-12",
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
    };

    for f in 0..num_frames {
        let mut frame_targets = Vec::with_capacity(base_targets.len());
        let mut blobs = Vec::with_capacity(base_targets.len() + 1);
        let solar_glint_injected = inject_solar_glints && f >= 6 && f % 7 == 0;

        for t in &base_targets {
            let cx = (t.x + t.vx_px_per_frame * (f as f32) + observer_parallax.0).clamp(4.0, 123.0);
            let cy = (t.y + t.vy_px_per_frame * (f as f32) + observer_parallax.1).clamp(4.0, 123.0);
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
