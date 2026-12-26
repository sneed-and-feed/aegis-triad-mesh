//! Safe bridge over `darksnail_tracker_rs` (`TrackerStateArena`, `677,952 B`, 64-byte aligned).

use std::fmt;

use darksnail_tracker_rs::{MAX_GRID_H, MAX_GRID_W, MAX_TRACKS, TrackOutput, TrackerStateArena};
use serde::{Deserialize, Serialize};

use crate::triad::MorseRegime;
use crate::{BridgeError, alloc_zeroed_boxed};

pub const TRACKER_ARENA_BYTES: usize = core::mem::size_of::<TrackerStateArena>();
pub const TRACKER_ARENA_ALIGN: usize = core::mem::align_of::<TrackerStateArena>();

const _: () = {
    assert!(TRACKER_ARENA_BYTES == 677_952);
    assert!(TRACKER_ARENA_ALIGN == 64);
};

/// Causal factorization class separating active generators (`G_act`) from passive decoys (`Omega_reg`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CausalClass {
    ActiveGeneratorGAct,
    PassiveDecoyOmegaReg,
}

/// Deterministic snapshot of a single tracked entity from `TrackerStateArena`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackSnapshot {
    pub id: i32,
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub classification: i32,
    pub regime: MorseRegime,
    pub confidence: f32,
    pub is_active_causal: bool,
    pub causal_class: CausalClass,
    pub n_local: i32,
    pub n_nonlocal: i32,
    pub eta_nonlocal: f32,
    /// Fixed-point causal generator ratio in basis points `[0, 10_000]` (`>= 5_000` => `G_act`).
    pub eta_nonlocal_e4: i64,
    /// Fixed-point causal generator ratio in Q14 `[0, 16_384]`.
    pub eta_nonlocal_q14: i64,
}

/// Deterministic per-frame tracking report with BLAKE3 commitment over sorted tracks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackerFrameReport {
    pub frame_idx: u64,
    pub num_medoids: u64,
    pub clock_pixels: usize,
    pub nope_pixels: usize,
    pub active_causal_count: usize,
    pub decoy_count: usize,
    pub tracks: Vec<TrackSnapshot>,
    pub state_digest: [u8; 32],
}

/// Safe heap-backed owner of a 64-byte aligned `TrackerStateArena` (`677,952 B`).
pub struct StyloTrackerEngine {
    arena: Box<TrackerStateArena>,
}

impl fmt::Debug for StyloTrackerEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StyloTrackerEngine")
            .field("arena_bytes", &TRACKER_ARENA_BYTES)
            .field("aligned_64b", &self.is_64b_aligned())
            .field("frame_idx", &self.arena.frame_idx)
            .finish()
    }
}

impl Default for StyloTrackerEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl StyloTrackerEngine {
    /// Allocates and initializes a 64-byte aligned `TrackerStateArena` on the heap.
    pub fn new() -> Self {
        // SAFETY: `TrackerStateArena` is `#[repr(C, align(64))]` of plain numeric fields;
        // zero-initialization followed by `init_after_zero()` yields a valid initialized arena.
        let mut arena = unsafe { alloc_zeroed_boxed::<TrackerStateArena>() };
        arena.init_after_zero();
        Self { arena }
    }

    pub fn reset(&mut self) {
        self.arena.reset();
    }

    pub const fn arena_bytes() -> usize {
        TRACKER_ARENA_BYTES
    }

    pub fn is_64b_aligned(&self) -> bool {
        ((&*self.arena as *const TrackerStateArena) as usize).is_multiple_of(64)
    }

    pub fn frame_idx(&self) -> u64 {
        self.arena.frame_idx
    }

    /// Steps the tracker over a single `f32` focal-plane frame (`height <= 128`, `width <= 128`).
    pub fn step_frame_f32(
        &mut self,
        frame: &[f32],
        height: usize,
        width: usize,
        dt: f32,
    ) -> Result<TrackerFrameReport, BridgeError> {
        if height == 0 || height > MAX_GRID_H || width == 0 || width > MAX_GRID_W {
            return Err(BridgeError::InvalidDimension {
                field: "height/width",
                expected: format!("1..={MAX_GRID_H} x 1..={MAX_GRID_W}"),
                actual: height.max(width),
            });
        }
        let expected_pixels = height * width;
        if frame.len() != expected_pixels {
            return Err(BridgeError::InvalidDimension {
                field: "frame",
                expected: expected_pixels.to_string(),
                actual: frame.len(),
            });
        }
        if !dt.is_finite() || dt <= 0.0 || !frame.iter().all(|x| x.is_finite()) {
            return Err(BridgeError::NonFiniteInput {
                field: "step_frame_f32",
            });
        }

        let mut out_buf = [TrackOutput::default(); MAX_TRACKS];
        let count = self
            .arena
            .step_frame(frame, height, width, dt, Some(&mut out_buf));
        if count < 0 {
            return Err(BridgeError::KernelError {
                op: "tracker_step_frame",
                code: count,
            });
        }

        let n_tracks = (count as usize).min(MAX_TRACKS);
        let mut tracks = Vec::with_capacity(n_tracks);
        let mut active_causal_count = 0usize;
        let mut decoy_count = 0usize;

        for out in out_buf.iter().take(n_tracks) {
            let (n_local, n_nonlocal) = self
                .arena
                .tracks
                .iter()
                .find(|t| t.active != 0 && t.track_id == out.id)
                .map_or((0, i32::from(out.is_active_causal != 0)), |t| {
                    (t.n_local, t.n_nonlocal)
                });
            let denom = (n_local + n_nonlocal).max(1) as f32;
            let eta_nonlocal = ((n_nonlocal as f32) / denom).clamp(0.0, 1.0);
            let eta_nonlocal_e4 = (eta_nonlocal as f64 * 10_000.0).round() as i64;
            let eta_nonlocal_q14 = (eta_nonlocal as f64 * 16_384.0).round() as i64;
            let is_active_causal = out.is_active_causal != 0;
            let causal_class = if is_active_causal {
                active_causal_count += 1;
                CausalClass::ActiveGeneratorGAct
            } else {
                decoy_count += 1;
                CausalClass::PassiveDecoyOmegaReg
            };

            tracks.push(TrackSnapshot {
                id: out.id,
                x: out.x,
                y: out.y,
                vx: out.vx,
                vy: out.vy,
                classification: out.classification,
                regime: MorseRegime::from_code(out.classification),
                confidence: out.confidence,
                is_active_causal,
                causal_class,
                n_local,
                n_nonlocal,
                eta_nonlocal,
                eta_nonlocal_e4,
                eta_nonlocal_q14,
            });
        }

        // Canonical ordering by track ID for deterministic commitments.
        tracks.sort_by_key(|t| t.id);

        let clock_pixels = self.arena.clock_mask[..expected_pixels]
            .iter()
            .filter(|&&b| b != 0)
            .count();
        let nope_pixels = self.arena.nope_mask[..expected_pixels]
            .iter()
            .filter(|&&b| b != 0)
            .count();

        let mut hasher = blake3::Hasher::new();
        hasher.update(b"aegis/stylo/track-frame/v1");
        hasher.update(&self.arena.frame_idx.to_le_bytes());
        for t in &tracks {
            hasher.update(&t.id.to_le_bytes());
            hasher.update(&((t.x as f64 * 1000.0).round() as i64).to_le_bytes());
            hasher.update(&((t.y as f64 * 1000.0).round() as i64).to_le_bytes());
            hasher.update(&t.classification.to_le_bytes());
            hasher.update(&[u8::from(t.is_active_causal)]);
        }
        let state_digest = *hasher.finalize().as_bytes();

        Ok(TrackerFrameReport {
            frame_idx: self.arena.frame_idx,
            num_medoids: self.arena.num_medoids,
            clock_pixels,
            nope_pixels,
            active_causal_count,
            decoy_count,
            tracks,
            state_digest,
        })
    }

    /// Steps the tracker over a single `Y8` (`u8`) focal-plane frame (`height <= 128`, `width <= 128`).
    pub fn step_frame_y8(
        &mut self,
        frame_y8: &[u8],
        height: usize,
        width: usize,
        dt: f32,
    ) -> Result<TrackerFrameReport, BridgeError> {
        let expected_pixels = height.saturating_mul(width);
        if frame_y8.len() != expected_pixels {
            return Err(BridgeError::InvalidDimension {
                field: "frame_y8",
                expected: expected_pixels.to_string(),
                actual: frame_y8.len(),
            });
        }
        let frame_f32: Vec<f32> = frame_y8.iter().map(|&px| (px as f32) / 255.0).collect();
        self.step_frame_f32(&frame_f32, height, width, dt)
    }

    /// Tracks an entire sequence of `Y8` frames deterministically.
    pub fn track_sequence_y8(
        &mut self,
        frames: &[Vec<u8>],
        height: usize,
        width: usize,
        dt: f32,
    ) -> Result<Vec<TrackerFrameReport>, BridgeError> {
        let mut reports = Vec::with_capacity(frames.len());
        for frame in frames {
            reports.push(self.step_frame_y8(frame, height, width, dt)?);
        }
        Ok(reports)
    }
}

/// Deterministic synthetic `Y8` focal-plane renderer for testing and simulation.
/// Each blob is `(cx, cy, sigma_px, peak_u8)`.
pub fn render_synthetic_y8_frame(
    width: usize,
    height: usize,
    blobs: &[(f32, f32, f32, u8)],
) -> Vec<u8> {
    let mut frame = vec![0u8; width * height];
    for &(cx, cy, sigma, peak) in blobs {
        let sig = sigma.max(0.5);
        let radius = (sig * 3.5).ceil() as isize;
        let inv_2sig2 = 1.0 / (2.0 * sig * sig);
        let cxi = cx.round() as isize;
        let cyi = cy.round() as isize;
        for dy in -radius..=radius {
            let py = cyi + dy;
            if py < 0 || py >= height as isize {
                continue;
            }
            for dx in -radius..=radius {
                let px = cxi + dx;
                if px < 0 || px >= width as isize {
                    continue;
                }
                let rx = px as f32 - cx;
                let ry = py as f32 - cy;
                let val = (peak as f32) * (-(rx * rx + ry * ry) * inv_2sig2).exp();
                let idx = (py as usize) * width + (px as usize);
                let added = (frame[idx] as f32 + val).round().clamp(0.0, 255.0) as u8;
                frame[idx] = added;
            }
        }
    }
    frame
}
