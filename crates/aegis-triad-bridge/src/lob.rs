//! Safe bridge over `lob_triad_rs` (`LOBStateArena`, `254,720 B`, 64-byte aligned).

use std::fmt;

use lob_triad_rs::{
    ACTION_ADD, ACTION_CANCEL, ACTION_EXECUTE, ACTION_REPLACE, ARENA_SIZE_BYTES, LOBStateArena,
    SIDE_ASK, SIDE_BID, safe_core,
};
use serde::{Deserialize, Serialize};

use crate::triad::{MorseGate1DResult, MorseRegime};
use crate::{BridgeError, alloc_zeroed_boxed};

pub const LOB_ARENA_BYTES: usize = core::mem::size_of::<LOBStateArena>();
pub const LOB_ARENA_ALIGN: usize = core::mem::align_of::<LOBStateArena>();

const _: () = {
    assert!(LOB_ARENA_BYTES == 254_720);
    assert!(LOB_ARENA_BYTES == ARENA_SIZE_BYTES);
    assert!(LOB_ARENA_ALIGN == 64);
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(u8)]
pub enum LobAction {
    Add = ACTION_ADD,
    Cancel = ACTION_CANCEL,
    Replace = ACTION_REPLACE,
    Execute = ACTION_EXECUTE,
}

impl LobAction {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            ACTION_ADD => Some(Self::Add),
            ACTION_CANCEL => Some(Self::Cancel),
            ACTION_REPLACE => Some(Self::Replace),
            ACTION_EXECUTE => Some(Self::Execute),
            _ => None,
        }
    }

    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(u8)]
pub enum LobSide {
    Bid = SIDE_BID,
    Ask = SIDE_ASK,
}

impl LobSide {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            SIDE_BID => Some(Self::Bid),
            SIDE_ASK => Some(Self::Ask),
            _ => None,
        }
    }

    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Level-3 limit order book event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct L3Event {
    pub action: LobAction,
    pub order_id: u64,
    pub side: LobSide,
    pub price: u32,
    pub volume: u32,
    pub timestamp_ns: u64,
}

/// Deterministic microstructure snapshot extracted from `LOBStateArena`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LobSnapshot {
    pub ticks_processed: u64,
    pub last_tick_timestamp_ns: u64,
    pub active_orders: u16,
    pub num_bid_levels: u64,
    pub num_ask_levels: u64,
    pub best_bid_price: u32,
    pub best_bid_volume: u32,
    pub best_ask_price: u32,
    pub best_ask_volume: u32,
    pub mid_price: f32,
    pub micro_price: f32,
    /// Cont-Stoikov micro-price scaled by 10^4 as deterministic `i64` for `mesh-oracle`.
    pub micro_price_e4: i64,
    pub ofi_raw: f64,
    pub ofi_purified: f64,
    pub ofi_raw_i64: i64,
    pub ofi_purified_i64: i64,
    pub total_trades_volume: u64,
    pub total_spoof_volume: u64,
    pub trades_count: u64,
    pub spoof_cancels_count: u64,
    pub clock_quarantined_levels: usize,
    pub nope_causal_levels: usize,
    pub morse_status_code: i32,
    pub morse_regime: MorseRegime,
    pub morse_total_glints: u32,
    pub morse_total_steps: u32,
}

/// Safe heap-backed owner of a 64-byte aligned `LOBStateArena` (`254,720 B`).
pub struct LobEngine {
    arena: Box<LOBStateArena>,
}

impl fmt::Debug for LobEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LobEngine")
            .field("arena_bytes", &LOB_ARENA_BYTES)
            .field("aligned_64b", &self.is_64b_aligned())
            .field("ticks_processed", &self.arena.ticks_processed)
            .finish()
    }
}

impl Default for LobEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl LobEngine {
    /// Allocates and initializes a 64-byte aligned `LOBStateArena` on the heap.
    pub fn new() -> Self {
        // SAFETY: `LOBStateArena` is `#[repr(C, align(64))]` of plain numeric fields;
        // zero-initialization followed by `reset()` populates free-lists, lookup tables,
        // and Morse gate defaults safely in-place.
        let mut arena = unsafe { alloc_zeroed_boxed::<LOBStateArena>() };
        arena.reset();
        Self { arena }
    }

    pub fn reset(&mut self) {
        self.arena.reset();
    }

    pub const fn arena_bytes() -> usize {
        LOB_ARENA_BYTES
    }

    pub fn is_64b_aligned(&self) -> bool {
        ((&*self.arena as *const LOBStateArena) as usize).is_multiple_of(64)
    }

    pub fn ticks_processed(&self) -> u64 {
        self.arena.ticks_processed
    }

    /// Processes a single L3 order event and returns the updated microstructure snapshot.
    pub fn process_event(&mut self, event: &L3Event) -> Result<LobSnapshot, BridgeError> {
        let rc = self.arena.process_tick(
            event.action.as_u8(),
            event.order_id,
            event.side.as_u8(),
            event.price,
            event.volume,
            event.timestamp_ns,
        );
        if rc != 0 {
            return Err(BridgeError::KernelError {
                op: "lob_process_tick",
                code: rc,
            });
        }
        Ok(self.snapshot())
    }

    /// Processes a batch of L3 events sequentially and returns the final snapshot.
    pub fn process_batch(&mut self, events: &[L3Event]) -> Result<LobSnapshot, BridgeError> {
        for ev in events {
            let rc = self.arena.process_tick(
                ev.action.as_u8(),
                ev.order_id,
                ev.side.as_u8(),
                ev.price,
                ev.volume,
                ev.timestamp_ns,
            );
            if rc != 0 {
                return Err(BridgeError::KernelError {
                    op: "lob_process_tick",
                    code: rc,
                });
            }
        }
        Ok(self.snapshot())
    }

    /// Configures 3-point discrete Morse gate tuning parameters.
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
        let rc = safe_core::set_morse_params(
            &mut self.arena.morse,
            variance,
            chi2_threshold,
            tau_ref_ns,
        );
        if rc != 0 {
            return Err(BridgeError::KernelError {
                op: "lob_set_morse_params",
                code: rc,
            });
        }
        Ok(())
    }

    /// Steps the 3-point discrete Morse impulse gate on an observed price series.
    pub fn step_morse_gate(
        &mut self,
        mid_price: f32,
        delta_t_ns: u64,
    ) -> Result<MorseGate1DResult, BridgeError> {
        if !mid_price.is_finite() {
            return Err(BridgeError::NonFiniteInput { field: "mid_price" });
        }
        let status = self.arena.step_morse_gate(mid_price, delta_t_ns);
        if status < 0 {
            return Err(BridgeError::KernelError {
                op: "lob_step_morse_gate",
                code: status,
            });
        }
        Ok(MorseGate1DResult {
            status_code: status,
            regime: MorseRegime::from_code(status),
            v_curr: self.arena.morse.v_curr,
            total_glints: self.arena.morse.total_glints,
            total_steps: self.arena.morse.total_steps,
        })
    }

    /// Evaluates the `so(C)` skew-symmetric multi-venue triad tie-breaker.
    pub fn evaluate_triad_tie_breaker(&mut self, eta: f32) -> Result<f32, BridgeError> {
        if !eta.is_finite() {
            return Err(BridgeError::NonFiniteInput { field: "eta" });
        }
        Ok(self.arena.evaluate_triad_tie_breaker(eta))
    }

    /// Extracts a deterministic microstructure snapshot from the current arena state.
    pub fn snapshot(&self) -> LobSnapshot {
        let (best_bid_price, best_bid_volume) = self.arena.best_bid();
        let (best_ask_price, best_ask_volume) = self.arena.best_ask();
        let mid_price = self.arena.mid_price();
        let micro_price = self.arena.micro_price();
        let micro_price_e4 = if micro_price.is_finite() {
            (micro_price as f64 * 10_000.0).round() as i64
        } else {
            0
        };
        let clock_quarantined_levels = self.arena.clock_mask.iter().filter(|&&b| b != 0).count();
        let nope_causal_levels = self.arena.nope_mask.iter().filter(|&&b| b != 0).count();

        LobSnapshot {
            ticks_processed: self.arena.ticks_processed,
            last_tick_timestamp_ns: self.arena.last_tick_timestamp_ns,
            active_orders: self.arena.active_orders_count,
            num_bid_levels: self.arena.num_bid_levels,
            num_ask_levels: self.arena.num_ask_levels,
            best_bid_price,
            best_bid_volume,
            best_ask_price,
            best_ask_volume,
            mid_price,
            micro_price,
            micro_price_e4,
            ofi_raw: self.arena.cum_raw_ofi,
            ofi_purified: self.arena.cum_purified_ofi,
            ofi_raw_i64: self.arena.cum_raw_ofi.round() as i64,
            ofi_purified_i64: self.arena.cum_purified_ofi.round() as i64,
            total_trades_volume: self.arena.total_trades_volume,
            total_spoof_volume: self.arena.total_spoof_volume,
            trades_count: self.arena.trades_count,
            spoof_cancels_count: self.arena.spoof_cancels_count,
            clock_quarantined_levels,
            nope_causal_levels,
            morse_status_code: self.arena.morse.gate_status,
            morse_regime: MorseRegime::from_code(self.arena.morse.gate_status),
            morse_total_glints: self.arena.morse.total_glints,
            morse_total_steps: self.arena.morse.total_steps,
        }
    }
}
