//! Deterministic `mesh_oracle::ObservationProvider` backed by 64-byte-aligned
//! `aegis_triad_bridge::LobEngine` (`LOBStateArena`, `254,720 B`) instances.
//!
//! Exposes three deterministic `ObservationValue::ScaledInt` feeds per registered symbol `<sym>`:
//! - `lob/<sym>/micro-price-e4`: Cont-Stoikov micro-price scaled by `10^4` after `H_clock`
//!   quote-flicker quarantine and 1-sample discrete Morse glitch rejection.
//! - `lob/<sym>/ofi-purified-i64`: Active execution graph (`G_act`) order-flow imbalance stripped
//!   of `Omega_reg` passive ask/bid layering spoofing.
//! - `lob/<sym>/morse-regime`: Discrete Morse gate regime (`0 = Nominal`, `1 = PendingImpulse`,
//!   `2 = StepManeuver`, `3 = GlintRejected`).

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Mutex;

use aegis_triad_bridge::{
    BridgeError, L3Event, LOB_ARENA_ALIGN, LOB_ARENA_BYTES, LobEngine, LobSnapshot,
    MorseGate1DResult, MorseRegime,
};
use mesh_oracle::{ObservationProvider, ObservationValue, OracleError};

/// Metric suffix for Cont-Stoikov micro-price scaled by `10^4` (`ScaledInt`).
pub const FEED_METRIC_MICRO_PRICE_E4: &str = "micro-price-e4";

/// Metric suffix for `G_act` purified order-flow imbalance (`ScaledInt`).
pub const FEED_METRIC_OFI_PURIFIED_I64: &str = "ofi-purified-i64";

/// Metric suffix for 3-point discrete Morse gate classification (`ScaledInt` in `0..=3`).
pub const FEED_METRIC_MORSE_REGIME: &str = "morse-regime";

/// Fixed-point scaling factor (`10^4`) for `micro-price-e4`.
pub const MICRO_PRICE_SCALE: f64 = 10_000.0;

/// Default minimum nanosecond delta passed to the Morse impulse gate when consecutive ticks
/// share an identical timestamp.
const DEFAULT_MIN_DELTA_T_NS: u64 = 1_000;

/// Format the canonical feed ID `lob/<sym>/micro-price-e4`.
#[must_use]
pub fn feed_micro_price_e4(symbol: &str) -> String {
    format!("lob/{symbol}/{FEED_METRIC_MICRO_PRICE_E4}")
}

/// Format the canonical feed ID `lob/<sym>/ofi-purified-i64`.
#[must_use]
pub fn feed_ofi_purified_i64(symbol: &str) -> String {
    format!("lob/{symbol}/{FEED_METRIC_OFI_PURIFIED_I64}")
}

/// Format the canonical feed ID `lob/<sym>/morse-regime`.
#[must_use]
pub fn feed_morse_regime(symbol: &str) -> String {
    format!("lob/{symbol}/{FEED_METRIC_MORSE_REGIME}")
}

/// Parsed LOB oracle feed descriptor (`lob/<symbol>/<metric>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LobFeedMetric {
    MicroPriceE4,
    OfiPurifiedI64,
    MorseRegime,
}

/// Parse a canonical `lob/<sym>/<metric>` feed URI.
#[must_use]
pub fn parse_lob_feed_id(feed_id: &str) -> Option<(&str, LobFeedMetric)> {
    let mut parts = feed_id.split('/');
    let prefix = parts.next()?;
    let symbol = parts.next()?;
    let metric = parts.next()?;
    if prefix != "lob" || symbol.is_empty() || parts.next().is_some() {
        return None;
    }
    let parsed_metric = match metric {
        FEED_METRIC_MICRO_PRICE_E4 => LobFeedMetric::MicroPriceE4,
        FEED_METRIC_OFI_PURIFIED_I64 => LobFeedMetric::OfiPurifiedI64,
        FEED_METRIC_MORSE_REGIME => LobFeedMetric::MorseRegime,
        _ => return None,
    };
    Some((symbol, parsed_metric))
}

/// Scale a finite floating-point price into deterministic `10^4` fixed-point `i64`.
#[inline]
#[must_use]
pub fn scale_price_e4(price: f32) -> i64 {
    if price.is_finite() {
        (f64::from(price) * MICRO_PRICE_SCALE).round() as i64
    } else {
        0
    }
}

/// Convert [`MorseRegime`] into its canonical `ScaledInt` oracle encoding (`0..=3`).
#[inline]
#[must_use]
pub const fn morse_regime_to_i64(regime: MorseRegime) -> i64 {
    regime.as_code() as i64
}

/// Per-symbol Level-3 order book engine and `H_clock`/Morse-filtered feed state.
struct VenueSymbolBook {
    engine: LobEngine,
    last_timestamp_ns: Option<u64>,
    last_spoof_cancels: u64,
    filtered_micro_price_e4: i64,
    morse_seeded: bool,
    last_snapshot: LobSnapshot,
}

impl fmt::Debug for VenueSymbolBook {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VenueSymbolBook")
            .field("engine", &self.engine)
            .field("filtered_micro_price_e4", &self.filtered_micro_price_e4)
            .field("morse_regime", &self.last_snapshot.morse_regime)
            .field("ofi_raw_i64", &self.last_snapshot.ofi_raw_i64)
            .field("ofi_purified_i64", &self.last_snapshot.ofi_purified_i64)
            .finish()
    }
}

impl VenueSymbolBook {
    fn new() -> Self {
        let engine = LobEngine::new();
        let last_snapshot = engine.snapshot();
        Self {
            engine,
            last_timestamp_ns: None,
            last_spoof_cancels: 0,
            filtered_micro_price_e4: 0,
            morse_seeded: false,
            last_snapshot,
        }
    }

    fn reset(&mut self) {
        self.engine.reset();
        self.last_timestamp_ns = None;
        self.last_spoof_cancels = 0;
        self.filtered_micro_price_e4 = 0;
        self.morse_seeded = false;
        self.last_snapshot = self.engine.snapshot();
    }

    fn ingest_event(&mut self, event: &L3Event) -> Result<LobSnapshot, BridgeError> {
        let prev_spoof_cancels = self.last_spoof_cancels;
        let prev_ts = self.last_timestamp_ns;

        let snap = self.engine.process_event(event)?;
        let is_flicker_quarantined = snap.spoof_cancels_count > prev_spoof_cancels;

        if !is_flicker_quarantined
            && snap.best_bid_price > 0
            && snap.best_ask_price > 0
            && snap.micro_price.is_finite()
        {
            let delta_t_ns = match prev_ts {
                Some(prev) if event.timestamp_ns > prev => event.timestamp_ns - prev,
                _ => DEFAULT_MIN_DELTA_T_NS,
            };
            let morse_res = self.engine.step_morse_gate(snap.micro_price, delta_t_ns)?;
            self.filtered_micro_price_e4 = scale_price_e4(morse_res.v_curr);
            self.morse_seeded = true;
            self.last_snapshot = self.engine.snapshot();
        } else {
            if !self.morse_seeded && snap.micro_price > 0.0 && snap.micro_price.is_finite() {
                self.filtered_micro_price_e4 = snap.micro_price_e4;
            }
            self.last_snapshot = snap;
        }

        self.last_timestamp_ns = Some(event.timestamp_ns);
        self.last_spoof_cancels = self.last_snapshot.spoof_cancels_count;
        Ok(self.last_snapshot.clone())
    }

    fn step_morse_observation(
        &mut self,
        observed_price: f32,
        delta_t_ns: u64,
    ) -> Result<MorseGate1DResult, BridgeError> {
        let res = self.engine.step_morse_gate(observed_price, delta_t_ns)?;
        self.filtered_micro_price_e4 = scale_price_e4(res.v_curr);
        self.morse_seeded = true;
        self.last_snapshot = self.engine.snapshot();
        Ok(res)
    }
}

/// Optional deterministic Byzantine fault override used in adversarial quorum tests to model
/// a single corrupted venue reporting spoofed or out-of-collar values.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FeedOverrideMap {
    overrides: BTreeMap<String, i64>,
}

impl FeedOverrideMap {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            overrides: BTreeMap::new(),
        }
    }

    pub fn insert(&mut self, feed_id: impl Into<String>, value: i64) {
        self.overrides.insert(feed_id.into(), value);
    }

    pub fn remove(&mut self, feed_id: &str) -> Option<i64> {
        self.overrides.remove(feed_id)
    }

    pub fn clear(&mut self) {
        self.overrides.clear();
    }

    #[must_use]
    pub fn get(&self, feed_id: &str) -> Option<i64> {
        self.overrides.get(feed_id).copied()
    }
}

/// Thread-safe, deterministic `mesh_oracle::ObservationProvider` wrapping a 64-byte-aligned
/// `aegis_triad_bridge::LobEngine` (`LOBStateArena`, `254,720 B`) per symbol for one venue node.
pub struct LobTriadObservationProvider {
    venue_id: String,
    books: Mutex<BTreeMap<String, VenueSymbolBook>>,
    overrides: Mutex<FeedOverrideMap>,
}

impl fmt::Debug for LobTriadObservationProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let symbols: Vec<String> = self
            .books
            .lock()
            .map(|g| g.keys().cloned().collect())
            .unwrap_or_default();
        f.debug_struct("LobTriadObservationProvider")
            .field("venue_id", &self.venue_id)
            .field("arena_bytes", &LOB_ARENA_BYTES)
            .field("arena_align", &LOB_ARENA_ALIGN)
            .field("symbols", &symbols)
            .finish()
    }
}

impl LobTriadObservationProvider {
    /// Construct a new venue observation provider with zero registered symbols.
    #[must_use]
    pub fn new(venue_id: impl Into<String>) -> Self {
        Self {
            venue_id: venue_id.into(),
            books: Mutex::new(BTreeMap::new()),
            overrides: Mutex::new(FeedOverrideMap::new()),
        }
    }

    /// Builder-style helper registering a symbol with a freshly allocated 64B-aligned
    /// `LOBStateArena` (`254,720 B`).
    #[must_use]
    pub fn with_symbol(self, symbol: impl Into<String>) -> Self {
        self.register_symbol(symbol);
        self
    }

    /// Return the static byte size of each underlying `LOBStateArena` (`254,720 B`).
    #[must_use]
    pub const fn arena_bytes() -> usize {
        LOB_ARENA_BYTES
    }

    /// Return the required cache-line alignment of each underlying `LOBStateArena` (`64 B`).
    #[must_use]
    pub const fn arena_align() -> usize {
        LOB_ARENA_ALIGN
    }

    /// Return this provider's venue identifier.
    #[must_use]
    pub fn venue_id(&self) -> &str {
        &self.venue_id
    }

    /// Register `symbol` if not already present, allocating a 64B-aligned `LobEngine`.
    pub fn register_symbol(&self, symbol: impl Into<String>) {
        if let Ok(mut books) = self.books.lock() {
            books
                .entry(symbol.into())
                .or_insert_with(VenueSymbolBook::new);
        }
    }

    /// Return deterministically sorted list of registered symbol names.
    #[must_use]
    pub fn symbols(&self) -> Vec<String> {
        self.books
            .lock()
            .map(|g| g.keys().cloned().collect())
            .unwrap_or_default()
    }

    /// Verify 64-byte alignment of `symbol`'s `LOBStateArena`.
    #[must_use]
    pub fn is_64b_aligned(&self, symbol: &str) -> bool {
        self.books
            .lock()
            .ok()
            .and_then(|g| g.get(symbol).map(|b| b.engine.is_64b_aligned()))
            .unwrap_or(false)
    }

    /// Reset `symbol`'s `LOBStateArena` and Morse/flicker state in place.
    pub fn reset_symbol(&self, symbol: &str) {
        if let Ok(mut books) = self.books.lock()
            && let Some(book) = books.get_mut(symbol)
        {
            book.reset();
        }
    }

    /// Configure the 3-point discrete Morse gate tuning parameters for `symbol`.
    pub fn set_morse_params(
        &self,
        symbol: &str,
        variance: f32,
        chi2_threshold: f32,
        tau_ref_ns: u64,
    ) -> Result<(), BridgeError> {
        let mut books = self.books.lock().map_err(|_| BridgeError::InvalidInput {
            field: "books",
            reason: "provider mutex poisoned",
        })?;
        let book = books
            .entry(symbol.to_owned())
            .or_insert_with(VenueSymbolBook::new);
        book.engine
            .set_morse_params(variance, chi2_threshold, tau_ref_ns)
    }

    /// Process a single L3 order event for `symbol`, updating `H_clock` quote-flicker quarantine,
    /// `G_act` purified OFI, and the 1-sample Morse glitch filter.
    pub fn ingest_event(&self, symbol: &str, event: &L3Event) -> Result<LobSnapshot, BridgeError> {
        let mut books = self.books.lock().map_err(|_| BridgeError::InvalidInput {
            field: "books",
            reason: "provider mutex poisoned",
        })?;
        let book = books
            .entry(symbol.to_owned())
            .or_insert_with(VenueSymbolBook::new);
        book.ingest_event(event)
    }

    /// Process a batch of L3 events sequentially for `symbol`, returning the final snapshot.
    pub fn ingest_batch(
        &self,
        symbol: &str,
        events: &[L3Event],
    ) -> Result<LobSnapshot, BridgeError> {
        let mut books = self.books.lock().map_err(|_| BridgeError::InvalidInput {
            field: "books",
            reason: "provider mutex poisoned",
        })?;
        let book = books
            .entry(symbol.to_owned())
            .or_insert_with(VenueSymbolBook::new);
        let mut snap = book.last_snapshot.clone();
        for ev in events {
            snap = book.ingest_event(ev)?;
        }
        Ok(snap)
    }

    /// Step `symbol`'s 3-point discrete Morse impulse gate directly with an external price sample
    /// (for testing 1-tick data glitches vs. structural step maneuvers).
    pub fn step_morse_observation(
        &self,
        symbol: &str,
        observed_price: f32,
        delta_t_ns: u64,
    ) -> Result<MorseGate1DResult, BridgeError> {
        let mut books = self.books.lock().map_err(|_| BridgeError::InvalidInput {
            field: "books",
            reason: "provider mutex poisoned",
        })?;
        let book = books
            .entry(symbol.to_owned())
            .or_insert_with(VenueSymbolBook::new);
        book.step_morse_observation(observed_price, delta_t_ns)
    }

    /// Return the latest deterministic [`LobSnapshot`] for `symbol`.
    #[must_use]
    pub fn snapshot(&self, symbol: &str) -> Option<LobSnapshot> {
        self.books
            .lock()
            .ok()
            .and_then(|g| g.get(symbol).map(|b| b.last_snapshot.clone()))
    }

    /// Return the current `H_clock` + Morse-filtered `micro-price-e4` reading for `symbol`.
    #[must_use]
    pub fn filtered_micro_price_e4(&self, symbol: &str) -> Option<i64> {
        self.books
            .lock()
            .ok()
            .and_then(|g| g.get(symbol).map(|b| b.filtered_micro_price_e4))
    }

    /// Install a deterministic feed override (for adversarial / Byzantine node simulation).
    pub fn set_feed_override(&self, feed_id: impl Into<String>, value: i64) {
        if let Ok(mut ov) = self.overrides.lock() {
            ov.insert(feed_id, value);
        }
    }

    /// Clear all deterministic feed overrides on this provider.
    pub fn clear_feed_overrides(&self) {
        if let Ok(mut ov) = self.overrides.lock() {
            ov.clear();
        }
    }
}

impl ObservationProvider for LobTriadObservationProvider {
    fn observe(&self, feed_id: &str, _round: u64) -> Result<ObservationValue, OracleError> {
        let (symbol, metric) = parse_lob_feed_id(feed_id)
            .ok_or_else(|| OracleError::UnknownFeed(feed_id.to_owned()))?;

        if let Ok(ov) = self.overrides.lock()
            && let Some(forced) = ov.get(feed_id)
        {
            return Ok(ObservationValue::ScaledInt(forced));
        }

        let books = self
            .books
            .lock()
            .map_err(|_| OracleError::InvalidFrame("LOB provider lock poisoned".to_owned()))?;
        let book = books
            .get(symbol)
            .ok_or_else(|| OracleError::UnknownFeed(feed_id.to_owned()))?;

        let val = match metric {
            LobFeedMetric::MicroPriceE4 => book.filtered_micro_price_e4,
            LobFeedMetric::OfiPurifiedI64 => book.last_snapshot.ofi_purified_i64,
            LobFeedMetric::MorseRegime => morse_regime_to_i64(book.last_snapshot.morse_regime),
        };
        Ok(ObservationValue::ScaledInt(val))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_canonical_lob_feed_uris_and_rejects_malformed() {
        assert_eq!(
            parse_lob_feed_id("lob/btc-usd/micro-price-e4"),
            Some(("btc-usd", LobFeedMetric::MicroPriceE4))
        );
        assert_eq!(
            parse_lob_feed_id("lob/eth-usd/ofi-purified-i64"),
            Some(("eth-usd", LobFeedMetric::OfiPurifiedI64))
        );
        assert_eq!(
            parse_lob_feed_id("lob/spy/morse-regime"),
            Some(("spy", LobFeedMetric::MorseRegime))
        );
        assert_eq!(parse_lob_feed_id("lob//micro-price-e4"), None);
        assert_eq!(parse_lob_feed_id("other/btc-usd/micro-price-e4"), None);
        assert_eq!(parse_lob_feed_id("lob/btc-usd/unknown"), None);
        assert_eq!(parse_lob_feed_id("lob/btc-usd/micro-price-e4/extra"), None);
    }

    #[test]
    fn scales_prices_and_morse_regimes_deterministically() {
        assert_eq!(scale_price_e4(10_025.0), 100_250_000);
        assert_eq!(scale_price_e4(f32::NAN), 0);
        assert_eq!(scale_price_e4(f32::INFINITY), 0);
        assert_eq!(morse_regime_to_i64(MorseRegime::Nominal), 0);
        assert_eq!(morse_regime_to_i64(MorseRegime::PendingImpulse), 1);
        assert_eq!(morse_regime_to_i64(MorseRegime::StepManeuver), 2);
        assert_eq!(morse_regime_to_i64(MorseRegime::GlintRejected), 3);
    }

    #[test]
    fn provider_override_and_reset_work_cleanly() {
        let p = LobTriadObservationProvider::new("venue-unit").with_symbol("btc-usd");
        assert!(p.is_64b_aligned("btc-usd"));
        assert_eq!(p.symbols(), vec!["btc-usd".to_owned()]);
        p.set_feed_override("lob/btc-usd/morse-regime", 2);
        assert_eq!(
            p.observe("lob/btc-usd/morse-regime", 1).expect("override"),
            ObservationValue::ScaledInt(2)
        );
        p.clear_feed_overrides();
        assert_eq!(
            p.observe("lob/btc-usd/morse-regime", 2).expect("nominal"),
            ObservationValue::ScaledInt(0)
        );
        p.reset_symbol("btc-usd");
        assert_eq!(p.filtered_micro_price_e4("btc-usd"), Some(0));
    }
}
