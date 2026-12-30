#![forbid(unsafe_code)]

//! `aegis-lob-sentinel` — Blueprint 2: Sovereign LOB Sentinel.
//!
//! Integrates `lob-triad`'s 64B-aligned `LOBStateArena` (`254,720 B`) with `mesh-oracle`
//! `K-of-N` (`3-of-5`) Byzantine-tolerant consensus, `mesh-iroh` Cedar 4.15 + `cvc5 1.3.1`
//! SymCC monotonic policy narrowing, pooled QUIC + `Reticulum500` KISS radio `256 B`
//! `RatchetStrict` flash-crash lease preemption (`I5`), and `DMR1` causal receipt journaling.

pub mod policy;
pub mod provider;
pub mod sentinel;

pub use policy::{
    ENV_SIM_POLICY_REQUIRE_CVC5, LobPolicyError, PolicyRefinementProof,
    SOVEREIGN_LOB_EXEC_POLICY_FILE, SOVEREIGN_LOB_TIGHTENED_POLICY_FILE, load_exec_policy,
    load_tightened_policy, sim_policy_require_cvc5, verify_sovereign_lob_refinement,
    workspace_policy_path,
};
pub use provider::{
    BESOV_COLLAR_MAX_Q16, FEED_METRIC_BESOV_PEAK_Q16, FEED_METRIC_CASCADE_CHIRALITY_Q16,
    FEED_METRIC_MICRO_PRICE_E4, FEED_METRIC_MORSE_REGIME, FEED_METRIC_OFI_PURIFIED_I64,
    FeedOverrideMap, LobFeedMetric, LobTriadObservationProvider, MICRO_PRICE_SCALE,
    feed_besov_peak_q16, feed_cascade_chirality_q16, feed_micro_price_e4, feed_morse_regime,
    feed_ofi_purified_i64, morse_regime_to_i64, parse_lob_feed_id, scale_price_e4,
};
pub use sentinel::{
    BENCHMARK_NOW_TS, DAEMON_LOB_REVOCATION_ALPN, DEFAULT_SYMBOL, Dmr1VerificationMetrics,
    LOB_EXECUTE_TOOL, LiveBenchmarkTimings, MultiHorizonCascadeOutcome, PREEMPTION_SLA_US,
    Phase1NominalMetrics, Phase2SpoofGlitchMetrics, Phase3FlashCrashMetrics,
    RATCHET_REVOCATION_BYTES, SentinelBenchmarkOutcome, SentinelConfig,
    SentinelDeterministicTelemetry, SentinelError, SentinelTickRow,
    build_homochiral_cross_scale_sweep_events, build_lob_execute_tool_spec,
    build_nested_three_horizon_quote_stuffing_events, build_phase1_nominal_events,
    build_phase2_l3_glitch_events, build_phase2_spoofing_events, build_phase3_flash_crash_events,
    report_within_lob_collar, run_five_node_multi_horizon_cascade_benchmark,
    run_five_node_sentinel_benchmark, should_trigger_chiral_cascade_preemption,
    should_trigger_flash_crash_preemption,
};

pub const SENTINEL_VERSION: &str = env!("CARGO_PKG_VERSION");
