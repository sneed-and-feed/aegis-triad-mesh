#![forbid(unsafe_code)]

//! Deterministic CLI for Blueprint 2 (`aegis-lob-sentinel`):
//! runs the 5-node spoofing + flash-crash preemption benchmark and writes byte-identical
//! JSON/CSV telemetry + a verified `DMR1` `CausalReceiptJournal` to `--out <dir>`.

use std::path::PathBuf;
use std::process::ExitCode;

use aegis_lob_sentinel::{
    DEFAULT_SYMBOL, SENTINEL_VERSION, SentinelConfig, run_five_node_sentinel_benchmark,
};
use clap::Parser;

#[derive(Debug, Parser)]
#[command(
    name = "aegis-lob-sentinel",
    version = SENTINEL_VERSION,
    about = "Blueprint 2: Sovereign LOB Sentinel (5-node K-of-N purified oracle + cvc5 SymCC + 256 B RatchetStrict flash-crash preemption)"
)]
struct Cli {
    /// Deterministic PRNG/key seed for all 5 venue observers, sentinel, and guard nodes.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Output directory for deterministic telemetry.json, ticks.csv, and receipts.dmr1.
    #[arg(long)]
    out: PathBuf,

    /// Market symbol observed across the 5-node LOB venue mesh.
    #[arg(long, default_value = DEFAULT_SYMBOL)]
    symbol: String,

    /// Optional override path for the baseline execution Cedar policy.
    #[arg(long)]
    exec_policy: Option<PathBuf>,

    /// Optional override path for the strict tightened refinement Cedar policy.
    #[arg(long)]
    tightened_policy: Option<PathBuf>,

    /// Fail closed if `cvc5` SMT solver is unavailable for SymCC refinement proof.
    #[arg(long, default_value_t = false)]
    require_cvc5: bool,
}

#[tokio::main(flavor = "multi_thread", worker_threads = 4)]
async fn main() -> ExitCode {
    let cli = Cli::parse();

    let mut cfg = SentinelConfig::new(cli.seed, cli.out);
    cfg.symbol = cli.symbol;
    cfg.exec_policy_path = cli.exec_policy;
    cfg.tightened_policy_path = cli.tightened_policy;
    cfg.require_cvc5 = cli.require_cvc5;

    match run_five_node_sentinel_benchmark(&cfg).await {
        Ok(outcome) => {
            let t = &outcome.telemetry;
            let m = &outcome.timings;
            println!("aegis-lob-sentinel v{} (seed={})", t.version, t.seed);
            println!(
                "  LOBStateArena : {} B (64B aligned={})",
                t.lob_arena_bytes, t.lob_arena_all_64b_aligned
            );
            println!(
                "  cvc5 SymCC    : forward={:?}, reverse={:?}, strict_narrowing={}, executed={}",
                t.policy_refinement.forward_verdict,
                t.policy_refinement.reverse_verdict,
                t.policy_refinement.strict_monotonic_narrowing,
                t.policy_refinement.cvc5_executed
            );
            println!(
                "  Phase 2 Spoof : OFI_raw={}, OFI_purified={} (quorum={}), L3_glitch={}, Morse_after_glitch={}, Byzantine_excluded={}, watchers_armed={}, observed_false_preemptions={}",
                t.phase2_spoof_glitch.honest_ofi_raw_i64,
                t.phase2_spoof_glitch.honest_ofi_purified_i64,
                t.phase2_spoof_glitch.quorum_ofi_purified_i64,
                t.phase2_spoof_glitch.l3_glitch_driven,
                t.phase2_spoof_glitch.quorum_morse_regime_after_glitch,
                t.phase2_spoof_glitch.byzantine_outlier_excluded,
                t.phase2_spoof_glitch.phase2_watchers_armed,
                t.phase2_spoof_glitch.false_preemptions
            );
            println!(
                "  Phase 3 Crash : Morse={}, micro_price_e4={}, envelope={} B, sign+seal={} us",
                t.phase3_flash_crash.quorum_morse_regime,
                t.phase3_flash_crash.quorum_micro_price_e4,
                t.phase3_flash_crash.revocation_envelope_bytes,
                m.sign_and_seal_latency_us
            );
            println!(
                "    QUIC path   : watcher_cancelled={}, daemon_revoked={} ({}), dispatch={} us, full_seal+dispatch={} us, pool_reuse={}",
                t.phase3_flash_crash.quic_orchestrator_watcher_cancelled,
                t.phase3_flash_crash.quic_daemon_node_revoked,
                t.phase3_flash_crash.quic_post_revocation_deny_reason,
                m.quic_dispatch_to_wakeup_us,
                m.quic_full_seal_and_dispatch_us,
                m.quic_pool_reuse_count
            );
            println!(
                "    Radio path  : watcher_cancelled={}, daemon_revoked={} ({}), dispatch={} us, full_seal+dispatch={} us, frags={}, dedup={}",
                t.phase3_flash_crash.radio_orchestrator_watcher_cancelled,
                t.phase3_flash_crash.radio_daemon_node_revoked,
                t.phase3_flash_crash.radio_post_revocation_deny_reason,
                m.radio_dispatch_to_wakeup_us,
                m.radio_full_seal_and_dispatch_us,
                t.phase3_flash_crash.reticulum500_fragments,
                t.phase3_flash_crash.reticulum500_deduped_messages
            );
            println!(
                "  DMR1 Journal  : entries={}, tip_seq={}, torn_tail={} B, verified={}, tip_hash={}",
                t.dmr1_journal.entry_count,
                t.dmr1_journal.tip_seq,
                t.dmr1_journal.torn_tail_bytes,
                t.dmr1_journal.verified,
                t.dmr1_journal.tip_chain_hash_hex
            );
            println!("  Artifacts     :");
            println!("    - {}", outcome.telemetry_json_path.display());
            println!("    - {}", outcome.ticks_csv_path.display());
            println!("    - {}", outcome.receipts_dmr1_path.display());
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("aegis-lob-sentinel failed: {err}");
            ExitCode::FAILURE
        }
    }
}
