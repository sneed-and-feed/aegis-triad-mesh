#![forbid(unsafe_code)]

//! Deterministic multi-seed CLI for Blueprint 1 (`aegis-stylo-swarm`).
//!
//! Example:
//! `cargo run --release -p aegis-stylo-swarm -- --seed 42 --seeds 10 --out ./results/run_a`

use std::path::PathBuf;

use aegis_stylo_swarm::run_multiseed_evaluation;
use clap::Parser;

#[derive(Debug, Parser)]
#[command(
    name = "aegis-stylo-swarm",
    version,
    about = "Blueprint 1: Off-Grid Stylo Swarm + MeshtasticLoRa237 + Moreau 6-DOF GNC evaluator"
)]
struct Cli {
    /// Deterministic base PRNG seed.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Number of consecutive deterministic seeds to evaluate.
    #[arg(long, default_value_t = 10)]
    seeds: usize,
    /// Output directory for deterministic CSV, JSON, SVG, and DMR1 receipt artifacts.
    #[arg(long, default_value = "./results/run_a")]
    out: PathBuf,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    let artifacts = run_multiseed_evaluation(cli.seed, cli.seeds, &cli.out).await?;
    let r = &artifacts.report;

    println!(
        "aegis-stylo-swarm v{} | seeds={}..{} | swaps={} | min_eta_q14={} | max_decoy_eta_q14={} | max_miss_m={:.5} | min_moreau_dvn={:.6} | lora_tx={} rx={} dropped={} deduped={} | i5_lockout_all={} | dmr1_entries={} tip_seq={} tip_hash={}",
        aegis_stylo_swarm::SWARM_VERSION,
        cli.seed,
        cli.seed + cli.seeds.saturating_sub(1) as u64,
        r.total_track_id_swaps,
        r.min_eta_nonlocal_q14,
        r.max_decoy_eta_nonlocal_q14,
        r.max_miss_distance_m,
        r.min_moreau_delta_v_n,
        r.total_lora_tx_frames,
        r.total_lora_rx_frames,
        r.total_lora_dropped_tx,
        r.total_lora_deduped_messages,
        r.all_i5_lockouts_verified,
        r.dmr1_entry_count,
        r.dmr1_tip_seq,
        r.dmr1_tip_chain_hash_hex,
    );
    Ok(())
}
