#![forbid(unsafe_code)]

//! Deterministic multi-seed CLI for Blueprint 1 (`aegis-stylo-swarm`).
//!
//! Example:
//! `cargo run --release -p aegis-stylo-swarm -- --seed 42 --seeds 10 --out ./results/run_a`

use std::path::PathBuf;

use aegis_stylo_swarm::{run_helical_triad_evaluation, run_multiseed_evaluation};
use clap::Parser;

#[derive(Debug, Parser)]
#[command(
    name = "aegis-stylo-swarm",
    version,
    about = "Blueprint 1: Off-Grid Stylo Swarm + Zero-QUIC MeshtasticLoRa237 + Moreau 6-DOF GNC evaluator"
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
    /// Run opt-in Helical-Toroid Chiral Dyadic Triad evaluation (Scenario 05 corkscrew decoy
    /// separator, Moreau SE(2) chatter Besov damping, and MeshtasticLoRa237 chiral contention).
    #[arg(long, default_value_t = false)]
    helical_triad: bool,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    if cli.helical_triad {
        let artifacts = run_helical_triad_evaluation(cli.seed, cli.seeds, &cli.out).await?;
        let r = &artifacts.report;
        println!(
            "aegis-stylo-swarm v{} [--helical-triad] | seeds={}..{} | s05_min_acc={:.4} min_chirality_margin_q16={} tp={} tn={} fp={} | chatter_min_red_pct={:.2} max_damped_miss_m={:.5} min_moreau_dvn={:.6} | lora_preempt_all={} i5_all={} quic_eps={} tx_B={} rx_B={} | out={}",
            aegis_stylo_swarm::SWARM_VERSION,
            cli.seed,
            cli.seed + cli.seeds.saturating_sub(1) as u64,
            r.min_corkscrew_separation_accuracy,
            r.min_chirality_margin_q16,
            r.total_active_true_positives,
            r.total_decoy_true_negatives,
            r.total_decoy_false_positives,
            r.min_chatter_energy_reduction_pct,
            r.max_damped_miss_distance_m,
            r.min_damped_moreau_delta_v_n,
            r.all_lora_revocations_preempted_under_saturation,
            r.all_i5_revocations_enforced,
            r.quic_endpoints_instantiated_total,
            r.total_lora_tx_wire_bytes_measured,
            r.total_lora_rx_wire_bytes_measured,
            artifacts.summary_path.display(),
        );
        return Ok(());
    }

    let artifacts = run_multiseed_evaluation(cli.seed, cli.seeds, &cli.out).await?;
    let r = &artifacts.report;

    println!(
        "aegis-stylo-swarm v{} | seeds={}..{} | s03_min_px={:.3} s03_swaps={} s04_swaps={} | min_eta_q14={} max_decoy_eta_q14={} | max_miss_m={:.5} min_moreau_dvn={:.6} | quic_eps={} lora_tx_B={} rx_B={} dropped={} deduped={} | i5_checks={} post_rev_mns={} i5_all={} | dmr1_entries={} tip_seq={} tip_hash={}",
        aegis_stylo_swarm::SWARM_VERSION,
        cli.seed,
        cli.seed + cli.seeds.saturating_sub(1) as u64,
        r.scenario03_max_min_pairwise_px,
        r.scenario03_total_swaps,
        r.scenario04_total_swaps,
        r.min_eta_nonlocal_q14,
        r.max_decoy_eta_nonlocal_q14,
        r.max_miss_distance_m,
        r.min_moreau_delta_v_n,
        r.quic_endpoints_instantiated_total,
        r.total_lora_tx_wire_bytes_measured,
        r.total_lora_rx_wire_bytes_measured,
        r.total_lora_dropped_tx,
        r.total_lora_deduped_messages,
        r.total_pre_burn_revocation_checks,
        r.total_post_revoke_impulse_mns,
        r.all_i5_lockouts_verified,
        r.dmr1_entry_count,
        r.dmr1_tip_seq,
        r.dmr1_tip_chain_hash_hex,
    );
    Ok(())
}
