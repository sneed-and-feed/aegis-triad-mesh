#![forbid(unsafe_code)]

//! Deterministic multi-seed Blueprint 1 evaluation runner emitting byte-identical
//! CSV, JSON, SVG, and verifiable `DMR1` `CausalReceiptJournal` artifacts.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use iroh::EndpointId;
use mesh_guard::{CausalReceiptJournal, GuardError, JournalVerificationReport};
use mesh_oracle::OracleQuorumPolicy;
use serde::{Deserialize, Serialize};

use crate::gnc_guard::{
    GuardedGncRunSummary, HelicalChatterGncSummary, MorseUwbRocPoint, evaluate_morse_uwb_roc,
    load_stylo_swarm_policy, run_guarded_6dof_gnc_docking, run_helical_chatter_bounded_gnc_check,
};
use crate::lora_radio::{
    HelicalLora237ContentionReport, LiveOffGridLoraSession, OffGridLoraLoopReport,
    SWARM_BASE_EPOCH_TS, SWARM_CHASER_DID, build_offgrid_trust_setup,
    run_helical_lora237_contention_eval,
};
use crate::oracle_provider::{
    ObserverTrackingSummary, Scenario05SeparationReport, SwarmScenarioKind, hex_encode,
    run_multi_gimbal_quorum, run_scenario05_helical_corkscrew_eval,
};

/// Per-seed combined Blueprint 1 telemetry record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SeedEvalRecord {
    pub seed: u64,
    pub scenario03_min_pairwise_px: f32,
    pub scenario03_swaps: usize,
    pub scenario04_swaps: usize,
    pub scenario04_eta_nonlocal_q14: i64,
    pub scenario04_decoy_max_eta_q14: i64,
    pub scenario04_active_count: usize,
    pub scenario04_decoy_count: usize,
    pub observer_summaries: Vec<ObserverTrackingSummary>,
    pub lora: OffGridLoraLoopReport,
    pub gnc: GuardedGncRunSummary,
}

/// Top-level deterministic 10-seed evaluation report written to `summary.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiSeedEvalReport {
    pub base_seed: u64,
    pub num_seeds: usize,
    pub scenario03_max_min_pairwise_px: f32,
    pub scenario03_total_swaps: usize,
    pub scenario04_total_swaps: usize,
    pub total_track_id_swaps: usize,
    pub min_eta_nonlocal_q14: i64,
    pub max_decoy_eta_nonlocal_q14: i64,
    pub max_miss_distance_m: f64,
    pub max_docking_speed_mps: f64,
    pub all_intercepts_succeeded: bool,
    pub min_moreau_delta_v_n: f32,
    pub total_moreau_clamps: u64,
    pub total_pre_burn_revocation_checks: u64,
    pub total_post_revoke_impulse_mns: u64,
    pub all_i5_lockouts_verified: bool,
    pub all_decoy_burns_denied: bool,
    pub quic_endpoints_instantiated_total: usize,
    pub total_lora_tx_frames: u64,
    pub total_lora_rx_frames: u64,
    pub total_lora_dropped_tx: u64,
    pub total_lora_deduped_messages: u64,
    pub total_lora_tx_wire_bytes_measured: u64,
    pub total_lora_rx_wire_bytes_measured: u64,
    pub lora_delivery_success_rate: f64,
    pub dmr1_entry_count: u64,
    pub dmr1_tip_seq: u64,
    pub dmr1_tip_chain_hash_hex: String,
    pub dmr1_torn_tail_bytes: usize,
    pub morse_uwb_roc_aggregate: Vec<MorseUwbRocPoint>,
    pub seeds: Vec<SeedEvalRecord>,
}

/// Outputs produced by [`run_multiseed_evaluation`].
#[derive(Debug, Clone)]
pub struct EvalArtifacts {
    pub report: MultiSeedEvalReport,
    pub dmr1_path: PathBuf,
    pub dmr1_verification: JournalVerificationReport,
}

/// Runs deterministic `num_seeds` evaluation starting from `base_seed`, emitting byte-identical
/// artifacts into `out_dir`:
/// - `summary.json`
/// - `morse_uwb_roc.csv`
/// - `gnc_6dof_trajectory.csv`
/// - `lora237_waterfall.csv`
/// - `morse_uwb_roc.svg`
/// - `gnc_6dof_docking.svg`
/// - `aegis_e2e_receipts.dmr1`
pub async fn run_multiseed_evaluation(
    base_seed: u64,
    num_seeds: usize,
    out_dir: &Path,
) -> Result<EvalArtifacts, GuardError> {
    fs::create_dir_all(out_dir)?;

    let dmr1_path = out_dir.join("aegis_e2e_receipts.dmr1");
    if dmr1_path.exists() {
        fs::remove_file(&dmr1_path)?;
    }
    let journal = CausalReceiptJournal::open(&dmr1_path)?;
    let policy = load_stylo_swarm_policy()?;
    let quorum_policy = OracleQuorumPolicy {
        quorum_k: 3,
        max_age_sec: 30,
        max_dispersion: 500,
    };

    let mut seed_records = Vec::with_capacity(num_seeds);
    let mut roc_accum: Vec<MorseUwbRocPoint> = Vec::new();

    for idx in 0..num_seeds {
        let seed = base_seed + idx as u64;
        let now_ts = SWARM_BASE_EPOCH_TS + (idx as u64) * 1_000;

        let trust = build_offgrid_trust_setup(seed, now_ts)
            .map_err(|e| GuardError::Protocol(format!("trust setup: {e}")))?;

        // Scenario 03: genuine 4-way crossing through (64, 64) over 32 frames
        let s03 = run_multi_gimbal_quorum(
            SwarmScenarioKind::Scenario03FourWayCrossing,
            seed,
            32,
            idx as u64 * 2 + 1,
            now_ts,
            &trust.observer_keypairs,
            &trust.registry,
            &trust.initial_state,
            &quorum_policy,
        )?;

        // Scenario 04: 12-target decoy swarm + 18 px solar glints
        let s04 = run_multi_gimbal_quorum(
            SwarmScenarioKind::Scenario04DecoySwarm12,
            seed,
            20,
            idx as u64 * 2 + 2,
            now_ts,
            &trust.observer_keypairs,
            &trust.registry,
            &trust.initial_state,
            &quorum_policy,
        )?;

        // Deterministic packet-loss drop schedule (~15-20% LoRa fragment drops, recovered cleanly)
        let mut drops = BTreeSet::new();
        drops.insert((idx % 3) as u64);
        drops.insert(5 + (idx % 2) as u64);

        // Establish truly zero-QUIC LoRa237 session (unrevoked actuator for Phase A docking,
        // then transmits real 256 B RatchetStrict revocation mid-flight in Phase B!).
        let mut lora_session =
            LiveOffGridLoraSession::establish_authorized(&trust, &s04.eta_report, now_ts, drops)
                .await
                .map_err(|e| GuardError::Protocol(format!("lora237 establish: {e}")))?;

        // Deterministic peer EndpointId derived directly from actuator public key bytes (ZERO QUIC socket!)
        let peer_id = EndpointId::from_bytes(&trust.kp_actuator.public_key_bytes())
            .map_err(|e| GuardError::Protocol(format!("peer EndpointId from actuator pk: {e}")))?;

        // Accumulate Morse UWB ROC across all seeds
        let seed_roc = evaluate_morse_uwb_roc(seed, peer_id);
        if roc_accum.is_empty() {
            roc_accum = seed_roc;
        } else {
            for (acc, pt) in roc_accum.iter_mut().zip(seed_roc.iter()) {
                acc.tp_spikes_rejected += pt.tp_spikes_rejected;
                acc.fn_spikes_missed += pt.fn_spikes_missed;
                acc.tn_nominal_passed += pt.tn_nominal_passed;
                acc.fp_nominal_flagged += pt.fp_nominal_flagged;
            }
        }

        // Guarded 6-DOF terminal RPO GNC loop (Phase A authorized docking + Phase B mid-flight I5 abort)
        let gnc_summary = run_guarded_6dof_gnc_docking(
            seed,
            now_ts,
            SWARM_CHASER_DID,
            peer_id,
            &policy,
            &s04.eta_report,
            trust.delegation_cid,
            &trust,
            &mut lora_session,
            &journal,
        )
        .await?;

        let lora_report = lora_session.build_report();

        let s04_eta_q14 = s04.eta_report.scaled_int_value().unwrap_or(0);
        let s04_decoy_max_eta = s04
            .observer_summaries
            .iter()
            .map(|s| s.decoy_max_eta_nonlocal_q14)
            .max()
            .unwrap_or(0);
        let s04_active_cnt = s04
            .observer_summaries
            .first()
            .map_or(0, |s| s.active_g_act_detected);
        let s04_decoy_cnt = s04
            .observer_summaries
            .first()
            .map_or(0, |s| s.decoy_omega_reg_detected);

        seed_records.push(SeedEvalRecord {
            seed,
            scenario03_min_pairwise_px: s03.min_pairwise_target_dist_px,
            scenario03_swaps: s03.total_track_id_swaps,
            scenario04_swaps: s04.total_track_id_swaps,
            scenario04_eta_nonlocal_q14: s04_eta_q14,
            scenario04_decoy_max_eta_q14: s04_decoy_max_eta,
            scenario04_active_count: s04_active_cnt,
            scenario04_decoy_count: s04_decoy_cnt,
            observer_summaries: s04.observer_summaries,
            lora: lora_report,
            gnc: gnc_summary,
        });
    }

    for pt in &mut roc_accum {
        pt.tpr = if pt.tp_spikes_rejected + pt.fn_spikes_missed > 0 {
            pt.tp_spikes_rejected as f64 / (pt.tp_spikes_rejected + pt.fn_spikes_missed) as f64
        } else {
            1.0
        };
        pt.fpr = if pt.fp_nominal_flagged + pt.tn_nominal_passed > 0 {
            pt.fp_nominal_flagged as f64 / (pt.fp_nominal_flagged + pt.tn_nominal_passed) as f64
        } else {
            0.0
        };
    }

    drop(journal);
    let dmr1_verification = CausalReceiptJournal::verify_file(&dmr1_path)?;

    let scenario03_max_min_pairwise_px = seed_records
        .iter()
        .map(|s| s.scenario03_min_pairwise_px)
        .fold(0.0f32, f32::max);
    let scenario03_total_swaps: usize = seed_records.iter().map(|s| s.scenario03_swaps).sum();
    let scenario04_total_swaps: usize = seed_records.iter().map(|s| s.scenario04_swaps).sum();
    let total_track_id_swaps = scenario03_total_swaps + scenario04_total_swaps;
    let min_eta_nonlocal_q14 = seed_records
        .iter()
        .map(|s| s.scenario04_eta_nonlocal_q14)
        .min()
        .unwrap_or(0);
    let max_decoy_eta_nonlocal_q14 = seed_records
        .iter()
        .map(|s| s.scenario04_decoy_max_eta_q14)
        .max()
        .unwrap_or(0);
    let max_miss_distance_m = seed_records
        .iter()
        .map(|s| s.gnc.final_miss_distance_m)
        .fold(0.0f64, f64::max);
    let max_docking_speed_mps = seed_records
        .iter()
        .map(|s| s.gnc.final_docking_speed_mps)
        .fold(0.0f64, f64::max);
    let all_intercepts_succeeded = seed_records.iter().all(|s| s.gnc.intercept_success);
    let min_moreau_delta_v_n = seed_records
        .iter()
        .map(|s| s.gnc.moreau_min_delta_v_n)
        .fold(f32::INFINITY, f32::min);
    let min_moreau_delta_v_n = if min_moreau_delta_v_n.is_finite() {
        min_moreau_delta_v_n
    } else {
        0.0
    };
    let total_moreau_clamps: u64 = seed_records
        .iter()
        .map(|s| s.gnc.moreau_clamps_applied)
        .sum();
    let total_pre_burn_revocation_checks: u64 = seed_records
        .iter()
        .map(|s| s.gnc.pre_burn_revocation_checks)
        .sum();
    let total_post_revoke_impulse_mns: u64 = seed_records
        .iter()
        .map(|s| s.gnc.midflight_abort.post_revoke_impulse_mns)
        .sum();
    let all_i5_lockouts_verified = seed_records.iter().all(|s| s.gnc.i5_lockout_verified);
    let all_decoy_burns_denied = seed_records
        .iter()
        .all(|s| s.gnc.decoy_burn_denied_verified);
    let quic_endpoints_instantiated_total: usize = seed_records
        .iter()
        .map(|s| s.lora.quic_endpoints_instantiated)
        .sum();
    let total_lora_tx_frames: u64 = seed_records.iter().map(|s| s.lora.tx_frames_total).sum();
    let total_lora_rx_frames: u64 = seed_records.iter().map(|s| s.lora.rx_frames_total).sum();
    let total_lora_dropped_tx: u64 = seed_records.iter().map(|s| s.lora.dropped_tx_total).sum();
    let total_lora_deduped_messages: u64 = seed_records
        .iter()
        .map(|s| s.lora.deduped_flood_messages)
        .sum();
    let total_lora_tx_wire_bytes_measured: u64 = seed_records
        .iter()
        .map(|s| s.lora.tx_wire_bytes_measured)
        .sum();
    let total_lora_rx_wire_bytes_measured: u64 = seed_records
        .iter()
        .map(|s| s.lora.rx_wire_bytes_measured)
        .sum();
    let total_deliverable_msgs = seed_records.len() * 4;
    let delivered_msgs: usize = seed_records
        .iter()
        .map(|s| {
            usize::from(s.lora.oracle_report_delivered)
                + usize::from(s.lora.warm_cell_auth_permitted)
                + usize::from(s.lora.receipt_640_fragments == 3)
                + usize::from(s.lora.revocation_applied_on_actuator)
        })
        .sum();
    let lora_delivery_success_rate = if total_deliverable_msgs > 0 {
        delivered_msgs as f64 / total_deliverable_msgs as f64
    } else {
        1.0
    };

    let report = MultiSeedEvalReport {
        base_seed,
        num_seeds,
        scenario03_max_min_pairwise_px,
        scenario03_total_swaps,
        scenario04_total_swaps,
        total_track_id_swaps,
        min_eta_nonlocal_q14,
        max_decoy_eta_nonlocal_q14,
        max_miss_distance_m,
        max_docking_speed_mps,
        all_intercepts_succeeded,
        min_moreau_delta_v_n,
        total_moreau_clamps,
        total_pre_burn_revocation_checks,
        total_post_revoke_impulse_mns,
        all_i5_lockouts_verified,
        all_decoy_burns_denied,
        quic_endpoints_instantiated_total,
        total_lora_tx_frames,
        total_lora_rx_frames,
        total_lora_dropped_tx,
        total_lora_deduped_messages,
        total_lora_tx_wire_bytes_measured,
        total_lora_rx_wire_bytes_measured,
        lora_delivery_success_rate,
        dmr1_entry_count: dmr1_verification.entry_count,
        dmr1_tip_seq: dmr1_verification.tip_seq,
        dmr1_tip_chain_hash_hex: hex_encode(&dmr1_verification.tip_chain_hash),
        dmr1_torn_tail_bytes: dmr1_verification.torn_tail_bytes,
        morse_uwb_roc_aggregate: roc_accum,
        seeds: seed_records,
    };

    write_summary_json(out_dir, &report)?;
    write_morse_roc_csv(out_dir, &report.morse_uwb_roc_aggregate)?;
    write_gnc_trajectory_csv(out_dir, &report.seeds)?;
    write_lora_waterfall_csv(out_dir, &report.seeds)?;
    write_morse_roc_svg(out_dir, &report.morse_uwb_roc_aggregate)?;
    write_gnc_docking_svg(out_dir, &report.seeds)?;

    Ok(EvalArtifacts {
        report,
        dmr1_path,
        dmr1_verification,
    })
}

fn write_summary_json(out_dir: &Path, report: &MultiSeedEvalReport) -> Result<(), GuardError> {
    let mut json = serde_json::to_string_pretty(report)?;
    json.push('\n');
    fs::write(out_dir.join("summary.json"), json)?;
    Ok(())
}

fn write_morse_roc_csv(out_dir: &Path, roc: &[MorseUwbRocPoint]) -> Result<(), GuardError> {
    let mut wtr = csv::Writer::from_path(out_dir.join("morse_uwb_roc.csv"))
        .map_err(|e| GuardError::Protocol(format!("csv writer: {e}")))?;
    wtr.write_record([
        "threshold_cm",
        "tp_spikes_rejected",
        "fn_spikes_missed",
        "tn_nominal_passed",
        "fp_nominal_flagged",
        "tpr",
        "fpr",
    ])
    .map_err(|e| GuardError::Protocol(format!("csv header: {e}")))?;
    for p in roc {
        wtr.write_record([
            p.threshold_cm.to_string(),
            p.tp_spikes_rejected.to_string(),
            p.fn_spikes_missed.to_string(),
            p.tn_nominal_passed.to_string(),
            p.fp_nominal_flagged.to_string(),
            format!("{:.6}", p.tpr),
            format!("{:.6}", p.fpr),
        ])
        .map_err(|e| GuardError::Protocol(format!("csv row: {e}")))?;
    }
    wtr.flush()?;
    Ok(())
}

fn write_gnc_trajectory_csv(out_dir: &Path, seeds: &[SeedEvalRecord]) -> Result<(), GuardError> {
    let mut wtr = csv::Writer::from_path(out_dir.join("gnc_6dof_trajectory.csv"))
        .map_err(|e| GuardError::Protocol(format!("csv writer: {e}")))?;
    wtr.write_record([
        "seed",
        "step",
        "time_s",
        "range_m",
        "speed_mps",
        "impulse_mns",
        "cumulative_impulse_mns",
        "moreau_clamped",
        "moreau_delta_v_n",
        "uwb_filtered_cm",
        "uwb_glint_rejected",
        "policy_permitted",
        "revoked_locked_out",
    ])
    .map_err(|e| GuardError::Protocol(format!("csv header: {e}")))?;
    for s in seeds {
        for pt in &s.gnc.trajectory {
            wtr.write_record([
                s.seed.to_string(),
                pt.step.to_string(),
                format!("{:.3}", pt.time_s),
                format!("{:.6}", pt.range_m),
                format!("{:.6}", pt.speed_mps),
                pt.impulse_mns.to_string(),
                pt.cumulative_impulse_mns.to_string(),
                pt.moreau_clamped.to_string(),
                format!("{:.6}", pt.moreau_delta_v_n),
                pt.uwb_filtered_cm.to_string(),
                pt.uwb_glint_rejected.to_string(),
                pt.policy_permitted.to_string(),
                pt.revoked_locked_out.to_string(),
            ])
            .map_err(|e| GuardError::Protocol(format!("csv row: {e}")))?;
        }
    }
    wtr.flush()?;
    Ok(())
}

fn write_lora_waterfall_csv(out_dir: &Path, seeds: &[SeedEvalRecord]) -> Result<(), GuardError> {
    let mut wtr = csv::Writer::from_path(out_dir.join("lora237_waterfall.csv"))
        .map_err(|e| GuardError::Protocol(format!("csv writer: {e}")))?;
    wtr.write_record([
        "seed",
        "seq",
        "label",
        "payload_kind",
        "payload_bytes",
        "fragments_per_tx",
        "tx_attempts",
        "fragments_sent_on_air",
        "fragments_dropped_by_schedule",
        "tx_wire_bytes_measured",
        "rx_wire_bytes_measured",
        "delivered",
        "duplicate_flood_suppressed",
    ])
    .map_err(|e| GuardError::Protocol(format!("csv header: {e}")))?;
    for s in seeds {
        for r in &s.lora.records {
            wtr.write_record([
                s.seed.to_string(),
                r.seq.to_string(),
                r.label.clone(),
                r.payload_kind.clone(),
                r.payload_bytes.to_string(),
                r.fragments_per_tx.to_string(),
                r.tx_attempts.to_string(),
                r.fragments_sent_on_air.to_string(),
                r.fragments_dropped_by_schedule.to_string(),
                r.tx_wire_bytes_measured.to_string(),
                r.rx_wire_bytes_measured.to_string(),
                r.delivered.to_string(),
                r.duplicate_flood_suppressed.to_string(),
            ])
            .map_err(|e| GuardError::Protocol(format!("csv row: {e}")))?;
        }
    }
    wtr.flush()?;
    Ok(())
}

fn write_morse_roc_svg(out_dir: &Path, roc: &[MorseUwbRocPoint]) -> Result<(), GuardError> {
    let mut svg = String::from(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 360" width="640" height="360">
  <rect width="640" height="360" fill="#0b1020"/>
  <text x="320" y="28" fill="#e6edf3" font-family="monospace" font-size="14" text-anchor="middle">Morse UWB NLOS Spike Rejection ROC (10-Seed Aggregate)</text>
  <line x1="70" y1="300" x2="590" y2="300" stroke="#30363d" stroke-width="1.5"/>
  <line x1="70" y1="50" x2="70" y2="300" stroke="#30363d" stroke-width="1.5"/>
  <line x1="70" y1="300" x2="590" y2="50" stroke="#484f58" stroke-dasharray="4 4" stroke-width="1"/>
  <text x="330" y="340" fill="#8b949e" font-family="monospace" font-size="12" text-anchor="middle">False Positive Rate (FPR)</text>
  <text x="22" y="175" fill="#8b949e" font-family="monospace" font-size="12" text-anchor="middle" transform="rotate(-90 22 175)">True Positive Rate (TPR)</text>
"##,
    );

    let mut sorted = roc.to_vec();
    sorted.sort_by(|a, b| {
        a.fpr
            .total_cmp(&b.fpr)
            .then_with(|| a.tpr.total_cmp(&b.tpr))
    });
    let mut poly = String::new();
    for p in &sorted {
        let x = 70.0 + p.fpr.clamp(0.0, 1.0) * 520.0;
        let y = 300.0 - p.tpr.clamp(0.0, 1.0) * 250.0;
        let _ = write!(poly, "{x:.1},{y:.1} ");
    }
    let _ = writeln!(
        svg,
        r##"  <polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="{}"/>"##,
        poly.trim()
    );
    for p in &sorted {
        let x = 70.0 + p.fpr.clamp(0.0, 1.0) * 520.0;
        let y = 300.0 - p.tpr.clamp(0.0, 1.0) * 250.0;
        let _ = writeln!(
            svg,
            r##"  <circle cx="{x:.1}" cy="{y:.1}" r="4" fill="#34d399"/><text x="{:.1}" y="{:.1}" fill="#c9d1d9" font-family="monospace" font-size="10">{}cm</text>"##,
            x + 6.0,
            y - 6.0,
            p.threshold_cm
        );
    }
    svg.push_str("</svg>\n");
    fs::write(out_dir.join("morse_uwb_roc.svg"), svg)?;
    Ok(())
}

fn write_gnc_docking_svg(out_dir: &Path, seeds: &[SeedEvalRecord]) -> Result<(), GuardError> {
    let mut svg = String::from(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 360" width="640" height="360">
  <rect width="640" height="360" fill="#0b1020"/>
  <text x="320" y="28" fill="#e6edf3" font-family="monospace" font-size="14" text-anchor="middle">Guarded 6-DOF HCW Terminal Docking Range (500 m -&gt; &lt;= 0.05 m)</text>
  <line x1="70" y1="300" x2="590" y2="300" stroke="#30363d" stroke-width="1.5"/>
  <line x1="70" y1="50" x2="70" y2="300" stroke="#30363d" stroke-width="1.5"/>
  <text x="330" y="340" fill="#8b949e" font-family="monospace" font-size="12" text-anchor="middle">Mission Time (s)</text>
  <text x="22" y="175" fill="#8b949e" font-family="monospace" font-size="12" text-anchor="middle" transform="rotate(-90 22 175)">Range (m)</text>
"##,
    );

    let colors = [
        "#38bdf8", "#34d399", "#fbbf24", "#f472b6", "#a78bfa", "#2dd4bf", "#fb7185", "#60a5fa",
        "#4ade80", "#facc15",
    ];
    for (idx, s) in seeds.iter().enumerate() {
        let mut poly = String::new();
        for pt in &s.gnc.trajectory {
            let x = 70.0 + (pt.time_s / 180.0).clamp(0.0, 1.0) * 520.0;
            let y = 300.0 - (pt.range_m / 500.0).clamp(0.0, 1.0) * 250.0;
            let _ = write!(poly, "{x:.1},{y:.1} ");
        }
        let color = colors[idx % colors.len()];
        let _ = writeln!(
            svg,
            r##"  <polyline fill="none" stroke="{color}" stroke-opacity="0.85" stroke-width="1.8" points="{}"/>"##,
            poly.trim()
        );
    }
    svg.push_str("</svg>\n");
    fs::write(out_dir.join("gnc_6dof_docking.svg"), svg)?;
    Ok(())
}

/// Per-seed additive `--helical-triad` evaluation telemetry record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HelicalTriadSeedRecord {
    pub seed: u64,
    pub scenario05: Scenario05SeparationReport,
    pub moreau_chatter: HelicalChatterGncSummary,
    pub lora237_contention: HelicalLora237ContentionReport,
}

/// Top-level deterministic `--helical-triad` evaluation report written to
/// `helical_triad_summary.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HelicalTriadEvalReport {
    pub base_seed: u64,
    pub num_seeds: usize,
    pub min_corkscrew_separation_accuracy: f64,
    pub min_chirality_margin_q16: i32,
    pub total_active_true_positives: usize,
    pub total_decoy_true_negatives: usize,
    pub total_decoy_false_positives: usize,
    pub all_damped_intercepts_succeeded: bool,
    pub max_damped_miss_distance_m: f64,
    pub min_damped_moreau_delta_v_n: f32,
    pub min_chatter_energy_reduction_pct: f64,
    pub all_zero_keepout_penetration_verified: bool,
    pub all_lora_revocations_preempted_under_saturation: bool,
    pub all_i5_revocations_enforced: bool,
    pub quic_endpoints_instantiated_total: usize,
    pub total_lora_tx_wire_bytes_measured: u64,
    pub total_lora_rx_wire_bytes_measured: u64,
    pub seeds: Vec<HelicalTriadSeedRecord>,
}

/// Outputs produced by [`run_helical_triad_evaluation`].
#[derive(Debug, Clone)]
pub struct HelicalTriadEvalArtifacts {
    pub report: HelicalTriadEvalReport,
    pub summary_path: PathBuf,
}

/// Runs deterministic `num_seeds` Helical-Toroid Chiral Dyadic Triad evaluations starting from
/// `base_seed`, emitting byte-identical `helical_triad_summary.json` into `out_dir`.
pub async fn run_helical_triad_evaluation(
    base_seed: u64,
    num_seeds: usize,
    out_dir: &Path,
) -> Result<HelicalTriadEvalArtifacts, GuardError> {
    const SCENARIO05_FRAMES: usize = 96;

    fs::create_dir_all(out_dir)?;
    let mut seed_records = Vec::with_capacity(num_seeds);

    for idx in 0..num_seeds {
        let seed = base_seed + idx as u64;
        let scenario05 = run_scenario05_helical_corkscrew_eval(seed, SCENARIO05_FRAMES)?;
        let moreau_chatter = run_helical_chatter_bounded_gnc_check(seed)?;
        let lora237_contention = run_helical_lora237_contention_eval(seed)
            .await
            .map_err(|e| GuardError::Protocol(format!("helical lora237 contention: {e}")))?;

        seed_records.push(HelicalTriadSeedRecord {
            seed,
            scenario05,
            moreau_chatter,
            lora237_contention,
        });
    }

    let min_corkscrew_separation_accuracy = seed_records
        .iter()
        .map(|s| s.scenario05.separation_accuracy)
        .fold(f64::INFINITY, f64::min);
    let min_corkscrew_separation_accuracy = if min_corkscrew_separation_accuracy.is_finite() {
        min_corkscrew_separation_accuracy
    } else {
        0.0
    };
    let min_chirality_margin_q16 = seed_records
        .iter()
        .map(|s| s.scenario05.chirality_margin_q16)
        .min()
        .unwrap_or(0);
    let total_active_true_positives: usize = seed_records
        .iter()
        .map(|s| s.scenario05.active_true_positives)
        .sum();
    let total_decoy_true_negatives: usize = seed_records
        .iter()
        .map(|s| s.scenario05.decoy_true_negatives)
        .sum();
    let total_decoy_false_positives: usize = seed_records
        .iter()
        .map(|s| s.scenario05.decoy_false_positives)
        .sum();
    let all_damped_intercepts_succeeded = seed_records
        .iter()
        .all(|s| s.moreau_chatter.damped_intercept_success);
    let max_damped_miss_distance_m = seed_records
        .iter()
        .map(|s| s.moreau_chatter.damped_final_miss_distance_m)
        .fold(0.0f64, f64::max);
    let min_damped_moreau_delta_v_n = seed_records
        .iter()
        .map(|s| s.moreau_chatter.damped_moreau_min_delta_v_n)
        .fold(f32::INFINITY, f32::min);
    let min_damped_moreau_delta_v_n = if min_damped_moreau_delta_v_n.is_finite() {
        min_damped_moreau_delta_v_n
    } else {
        0.0
    };
    let min_chatter_energy_reduction_pct = seed_records
        .iter()
        .map(|s| s.moreau_chatter.chatter_energy_reduction_pct)
        .fold(f64::INFINITY, f64::min);
    let min_chatter_energy_reduction_pct = if min_chatter_energy_reduction_pct.is_finite() {
        min_chatter_energy_reduction_pct
    } else {
        0.0
    };
    let all_zero_keepout_penetration_verified = seed_records
        .iter()
        .all(|s| s.moreau_chatter.zero_keepout_penetration_verified);
    let all_lora_revocations_preempted_under_saturation = seed_records
        .iter()
        .all(|s| s.lora237_contention.revocation_preempted_under_saturation);
    let all_i5_revocations_enforced = seed_records
        .iter()
        .all(|s| s.lora237_contention.i5_revocation_enforced);
    let quic_endpoints_instantiated_total: usize = seed_records
        .iter()
        .map(|s| s.lora237_contention.quic_endpoints_instantiated)
        .sum();
    let total_lora_tx_wire_bytes_measured: u64 = seed_records
        .iter()
        .map(|s| s.lora237_contention.tx_wire_bytes_measured)
        .sum();
    let total_lora_rx_wire_bytes_measured: u64 = seed_records
        .iter()
        .map(|s| s.lora237_contention.rx_wire_bytes_measured)
        .sum();

    let report = HelicalTriadEvalReport {
        base_seed,
        num_seeds,
        min_corkscrew_separation_accuracy,
        min_chirality_margin_q16,
        total_active_true_positives,
        total_decoy_true_negatives,
        total_decoy_false_positives,
        all_damped_intercepts_succeeded,
        max_damped_miss_distance_m,
        min_damped_moreau_delta_v_n,
        min_chatter_energy_reduction_pct,
        all_zero_keepout_penetration_verified,
        all_lora_revocations_preempted_under_saturation,
        all_i5_revocations_enforced,
        quic_endpoints_instantiated_total,
        total_lora_tx_wire_bytes_measured,
        total_lora_rx_wire_bytes_measured,
        seeds: seed_records,
    };

    let summary_path = out_dir.join("helical_triad_summary.json");
    let mut json = serde_json::to_string_pretty(&report)?;
    json.push('\n');
    fs::write(&summary_path, json)?;

    Ok(HelicalTriadEvalArtifacts {
        report,
        summary_path,
    })
}
