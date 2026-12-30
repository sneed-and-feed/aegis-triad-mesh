#![forbid(unsafe_code)]

//! Integration test suite for Blueprint 2 (`aegis-lob-sentinel`):
//! 1. `LobTriadObservationProvider` 64B-aligned `LOBStateArena` (`254,720 B`), `H_clock`
//!    spoofing purification (`OFI_raw = -20,000` vs `OFI_purified = +19,800`), 1-sample
//!    Morse glitch rejection, and `STEP_MANEUVER` detection.
//! 2. `cvc5 1.3.1` SymCC proof verifying `sovereign_lob_tightened.cedar` is a strict
//!    `MonotonicNarrowing` of `sovereign_lob_exec.cedar`, plus concrete Cedar policy tests.
//! 3. 5-node live QUIC `3-of-5` spoofing + glitch + Byzantine resilience & `STEP_MANEUVER`
//!    `256 B` `RatchetStrict` revocation over pooled QUIC + `Reticulum500` KISS radio with
//!    `< 1 ms` `I5` lease preemption and verified `DMR1` journal (including tamper rejection).
//! 4. Byte-identical deterministic replay verification across repeated `--seed 42` runs.

use std::fs;

use aegis_lob_sentinel::{
    BESOV_COLLAR_MAX_Q16, DEFAULT_SYMBOL, LOB_EXECUTE_TOOL, LobTriadObservationProvider,
    PREEMPTION_SLA_US, RATCHET_REVOCATION_BYTES, SentinelConfig,
    build_homochiral_cross_scale_sweep_events, build_nested_three_horizon_quote_stuffing_events,
    build_phase1_nominal_events, build_phase2_l3_glitch_events, build_phase2_spoofing_events,
    build_phase3_flash_crash_events, feed_besov_peak_q16, feed_cascade_chirality_q16,
    feed_micro_price_e4, feed_morse_regime, feed_ofi_purified_i64, load_exec_policy,
    load_tightened_policy, run_five_node_multi_horizon_cascade_benchmark,
    run_five_node_sentinel_benchmark, sim_policy_require_cvc5, verify_sovereign_lob_refinement,
};
use aegis_triad_bridge::{LOB_ARENA_ALIGN, LOB_ARENA_BYTES, MorseRegime};
use mesh_guard::CausalReceiptJournal;
use mesh_iroh::AppPolicyContext;
use mesh_iroh::app_policy::symcc_refinement::RefinementVerdict;
use mesh_oracle::{ObservationProvider, ObservationValue, OracleError};
use sim_core::Tier;
use tempfile::tempdir;

#[test]
fn provider_exposes_64b_aligned_feeds_purifies_spoofing_and_rejects_morse_glitches() {
    assert_eq!(LobTriadObservationProvider::arena_bytes(), 254_720);
    assert_eq!(LobTriadObservationProvider::arena_bytes(), LOB_ARENA_BYTES);
    assert_eq!(LobTriadObservationProvider::arena_align(), 64);
    assert_eq!(LobTriadObservationProvider::arena_align(), LOB_ARENA_ALIGN);

    let provider = LobTriadObservationProvider::new("venue-test-1").with_symbol(DEFAULT_SYMBOL);
    assert!(provider.is_64b_aligned(DEFAULT_SYMBOL));

    let f_price = feed_micro_price_e4(DEFAULT_SYMBOL);
    let f_ofi = feed_ofi_purified_i64(DEFAULT_SYMBOL);
    let f_morse = feed_morse_regime(DEFAULT_SYMBOL);

    // Unknown feeds fail closed.
    assert!(matches!(
        provider.observe("lob/unknown-sym/micro-price-e4", 1),
        Err(OracleError::UnknownFeed(_))
    ));
    assert!(matches!(
        provider.observe("lob/btc-usd/nonexistent", 1),
        Err(OracleError::UnknownFeed(_))
    ));

    // Phase 1: nominal standing book + causal trades.
    let p1 = build_phase1_nominal_events(42, 0);
    let snap1 = provider
        .ingest_batch(DEFAULT_SYMBOL, &p1)
        .expect("ingest phase 1");
    assert!(snap1.nope_causal_levels >= 1);
    assert_eq!(snap1.morse_regime, MorseRegime::Nominal);
    assert_eq!(
        provider.observe(&f_morse, 1).expect("observe morse"),
        ObservationValue::ScaledInt(0)
    );
    let ObservationValue::ScaledInt(base_micro_e4) =
        provider.observe(&f_price, 1).expect("observe micro-price")
    else {
        panic!("expected ScaledInt micro-price");
    };
    assert!(
        (100_200_000..=100_300_000).contains(&base_micro_e4),
        "unexpected baseline micro-price-e4: {base_micro_e4}"
    );

    // Phase 2A: predatory ask-layering spoofing (`OFI_raw = -20,000`, `OFI_purified = +19,800`).
    let spoof = build_phase2_spoofing_events();
    let snap2 = provider
        .ingest_batch(DEFAULT_SYMBOL, &spoof)
        .expect("ingest spoof");
    assert_eq!(snap2.ofi_raw_i64, -20_000);
    assert!(snap2.ofi_purified_i64 > 0);
    assert_eq!(snap2.ofi_purified_i64, 19_800);
    assert!(snap2.clock_quarantined_levels >= 1);
    assert_eq!(
        provider.observe(&f_ofi, 2).expect("observe purified ofi"),
        ObservationValue::ScaledInt(19_800)
    );
    // `H_clock` quarantine keeps `micro-price-e4` pinned near baseline.
    assert_eq!(
        provider
            .observe(&f_price, 2)
            .expect("observe micro-price post-spoof"),
        ObservationValue::ScaledInt(base_micro_e4)
    );

    // Phase 2B: L3-driven 1-tick fat-finger quote glitch (`ADD` + immediate `CANCEL` via `LOBStateArena`).
    let glitch = build_phase2_l3_glitch_events();
    let pending_snap = provider
        .ingest_batch(DEFAULT_SYMBOL, &glitch[..1])
        .expect("ingest L3 glitch add");
    assert_eq!(pending_snap.morse_regime, MorseRegime::PendingImpulse);
    assert_eq!(
        provider.observe(&f_morse, 3).expect("observe pending"),
        ObservationValue::ScaledInt(1)
    );
    // Crucial: filtered micro-price-e4 MUST hold baseline during PendingImpulse (not jump to 10049.96)!
    assert_eq!(
        provider.observe(&f_price, 3).expect("observe held price"),
        ObservationValue::ScaledInt(base_micro_e4)
    );

    let rejected_snap = provider
        .ingest_batch(DEFAULT_SYMBOL, &glitch[1..])
        .expect("ingest L3 glitch cancel");
    assert_eq!(rejected_snap.morse_regime, MorseRegime::GlintRejected);
    assert_eq!(rejected_snap.ofi_raw_i64, -20_000);
    assert_eq!(rejected_snap.ofi_purified_i64, 19_800);
    assert_eq!(
        provider
            .observe(&f_morse, 4)
            .expect("observe glint rejected"),
        ObservationValue::ScaledInt(3)
    );

    // Phase 3: structural liquidity vacuum confirms `STEP_MANEUVER` (2).
    let crash = build_phase3_flash_crash_events();
    let snap3 = provider
        .ingest_batch(DEFAULT_SYMBOL, &crash)
        .expect("ingest crash");
    assert_eq!(snap3.morse_regime, MorseRegime::StepManeuver);
    assert_eq!(
        provider.observe(&f_morse, 5).expect("observe step"),
        ObservationValue::ScaledInt(2)
    );
    let ObservationValue::ScaledInt(crash_price_e4) =
        provider.observe(&f_price, 5).expect("observe crash price")
    else {
        panic!("expected ScaledInt crash price");
    };
    assert!(
        crash_price_e4 < 98_000_000,
        "expected crash micro-price below 98_000_000 collar, got {crash_price_e4}"
    );
}

#[test]
fn cvc5_symcc_proves_strict_monotonic_narrowing_and_enforces_lob_policy_rules() {
    let require_cvc5 = sim_policy_require_cvc5();
    let proof = verify_sovereign_lob_refinement(None, None, require_cvc5)
        .expect("cvc5 SymCC monotonic narrowing proof must succeed");

    if require_cvc5 || proof.cvc5_executed {
        assert!(proof.cvc5_executed);
        assert_eq!(proof.forward_verdict, RefinementVerdict::MonotonicNarrowing);
        assert_eq!(proof.reverse_verdict, RefinementVerdict::WideningDetected);
        assert!(proof.strict_monotonic_narrowing);
    }

    let exec = load_exec_policy(None).expect("load sovereign_lob_exec.cedar");
    let tightened = load_tightened_policy(None).expect("load sovereign_lob_tightened.cedar");

    // Request inside baseline collar & 3-of-5 quorum ($20,000 order): permitted by exec, denied by tightened.
    let baseline_only_ctx = AppPolicyContext {
        tool_name: LOB_EXECUTE_TOOL.to_owned(),
        amount_cents: 2_000_000,
        hour_utc: 14,
        transport_medium: "mcp-sidecar".to_owned(),
        oracle_feed_id: feed_micro_price_e4(DEFAULT_SYMBOL),
        oracle_verified: true,
        oracle_signer_count: 3,
        oracle_value_i64: 98_500_000,
        session_call_count: 10,
        session_spend_cents: 6_000_000,
        session_tainted: false,
        ..AppPolicyContext::default()
    };
    assert!(
        exec.evaluate(2, Tier::High, &baseline_only_ctx)
            .expect("eval exec")
            .permit
    );
    assert!(
        !tightened
            .evaluate(2, Tier::High, &baseline_only_ctx)
            .expect("eval tightened")
            .permit
    );

    // Request satisfying tightened bounds: permitted by BOTH.
    let tightened_ok_ctx = AppPolicyContext {
        tool_name: LOB_EXECUTE_TOOL.to_owned(),
        amount_cents: 500_000,
        hour_utc: 14,
        transport_medium: "reticulum-500".to_owned(),
        oracle_feed_id: feed_micro_price_e4(DEFAULT_SYMBOL),
        oracle_verified: true,
        oracle_signer_count: 4,
        oracle_value_i64: 100_250_000,
        session_call_count: 5,
        session_spend_cents: 1_500_000,
        session_tainted: false,
        ..AppPolicyContext::default()
    };
    assert!(
        exec.evaluate(2, Tier::High, &tightened_ok_ctx)
            .expect("eval exec ok")
            .permit
    );
    assert!(
        tightened
            .evaluate(2, Tier::High, &tightened_ok_ctx)
            .expect("eval tightened ok")
            .permit
    );

    // Tainted session MUST be forbidden by BOTH policies.
    let tainted_ctx = AppPolicyContext {
        session_tainted: true,
        ..tightened_ok_ctx.clone()
    };
    assert!(
        !exec
            .evaluate(2, Tier::High, &tainted_ctx)
            .expect("eval exec tainted")
            .permit
    );
    assert!(
        !tightened
            .evaluate(2, Tier::High, &tainted_ctx)
            .expect("eval tightened tainted")
            .permit
    );

    // Out-of-collar flash-crash micro-price MUST be forbidden by BOTH policies.
    let crash_ctx = AppPolicyContext {
        oracle_value_i64: 96_250_000,
        ..tightened_ok_ctx.clone()
    };
    assert!(
        !exec
            .evaluate(2, Tier::High, &crash_ctx)
            .expect("eval exec crash")
            .permit
    );
    assert!(
        !tightened
            .evaluate(2, Tier::High, &crash_ctx)
            .expect("eval tightened crash")
            .permit
    );

    // Discrete Besov B^0_{infty,1} peak norm at upper collar (2_621_440): permitted by BOTH.
    let besov_boundary_ctx = AppPolicyContext {
        besov_peak_q16: BESOV_COLLAR_MAX_Q16,
        ..tightened_ok_ctx.clone()
    };
    assert!(
        exec.evaluate(2, Tier::High, &besov_boundary_ctx)
            .expect("eval exec besov boundary")
            .permit
    );
    assert!(
        tightened
            .evaluate(2, Tier::High, &besov_boundary_ctx)
            .expect("eval tightened besov boundary")
            .permit
    );

    // Besov surge above collar (2_621_441): permitted by baseline exec, FORBIDDEN by tightened.
    let besov_surge_ctx = AppPolicyContext {
        besov_peak_q16: BESOV_COLLAR_MAX_Q16 + 1,
        ..tightened_ok_ctx.clone()
    };
    assert!(
        exec.evaluate(2, Tier::High, &besov_surge_ctx)
            .expect("eval exec besov surge")
            .permit
    );
    let tightened_surge_eval = tightened
        .evaluate(2, Tier::High, &besov_surge_ctx)
        .expect("eval tightened besov surge");
    assert!(
        !tightened_surge_eval.permit,
        "tightened policy must forbid besovPeakQ16 > 2621440"
    );

    // Negative Besov peak norm: denied by tightened policy.
    let besov_neg_ctx = AppPolicyContext {
        besov_peak_q16: -1,
        ..tightened_ok_ctx
    };
    assert!(
        !tightened
            .evaluate(2, Tier::High, &besov_neg_ctx)
            .expect("eval tightened besov negative")
            .permit
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn five_node_spoofing_resilience_and_sub_ms_flash_crash_preemption_with_dmr1() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = SentinelConfig::new(42, dir.path());
    cfg.require_cvc5 = sim_policy_require_cvc5();

    let outcome = run_five_node_sentinel_benchmark(&cfg)
        .await
        .expect("5-node sentinel benchmark must succeed");

    let t = &outcome.telemetry;
    let m = &outcome.timings;

    // 1. Arena & cvc5 verification.
    assert_eq!(t.venue_count, 5);
    assert_eq!(t.quorum_k, 3);
    assert_eq!(t.lob_arena_bytes, 254_720);
    assert!(t.lob_arena_all_64b_aligned);
    if cfg.require_cvc5 || t.policy_refinement.cvc5_executed {
        assert_eq!(
            t.policy_refinement.forward_verdict,
            RefinementVerdict::MonotonicNarrowing
        );
        assert!(t.policy_refinement.strict_monotonic_narrowing);
    }

    // 2. Phase 2: Spoofing (`OFI_raw = -20,000` vs positive `OFI_purified = +19,800`) +
    //    L3-driven 1-tick Morse glitch + Byzantine outlier fail to fool 3-of-5 consensus or
    //    trigger armed Phase 2 preemption watchers.
    assert_eq!(t.phase2_spoof_glitch.honest_ofi_raw_i64, -20_000);
    assert_eq!(t.phase2_spoof_glitch.honest_ofi_purified_i64, 19_800);
    assert!(
        (19_799..=19_800).contains(&t.phase2_spoof_glitch.quorum_ofi_purified_i64),
        "expected floor-median purified OFI in 19799..=19800, got {}",
        t.phase2_spoof_glitch.quorum_ofi_purified_i64
    );
    assert_eq!(t.phase2_spoof_glitch.quorum_morse_regime_pending, 1);
    assert_eq!(t.phase2_spoof_glitch.quorum_morse_regime_after_glitch, 3);
    assert!(t.phase2_spoof_glitch.byzantine_outlier_excluded);
    assert!(t.phase2_spoof_glitch.l3_glitch_driven);
    assert!(t.phase2_spoof_glitch.phase2_watchers_armed);
    assert_eq!(t.phase2_spoof_glitch.false_preemptions, 0);
    assert_eq!(t.phase2_spoof_glitch.guardrail_decision, "Permit");

    // 3. Phase 3: True STEP_MANEUVER emits 256 B RatchetStrict over pooled QUIC + Reticulum500,
    //    cancelling orchestrator staged-execution watchers AND enforcing DaemonNode `I5` revocation!
    assert_eq!(t.phase3_flash_crash.quorum_morse_regime, 2);
    assert!(t.phase3_flash_crash.quorum_micro_price_e4 < 98_000_000);
    assert_eq!(
        t.phase3_flash_crash.revocation_envelope_bytes,
        RATCHET_REVOCATION_BYTES
    );
    assert!(t.phase3_flash_crash.quic_pool_reused);
    assert!(m.quic_pool_reuse_count >= 1);
    assert!(t.phase3_flash_crash.quic_orchestrator_watcher_cancelled);
    assert!(t.phase3_flash_crash.quic_daemon_node_revoked);
    assert_eq!(t.phase3_flash_crash.reticulum500_fragments, 1);
    assert!(t.phase3_flash_crash.reticulum500_deduped_messages >= 1);
    assert!(t.phase3_flash_crash.radio_orchestrator_watcher_cancelled);
    assert!(t.phase3_flash_crash.radio_daemon_node_revoked);
    assert_eq!(
        t.phase3_flash_crash.quic_post_revocation_deny_reason,
        "Some(RevokedCid)"
    );
    assert_eq!(
        t.phase3_flash_crash.radio_post_revocation_deny_reason,
        "Some(RevokedCid)"
    );
    let profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };
    println!(
        "[benchmark:{profile}] sign+seal = {} us | pooled QUIC dispatch = {} us, full(seal+dispatch) = {} us (pool_reuse={}) | Reticulum500 KISS dispatch = {} us, full(seal+dispatch) = {} us (frags={}, dedup={}) | combined_full = {} us (release SLA < {} us)",
        m.sign_and_seal_latency_us,
        m.quic_dispatch_to_wakeup_us,
        m.quic_full_seal_and_dispatch_us,
        m.quic_pool_reuse_count,
        m.radio_dispatch_to_wakeup_us,
        m.radio_full_seal_and_dispatch_us,
        t.phase3_flash_crash.reticulum500_fragments,
        t.phase3_flash_crash.reticulum500_deduped_messages,
        m.combined_full_seal_and_dispatch_us,
        PREEMPTION_SLA_US
    );
    assert!(m.quic_full_seal_and_dispatch_us >= m.quic_dispatch_to_wakeup_us);
    assert!(m.radio_full_seal_and_dispatch_us >= m.radio_dispatch_to_wakeup_us);

    let latency_ceiling_us = if cfg!(debug_assertions) {
        // Unoptimized debug builds run pure-Rust curve25519-dalek scalar mul ~20x slower;
        // strict < 1,000 us (< 1 ms) SLA is enforced in `--release` builds & CLI benchmarks.
        50_000
    } else {
        PREEMPTION_SLA_US
    };
    assert!(
        m.quic_dispatch_to_wakeup_us < latency_ceiling_us,
        "pooled QUIC dispatch-to-wakeup took {} us (>= {} us ceiling)",
        m.quic_dispatch_to_wakeup_us,
        latency_ceiling_us
    );
    assert!(
        m.radio_dispatch_to_wakeup_us < latency_ceiling_us,
        "Reticulum500 KISS dispatch-to-wakeup took {} us (>= {} us ceiling)",
        m.radio_dispatch_to_wakeup_us,
        latency_ceiling_us
    );
    assert!(
        m.quic_full_seal_and_dispatch_us < latency_ceiling_us,
        "pooled QUIC full sign+seal+dispatch took {} us (>= {} us ceiling)",
        m.quic_full_seal_and_dispatch_us,
        latency_ceiling_us
    );
    assert!(
        m.radio_full_seal_and_dispatch_us < latency_ceiling_us,
        "Reticulum500 KISS full sign+seal+dispatch took {} us (>= {} us ceiling)",
        m.radio_full_seal_and_dispatch_us,
        latency_ceiling_us
    );
    #[cfg(not(debug_assertions))]
    {
        assert!(m.quic_dispatch_within_1ms);
        assert!(m.radio_dispatch_within_1ms);
        assert!(m.quic_full_within_1ms);
        assert!(m.radio_full_within_1ms);
    }

    // 4. Verify sealed `DMR1` journal on disk + fail-closed tamper detection.
    assert!(t.dmr1_journal.verified);
    assert_eq!(t.dmr1_journal.torn_tail_bytes, 0);
    assert_eq!(t.dmr1_journal.entry_count, 6);
    let verified = CausalReceiptJournal::verify_file(&outcome.receipts_dmr1_path)
        .expect("DMR1 verify_file must succeed");
    assert_eq!(verified.entry_count, 6);
    assert_eq!(verified.tip_seq, 6);
    println!(
        "[dmr1] verified entries={}, tip_seq={}, torn_tail={} B, tip_hash={}",
        verified.entry_count,
        verified.tip_seq,
        verified.torn_tail_bytes,
        t.dmr1_journal.tip_chain_hash_hex
    );

    // Flip 1 bit in a copied DMR1 journal and assert `verify_file` fails closed.
    let tampered_path = dir.path().join("tampered.dmr1");
    let mut raw_dmr1 = fs::read(&outcome.receipts_dmr1_path).expect("read dmr1");
    let flip_idx = raw_dmr1.len() / 2;
    raw_dmr1[flip_idx] ^= 0x01;
    fs::write(&tampered_path, &raw_dmr1).expect("write tampered dmr1");
    assert!(
        CausalReceiptJournal::verify_file(&tampered_path).is_err(),
        "tampered DMR1 journal must fail closed"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn deterministic_replay_produces_byte_identical_json_csv_and_dmr1() {
    let dir_a = tempdir().expect("tempdir a");
    let dir_b = tempdir().expect("tempdir b");

    let cfg_a = SentinelConfig::new(42, dir_a.path());
    let cfg_b = SentinelConfig::new(42, dir_b.path());

    let out_a = run_five_node_sentinel_benchmark(&cfg_a)
        .await
        .expect("run A");
    let out_b = run_five_node_sentinel_benchmark(&cfg_b)
        .await
        .expect("run B");

    assert_eq!(out_a.telemetry, out_b.telemetry);

    let json_a = fs::read(&out_a.telemetry_json_path).expect("read json A");
    let json_b = fs::read(&out_b.telemetry_json_path).expect("read json B");
    assert_eq!(json_a, json_b, "telemetry.json must be byte-identical");

    let csv_a = fs::read(&out_a.ticks_csv_path).expect("read csv A");
    let csv_b = fs::read(&out_b.ticks_csv_path).expect("read csv B");
    assert_eq!(csv_a, csv_b, "ticks.csv must be byte-identical");

    let dmr1_a = fs::read(&out_a.receipts_dmr1_path).expect("read dmr1 A");
    let dmr1_b = fs::read(&out_b.receipts_dmr1_path).expect("read dmr1 B");
    assert_eq!(dmr1_a, dmr1_b, "receipts.dmr1 must be byte-identical");
}

#[test]
fn cvc5_symcc_detects_widened_collar_policy_violation() {
    let dir = tempdir().expect("tempdir");
    let widened_path = dir.path().join("widened.cedar");
    let widened_cedar = r#"
@id("permit-widened-collar")
permit (
  principal is DaemonApp::Agent,
  action == DaemonApp::Action::"Invoke",
  resource is DaemonApp::Tool
)
when {
  context.tier == "High" &&
  context.toolName == "lob.execute_order" &&
  context.oracleFeedId == "lob/btc-usd/micro-price-e4" &&
  context.oracleVerified &&
  context.oracleSignerCount >= 2 &&
  context.oracleValue >= 90000000 &&
  context.oracleValue <= 110000000 &&
  context.amountCents > 0 &&
  context.amountCents <= 2500000 &&
  context.sessionSpendCents >= 0 &&
  context.sessionSpendCents <= 10000000 &&
  !context.sessionTainted &&
  context.transportMedium == "quic"
};
"#;
    fs::write(&widened_path, widened_cedar).expect("write widened policy");

    let require_cvc5 = sim_policy_require_cvc5();
    let res = verify_sovereign_lob_refinement(None, Some(&widened_path), require_cvc5);
    assert!(
        matches!(
            res,
            Err(aegis_lob_sentinel::LobPolicyError::NotMonotonicNarrowing(
                RefinementVerdict::WideningDetected
            ))
        ),
        "expected cvc5 to reject widened collar policy, got {res:?}"
    );
}

#[test]
fn provider_separates_three_horizon_quote_stuffing_from_homochiral_sweep() {
    let provider =
        LobTriadObservationProvider::new("venue-chiral-unit").with_symbol(DEFAULT_SYMBOL);
    assert!(provider.is_64b_aligned(DEFAULT_SYMBOL));

    let f_besov = feed_besov_peak_q16(DEFAULT_SYMBOL);
    let f_chirality = feed_cascade_chirality_q16(DEFAULT_SYMBOL);

    // 1. Nominal baseline: low Besov norm (within Cedar collar), positive homochiral flow.
    let p1 = build_phase1_nominal_events(42, 0);
    provider
        .ingest_batch(DEFAULT_SYMBOL, &p1)
        .expect("ingest nominal");
    let ObservationValue::ScaledInt(nom_besov) =
        provider.observe(&f_besov, 1).expect("observe nom besov")
    else {
        panic!("expected ScaledInt besov");
    };
    let ObservationValue::ScaledInt(nom_chirality) = provider
        .observe(&f_chirality, 1)
        .expect("observe nom chirality")
    else {
        panic!("expected ScaledInt chirality");
    };
    assert!(
        (0..=BESOV_COLLAR_MAX_Q16).contains(&nom_besov),
        "nominal besov-peak-q16 out of collar: {nom_besov}"
    );
    assert!(
        nom_chirality > 0,
        "expected positive nominal chirality, got {nom_chirality}"
    );

    // 2. Nested 3-horizon (10 us, 100 us, 1 ms) quote-stuffing: heterochiral churn (< 0).
    let stuffing = build_nested_three_horizon_quote_stuffing_events();
    provider
        .ingest_batch(DEFAULT_SYMBOL, &stuffing)
        .expect("ingest 3-horizon stuffing");
    let cell_after_stuffing = provider
        .chiral_cell(DEFAULT_SYMBOL)
        .expect("chiral cell snapshot");
    assert!(
        cell_after_stuffing.heterochiral_norm() > cell_after_stuffing.homochiral_norm(),
        "expected heterochiral dominance after 3-horizon stuffing: plus={}, minus={}",
        cell_after_stuffing.homochiral_norm(),
        cell_after_stuffing.heterochiral_norm()
    );
    let ObservationValue::ScaledInt(stuffing_chirality) = provider
        .observe(&f_chirality, 2)
        .expect("observe stuffing chirality")
    else {
        panic!("expected ScaledInt chirality");
    };
    assert!(
        (-65_536..0).contains(&stuffing_chirality),
        "expected negative heterochiral chirality under 3-horizon stuffing, got {stuffing_chirality}"
    );

    // 3. Cross-scale homochiral STEP_MANEUVER sweep: Besov norm > collar AND chirality > 0.
    let sweep = build_homochiral_cross_scale_sweep_events();
    let sweep_snap = provider
        .ingest_batch(DEFAULT_SYMBOL, &sweep)
        .expect("ingest homochiral sweep");
    assert_eq!(sweep_snap.morse_regime, MorseRegime::StepManeuver);
    let ObservationValue::ScaledInt(sweep_besov) =
        provider.observe(&f_besov, 3).expect("observe sweep besov")
    else {
        panic!("expected ScaledInt sweep besov");
    };
    let ObservationValue::ScaledInt(sweep_chirality) = provider
        .observe(&f_chirality, 3)
        .expect("observe sweep chirality")
    else {
        panic!("expected ScaledInt sweep chirality");
    };
    assert!(
        sweep_besov > BESOV_COLLAR_MAX_Q16,
        "expected sweep besov-peak-q16 > {BESOV_COLLAR_MAX_Q16}, got {sweep_besov}"
    );
    assert!(
        (1..=65_536).contains(&sweep_chirality),
        "expected positive homochiral chirality on sweep, got {sweep_chirality}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn five_node_multi_horizon_quote_stuffing_vs_homochiral_cascade_preemption() {
    let out = run_five_node_multi_horizon_cascade_benchmark(42, DEFAULT_SYMBOL)
        .await
        .expect("5-node multi-horizon chiral cascade benchmark must succeed");

    assert!(out.all_64b_aligned);
    assert!((0..=BESOV_COLLAR_MAX_Q16).contains(&out.nominal_quorum_besov_peak_q16));
    assert!(out.nominal_quorum_chirality_q16 > 0);

    // Under nested 3-horizon (10 us, 100 us, 1 ms) quote-stuffing + Byzantine outlier:
    // 3-of-5 quorum records heterochiral churn (`cascade-chirality-q16 < 0`) and ZERO false I5 preemptions.
    assert!(out.stuffing_quorum_signers >= 3);
    assert!(out.stuffing_byzantine_excluded);
    assert!(out.stuffing_watchers_armed);
    assert!(
        out.stuffing_quorum_chirality_q16 < 0,
        "expected 3-of-5 quorum cascade-chirality-q16 < 0 under 3-horizon quote-stuffing, got {}",
        out.stuffing_quorum_chirality_q16
    );
    assert_eq!(
        out.stuffing_false_preemptions, 0,
        "armed QUIC + Reticulum500 watchers must record 0 false I5 preemptions under 3-horizon stuffing"
    );

    // Under cross-scale homochiral STEP_MANEUVER sweep:
    // 3-of-5 quorum exceeds Besov collar AND chirality > 0 -> dual-path 256 B RatchetStrict I5 revocation.
    assert!(out.sweep_quorum_signers >= 3);
    assert_eq!(out.sweep_quorum_morse_regime, 2);
    assert!(out.sweep_quorum_micro_price_e4 < 98_000_000);
    assert!(
        out.sweep_quorum_besov_peak_q16 > BESOV_COLLAR_MAX_Q16,
        "expected 3-of-5 quorum besov-peak-q16 > {BESOV_COLLAR_MAX_Q16}, got {}",
        out.sweep_quorum_besov_peak_q16
    );
    assert!(
        out.sweep_quorum_chirality_q16 > 0,
        "expected 3-of-5 quorum cascade-chirality-q16 > 0 on homochiral sweep, got {}",
        out.sweep_quorum_chirality_q16
    );
    assert_eq!(out.revocation_envelope_bytes, RATCHET_REVOCATION_BYTES);
    assert!(out.quic_pool_reused);
    assert!(out.quic_orchestrator_watcher_cancelled);
    assert!(out.quic_daemon_node_revoked);
    assert_eq!(out.quic_post_revocation_deny_reason, "Some(RevokedCid)");
    assert_eq!(out.reticulum500_fragments, 1);
    assert!(out.radio_orchestrator_watcher_cancelled);
    assert!(out.radio_daemon_node_revoked);
    assert_eq!(out.radio_post_revocation_deny_reason, "Some(RevokedCid)");

    let m = &out.timings;
    let profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };
    println!(
        "[chiral-benchmark:{profile}] stuffing(besov={}, chirality={}, false_preemptions={}) | sweep(besov={}, chirality={}, micro_e4={}) | sign+seal={} us | QUIC dispatch={} us, full={} us | Reticulum500 dispatch={} us, full={} us | combined_full={} us (release SLA < {} us)",
        out.stuffing_quorum_besov_peak_q16,
        out.stuffing_quorum_chirality_q16,
        out.stuffing_false_preemptions,
        out.sweep_quorum_besov_peak_q16,
        out.sweep_quorum_chirality_q16,
        out.sweep_quorum_micro_price_e4,
        m.sign_and_seal_latency_us,
        m.quic_dispatch_to_wakeup_us,
        m.quic_full_seal_and_dispatch_us,
        m.radio_dispatch_to_wakeup_us,
        m.radio_full_seal_and_dispatch_us,
        m.combined_full_seal_and_dispatch_us,
        PREEMPTION_SLA_US
    );

    let latency_ceiling_us = if cfg!(debug_assertions) {
        50_000
    } else {
        PREEMPTION_SLA_US
    };
    assert!(
        m.quic_dispatch_to_wakeup_us < latency_ceiling_us,
        "chiral pooled QUIC dispatch took {} us (>= {} us)",
        m.quic_dispatch_to_wakeup_us,
        latency_ceiling_us
    );
    assert!(
        m.radio_dispatch_to_wakeup_us < latency_ceiling_us,
        "chiral Reticulum500 dispatch took {} us (>= {} us)",
        m.radio_dispatch_to_wakeup_us,
        latency_ceiling_us
    );
    assert!(
        m.quic_full_seal_and_dispatch_us < latency_ceiling_us,
        "chiral pooled QUIC full seal+dispatch took {} us (>= {} us)",
        m.quic_full_seal_and_dispatch_us,
        latency_ceiling_us
    );
    assert!(
        m.radio_full_seal_and_dispatch_us < latency_ceiling_us,
        "chiral Reticulum500 full seal+dispatch took {} us (>= {} us)",
        m.radio_full_seal_and_dispatch_us,
        latency_ceiling_us
    );
    #[cfg(not(debug_assertions))]
    {
        assert!(m.quic_dispatch_within_1ms);
        assert!(m.radio_dispatch_within_1ms);
        assert!(m.quic_full_within_1ms);
        assert!(m.radio_full_within_1ms);
    }
}
