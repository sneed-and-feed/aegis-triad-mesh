#![forbid(unsafe_code)]

//! `aegis-stylo-swarm` — Blueprint 1: Off-Grid Stylo Multi-Gimbal Anti-Decoy Oracle,
//! Zero-QUIC `MeshtasticLoRa237` Radio Loop, and Guarded Moreau 6-DOF Terminal RPO GNC.

pub mod eval;
pub mod gnc_guard;
pub mod lora_radio;
pub mod oracle_provider;

pub use eval::{
    EvalArtifacts, HelicalTriadEvalArtifacts, HelicalTriadEvalReport, HelicalTriadSeedRecord,
    MultiSeedEvalReport, SeedEvalRecord, run_helical_triad_evaluation, run_multiseed_evaluation,
};
pub use gnc_guard::{
    GuardedGncRunSummary, HelicalChatterGncSummary, MidFlightAbortSummary, MorseUwbRocPoint,
    ScriptedUwbRangingSensor, TrajectorySample, evaluate_morse_uwb_roc, load_stylo_swarm_policy,
    run_guarded_6dof_gnc_docking, run_helical_chatter_bounded_gnc_check, workspace_policy_path,
};
pub use lora_radio::{
    HelicalLora237ContentionReport, LiveOffGridLoraSession, LoraTransmissionRecord,
    OffGridLoraLoopReport, OffGridRadioPeer, OffGridSwarmTrustSetup, SWARM_ACTUATOR_DID,
    SWARM_BASE_EPOCH_TS, SWARM_CHASER_DID, SWARM_OBSERVER_DIDS, SWARM_ROOT_DID,
    build_offgrid_trust_setup, derive_deterministic_seed, derive_ratchet_salt_16,
    run_helical_lora237_contention_eval, run_offgrid_lora237_exchange,
};
pub use oracle_provider::{
    CHIRAL_CORKSCREW_THRESHOLD_Q16, ChiralCorkscrewSeparator, ChiralTrackClass, ChiralTrackVerdict,
    ETA_NONLOCAL_G_ACT_THRESHOLD_Q14, FEED_ACTIVE_COUNT, FEED_BESOV_PEAK_Q16, FEED_CHIRALITY_Q16,
    FEED_DECOY_COUNT, FEED_ETA_NONLOCAL_Q14, FEED_LOS_AZ_URAD, FEED_LOS_EL_URAD, FEED_TRACK_DIGEST,
    FOCAL_PLANE_DT_S, FOCAL_PLANE_H, FOCAL_PLANE_W, GroundTruthTarget, MultiGimbalQuorumBundle,
    ObserverTrackingSummary, SOLAR_GLINT_OFFSET_PX, Scenario05SeparationReport,
    StyloSwarmObservationProvider, SwarmScenarioKind, SyntheticFocalFrame,
    generate_scenario_frames, hex_encode, pixel_to_los_urad, run_multi_gimbal_quorum,
    run_scenario05_helical_corkscrew_eval,
};

pub const SWARM_VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use iroh::EndpointId;
    use mesh_guard::CausalReceiptJournal;
    use mesh_iroh::app_policy::symcc_refinement::{
        RefinementVerdict, cvc5_available, verify_monotonic_refinement,
    };
    use mesh_iroh::{AppCedarEngine, AppPolicyContext};
    use mesh_oracle::{ObservationProvider, ObservationValue, OracleQuorumPolicy};
    use sim_core::Tier;

    use super::*;

    #[test]
    fn stylo_swarm_policy_validates_and_enforces_all_blueprint1_constraints() {
        let policy = load_stylo_swarm_policy().expect("load policies/stylo_swarm_gnc.cedar");

        let valid_ctx = AppPolicyContext {
            tool_name: "gnc.thruster_burn".to_owned(),
            amount_cents: 4_250,
            hour_utc: 12,
            transport_medium: "meshtastic-lora-237".to_owned(),
            oracle_feed_id: FEED_ETA_NONLOCAL_Q14.to_owned(),
            oracle_verified: true,
            oracle_signer_count: 3,
            oracle_value_i64: 15_400,
            server_id: "aegis-stylo-swarm".to_owned(),
            session_call_count: 10,
            session_spend_cents: 120_000,
            session_tainted: false,
            arg_values: vec![
                "uwb-morse-copresent".to_owned(),
                "moreau-keepout-safe".to_owned(),
            ],
            arg_min_int: 0,
            arg_max_int: 180,
            ..AppPolicyContext::default()
        };

        // 1. Nominal G_act burn over LoRa237 -> Permit
        let ok = policy
            .evaluate(SWARM_CHASER_DID, Tier::High, &valid_ctx)
            .expect("eval valid");
        assert!(ok.permit, "expected permit, got {:?}", ok);

        // 2. Passive Omega_reg decoy (`eta_nonlocal_q14 < 5000`) -> Deny
        let decoy = AppPolicyContext {
            oracle_value_i64: 2_048,
            ..valid_ctx.clone()
        };
        let dec = policy
            .evaluate(SWARM_CHASER_DID, Tier::High, &decoy)
            .expect("eval decoy");
        assert!(!dec.permit);
        assert!(
            dec.fired_policies
                .contains(&"forbid-decoy-omega-reg-oracle".to_owned())
        );

        // 3. Moreau keep-out penetration (`delta_v_n < 0`) -> Deny
        let penetrating = AppPolicyContext {
            arg_min_int: -12,
            ..valid_ctx.clone()
        };
        let dec = policy
            .evaluate(SWARM_CHASER_DID, Tier::High, &penetrating)
            .expect("eval moreau");
        assert!(!dec.permit);
        assert!(
            dec.fired_policies
                .contains(&"forbid-moreau-keepout-penetration".to_owned())
        );

        // 4. Missing UWB Morse co-presence -> Deny
        let no_uwb = AppPolicyContext {
            arg_values: vec!["moreau-keepout-safe".to_owned()],
            ..valid_ctx.clone()
        };
        let dec = policy
            .evaluate(SWARM_CHASER_DID, Tier::High, &no_uwb)
            .expect("eval no uwb");
        assert!(!dec.permit);
        assert!(
            dec.fired_policies
                .contains(&"forbid-uwb-morse-copresence-unverified".to_owned())
        );

        // 5. Affine delta-v lease cap exceeded -> Deny
        let over_dv = AppPolicyContext {
            amount_cents: 30_000,
            ..valid_ctx.clone()
        };
        let dec = policy
            .evaluate(SWARM_CHASER_DID, Tier::High, &over_dv)
            .expect("eval over dv");
        assert!(!dec.permit);
        assert!(
            dec.fired_policies
                .contains(&"forbid-delta-v-lease-exceeded".to_owned())
        );

        // 6. Tainted session -> Deny
        let tainted = AppPolicyContext {
            session_tainted: true,
            ..valid_ctx
        };
        let dec = policy
            .evaluate(SWARM_CHASER_DID, Tier::High, &tainted)
            .expect("eval tainted");
        assert!(!dec.permit);
        assert!(
            dec.fired_policies
                .contains(&"forbid-tainted-thruster-actuation".to_owned())
        );
    }

    #[test]
    fn stylo_swarm_policy_cvc5_symcc_monotonic_refinement() {
        let parent = load_stylo_swarm_policy().expect("load parent policy");

        let child_src = r#"
@id("permit-stylo-gnc-terminal-tightened")
permit (
  principal is DaemonApp::Agent,
  action == DaemonApp::Action::"Invoke",
  resource is DaemonApp::Tool
)
when {
  context.toolName == "gnc.thruster_burn" &&
  context.tier == "High" &&
  context.transportMedium == "meshtastic-lora-237" &&
  context.oracleFeedId == "stylo/swarm/eta-nonlocal-q14" &&
  context.oracleVerified &&
  context.oracleSignerCount >= 3 &&
  context.oracleValue >= 8000 &&
  context.amountCents >= 0 &&
  context.amountCents <= 10000 &&
  context.sessionSpendCents >= 0 &&
  context.sessionSpendCents <= 8000000 &&
  !context.sessionTainted &&
  context.argMinInt >= 0 &&
  context.argValues.contains("uwb-morse-copresent") &&
  context.argValues.contains("moreau-keepout-safe")
};
"#;
        let child = AppCedarEngine::from_cedar_str(child_src).expect("valid child policy");
        let verdict =
            verify_monotonic_refinement(&parent, &child).expect("verify monotonic refinement");

        if std::env::var("SIM_POLICY_REQUIRE_CVC5").ok().as_deref() == Some("1") || cvc5_available()
        {
            assert_eq!(
                verdict,
                RefinementVerdict::MonotonicNarrowing,
                "cvc5 must prove tightened terminal policy strictly implies stylo_swarm_gnc.cedar"
            );
        } else {
            assert_eq!(verdict, RefinementVerdict::SolverUnavailable);
        }

        let widened_src = r#"
@id("permit-stylo-widened-unsafe")
permit (
  principal is DaemonApp::Agent,
  action == DaemonApp::Action::"Invoke",
  resource is DaemonApp::Tool
)
when {
  context.toolName == "gnc.thruster_burn" &&
  context.tier == "High" &&
  context.transportMedium == "meshtastic-lora-237" &&
  context.oracleFeedId == "stylo/swarm/eta-nonlocal-q14" &&
  context.oracleVerified &&
  context.oracleSignerCount >= 3 &&
  context.oracleValue >= 1000 &&
  context.amountCents >= 0 &&
  context.amountCents <= 25000 &&
  context.sessionSpendCents >= 0 &&
  context.sessionSpendCents <= 15000000 &&
  !context.sessionTainted &&
  context.argMinInt >= 0 &&
  context.argValues.contains("uwb-morse-copresent") &&
  context.argValues.contains("moreau-keepout-safe")
};
"#;
        let widened = AppCedarEngine::from_cedar_str(widened_src).expect("valid widened policy");
        let wide_verdict =
            verify_monotonic_refinement(&parent, &widened).expect("verify widening detection");
        if std::env::var("SIM_POLICY_REQUIRE_CVC5").ok().as_deref() == Some("1") || cvc5_available()
        {
            assert_eq!(wide_verdict, RefinementVerdict::WideningDetected);
        }
    }

    #[test]
    fn multi_gimbal_scenario03_genuine_crossing_and_scenario04_anti_decoy_quorum() {
        let trust = build_offgrid_trust_setup(42, SWARM_BASE_EPOCH_TS).expect("trust setup");
        let qpol = OracleQuorumPolicy {
            quorum_k: 3,
            max_age_sec: 30,
            max_dispersion: 500,
        };

        // Scenario 03: genuine 4-way crossing through (64, 64) over 32 frames
        let s03 = run_multi_gimbal_quorum(
            SwarmScenarioKind::Scenario03FourWayCrossing,
            42,
            32,
            1,
            SWARM_BASE_EPOCH_TS,
            &trust.observer_keypairs,
            &trust.registry,
            &trust.initial_state,
            &qpol,
        )
        .expect("scenario 03 quorum");
        assert!(
            s03.min_pairwise_target_dist_px < 2.0,
            "Scenario 03 must genuinely intersect (< 2 px), got {} px",
            s03.min_pairwise_target_dist_px
        );
        assert!(s03.eta_report.scaled_int_value().unwrap_or(0) >= ETA_NONLOCAL_G_ACT_THRESHOLD_Q14);
        assert!(matches!(
            s03.digest_report.consensus_value,
            ObservationValue::ExactDigest(_)
        ));
        eprintln!(
            "Scenario 03 genuine crossing: min_pairwise_px={:.3}, measured_swaps={}",
            s03.min_pairwise_target_dist_px, s03.total_track_id_swaps
        );

        // Scenario 04: 12-target decoy swarm + 18 px solar glints -> G_act >= 5000, Omega_reg < 5000
        let s04 = run_multi_gimbal_quorum(
            SwarmScenarioKind::Scenario04DecoySwarm12,
            42,
            20,
            2,
            SWARM_BASE_EPOCH_TS,
            &trust.observer_keypairs,
            &trust.registry,
            &trust.initial_state,
            &qpol,
        )
        .expect("scenario 04 quorum");
        let eta = s04.eta_report.scaled_int_value().unwrap_or(0);
        assert!(
            eta >= ETA_NONLOCAL_G_ACT_THRESHOLD_Q14,
            "expected G_act eta_q14 >= 5000, got {eta}"
        );
        for obs in &s04.observer_summaries {
            assert_eq!(obs.arena_bytes, 677_952);
            assert!(obs.arena_64b_aligned);
            assert!(
                obs.active_g_act_detected >= 2,
                "expected >= 2 active G_act targets, got {:?}",
                obs
            );
            assert!(
                obs.decoy_omega_reg_detected >= 8,
                "expected Omega_reg decoys classified, got {:?}",
                obs
            );
            assert!(
                obs.decoy_max_eta_nonlocal_q14 < ETA_NONLOCAL_G_ACT_THRESHOLD_Q14,
                "decoys must remain below 5000 Q14, got {}",
                obs.decoy_max_eta_nonlocal_q14
            );
        }

        // Verify direct ObservationProvider trait impl
        let direct =
            StyloSwarmObservationProvider::new(101, SwarmScenarioKind::Scenario04DecoySwarm12);
        let frames = generate_scenario_frames(
            SwarmScenarioKind::Scenario04DecoySwarm12,
            42,
            10,
            (0.0, 0.0),
            true,
        );
        for f in &frames {
            direct.ingest_frame(f).expect("ingest frame");
        }
        assert!(matches!(
            direct.observe(FEED_TRACK_DIGEST, 1).expect("digest feed"),
            ObservationValue::ExactDigest(_)
        ));
        assert!(matches!(
            direct.observe(FEED_ETA_NONLOCAL_Q14, 1).expect("eta feed"),
            ObservationValue::ScaledInt(v) if v >= ETA_NONLOCAL_G_ACT_THRESHOLD_Q14
        ));
    }

    #[tokio::test]
    async fn offgrid_lora237_zero_quic_and_guarded_6dof_gnc_midflight_abort_e2e() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let dmr1_path = tmp.path().join("test_e2e.dmr1");
        let journal = CausalReceiptJournal::open(&dmr1_path).expect("open dmr1");
        let policy = load_stylo_swarm_policy().expect("load policy");

        let trust = build_offgrid_trust_setup(42, SWARM_BASE_EPOCH_TS).expect("trust");
        let qpol = OracleQuorumPolicy {
            quorum_k: 3,
            max_age_sec: 30,
            max_dispersion: 500,
        };
        let s04 = run_multi_gimbal_quorum(
            SwarmScenarioKind::Scenario04DecoySwarm12,
            42,
            20,
            1,
            SWARM_BASE_EPOCH_TS,
            &trust.observer_keypairs,
            &trust.registry,
            &trust.initial_state,
            &qpol,
        )
        .expect("s04 quorum");

        let mut drops = BTreeSet::new();
        drops.insert(0);
        drops.insert(5);
        let mut session = LiveOffGridLoraSession::establish_authorized(
            &trust,
            &s04.eta_report,
            SWARM_BASE_EPOCH_TS,
            drops,
        )
        .await
        .expect("establish zero-QUIC lora237 session");

        // Zero QUIC endpoints instantiated; actuator is unrevoked before mid-flight abort
        assert_eq!(session.peer_chaser.quic_endpoints_instantiated(), 0);
        assert_eq!(session.peer_actuator.quic_endpoints_instantiated(), 0);
        assert!(
            !session
                .peer_actuator
                .ctx
                .revoked_full_cids_snapshot()
                .contains(&trust.delegation_cid)
        );

        let peer_id = EndpointId::from_bytes(&trust.kp_actuator.public_key_bytes()).expect("id");
        let gnc = run_guarded_6dof_gnc_docking(
            42,
            SWARM_BASE_EPOCH_TS,
            SWARM_CHASER_DID,
            peer_id,
            &policy,
            &s04.eta_report,
            trust.delegation_cid,
            &trust,
            &mut session,
            &journal,
        )
        .await
        .expect("guarded gnc");

        let lora = session.build_report();
        assert_eq!(lora.quic_endpoints_instantiated, 0);
        assert!(lora.zero_quic_verified);
        assert!(lora.oracle_report_delivered);
        assert_eq!(lora.warm_cell_640_fragments, 3);
        assert!(lora.warm_cell_auth_permitted);
        assert_eq!(lora.receipt_640_fragments, 3);
        assert_eq!(lora.revocation_256_fragments, 2);
        assert!(lora.revocation_applied_on_actuator);
        assert!(lora.deduped_flood_messages >= 1);
        assert!(lora.dropped_tx_total >= 2);
        assert!(lora.tx_wire_bytes_measured > 0);
        assert!(lora.rx_wire_bytes_measured > 0);

        assert!(
            gnc.intercept_success,
            "expected soft dock <= 0.05 m: {:?}",
            gnc
        );
        assert!(gnc.final_miss_distance_m <= 0.05);
        assert!(gnc.moreau_min_delta_v_n >= -1.0e-5);
        assert!(gnc.glints_rejected >= 5);
        assert!(gnc.uwb_nlos_spikes_rejected >= 1);
        assert!(gnc.decoy_burn_denied_verified);
        assert!(gnc.pre_burn_revocation_checks >= gnc.burns_permitted + 400);
        assert!(gnc.i5_lockout_verified);
        assert!(gnc.midflight_abort.pre_revoke_burns_permitted == 200);
        assert!(gnc.midflight_abort.post_revoke_burns_permitted == 0);
        assert!(gnc.midflight_abort.post_revoke_impulse_mns == 0);
        assert!(gnc.midflight_abort.post_revoke_burns_locked_out == 200);
        assert!(gnc.final_quat_norm_residual < 1.0e-12);

        drop(journal);
        let verified = CausalReceiptJournal::verify_file(&dmr1_path).expect("verify dmr1");
        assert_eq!(verified.torn_tail_bytes, 0);
        assert!(verified.entry_count >= 5);
    }

    #[tokio::test]
    async fn deterministic_replay_produces_byte_identical_artifacts() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let dir_a = tmp.path().join("run_a");
        let dir_b = tmp.path().join("run_b");

        let a = run_multiseed_evaluation(42, 2, &dir_a)
            .await
            .expect("eval run_a");
        let b = run_multiseed_evaluation(42, 2, &dir_b)
            .await
            .expect("eval run_b");

        assert_eq!(a.report, b.report);
        assert_eq!(a.dmr1_verification, b.dmr1_verification);
        assert_eq!(a.report.quic_endpoints_instantiated_total, 0);
        assert!(a.report.scenario03_max_min_pairwise_px < 2.0);
        assert!(a.report.all_intercepts_succeeded);
        assert!(a.report.max_miss_distance_m <= 0.05);
        assert!(a.report.min_moreau_delta_v_n >= -1.0e-5);
        assert!(a.report.all_i5_lockouts_verified);
        assert_eq!(a.report.total_post_revoke_impulse_mns, 0);

        for name in [
            "summary.json",
            "morse_uwb_roc.csv",
            "gnc_6dof_trajectory.csv",
            "lora237_waterfall.csv",
            "morse_uwb_roc.svg",
            "gnc_6dof_docking.svg",
            "aegis_e2e_receipts.dmr1",
        ] {
            let bytes_a = std::fs::read(dir_a.join(name)).expect("read a");
            let bytes_b = std::fs::read(dir_b.join(name)).expect("read b");
            assert_eq!(bytes_a, bytes_b, "artifact {name} must be byte-identical");
        }
    }

    #[test]
    fn scenario05_helical_corkscrew_separator_distinguishes_g_act_from_decoys() {
        for seed in [42u64, 43, 44] {
            let rep = run_scenario05_helical_corkscrew_eval(seed, 96).expect("scenario05 eval");
            assert_eq!(rep.active_ground_truth_count, 2);
            assert_eq!(rep.decoy_ground_truth_count, 4);
            assert_eq!(
                rep.active_true_positives, 2,
                "seed={seed}: expected both active maneuvering G_act vehicles classified: {:?}",
                rep
            );
            assert_eq!(
                rep.decoy_true_negatives, 4,
                "seed={seed}: expected all 4 rational-pitch corkscrew decoys classified: {:?}",
                rep
            );
            assert_eq!(rep.decoy_false_positives, 0);
            assert_eq!(rep.active_false_negatives, 0);
            assert!((rep.separation_accuracy - 1.0).abs() < 1.0e-12);
            assert!(
                rep.active_min_chirality_q16 >= CHIRAL_CORKSCREW_THRESHOLD_Q16,
                "active min chirality must be strongly positive homochiral: {}",
                rep.active_min_chirality_q16
            );
            assert!(
                rep.decoy_max_chirality_q16 <= -CHIRAL_CORKSCREW_THRESHOLD_Q16,
                "decoy max chirality must be strongly negative heterochiral: {}",
                rep.decoy_max_chirality_q16
            );
            assert!(
                rep.chirality_margin_q16 >= 2 * CHIRAL_CORKSCREW_THRESHOLD_Q16,
                "chirality separation margin too small: {}",
                rep.chirality_margin_q16
            );
            assert!(rep.decoy_max_besov_b1_peak_q16 > rep.active_max_besov_peak_q16);
        }

        // Verify Scenario 05 chiral feeds on StyloSwarmObservationProvider
        let provider =
            StyloSwarmObservationProvider::new(101, SwarmScenarioKind::Scenario05HelicalCorkscrew);
        let frames = generate_scenario_frames(
            SwarmScenarioKind::Scenario05HelicalCorkscrew,
            42,
            96,
            (0.0, 0.0),
            false,
        );
        for f in &frames {
            provider.ingest_frame(f).expect("ingest s05 frame");
        }
        assert!(matches!(
            provider.observe(FEED_BESOV_PEAK_Q16, 1).expect("besov feed"),
            ObservationValue::ScaledInt(v) if v > 0
        ));
        assert!(matches!(
            provider.observe(FEED_CHIRALITY_Q16, 1).expect("chirality feed"),
            ObservationValue::ScaledInt(v) if v >= i64::from(CHIRAL_CORKSCREW_THRESHOLD_Q16)
        ));
    }

    #[test]
    fn moreau_terminal_chatter_besov_damping_reduces_chatter_and_docks_safely() {
        for seed in [42u64, 43, 44] {
            let res = run_helical_chatter_bounded_gnc_check(seed).expect("chatter bounded gnc");
            assert!(
                res.damped_intercept_success,
                "seed={seed}: damped docking must reach <= 0.05 m: {:?}",
                res
            );
            assert!(res.damped_final_miss_distance_m <= 0.05);
            assert!(res.zero_keepout_penetration_verified);
            assert!(res.damped_moreau_min_delta_v_n >= -1.0e-5);
            assert!(
                res.damped_terminal_chatter_energy_n2 < res.baseline_terminal_chatter_energy_n2,
                "seed={seed}: Besov damping must reduce terminal chatter energy: {:?}",
                res
            );
            assert!(
                res.chatter_energy_reduction_pct > 25.0,
                "seed={seed}: expected substantial chatter reduction, got {:.2}%",
                res.chatter_energy_reduction_pct
            );
            assert!(res.besov_damping_activations > 0);
            assert!(res.peak_chatter_besov_b1_q16 > 0);
            assert!(res.damped_final_quat_norm_residual < 1.0e-12);
        }
    }

    #[tokio::test]
    async fn live_lora237_chiral_contention_preempts_saturated_bulk_over_toroidal_chords() {
        let rep = run_helical_lora237_contention_eval(42)
            .await
            .expect("lora237 contention eval");
        assert_eq!(rep.topology_nodes, 5);
        assert_eq!(rep.topology_chord_q, 2);
        assert_eq!(rep.topology_coprime_gcd, 1);
        assert_eq!(rep.quic_endpoints_instantiated, 0);
        assert!(rep.zero_quic_verified);
        assert!(rep.besov_norm_at_saturation > rep.duty_cycle_besov_collar);
        assert!(rep.bulk_paced_before_revocation);
        assert_eq!(rep.revocation_payload_bytes, 256);
        assert_eq!(rep.revocation_fragments_on_lora237, 2);
        assert!(rep.revocation_preempted_under_saturation);
        assert!(rep.revocation_besov_norm_at_dispatch > rep.duty_cycle_besov_collar);
        assert!(rep.revocation_routed_via_toroidal_chord);
        assert_eq!(
            rep.bulk_still_queued_after_revocation,
            rep.bulk_frames_enqueued
        );
        assert!(rep.revocation_applied_on_actuator);
        assert!(rep.revocation_applied_on_toroidal_peer);
        assert!(rep.i5_revocation_enforced);
        assert!(rep.airtime_ticks_until_bulk_resumes > 0);
        assert!(rep.besov_norm_after_decay <= rep.duty_cycle_besov_collar);
        assert!(rep.bulk_resumed_over_poloidal_link);
        assert!(rep.bulk_delivered_on_poloidal_peer);
        assert_eq!(rep.bulk_fragments_per_640b, 3);
        assert!(rep.tx_wire_bytes_measured > 0);
        assert!(rep.rx_wire_bytes_measured > 0);
    }

    #[tokio::test]
    async fn helical_triad_evaluation_produces_byte_identical_replay() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let dir_a = tmp.path().join("hel_a");
        let dir_b = tmp.path().join("hel_b");

        let a = run_helical_triad_evaluation(42, 2, &dir_a)
            .await
            .expect("helical run_a");
        let b = run_helical_triad_evaluation(42, 2, &dir_b)
            .await
            .expect("helical run_b");

        assert_eq!(a.report, b.report);
        assert_eq!(a.report.quic_endpoints_instantiated_total, 0);
        assert!((a.report.min_corkscrew_separation_accuracy - 1.0).abs() < 1.0e-12);
        assert_eq!(a.report.total_decoy_false_positives, 0);
        assert!(a.report.all_damped_intercepts_succeeded);
        assert!(a.report.max_damped_miss_distance_m <= 0.05);
        assert!(a.report.all_zero_keepout_penetration_verified);
        assert!(a.report.all_lora_revocations_preempted_under_saturation);
        assert!(a.report.all_i5_revocations_enforced);

        let bytes_a = std::fs::read(&a.summary_path).expect("read hel_a");
        let bytes_b = std::fs::read(&b.summary_path).expect("read hel_b");
        assert_eq!(
            bytes_a, bytes_b,
            "helical_triad_summary.json must be byte-identical"
        );
    }
}
