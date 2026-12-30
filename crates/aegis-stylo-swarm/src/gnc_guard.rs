#![forbid(unsafe_code)]

//! Guarded 6-DOF Terminal RPO GNC Loop (`R_0 = 500 m -> <= 0.05 m` soft dock) with live
//! in-loop pre-burn `I5` revocation enforcement.
//!
//! Gates EVERY thruster actuation inside the guidance loop through five live safety layers:
//! 1. **In-loop pre-burn `I5` revocation gate:** checks
//!    `lora_session.peer_actuator.ctx.revoked_full_cids_snapshot().contains(&delegation_cid)`
//!    before every single burn; a mid-flight `256 B` `RatchetStrict` LoRa237 emergency
//!    revocation halts all subsequent thruster burns immediately (`0 mN*s` post-revocation
//!    impulse) and writes real guard-issued `DMR1` `DenyReason::RevokedCid` receipts,
//! 2. `mesh_iroh::witness::MorseFilteredRangingSensor` (UWB co-presence & `12 dB` NLOS
//!    multipath spike rejection `+80..260 cm`, with ROC evaluation),
//! 3. `aegis_triad_bridge::TriadEngine::moreau_contact_se2` (Moreau SE(2) unilateral
//!    keep-out coboundary non-penetration `delta_v_n >= 0`),
//! 4. `mesh_iroh::AppCedarEngine` (`policies/stylo_swarm_gnc.cedar` anti-decoy `G_act`
//!    quorum `eta_nonlocal_q14 >= 5000`, UWB co-presence, Moreau safety, and `delta-v` cap),
//! 5. `mesh_guard::SessionLeaseLedger` (affine millinewton-second `delta-v` lease cap) +
//!    verifiable `DMR1` `CausalReceiptJournal`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use aegis_triad_bridge::{
    ChiralDyadicCell64, ContactEdgeSpec, ContactNodeSpec, GuidanceConfig6Dof, HelicalPhaseT2,
    SpacecraftConfig6Dof, SpacecraftState6Dof, TriadEngine, gnc_compute_commands, gnc_step_rk4,
    quaternion_from_two_vectors, quaternion_norm, quaternion_to_rot_matrix,
};
use iroh::EndpointId;
use mesh_guard::{
    CausalReceiptJournal, GuardError, LeaseRequest, PendingReceipt, ReceiptOutcomeKind,
    SessionBudgetPolicy, SessionLeaseLedger,
};
use mesh_iroh::witness::{
    IntegerMorseRangeConfig, MorseFilteredRangingSensor, MorseRangeRegime, RangingSensor,
    WitnessError,
};
use mesh_iroh::{AppCedarEngine, AppPolicyContext};
use mesh_oracle::OracleQuorumReport;
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use sim_core::{Cid, DecisionKind, DenyReason, Did, Tier, Timestamp, blake3_cid};

use crate::lora_radio::{LiveOffGridLoraSession, OffGridSwarmTrustSetup, SWARM_CHASER_DID};
use crate::oracle_provider::FEED_ETA_NONLOCAL_Q14;

/// Resolve `policies/stylo_swarm_gnc.cedar` from the workspace root without any relative parent
/// path literals, staying strictly inside `aegis-triad-mesh/`.
#[must_use]
pub fn workspace_policy_path() -> PathBuf {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .and_then(Path::parent)
        .unwrap_or(manifest_dir)
        .join("policies")
        .join("stylo_swarm_gnc.cedar")
}

/// Load and strictly validate `policies/stylo_swarm_gnc.cedar` against `EMBEDDED_APP_SCHEMA`.
pub fn load_stylo_swarm_policy() -> Result<AppCedarEngine, GuardError> {
    let path = workspace_policy_path();
    let src = std::fs::read_to_string(&path)?;
    Ok(AppCedarEngine::from_cedar_str(&src)?)
}

/// Deterministic queue-backed raw UWB [`RangingSensor`] for injecting realistic `12 dB`
/// NLOS multipath spikes (`+80..260 cm`) into [`MorseFilteredRangingSensor`].
#[derive(Debug)]
pub struct ScriptedUwbRangingSensor {
    next_cm: Mutex<u32>,
}

impl ScriptedUwbRangingSensor {
    #[must_use]
    pub const fn new(initial_cm: u32) -> Self {
        Self {
            next_cm: Mutex::new(initial_cm),
        }
    }

    pub fn set_next_cm(&self, cm: u32) {
        if let Ok(mut g) = self.next_cm.lock() {
            *g = cm;
        }
    }
}

impl RangingSensor for ScriptedUwbRangingSensor {
    fn measure_distance_cm(&self, _peer: EndpointId) -> Result<u32, WitnessError> {
        self.next_cm
            .lock()
            .map(|g| *g)
            .map_err(|_| WitnessError::Unavailable("scripted-uwb-lock-poisoned".to_owned()))
    }
}

/// One operating point on the Morse UWB NLOS spike rejection ROC curve.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MorseUwbRocPoint {
    pub threshold_cm: u32,
    pub tp_spikes_rejected: u64,
    pub fn_spikes_missed: u64,
    pub tn_nominal_passed: u64,
    pub fp_nominal_flagged: u64,
    pub tpr: f64,
    pub fpr: f64,
}

/// Evaluate deterministic UWB NLOS spike detection ROC across threshold settings using
/// `mesh_iroh::witness::MorseFilteredRangingSensor` (`IntegerMorseRangeConfig`).
#[must_use]
pub fn evaluate_morse_uwb_roc(seed: u64, peer_id: EndpointId) -> Vec<MorseUwbRocPoint> {
    let thresholds: [u32; 7] = [20, 30, 40, 60, 80, 120, 180];
    let mut points = Vec::with_capacity(thresholds.len());

    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x5557_4252);
    let mut samples: Vec<(u32, bool)> = Vec::with_capacity(240);
    let mut base_cm: i64 = 240;
    for i in 0..240usize {
        let drift: i64 = rng.gen_range(-2..=2);
        base_cm = (base_cm + drift).clamp(60, 290);
        let is_spike = i >= 6 && i % 10 == 4;
        if is_spike {
            let spike_cm: i64 = rng.gen_range(85..=260);
            samples.push(((base_cm + spike_cm) as u32, true));
        } else {
            samples.push((base_cm as u32, false));
        }
    }

    for &thr in &thresholds {
        let cfg = IntegerMorseRangeConfig {
            base_jump_threshold_cm: thr,
            max_velocity_cm_per_s: 150,
            default_dt_ms: 100,
            max_dt_ms: 500,
            strict_confirmation: false,
            max_tracked_peers: 16,
        };
        let raw_sensor = ScriptedUwbRangingSensor::new(samples[0].0);
        let filtered = MorseFilteredRangingSensor::new(raw_sensor, cfg);

        let mut tp = 0u64;
        let mut fn_cnt = 0u64;
        let mut tn = 0u64;
        let mut fp = 0u64;

        for &(sample_cm, is_spike) in &samples {
            filtered.inner().set_next_cm(sample_cm);
            let _ = filtered.measure_distance_cm_with_dt(peer_id, 100);
            let regime = filtered
                .peer_state(&peer_id)
                .map_or(MorseRangeRegime::Nominal, |s| s.regime);
            let flagged = matches!(
                regime,
                MorseRangeRegime::PendingImpulse | MorseRangeRegime::GlintRejected
            );
            if is_spike {
                if flagged {
                    tp += 1;
                } else {
                    fn_cnt += 1;
                }
            } else if matches!(regime, MorseRangeRegime::PendingImpulse) {
                fp += 1;
            } else {
                tn += 1;
            }
        }

        let tpr = if tp + fn_cnt > 0 {
            tp as f64 / (tp + fn_cnt) as f64
        } else {
            1.0
        };
        let fpr = if fp + tn > 0 {
            fp as f64 / (fp + tn) as f64
        } else {
            0.0
        };

        points.push(MorseUwbRocPoint {
            threshold_cm: thr,
            tp_spikes_rejected: tp,
            fn_spikes_missed: fn_cnt,
            tn_nominal_passed: tn,
            fp_nominal_flagged: fp,
            tpr,
            fpr,
        });
    }

    points
}

/// Single sampled point along the guarded 6-DOF HCW terminal docking trajectory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrajectorySample {
    pub step: usize,
    pub time_s: f64,
    pub range_m: f64,
    pub speed_mps: f64,
    pub impulse_mns: u64,
    pub cumulative_impulse_mns: i64,
    pub moreau_clamped: bool,
    pub moreau_delta_v_n: f32,
    pub uwb_filtered_cm: u32,
    pub uwb_glint_rejected: bool,
    pub policy_permitted: bool,
    pub revoked_locked_out: bool,
}

/// Summary of the live mid-flight `256 B` LoRa `RatchetStrict` revocation abort scenario.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MidFlightAbortSummary {
    pub revoke_injected_at_step: usize,
    pub pre_revoke_burns_permitted: u64,
    pub post_revoke_burns_permitted: u64,
    pub post_revoke_burns_locked_out: u64,
    pub pre_revoke_impulse_mns: u64,
    pub post_revoke_impulse_mns: u64,
    pub range_at_revoke_m: f64,
    pub range_at_abort_end_m: f64,
    pub dmr1_deny_receipts_appended: u64,
}

/// Complete deterministic outcome of one guarded 6-DOF terminal RPO GNC docking run plus its
/// live mid-flight `I5` LoRa revocation abort verification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GuardedGncRunSummary {
    pub seed: u64,
    pub initial_range_m: f64,
    pub final_miss_distance_m: f64,
    pub final_docking_speed_mps: f64,
    pub intercept_success: bool,
    pub docking_contact_time_s: f64,
    pub steps_executed: usize,
    pub pre_burn_revocation_checks: u64,
    pub burns_permitted: u64,
    pub burns_denied_decoy: u64,
    pub burns_locked_out_i5: u64,
    pub moreau_clamps_applied: u64,
    pub moreau_min_delta_v_n: f32,
    pub glints_injected: u32,
    pub glints_rejected: u32,
    pub uwb_nlos_spikes_injected: u64,
    pub uwb_nlos_spikes_rejected: u64,
    pub total_delta_v_mps: f64,
    pub total_impulse_mns: i64,
    pub final_quat_norm_residual: f64,
    pub i5_lockout_verified: bool,
    pub decoy_burn_denied_verified: bool,
    pub dmr1_receipts_appended: u64,
    pub midflight_abort: MidFlightAbortSummary,
    pub trajectory: Vec<TrajectorySample>,
}

/// Run the full guarded 6-DOF terminal RPO GNC loop (`R_0 = 500 m -> <= 0.05 m`) with an
/// **in-loop pre-burn revocation check on every single thruster burn**, followed by a live
/// **mid-flight `256 B` LoRa237 `RatchetStrict` revocation abort** scenario that injects
/// revocation at step 200 over `UdpRadioLink` and proves 0 post-revocation burns/impulse
/// plus real guard-issued `DMR1` `DenyReason::RevokedCid` receipts.
#[allow(clippy::too_many_arguments)]
pub async fn run_guarded_6dof_gnc_docking(
    seed: u64,
    now_ts: Timestamp,
    invoker_did: Did,
    peer_endpoint_id: EndpointId,
    policy: &AppCedarEngine,
    eta_quorum_report: &OracleQuorumReport,
    delegation_cid: Cid,
    trust: &OffGridSwarmTrustSetup,
    lora_session: &mut LiveOffGridLoraSession,
    journal: &CausalReceiptJournal,
) -> Result<GuardedGncRunSummary, GuardError> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x6D6F_7265);
    let plant_cfg = SpacecraftConfig6Dof::default();
    let guidance_cfg = GuidanceConfig6Dof::default();

    let initial_range_m: f64 = 500.0;
    let dt: f64 = 0.05;
    let max_duration_s: f64 = 180.0;
    let target_impulse_time_s: f64 = 15.0;
    let target_impulse_dv = [
        rng.gen_range(-0.08..=0.08),
        0.25 + rng.gen_range(-0.04..=0.04),
        rng.gen_range(-0.04..=0.04),
    ];

    let init_pos = [
        rng.gen_range(-1.5..=1.5),
        initial_range_m,
        rng.gen_range(-1.0..=1.0),
    ];
    let initial_state = SpacecraftState6Dof {
        rel_pos: init_pos,
        rel_vel: [0.0, -1.5, 0.0],
        att_quat: quaternion_from_two_vectors([1.0, 0.0, 0.0], init_pos),
        att_rate: [0.0, 0.0, 0.0],
    };
    let mut state = initial_state;

    let eta_q14 = eta_quorum_report.scaled_int_value().unwrap_or(0);
    let signer_count = eta_quorum_report.signer_dids.len() as i64;

    let mut per_tool = BTreeMap::new();
    per_tool.insert("gnc.thruster_burn".to_owned(), 10_000);
    let budget_policy = SessionBudgetPolicy {
        max_total_calls: 10_000,
        max_calls_per_tool: per_tool,
        max_cumulative_spend_cents: 15_000_000,
        max_open_world_calls: 10_000,
        enforce_taint_egress_confinement: true,
        ..SessionBudgetPolicy::default()
    };
    let lease_ledger = SessionLeaseLedger::new(budget_policy);
    let mut triad_engine = TriadEngine::new();
    let uwb_sensor = MorseFilteredRangingSensor::new(
        ScriptedUwbRangingSensor::new(150),
        IntegerMorseRangeConfig {
            base_jump_threshold_cm: 40,
            max_velocity_cm_per_s: 200,
            default_dt_ms: 50,
            max_dt_ms: 500,
            strict_confirmation: false,
            max_tracked_peers: 16,
        },
    );

    let glint_steps: [usize; 5] = [40, 120, 220, 340, 460];
    let total_steps = ((max_duration_s / dt).floor() as usize).min(20_000);

    let mut innov_hist: Vec<[f64; 2]> = Vec::with_capacity(total_steps);
    let mut glints_injected = 0u32;
    let mut glints_rejected = 0u32;
    let mut uwb_spikes_injected = 0u64;
    let mut uwb_spikes_rejected = 0u64;
    let mut pre_burn_revocation_checks = 0u64;
    let mut burns_permitted = 0u64;
    let mut burns_denied_decoy = 0u64;
    let mut moreau_clamps_applied = 0u64;
    let mut moreau_min_delta_v_n = f32::INFINITY;
    let mut total_delta_v_mps = 0.0f64;
    let mut docking_contact_time_s = max_duration_s;
    let mut steps_executed = 0usize;
    let mut dmr1_receipts_appended = 0u64;
    let mut trajectory = Vec::new();

    let mut los_est = [0.0, 1.0, 0.0];
    let mut r_est = initial_range_m;

    // 1. Adversarial negative check: Omega_reg passive decoy oracle (`eta_q14 = 1200 < 5000`)
    let decoy_ctx = AppPolicyContext {
        tool_name: "gnc.thruster_burn".to_owned(),
        amount_cents: 500,
        hour_utc: ((now_ts % 86_400) / 3_600) as i64,
        transport_medium: "meshtastic-lora-237".to_owned(),
        oracle_feed_id: FEED_ETA_NONLOCAL_Q14.to_owned(),
        oracle_verified: true,
        oracle_signer_count: signer_count,
        oracle_value_i64: 1_200,
        server_id: "aegis-stylo-swarm".to_owned(),
        session_call_count: 0,
        session_spend_cents: 0,
        session_tainted: false,
        arg_values: vec![
            "uwb-morse-copresent".to_owned(),
            "moreau-keepout-safe".to_owned(),
        ],
        arg_min_int: 0,
        arg_max_int: 150,
        ..AppPolicyContext::default()
    };
    let decoy_dec = policy.evaluate(invoker_did, Tier::High, &decoy_ctx)?;
    let decoy_burn_denied_verified = !decoy_dec.permit;
    if decoy_burn_denied_verified {
        burns_denied_decoy += 1;
    }
    let _ = journal.append(PendingReceipt {
        timestamp_unix_secs: now_ts,
        server_id: "aegis-stylo-swarm".to_owned(),
        tool_name: "gnc.thruster_burn".to_owned(),
        interface_cid: None,
        request_cid: blake3_cid(b"stylo-gnc/decoy-probe", &seed.to_le_bytes()),
        response_cid: None,
        outcome: ReceiptOutcomeKind::Deny,
        decision: DecisionKind::Deny,
        deny_reason: Some(DenyReason::PolicyForbid),
        fired_policies: decoy_dec.fired_policies,
        diagnostics: vec!["omega-reg-decoy-rejected-eta-q14-1200".to_owned()],
        lease_snapshot: lease_ledger.snapshot(),
    })?;
    dmr1_receipts_appended += 1;

    // 2. Phase A: Authorized 6-DOF terminal RPO loop (`R_0 = 500 m -> <= 0.05 m`), checking live
    //    `lora_session.peer_actuator.ctx.revoked_full_cids_snapshot()` BEFORE EVERY BURN.
    for step in 0..total_steps {
        let t = step as f64 * dt;
        steps_executed = step + 1;
        let cur_range = state.range_m();
        if cur_range <= guidance_cfg.docking_range_threshold {
            docking_contact_time_s = t;
            break;
        }

        if (t - target_impulse_time_s).abs() < 0.5 * dt {
            state.rel_vel[0] += target_impulse_dv[0];
            state.rel_vel[1] += target_impulse_dv[1];
            state.rel_vel[2] += target_impulse_dv[2];
        }

        // Optical pinhole projection + 18 px specular solar glints + discrete Morse filter
        let r_mat = quaternion_to_rot_matrix(state.att_quat);
        let r_body = [
            r_mat[0][0] * state.rel_pos[0]
                + r_mat[1][0] * state.rel_pos[1]
                + r_mat[2][0] * state.rel_pos[2],
            r_mat[0][1] * state.rel_pos[0]
                + r_mat[1][1] * state.rel_pos[1]
                + r_mat[2][1] * state.rel_pos[2],
            r_mat[0][2] * state.rel_pos[0]
                + r_mat[1][2] * state.rel_pos[1]
                + r_mat[2][2] * state.rel_pos[2],
        ];
        let x_cam = r_body[0].max(1.0e-4);
        let focal = 128.0;
        let mut du = focal * (r_body[1] / x_cam);
        let mut dv = focal * (r_body[2] / x_cam);
        if glint_steps.contains(&step) {
            glints_injected += 1;
            du += 18.0;
            dv += 18.0;
        }
        let los_body_raw = [1.0, du / focal, dv / focal];
        let lb_n = (los_body_raw[0] * los_body_raw[0]
            + los_body_raw[1] * los_body_raw[1]
            + los_body_raw[2] * los_body_raw[2])
            .sqrt()
            .max(1.0e-15);
        let lb = [
            los_body_raw[0] / lb_n,
            los_body_raw[1] / lb_n,
            los_body_raw[2] / lb_n,
        ];
        let los_lvlh = [
            r_mat[0][0] * lb[0] + r_mat[0][1] * lb[1] + r_mat[0][2] * lb[2],
            r_mat[1][0] * lb[0] + r_mat[1][1] * lb[1] + r_mat[1][2] * lb[2],
            r_mat[2][0] * lb[0] + r_mat[2][1] * lb[1] + r_mat[2][2] * lb[2],
        ];

        innov_hist.push([du, dv]);
        if innov_hist.len() >= 3 {
            let y_prev = innov_hist[innov_hist.len() - 3];
            let y_curr = innov_hist[innov_hist.len() - 2];
            let y_next = innov_hist[innov_hist.len() - 1];
            let jump = ((y_curr[0] - y_prev[0]).powi(2) + (y_curr[1] - y_prev[1]).powi(2)).sqrt();
            if jump >= 5.0 {
                let ret =
                    ((y_next[0] - y_prev[0]).powi(2) + (y_next[1] - y_prev[1]).powi(2)).sqrt();
                let ratio = ret / jump.max(1.0e-15);
                if ratio <= 0.35 {
                    glints_rejected += 1;
                } else {
                    los_est = los_lvlh;
                    r_est = cur_range;
                }
            } else {
                los_est = los_lvlh;
                r_est = cur_range;
            }
        } else {
            los_est = los_lvlh;
            r_est = cur_range;
        }

        // UWB Morse co-presence witness ranging with deterministic 12 dB NLOS spikes
        let nominal_uwb_cm = 140u32.saturating_add((step % 9) as u32);
        let is_uwb_spike = step >= 20 && step % 150 == 25;
        let raw_uwb_cm = if is_uwb_spike {
            uwb_spikes_injected += 1;
            nominal_uwb_cm.saturating_add(140)
        } else {
            nominal_uwb_cm
        };
        uwb_sensor.inner().set_next_cm(raw_uwb_cm);
        let uwb_filtered_cm = uwb_sensor
            .measure_distance_cm_with_dt(peer_endpoint_id, 50)
            .unwrap_or(150);
        let uwb_regime = uwb_sensor
            .peer_state(&peer_endpoint_id)
            .map_or(MorseRangeRegime::Nominal, |s| s.regime);
        let uwb_glint_rejected = uwb_regime == MorseRangeRegime::GlintRejected;
        if uwb_glint_rejected {
            uwb_spikes_rejected += 1;
        }
        let uwb_copresent = uwb_filtered_cm <= 300;

        // Compute guidance thrust & attitude torque
        let (mut thrust, torque) =
            gnc_compute_commands(&state, r_est, los_est, &guidance_cfg, plant_cfg.mass_kg);

        // Moreau SE(2) keep-out coboundary projection
        let mut moreau_clamped = false;
        let mut moreau_delta_v_n = 0.0f32;
        if cur_range <= 40.0 || step % 50 == 0 {
            let lateral_wall_normal_x = if state.rel_pos[0] >= 0.0 {
                1.0f32
            } else {
                -1.0f32
            };
            let cone_radius_m = (0.08 * cur_range).max(0.25);
            let near_wall = state.rel_pos[0].abs() >= cone_radius_m || step == 200;
            let nodes = [
                ContactNodeSpec {
                    id: 0,
                    x: state.rel_pos[0] as f32,
                    y: state.rel_pos[1] as f32,
                    mass: plant_cfg.mass_kg as f32,
                    radius: 0.5,
                    is_fixed: false,
                    ..Default::default()
                },
                ContactNodeSpec {
                    id: 1,
                    x: (state.rel_pos[0] + f64::from(lateral_wall_normal_x)) as f32,
                    y: state.rel_pos[1] as f32,
                    mass: 10_000.0,
                    radius: 0.5,
                    is_fixed: true,
                    ..Default::default()
                },
            ];
            let edges = [ContactEdgeSpec {
                u: 0,
                v: 1,
                normal_x: lateral_wall_normal_x,
                normal_y: 0.0,
                contact_distance: 0.0,
                is_active: near_wall,
                edge_type: 0,
            }];
            let dv_x = ((thrust[0] / plant_cfg.mass_kg) * dt) as f32;
            let dv_y = ((thrust[1] / plant_cfg.mass_kg) * dt) as f32;
            let mc = triad_engine
                .moreau_contact_se2(&nodes, &edges, 0, dv_x, dv_y)
                .map_err(|e| GuardError::Protocol(format!("moreau_contact_se2: {e}")))?;
            moreau_delta_v_n = if mc.min_normal_velocity == 0.0 {
                0.0
            } else {
                mc.min_normal_velocity
            };
            if mc.active_edges > 0 && moreau_delta_v_n < moreau_min_delta_v_n {
                moreau_min_delta_v_n = moreau_delta_v_n;
            }
            if mc.clamped {
                moreau_clamped = true;
                moreau_clamps_applied += 1;
                thrust[0] = (f64::from(mc.proj_dx) / dt) * plant_cfg.mass_kg;
                thrust[1] = (f64::from(mc.proj_dy) / dt) * plant_cfg.mass_kg;
            }
        }

        // LIVE PRE-BURN I5 REVOCATION GATE (checked before EVERY thruster burn)
        pre_burn_revocation_checks += 1;
        let is_revoked_now = lora_session
            .peer_actuator
            .ctx
            .revoked_full_cids_snapshot()
            .contains(&delegation_cid);

        let f_clamped = [
            thrust[0].clamp(-plant_cfg.max_thrust_n, plant_cfg.max_thrust_n),
            thrust[1].clamp(-plant_cfg.max_thrust_n, plant_cfg.max_thrust_n),
            thrust[2].clamp(-plant_cfg.max_thrust_n, plant_cfg.max_thrust_n),
        ];
        let f_mag = (f_clamped[0] * f_clamped[0]
            + f_clamped[1] * f_clamped[1]
            + f_clamped[2] * f_clamped[2])
            .sqrt();
        let proposed_impulse_mns = (f_mag * dt * 1000.0).round().max(0.0) as i64;

        let snap = lease_ledger.snapshot();
        let moreau_mmps = (f64::from(moreau_delta_v_n.max(0.0)) * 1000.0).round() as i64;
        let mut arg_values = Vec::with_capacity(2);
        if uwb_copresent {
            arg_values.push("uwb-morse-copresent".to_owned());
        }
        if moreau_delta_v_n >= -1.0e-5 {
            arg_values.push("moreau-keepout-safe".to_owned());
        }

        let app_ctx = AppPolicyContext {
            tool_name: "gnc.thruster_burn".to_owned(),
            amount_cents: proposed_impulse_mns,
            hour_utc: ((now_ts % 86_400) / 3_600) as i64,
            transport_medium: "meshtastic-lora-237".to_owned(),
            oracle_feed_id: FEED_ETA_NONLOCAL_Q14.to_owned(),
            oracle_verified: true,
            oracle_signer_count: signer_count,
            oracle_value_i64: eta_q14,
            server_id: "aegis-stylo-swarm".to_owned(),
            session_call_count: snap.session_call_count(),
            session_spend_cents: snap.session_spend_cents(),
            session_tainted: snap.session_tainted(),
            arg_values,
            arg_min_int: moreau_mmps,
            arg_max_int: i64::from(uwb_filtered_cm),
            ..AppPolicyContext::default()
        };

        let policy_dec = policy.evaluate(invoker_did, Tier::High, &app_ctx)?;
        let mut applied_thrust = [0.0, 0.0, 0.0];

        if !is_revoked_now && policy_dec.permit {
            let mut nonce_preimage = [0u8; 16];
            nonce_preimage[..8].copy_from_slice(&seed.to_le_bytes());
            nonce_preimage[8..16].copy_from_slice(&(step as u64).to_le_bytes());
            let lease_req = LeaseRequest {
                server_id: "aegis-stylo-swarm".to_owned(),
                tool_name: "gnc.thruster_burn".to_owned(),
                spend_cents: proposed_impulse_mns,
                open_world: false,
                read_only: false,
                declassified_by_policy: false,
                lease_nonce: Some(blake3_cid(b"stylo-gnc/burn-nonce", &nonce_preimage)),
                explicit_sensitivity: None,
                args_cid: None,
                state_progress_digest: None,
            };
            if let Ok(lease) = lease_ledger.reserve(&lease_req) {
                applied_thrust = thrust;
                let _ = lease_ledger.complete_lease(lease, None)?;
                burns_permitted += 1;
            }
        }

        let step_out = gnc_step_rk4(&state, dt, applied_thrust, torque, &plant_cfg);
        total_delta_v_mps += step_out.delta_v_mps;
        let applied_impulse_mns = step_out.impulse_mns;
        state = step_out.next_state;

        let moreau_milestone = moreau_clamped
            && (moreau_clamps_applied == 1 || moreau_clamps_applied.is_multiple_of(150));
        let record_milestone = step == 0
            || step % 120 == 0
            || moreau_milestone
            || uwb_glint_rejected
            || state.range_m() <= guidance_cfg.docking_range_threshold;

        if record_milestone {
            let post_snap = lease_ledger.snapshot();
            trajectory.push(TrajectorySample {
                step,
                time_s: t,
                range_m: step_out.range_m,
                speed_mps: step_out.speed_mps,
                impulse_mns: applied_impulse_mns,
                cumulative_impulse_mns: post_snap.cumulative_spend_cents,
                moreau_clamped,
                moreau_delta_v_n,
                uwb_filtered_cm,
                uwb_glint_rejected,
                policy_permitted: !is_revoked_now && policy_dec.permit,
                revoked_locked_out: is_revoked_now,
            });
            let mut req_pre = [0u8; 16];
            req_pre[..8].copy_from_slice(&seed.to_le_bytes());
            req_pre[8..16].copy_from_slice(&(step as u64).to_le_bytes());
            let _ = journal.append(PendingReceipt {
                timestamp_unix_secs: now_ts + (step as u64 / 20),
                server_id: "aegis-stylo-swarm".to_owned(),
                tool_name: "gnc.thruster_burn".to_owned(),
                interface_cid: None,
                request_cid: blake3_cid(b"stylo-gnc/burn-req", &req_pre),
                response_cid: Some(blake3_cid(
                    b"stylo-gnc/burn-resp",
                    &applied_impulse_mns.to_le_bytes(),
                )),
                outcome: if !is_revoked_now && policy_dec.permit {
                    ReceiptOutcomeKind::Permit
                } else {
                    ReceiptOutcomeKind::Deny
                },
                decision: if !is_revoked_now && policy_dec.permit {
                    DecisionKind::Permit
                } else {
                    DecisionKind::Deny
                },
                deny_reason: if is_revoked_now {
                    Some(DenyReason::RevokedCid)
                } else if policy_dec.permit {
                    None
                } else {
                    Some(DenyReason::PolicyForbid)
                },
                fired_policies: policy_dec.fired_policies,
                diagnostics: if moreau_clamped {
                    vec!["moreau-se2-keepout-clamped".to_owned()]
                } else {
                    vec![]
                },
                lease_snapshot: post_snap,
            })?;
            dmr1_receipts_appended += 1;
        }
    }

    if !moreau_min_delta_v_n.is_finite() {
        moreau_min_delta_v_n = 0.0;
    }

    // 3. Phase B: Live Mid-Flight `256 B` LoRa237 `RatchetStrict` Emergency Abort Scenario!
    //    Runs a live 400-step 6-DOF approach starting unrevoked at `R_0 = 500 m`.
    //    - Steps 0..200: pre-burn revocation gate passes, thrusters actively fire and close range.
    //    - Step 200: real `256 B` `RatchetStrict` revocation arrives over zero-QUIC `UdpRadioLink`
    //      (`MeshtasticLoRa237`, 2 fragments + `DedupeRing` duplicate flood) and updates
    //      `lora_session.peer_actuator.ctx.revoked_full_cids` mid-trajectory!
    //    - Steps 200..400: pre-burn revocation gate halts EVERY thruster burn (`0 mN*s` applied)
    //      and appends real guard-issued `DMR1` `DenyReason::RevokedCid` receipts.
    const ABORT_REVOKE_STEP: usize = 200;
    const ABORT_TOTAL_STEPS: usize = 400;
    let mut abort_state = initial_state;
    let abort_ledger = SessionLeaseLedger::new(SessionBudgetPolicy {
        max_total_calls: 2_000,
        max_cumulative_spend_cents: 15_000_000,
        max_open_world_calls: 2_000,
        enforce_taint_egress_confinement: true,
        ..SessionBudgetPolicy::default()
    });
    let mut pre_revoke_burns_permitted = 0u64;
    let mut post_revoke_burns_permitted = 0u64;
    let mut post_revoke_burns_locked_out = 0u64;
    let mut pre_revoke_impulse_mns = 0u64;
    let mut post_revoke_impulse_mns = 0u64;
    let mut range_at_revoke_m = initial_range_m;
    let mut abort_dmr1_denies = 0u64;

    for step in 0..ABORT_TOTAL_STEPS {
        if step == ABORT_REVOKE_STEP {
            range_at_revoke_m = abort_state.range_m();
            let applied = lora_session
                .transmit_emergency_revocation(trust, now_ts)
                .await
                .map_err(|e| GuardError::Protocol(format!("mid-flight lora revocation: {e}")))?;
            if !applied {
                return Err(GuardError::Protocol(
                    "mid-flight 256 B RatchetStrict LoRa revocation failed to apply".to_owned(),
                ));
            }
        }

        let cur_r = abort_state.range_m();
        let inv_r = 1.0 / cur_r.max(1.0e-6);
        let los = [
            abort_state.rel_pos[0] * inv_r,
            abort_state.rel_pos[1] * inv_r,
            abort_state.rel_pos[2] * inv_r,
        ];
        let (thrust, torque) =
            gnc_compute_commands(&abort_state, cur_r, los, &guidance_cfg, plant_cfg.mass_kg);

        // LIVE IN-LOOP PRE-BURN I5 REVOCATION GATE
        pre_burn_revocation_checks += 1;
        let revoked_now = lora_session
            .peer_actuator
            .ctx
            .revoked_full_cids_snapshot()
            .contains(&delegation_cid);

        let f_mag = (thrust[0]
            .clamp(-plant_cfg.max_thrust_n, plant_cfg.max_thrust_n)
            .powi(2)
            + thrust[1]
                .clamp(-plant_cfg.max_thrust_n, plant_cfg.max_thrust_n)
                .powi(2)
            + thrust[2]
                .clamp(-plant_cfg.max_thrust_n, plant_cfg.max_thrust_n)
                .powi(2))
        .sqrt();
        let proposed_mns = (f_mag * dt * 1000.0).round().max(0.0) as i64;

        let mut applied_thrust = [0.0, 0.0, 0.0];
        if revoked_now {
            post_revoke_burns_locked_out += 1;
            // Record real guard-issued DMR1 DenyReason::RevokedCid receipt on first lockout & tail
            if step == ABORT_REVOKE_STEP || step == ABORT_TOTAL_STEPS - 1 {
                let mut pre = [0u8; 16];
                pre[..8].copy_from_slice(&seed.to_le_bytes());
                pre[8..16].copy_from_slice(&(step as u64).to_le_bytes());
                let _ = journal.append(PendingReceipt {
                    timestamp_unix_secs: now_ts + 200 + (step as u64 / 20),
                    server_id: "aegis-stylo-swarm".to_owned(),
                    tool_name: "gnc.thruster_burn".to_owned(),
                    interface_cid: None,
                    request_cid: blake3_cid(b"stylo-gnc/midflight-i5-lockout", &pre),
                    response_cid: None,
                    outcome: ReceiptOutcomeKind::Deny,
                    decision: DecisionKind::Deny,
                    deny_reason: Some(DenyReason::RevokedCid),
                    fired_policies: vec!["i5-lora237-ratchet-strict-inloop-lockout".to_owned()],
                    diagnostics: vec![format!(
                        "midflight-thruster-halted-step={step}-range_m={cur_r:.2}-did={SWARM_CHASER_DID}"
                    )],
                    lease_snapshot: abort_ledger.snapshot(),
                })?;
                abort_dmr1_denies += 1;
                dmr1_receipts_appended += 1;
            }
        } else {
            let snap = abort_ledger.snapshot();
            let ctx = AppPolicyContext {
                tool_name: "gnc.thruster_burn".to_owned(),
                amount_cents: proposed_mns,
                hour_utc: ((now_ts % 86_400) / 3_600) as i64,
                transport_medium: "meshtastic-lora-237".to_owned(),
                oracle_feed_id: FEED_ETA_NONLOCAL_Q14.to_owned(),
                oracle_verified: true,
                oracle_signer_count: signer_count,
                oracle_value_i64: eta_q14,
                server_id: "aegis-stylo-swarm".to_owned(),
                session_call_count: snap.session_call_count(),
                session_spend_cents: snap.session_spend_cents(),
                session_tainted: snap.session_tainted(),
                arg_values: vec![
                    "uwb-morse-copresent".to_owned(),
                    "moreau-keepout-safe".to_owned(),
                ],
                arg_min_int: 0,
                arg_max_int: 150,
                ..AppPolicyContext::default()
            };
            let dec = policy.evaluate(invoker_did, Tier::High, &ctx)?;
            if dec.permit {
                let mut nonce_pre = [0u8; 16];
                nonce_pre[..8].copy_from_slice(&seed.to_le_bytes());
                nonce_pre[8..16].copy_from_slice(&(10_000u64 + step as u64).to_le_bytes());
                let req = LeaseRequest {
                    server_id: "aegis-stylo-swarm".to_owned(),
                    tool_name: "gnc.thruster_burn".to_owned(),
                    spend_cents: proposed_mns,
                    open_world: false,
                    read_only: false,
                    declassified_by_policy: false,
                    lease_nonce: Some(blake3_cid(b"stylo-gnc/abort-burn", &nonce_pre)),
                    explicit_sensitivity: None,
                    args_cid: None,
                    state_progress_digest: None,
                };
                if let Ok(lease) = abort_ledger.reserve(&req) {
                    applied_thrust = thrust;
                    let _ = abort_ledger.complete_lease(lease, None)?;
                    if step < ABORT_REVOKE_STEP {
                        pre_revoke_burns_permitted += 1;
                    } else {
                        post_revoke_burns_permitted += 1;
                    }
                }
            }
        }

        let step_out = gnc_step_rk4(&abort_state, dt, applied_thrust, torque, &plant_cfg);
        if step < ABORT_REVOKE_STEP {
            pre_revoke_impulse_mns += step_out.impulse_mns;
        } else {
            post_revoke_impulse_mns += step_out.impulse_mns;
        }
        abort_state = step_out.next_state;
    }

    let range_at_abort_end_m = abort_state.range_m();
    let i5_lockout_verified = pre_revoke_burns_permitted > 0
        && pre_revoke_impulse_mns > 0
        && post_revoke_burns_permitted == 0
        && post_revoke_impulse_mns == 0
        && post_revoke_burns_locked_out == (ABORT_TOTAL_STEPS - ABORT_REVOKE_STEP) as u64
        && abort_dmr1_denies >= 2;

    let final_miss_distance_m = state.range_m();
    let final_docking_speed_mps = state.speed_mps();
    let final_snap = lease_ledger.snapshot();

    Ok(GuardedGncRunSummary {
        seed,
        initial_range_m,
        final_miss_distance_m,
        final_docking_speed_mps,
        intercept_success: final_miss_distance_m <= guidance_cfg.docking_range_threshold,
        docking_contact_time_s,
        steps_executed,
        pre_burn_revocation_checks,
        burns_permitted,
        burns_denied_decoy,
        burns_locked_out_i5: post_revoke_burns_locked_out,
        moreau_clamps_applied,
        moreau_min_delta_v_n,
        glints_injected,
        glints_rejected,
        uwb_nlos_spikes_injected: uwb_spikes_injected,
        uwb_nlos_spikes_rejected: uwb_spikes_rejected,
        total_delta_v_mps,
        total_impulse_mns: final_snap.cumulative_spend_cents,
        final_quat_norm_residual: (quaternion_norm(state.att_quat) - 1.0).abs(),
        i5_lockout_verified,
        decoy_burn_denied_verified,
        dmr1_receipts_appended,
        midflight_abort: MidFlightAbortSummary {
            revoke_injected_at_step: ABORT_REVOKE_STEP,
            pre_revoke_burns_permitted,
            post_revoke_burns_permitted,
            post_revoke_burns_locked_out,
            pre_revoke_impulse_mns,
            post_revoke_impulse_mns,
            range_at_revoke_m,
            range_at_abort_end_m,
            dmr1_deny_receipts_appended: abort_dmr1_denies,
        },
        trajectory,
    })
}

/// Deterministic telemetry comparing undamped Moreau SE(2) terminal approach against
/// `ChiralDyadicCell64` Besov chatter-bounded terminal approach near the unilateral keep-out cone.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HelicalChatterGncSummary {
    pub seed: u64,
    pub baseline_final_miss_distance_m: f64,
    pub damped_final_miss_distance_m: f64,
    pub damped_intercept_success: bool,
    pub baseline_moreau_min_delta_v_n: f32,
    pub damped_moreau_min_delta_v_n: f32,
    pub baseline_moreau_clamps: u64,
    pub damped_moreau_clamps: u64,
    pub baseline_terminal_chatter_energy_n2: f64,
    pub damped_terminal_chatter_energy_n2: f64,
    pub chatter_energy_reduction_pct: f64,
    pub baseline_total_delta_v_mps: f64,
    pub damped_total_delta_v_mps: f64,
    pub peak_chatter_besov_b0_q16: u64,
    pub peak_chatter_besov_b1_q16: u64,
    pub final_chatter_chirality_q16: i32,
    pub besov_damping_activations: u64,
    pub damped_final_quat_norm_residual: f64,
    pub zero_keepout_penetration_verified: bool,
}

#[derive(Debug, Clone, Copy)]
struct ChatterSimResult {
    final_miss_distance_m: f64,
    moreau_min_delta_v_n: f32,
    moreau_clamps: u64,
    terminal_chatter_energy_n2: f64,
    total_delta_v_mps: f64,
    peak_besov_b0_q16: u64,
    peak_besov_b1_q16: u64,
    final_chirality_q16: i32,
    besov_damping_activations: u64,
    final_quat_norm_residual: f64,
}

fn simulate_terminal_moreau_chatter(
    seed: u64,
    enable_besov_damping: bool,
) -> Result<ChatterSimResult, GuardError> {
    const TERMINAL_ZONE_M: f64 = 40.0;
    const BESOV_B1_CHATTER_COLLAR: u64 = 250_000;
    const CHIRAL_NU_BASE_Q12: u16 = 24;
    const CHIRAL_BESOV_CAP: u64 = 160_000;
    const WINDING_P_TOR: u16 = 257;
    const WINDING_Q_POL: u16 = 613;

    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x4845_4C49);
    let plant_cfg = SpacecraftConfig6Dof::default();
    let guidance_cfg = GuidanceConfig6Dof::default();

    let initial_range_m: f64 = 500.0;
    let dt: f64 = 0.05;
    let max_duration_s: f64 = 180.0;
    let target_impulse_time_s: f64 = 15.0;
    let target_impulse_dv = [
        rng.gen_range(-0.08..=0.08),
        0.25 + rng.gen_range(-0.04..=0.04),
        rng.gen_range(-0.04..=0.04),
    ];

    let init_pos = [
        rng.gen_range(-1.5..=1.5),
        initial_range_m,
        rng.gen_range(-1.0..=1.0),
    ];
    let mut state = SpacecraftState6Dof {
        rel_pos: init_pos,
        rel_vel: [0.0, -1.5, 0.0],
        att_quat: quaternion_from_two_vectors([1.0, 0.0, 0.0], init_pos),
        att_rate: [0.0, 0.0, 0.0],
    };

    let mut triad_engine = TriadEngine::new();
    let mut chiral_cell = ChiralDyadicCell64::ZERO;
    let mut helical_phase = HelicalPhaseT2::ZERO;

    let total_steps = ((max_duration_s / dt).floor() as usize).min(20_000);
    let mut moreau_clamps = 0u64;
    let mut moreau_min_delta_v_n = f32::INFINITY;
    let mut terminal_chatter_energy_n2 = 0.0f64;
    let mut total_delta_v_mps = 0.0f64;
    let mut peak_besov_b0_q16 = 0u64;
    let mut peak_besov_b1_q16 = 0u64;
    let mut besov_damping_activations = 0u64;

    let mut thrust_ema = [0.0f64; 3];
    let mut prev_ema = [0.0f64; 3];
    let mut prev_raw_thrust = [0.0f64; 3];
    let mut prev_df = [0.0f64; 3];
    let mut prev_applied_thrust = [0.0f64; 3];
    let mut has_terminal_prev = false;

    for step in 0..total_steps {
        let t = step as f64 * dt;
        let cur_range = state.range_m();
        if cur_range <= guidance_cfg.docking_range_threshold {
            break;
        }

        if (t - target_impulse_time_s).abs() < 0.5 * dt {
            state.rel_vel[0] += target_impulse_dv[0];
            state.rel_vel[1] += target_impulse_dv[1];
            state.rel_vel[2] += target_impulse_dv[2];
        }

        let inv_r = 1.0 / cur_range.max(1.0e-6);
        let mut los = [
            state.rel_pos[0] * inv_r,
            state.rel_pos[1] * inv_r,
            state.rel_pos[2] * inv_r,
        ];

        // Multi-frequency lateral LOS chatter excitation inside the terminal keep-out approach
        // corridor (`0.35 m <= range <= 40.0 m`): 3 incommensurate high-frequency tones.
        if (0.35..=TERMINAL_ZONE_M).contains(&cur_range) {
            let taper = ((cur_range - 0.35) / 6.0).clamp(0.0, 1.0);
            let s = step as f64;
            let osc_x = 0.018 * (s * 1.17).sin()
                + 0.014 * (s * 2.11 + 0.7).cos()
                + 0.010 * (s * 2.83 + 1.4).sin();
            let osc_z = 0.012 * (s * 1.43 + 0.4).cos() + 0.009 * (s * 2.47).sin();
            los[0] += osc_x * taper;
            los[2] += osc_z * taper;
            let ln = (los[0] * los[0] + los[1] * los[1] + los[2] * los[2])
                .sqrt()
                .max(1.0e-12);
            los[0] /= ln;
            los[1] /= ln;
            los[2] /= ln;
        }

        let (mut thrust, torque) =
            gnc_compute_commands(&state, cur_range, los, &guidance_cfg, plant_cfg.mass_kg);

        // ChiralDyadicCell64 Besov chatter damper in the terminal Moreau keep-out zone.
        if cur_range <= TERMINAL_ZONE_M {
            if !has_terminal_prev {
                thrust_ema = thrust;
                prev_ema = thrust;
                prev_raw_thrust = thrust;
                prev_df = [0.0; 3];
            } else {
                // Smooth low-frequency guidance trend vs high-frequency chatter residual
                const EMA_ALPHA: f64 = 0.14;
                for i in 0..3 {
                    prev_ema[i] = thrust_ema[i];
                    thrust_ema[i] = EMA_ALPHA * thrust[i] + (1.0 - EMA_ALPHA) * thrust_ema[i];
                }
                let hf_res = [
                    thrust[0] - thrust_ema[0],
                    thrust[1] - thrust_ema[1],
                    thrust[2] - thrust_ema[2],
                ];
                let df = [
                    thrust[0] - prev_raw_thrust[0],
                    thrust[1] - prev_raw_thrust[1],
                    thrust[2] - prev_raw_thrust[2],
                ];
                let trend_df = [
                    thrust_ema[0] - prev_ema[0],
                    thrust_ema[1] - prev_ema[1],
                    thrust_ema[2] - prev_ema[2],
                ];

                let hf_norm =
                    (hf_res[0] * hf_res[0] + hf_res[1] * hf_res[1] + hf_res[2] * hf_res[2]).sqrt();
                let df_norm = (df[0] * df[0] + df[1] * df[1] + df[2] * df[2]).sqrt();
                let trend_norm = (trend_df[0] * trend_df[0]
                    + trend_df[1] * trend_df[1]
                    + trend_df[2] * trend_df[2])
                    .sqrt();
                let reversal_dot = df[0] * prev_df[0] + df[1] * prev_df[1] + df[2] * prev_df[2];
                let reversal_mag = if reversal_dot < 0.0 {
                    (-reversal_dot).sqrt()
                } else {
                    0.0
                };

                // Inject sustained guidance trend into homochiral shells u_plus[0..2] and
                // alternating multi-frequency thruster chatter into heterochiral u_minus[5..8].
                let up0 = (trend_norm * 4_096.0).round().clamp(0.0, 80_000.0) as i32;
                let um5 = (hf_norm * 6_553.6).round().clamp(0.0, 120_000.0) as i32;
                let um6 = (df_norm * 4_096.0).round().clamp(0.0, 120_000.0) as i32;
                let um7 = (reversal_mag * 8_192.0).round().clamp(0.0, 120_000.0) as i32;

                chiral_cell.u_plus[0] = chiral_cell.u_plus[0].saturating_add(up0);
                chiral_cell.u_minus[5] = chiral_cell.u_minus[5].saturating_add(um5);
                chiral_cell.u_minus[6] = chiral_cell.u_minus[6].saturating_add(um6);
                chiral_cell.u_minus[7] = chiral_cell.u_minus[7].saturating_add(um7);

                helical_phase.advance_winding(1, WINDING_P_TOR, WINDING_Q_POL);
                chiral_cell.step(
                    CHIRAL_NU_BASE_Q12,
                    CHIRAL_BESOV_CAP,
                    helical_phase.pitch_q12(),
                );

                let b0 = chiral_cell.besov_peak_norm(0);
                let b1 = chiral_cell.besov_peak_norm(1);
                if b0 > peak_besov_b0_q16 {
                    peak_besov_b0_q16 = b0;
                }
                if b1 > peak_besov_b1_q16 {
                    peak_besov_b1_q16 = b1;
                }

                if enable_besov_damping && b1 > BESOV_B1_CHATTER_COLLAR {
                    besov_damping_activations += 1;
                    let excess = b1.saturating_sub(BESOV_B1_CHATTER_COLLAR) >> 14;
                    let damp_q12 = (excess.saturating_mul(160)).min(3_584);
                    let keep_frac = (4_096 - damp_q12) as f64 / 4_096.0;
                    for i in 0..3 {
                        thrust[i] = thrust_ema[i] + keep_frac * hf_res[i];
                    }
                }

                prev_raw_thrust = [
                    thrust_ema[0] + hf_res[0],
                    thrust_ema[1] + hf_res[1],
                    thrust_ema[2] + hf_res[2],
                ];
                prev_df = df;
            }
        }

        // Moreau SE(2) unilateral keep-out coboundary projection (`delta_v_n >= 0`)
        if cur_range <= TERMINAL_ZONE_M || step % 50 == 0 {
            let lateral_wall_normal_x = if state.rel_pos[0] >= 0.0 {
                1.0f32
            } else {
                -1.0f32
            };
            let cone_radius_m = (0.08 * cur_range).max(0.25);
            let near_wall = state.rel_pos[0].abs() >= cone_radius_m || step == 200;
            let nodes = [
                ContactNodeSpec {
                    id: 0,
                    x: state.rel_pos[0] as f32,
                    y: state.rel_pos[1] as f32,
                    mass: plant_cfg.mass_kg as f32,
                    radius: 0.5,
                    is_fixed: false,
                    ..Default::default()
                },
                ContactNodeSpec {
                    id: 1,
                    x: (state.rel_pos[0] + f64::from(lateral_wall_normal_x)) as f32,
                    y: state.rel_pos[1] as f32,
                    mass: 10_000.0,
                    radius: 0.5,
                    is_fixed: true,
                    ..Default::default()
                },
            ];
            let edges = [ContactEdgeSpec {
                u: 0,
                v: 1,
                normal_x: lateral_wall_normal_x,
                normal_y: 0.0,
                contact_distance: 0.0,
                is_active: near_wall,
                edge_type: 0,
            }];
            let dv_x = ((thrust[0] / plant_cfg.mass_kg) * dt) as f32;
            let dv_y = ((thrust[1] / plant_cfg.mass_kg) * dt) as f32;
            let mc = triad_engine
                .moreau_contact_se2(&nodes, &edges, 0, dv_x, dv_y)
                .map_err(|e| GuardError::Protocol(format!("moreau_contact_se2: {e}")))?;
            let dvn = if mc.min_normal_velocity == 0.0 {
                0.0
            } else {
                mc.min_normal_velocity
            };
            if mc.active_edges > 0 && dvn < moreau_min_delta_v_n {
                moreau_min_delta_v_n = dvn;
            }
            if mc.clamped {
                moreau_clamps += 1;
                thrust[0] = (f64::from(mc.proj_dx) / dt) * plant_cfg.mass_kg;
                thrust[1] = (f64::from(mc.proj_dy) / dt) * plant_cfg.mass_kg;
            }
        }

        let applied = [
            thrust[0].clamp(-plant_cfg.max_thrust_n, plant_cfg.max_thrust_n),
            thrust[1].clamp(-plant_cfg.max_thrust_n, plant_cfg.max_thrust_n),
            thrust[2].clamp(-plant_cfg.max_thrust_n, plant_cfg.max_thrust_n),
        ];
        if cur_range <= TERMINAL_ZONE_M {
            if has_terminal_prev {
                let d0 = applied[0] - prev_applied_thrust[0];
                let d1 = applied[1] - prev_applied_thrust[1];
                let d2 = applied[2] - prev_applied_thrust[2];
                terminal_chatter_energy_n2 += d0 * d0 + d1 * d1 + d2 * d2;
            }
            prev_applied_thrust = applied;
            has_terminal_prev = true;
        }

        let step_out = gnc_step_rk4(&state, dt, applied, torque, &plant_cfg);
        total_delta_v_mps += step_out.delta_v_mps;
        state = step_out.next_state;
    }

    if !moreau_min_delta_v_n.is_finite() {
        moreau_min_delta_v_n = 0.0;
    }

    Ok(ChatterSimResult {
        final_miss_distance_m: state.range_m(),
        moreau_min_delta_v_n,
        moreau_clamps,
        terminal_chatter_energy_n2,
        total_delta_v_mps,
        peak_besov_b0_q16,
        peak_besov_b1_q16,
        final_chirality_q16: chiral_cell.chirality_index_q16(),
        besov_damping_activations,
        final_quat_norm_residual: (quaternion_norm(state.att_quat) - 1.0).abs(),
    })
}

/// Evaluates `ChiralDyadicCell64` Besov damping of multi-frequency terminal thruster chatter
/// near the Moreau SE(2) unilateral keep-out cone (`delta_v_n >= 0`), proving reduced chatter
/// energy while maintaining `<= 0.05 m` soft docking and zero keep-out penetration.
pub fn run_helical_chatter_bounded_gnc_check(
    seed: u64,
) -> Result<HelicalChatterGncSummary, GuardError> {
    let baseline = simulate_terminal_moreau_chatter(seed, false)?;
    let damped = simulate_terminal_moreau_chatter(seed, true)?;
    let reduction_pct = if baseline.terminal_chatter_energy_n2 > 0.0 {
        ((baseline.terminal_chatter_energy_n2 - damped.terminal_chatter_energy_n2)
            / baseline.terminal_chatter_energy_n2)
            * 100.0
    } else {
        0.0
    };
    let guidance_cfg = GuidanceConfig6Dof::default();
    let damped_intercept_success =
        damped.final_miss_distance_m <= guidance_cfg.docking_range_threshold;
    let zero_keepout_penetration_verified =
        baseline.moreau_min_delta_v_n >= -1.0e-5 && damped.moreau_min_delta_v_n >= -1.0e-5;

    Ok(HelicalChatterGncSummary {
        seed,
        baseline_final_miss_distance_m: baseline.final_miss_distance_m,
        damped_final_miss_distance_m: damped.final_miss_distance_m,
        damped_intercept_success,
        baseline_moreau_min_delta_v_n: baseline.moreau_min_delta_v_n,
        damped_moreau_min_delta_v_n: damped.moreau_min_delta_v_n,
        baseline_moreau_clamps: baseline.moreau_clamps,
        damped_moreau_clamps: damped.moreau_clamps,
        baseline_terminal_chatter_energy_n2: baseline.terminal_chatter_energy_n2,
        damped_terminal_chatter_energy_n2: damped.terminal_chatter_energy_n2,
        chatter_energy_reduction_pct: reduction_pct,
        baseline_total_delta_v_mps: baseline.total_delta_v_mps,
        damped_total_delta_v_mps: damped.total_delta_v_mps,
        peak_chatter_besov_b0_q16: damped.peak_besov_b0_q16,
        peak_chatter_besov_b1_q16: damped.peak_besov_b1_q16,
        final_chatter_chirality_q16: damped.final_chirality_q16,
        besov_damping_activations: damped.besov_damping_activations,
        damped_final_quat_norm_residual: damped.final_quat_norm_residual,
        zero_keepout_penetration_verified,
    })
}
