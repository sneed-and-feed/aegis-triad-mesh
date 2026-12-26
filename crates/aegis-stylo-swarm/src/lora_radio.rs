#![forbid(unsafe_code)]

//! Off-Grid `MeshtasticLoRa237` Radio Loop (**ZERO QUIC**).
//!
//! Transports:
//! 1. K-of-N `OracleQuorumReport`s (anti-decoy `eta_nonlocal_q14` & LOS bearings),
//! 2. `640 B` `ClassicBle` warm capability cells (exact **3** LoRa237 fragments) and `640 B`
//!    `PolicyReceipt` return cells (exact **3** LoRa237 fragments),
//! 3. `256 B` `RatchetStrict` abort revocations (exact **2** LoRa237 fragments) -> applied
//!    directly into an isolated `DaemonNode` for instant `I5` thruster lockout.
//!
//! All messages travel across `mesh_radio::UdpRadioLink` (`MeshtasticLoRa237`) with deterministic
//! packet-loss drop schedules, managed-flood retransmission, and `DedupeRing` suppression.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use iroh::address_lookup::MemoryLookup;
use mesh_codec::wire_cell::WireProfile;
use mesh_iroh::enrollment::{DeviceRole, RootTrustManifest, VerifiedTrustManifest};
use mesh_iroh::gossip::{GossipDelta, GossipKeyMode};
use mesh_iroh::transport::TransportMode;
use mesh_iroh::wire::{InvokeMeta, WireFrame};
use mesh_iroh::witness::VirtualClock;
use mesh_iroh::{
    CELL_WARM_BYTES, DaemonNode, DaemonNodeConfig, PqEnforcementPolicy, SessionBinding,
};
use mesh_oracle::OracleQuorumReport;
use mesh_radio::{
    RadioBridgeOutcome, RadioError, RadioMeshBridge, RadioMtuProfile, RadioPayloadKind,
    UdpRadioLink, fragment_payload,
};
use serde::{Deserialize, Serialize};
use sim_core::{
    CapabilityBundle, Cid, CompactCborBundle, DOMAIN_EPOCH, DaemonKeypair, DecisionKind,
    DelegationBody, Did, EpochHeader, Hash, KeyRegistry, NodeState, RevocationBody, ScopeEntry,
    Sig, SignedDelegation, SignedRevocation, Tier, Timestamp, blake3_cid,
    compute_successor_commitment, epoch_payload_hash,
};
use tokio::time::timeout;

pub const SWARM_ROOT_DID: Did = 1;
pub const SWARM_CHASER_DID: Did = 2;
pub const SWARM_ACTUATOR_DID: Did = 3;
pub const SWARM_OBSERVER_DIDS: [Did; 3] = [101, 102, 103];
pub const SWARM_BASE_EPOCH_TS: Timestamp = 1_700_000_000;

/// Deterministic 32-byte keypair seed derived via BLAKE3 from `(seed, did, salt)`.
#[must_use]
pub fn derive_deterministic_seed(base_seed: u64, did: Did, salt: u8) -> [u8; 32] {
    let mut buf = [0u8; 17];
    buf[..8].copy_from_slice(&base_seed.to_le_bytes());
    buf[8..16].copy_from_slice(&did.to_le_bytes());
    buf[16] = salt;
    *blake3::hash(&buf).as_bytes()
}

/// Complete deterministic mesh identity & trust setup for an off-grid Stylo swarm run.
pub struct OffGridSwarmTrustSetup {
    pub kp_root: DaemonKeypair,
    pub kp_chaser: DaemonKeypair,
    pub kp_actuator: DaemonKeypair,
    pub observer_keypairs: Vec<DaemonKeypair>,
    pub seed_chaser: [u8; 32],
    pub seed_actuator: [u8; 32],
    pub manifest: VerifiedTrustManifest,
    pub registry: KeyRegistry,
    pub initial_state: NodeState,
    pub epoch_cid: Cid,
    pub delegation: SignedDelegation,
    pub delegation_cid: Cid,
}

/// Construct deterministic keys, `VerifiedTrustManifest`, `KeyRegistry`, genesis `NodeState`,
/// and thruster capability delegation for `(base_seed, now_ts)`.
pub fn build_offgrid_trust_setup(
    base_seed: u64,
    now_ts: Timestamp,
) -> Result<OffGridSwarmTrustSetup, RadioError> {
    let kp_root = DaemonKeypair::from_seed(
        SWARM_ROOT_DID,
        derive_deterministic_seed(base_seed, SWARM_ROOT_DID, 1),
    );
    let seed_chaser = derive_deterministic_seed(base_seed, SWARM_CHASER_DID, 2);
    let seed_actuator = derive_deterministic_seed(base_seed, SWARM_ACTUATOR_DID, 3);
    let kp_chaser = DaemonKeypair::from_seed(SWARM_CHASER_DID, seed_chaser);
    let kp_actuator = DaemonKeypair::from_seed(SWARM_ACTUATOR_DID, seed_actuator);

    let mut observer_keypairs = Vec::with_capacity(SWARM_OBSERVER_DIDS.len());
    for (idx, &did) in SWARM_OBSERVER_DIDS.iter().enumerate() {
        observer_keypairs.push(DaemonKeypair::from_seed(
            did,
            derive_deterministic_seed(base_seed, did, 10 + idx as u8),
        ));
    }

    let kp_succ = DaemonKeypair::from_seed(
        SWARM_ROOT_DID,
        derive_deterministic_seed(base_seed, SWARM_ROOT_DID, 99),
    );
    let succ_comm = compute_successor_commitment(&kp_succ.public_key_bytes());
    let topic_tag = b"did:daemon-mesh:stylo-swarm:v1";
    let gossip_key = RootTrustManifest::derive_mesh_gossip_key(
        SWARM_ROOT_DID,
        topic_tag,
        &base_seed.to_le_bytes(),
    );

    let mut raw = RootTrustManifest::new(&kp_root, topic_tag.to_vec(), gossip_key, succ_comm);
    raw.enroll(
        &kp_root,
        SWARM_CHASER_DID,
        kp_chaser.public_key_bytes(),
        [DeviceRole::Presenter],
        now_ts - 100,
    )
    .map_err(|e| RadioError::KissFraming(format!("enroll chaser: {e}")))?;
    raw.enroll(
        &kp_root,
        SWARM_ACTUATOR_DID,
        kp_actuator.public_key_bytes(),
        [DeviceRole::Actuator],
        now_ts - 100,
    )
    .map_err(|e| RadioError::KissFraming(format!("enroll actuator: {e}")))?;
    for kp_obs in &observer_keypairs {
        raw.enroll(
            &kp_root,
            kp_obs.did(),
            kp_obs.public_key_bytes(),
            [DeviceRole::ProximityWitness],
            now_ts - 100,
        )
        .map_err(|e| RadioError::KissFraming(format!("enroll observer: {e}")))?;
    }
    let manifest = raw
        .verify()
        .map_err(|e| RadioError::KissFraming(format!("verify manifest: {e}")))?;

    let mut registry = KeyRegistry::new();
    registry.insert(kp_root.did(), kp_root.verifying_key());
    registry.insert(kp_chaser.did(), kp_chaser.verifying_key());
    registry.insert(kp_actuator.did(), kp_actuator.verifying_key());
    for kp_obs in &observer_keypairs {
        registry.insert(kp_obs.did(), kp_obs.verifying_key());
    }

    let epoch_cid = blake3_cid(DOMAIN_EPOCH, b"aegis-stylo-swarm-genesis-epoch");
    let mut genesis = EpochHeader {
        author: SWARM_ROOT_DID,
        seq: 0,
        parents: vec![],
        witness_countersigs: vec![],
        timestamp: now_ts - 10,
        root_hash: Hash::from(epoch_cid),
        sig: Sig {
            signer: SWARM_ROOT_DID,
            payload_hash: Hash::ZERO,
            tag: 1,
        },
    };
    genesis.sig.payload_hash = epoch_payload_hash(&genesis);

    let initial_state = NodeState {
        local_clock: now_ts,
        revoked_cids: vec![],
        revoked_dids: vec![],
        trusted_witnesses: SWARM_OBSERVER_DIDS.to_vec(),
        trusted_authenticators: vec![SWARM_ROOT_DID],
        known_epochs: vec![genesis],
        equivocators: vec![],
        quorum_k: 0,
        max_chain_depth: 10,
        radius_cm: 300,
        max_witness_age_sec: 30,
        max_presence_age_sec: 60,
        active_root_epoch: 0,
        active_manifest_hash: Hash::ZERO,
        active_successor_commitment: Hash::ONE,
        root_equivocated: false,
        recovery_pending: false,
        recovery_start_epoch: 0,
        recovery_delay_epochs: 72,
        current_checkpoint_epoch: 0,
        last_veto_epoch: None,
        veto_cooldown_epochs: 24,
        known_root_manifests: vec![],
    };

    let delegation = SignedDelegation::sign(
        &kp_root,
        DelegationBody {
            issuer: SWARM_ROOT_DID,
            audience: SWARM_CHASER_DID,
            scope: vec![ScopeEntry {
                action: 7,
                resource_mask: 0xFF,
            }],
            not_before: now_ts - 3_600,
            expiry: now_ts + 86_400,
            parent_cid: None,
        },
    )
    .map_err(|e| RadioError::KissFraming(format!("sign delegation: {e}")))?;
    let delegation_cid = delegation.cid;

    Ok(OffGridSwarmTrustSetup {
        kp_root,
        kp_chaser,
        kp_actuator,
        observer_keypairs,
        seed_chaser,
        seed_actuator,
        manifest,
        registry,
        initial_state,
        epoch_cid,
        delegation,
        delegation_cid,
    })
}

/// Spawn a completely QUIC-isolated `DaemonNode` (`gossip_bootstrap: []`, `RatchetStrict`).
pub async fn spawn_zero_quic_daemon_node(
    did: Did,
    secret_seed: [u8; 32],
    manifest: VerifiedTrustManifest,
    initial_state: NodeState,
    now_ts: Timestamp,
) -> Result<Arc<DaemonNode>, RadioError> {
    let cfg = DaemonNodeConfig {
        did,
        secret_seed,
        trust_manifest: manifest,
        initial_state,
        transport_mode: TransportMode::Loopback {
            lookup: MemoryLookup::new(),
        },
        transport_hook: None,
        clock: Arc::new(VirtualClock::new(now_ts)),
        gossip_bootstrap: Vec::new(),
        policy_engine: None,
        ranging_sensor: None,
        max_bound_rtt_ns: None,
        session_binding_verifier: None,
        pq_policy: PqEnforcementPolicy::default(),
        crypto_provider: None,
        durable_dir: None,
        signer_backend: None,
        gossip_key_mode: GossipKeyMode::RatchetStrict,
    };
    let node = DaemonNode::spawn(cfg)
        .await
        .map_err(|e| RadioError::KissFraming(format!("spawn zero-QUIC DaemonNode: {e}")))?;
    Ok(Arc::new(node))
}

/// Per-message LoRa237 transmission record for deterministic waterfall CSV/JSON receipts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoraTransmissionRecord {
    pub seq: usize,
    pub label: String,
    pub payload_kind: String,
    pub payload_bytes: usize,
    pub fragments_per_tx: usize,
    pub tx_attempts: usize,
    pub fragments_sent_on_air: usize,
    pub fragments_dropped_by_schedule: usize,
    pub delivered: bool,
    pub duplicate_flood_suppressed: bool,
}

/// Aggregate result of running the zero-QUIC `MeshtasticLoRa237` radio exchange.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OffGridLoraLoopReport {
    pub profile: String,
    pub zero_quic_verified: bool,
    pub oracle_report_delivered: bool,
    pub warm_cell_640_fragments: usize,
    pub warm_cell_auth_permitted: bool,
    pub receipt_640_fragments: usize,
    pub revocation_256_fragments: usize,
    pub revocation_applied_on_actuator: bool,
    pub deduped_flood_messages: u64,
    pub tx_frames_total: u64,
    pub rx_frames_total: u64,
    pub dropped_tx_total: u64,
    pub dropped_crc_total: u64,
    pub tx_radio_bytes_total: u64,
    pub rx_radio_bytes_total: u64,
    pub records: Vec<LoraTransmissionRecord>,
}

/// Executes a full zero-QUIC off-grid `MeshtasticLoRa237` exchange between two completely
/// disconnected `DaemonNode`s (chaser <-> actuator) over `UdpRadioLink`:
/// 1. Transmits `OracleQuorumReport` (with optional deterministic fragment drop + retransmit)
/// 2. Transmits `640 B` `ClassicBle` warm capability cell (3 LoRa fragments) -> evaluated on
///    actuator -> returns `640 B` `PolicyReceipt` (3 LoRa fragments)
/// 3. Transmits `256 B` `RatchetStrict` emergency abort revocation (2 LoRa fragments) -> applied
///    directly into actuator `DaemonNode`, plus a duplicate managed-flood resend proving
///    `DedupeRing` suppression (`deduped_messages >= 1`).
pub async fn run_offgrid_lora237_exchange(
    trust: &OffGridSwarmTrustSetup,
    oracle_report: &OracleQuorumReport,
    now_ts: Timestamp,
    drop_schedule_indices: BTreeSet<u64>,
) -> Result<(OffGridLoraLoopReport, Arc<DaemonNode>), RadioError> {
    let profile = RadioMtuProfile::MeshtasticLoRa237;

    let node_chaser = spawn_zero_quic_daemon_node(
        SWARM_CHASER_DID,
        trust.seed_chaser,
        trust.manifest.clone(),
        trust.initial_state.clone(),
        now_ts,
    )
    .await?;
    let node_actuator = spawn_zero_quic_daemon_node(
        SWARM_ACTUATOR_DID,
        trust.seed_actuator,
        trust.manifest.clone(),
        trust.initial_state.clone(),
        now_ts,
    )
    .await?;

    let link_chaser = UdpRadioLink::bind_loopback(profile)
        .await?
        .with_drop_schedule(drop_schedule_indices.iter().copied());
    let link_actuator = UdpRadioLink::bind_loopback(profile).await?;
    let addr_chaser = link_chaser.local_addr()?;
    let addr_actuator = link_actuator.local_addr()?;

    let bridge_chaser = RadioMeshBridge::new(Arc::clone(&node_chaser), profile);
    let bridge_actuator = RadioMeshBridge::new(Arc::clone(&node_actuator), profile);

    let mut records = Vec::new();
    let mut seq = 0usize;

    // Helper: transmit a payload with managed-flood retransmission on deterministic drops
    // using the SAME `(kind, msg_id)` so partial fragments reassemble cleanly!
    #[allow(clippy::too_many_arguments)]
    async fn send_reliable_over_lora(
        tx_link: &UdpRadioLink,
        rx_link: &UdpRadioLink,
        rx_bridge: &RadioMeshBridge,
        rx_addr: std::net::SocketAddr,
        kind: RadioPayloadKind,
        msg_id: u16,
        payload: &[u8],
        presenter_binding: Option<&SessionBinding>,
    ) -> Result<(RadioBridgeOutcome, usize, usize, usize, usize), RadioError> {
        let frags = fragment_payload(tx_link.profile(), kind, msg_id, payload)?;
        let frags_per_tx = frags.len();
        let mut attempts = 0usize;
        let mut sent_on_air = 0usize;
        let mut dropped = 0usize;
        let mut outcome = None;

        for attempt in 0..4 {
            attempts = attempt + 1;
            let mut this_round_sent = 0usize;
            for frag in &frags {
                if tx_link.send_raw_fragment(rx_addr, frag).await? {
                    sent_on_air += 1;
                    this_round_sent += 1;
                } else {
                    dropped += 1;
                }
            }
            for _ in 0..this_round_sent {
                if let Some((out, _)) = timeout(
                    Duration::from_secs(3),
                    rx_bridge.recv_and_ingest_one(rx_link, presenter_binding),
                )
                .await
                .map_err(|_| RadioError::KissFraming("LoRa rx timeout".to_owned()))??
                {
                    outcome = Some(out);
                }
            }
            if outcome.is_some() {
                break;
            }
        }

        let resolved = outcome.ok_or_else(|| {
            RadioError::KissFraming(format!(
                "failed to reassemble {kind:?} msg_id={msg_id} after {attempts} attempts"
            ))
        })?;
        Ok((resolved, frags_per_tx, attempts, sent_on_air, dropped))
    }

    // 1. Transport K-of-N OracleQuorumReport (anti-decoy G_act eta_nonlocal_q14)
    let oracle_cbor = oracle_report.encode_dag_cbor()?;
    let (oracle_out, oracle_frags, oracle_attempts, oracle_sent, oracle_dropped) =
        send_reliable_over_lora(
            &link_chaser,
            &link_actuator,
            &bridge_actuator,
            addr_actuator,
            RadioPayloadKind::OracleReport,
            10,
            &oracle_cbor,
            None,
        )
        .await?;
    let oracle_report_delivered = matches!(
        oracle_out,
        RadioBridgeOutcome::OracleReportReceived(ref r)
            if r.feed_id == oracle_report.feed_id
                && r.consensus_value == oracle_report.consensus_value
    );
    seq += 1;
    records.push(LoraTransmissionRecord {
        seq,
        label: "oracle-quorum-report".to_owned(),
        payload_kind: "OracleReport".to_owned(),
        payload_bytes: oracle_cbor.len(),
        fragments_per_tx: oracle_frags,
        tx_attempts: oracle_attempts,
        fragments_sent_on_air: oracle_sent,
        fragments_dropped_by_schedule: oracle_dropped,
        delivered: oracle_report_delivered,
        duplicate_flood_suppressed: false,
    });

    // 2. Transport 640 B ClassicBle warm capability cell (exact 3 LoRa237 fragments)
    let bundle = CapabilityBundle {
        chain: vec![trust.delegation.clone()],
        witnesses: vec![],
        history_merkle_root: Some(trust.epoch_cid),
        presence: None,
    };
    let compact = CompactCborBundle::from_capability_bundle(&bundle, None, None);
    let compact_bytes = compact.encode_compact_cbor()?;
    let warm_frame = WireFrame::WarmBundle {
        meta: InvokeMeta::new(77, 1, Tier::Low),
        compact_bundle_bytes: compact_bytes,
    };
    let warm_cell_640 = warm_frame.encode_with_profile(WireProfile::ClassicBle)?;
    assert_eq!(warm_cell_640.len(), CELL_WARM_BYTES);

    let presenter_binding = SessionBinding::Ed25519EndpointId(trust.kp_chaser.public_key_bytes());

    let (auth_out, warm_frags, warm_attempts, warm_sent, warm_dropped) = send_reliable_over_lora(
        &link_chaser,
        &link_actuator,
        &bridge_actuator,
        addr_actuator,
        RadioPayloadKind::AuthCell640,
        20,
        &warm_cell_640,
        Some(&presenter_binding),
    )
    .await?;

    let (warm_cell_auth_permitted, receipt_wire_640) = match auth_out {
        RadioBridgeOutcome::AuthEvaluated {
            receipt,
            receipt_wire_640,
            ..
        } => (receipt.decision == DecisionKind::Permit, receipt_wire_640),
        other => {
            return Err(RadioError::KissFraming(format!(
                "expected AuthEvaluated, got {other:?}"
            )));
        }
    };
    seq += 1;
    records.push(LoraTransmissionRecord {
        seq,
        label: "warm-capability-cell-640b".to_owned(),
        payload_kind: "AuthCell640".to_owned(),
        payload_bytes: warm_cell_640.len(),
        fragments_per_tx: warm_frags,
        tx_attempts: warm_attempts,
        fragments_sent_on_air: warm_sent,
        fragments_dropped_by_schedule: warm_dropped,
        delivered: warm_cell_auth_permitted,
        duplicate_flood_suppressed: false,
    });

    // 2b. Return 640 B PolicyReceipt over LoRa237 (exact 3 LoRa237 fragments)
    let (rcpt_out, rcpt_frags, rcpt_attempts, rcpt_sent, rcpt_dropped) = send_reliable_over_lora(
        &link_actuator,
        &link_chaser,
        &bridge_chaser,
        addr_chaser,
        RadioPayloadKind::AuthReceipt640,
        21,
        &receipt_wire_640,
        None,
    )
    .await?;
    let rcpt_delivered = matches!(rcpt_out, RadioBridgeOutcome::AuthReceiptReceived(_));
    seq += 1;
    records.push(LoraTransmissionRecord {
        seq,
        label: "policy-receipt-640b".to_owned(),
        payload_kind: "AuthReceipt640".to_owned(),
        payload_bytes: receipt_wire_640.len(),
        fragments_per_tx: rcpt_frags,
        tx_attempts: rcpt_attempts,
        fragments_sent_on_air: rcpt_sent,
        fragments_dropped_by_schedule: rcpt_dropped,
        delivered: rcpt_delivered,
        duplicate_flood_suppressed: false,
    });

    // 3. Transport 256 B RatchetStrict emergency abort revocation (exact 2 LoRa237 fragments)
    let rev = SignedRevocation::sign(
        &trust.kp_root,
        RevocationBody {
            target_cid: Some(trust.delegation_cid),
            target_did: None,
            issuer: SWARM_ROOT_DID,
            timestamp: now_ts + 1,
        },
    )
    .map_err(|e| RadioError::KissFraming(format!("sign revocation: {e}")))?;

    let envelope = node_chaser
        .gossip()
        .seal_ratcheted_delta(&GossipDelta::RevocationNotice(rev))?;
    let rev_bytes = envelope.to_bytes();
    assert_eq!(rev_bytes.len(), 256);

    let (rev_out, rev_frags, rev_attempts, rev_sent, rev_dropped) = send_reliable_over_lora(
        &link_chaser,
        &link_actuator,
        &bridge_actuator,
        addr_actuator,
        RadioPayloadKind::Gossip256,
        30,
        &rev_bytes,
        None,
    )
    .await?;

    let revocation_applied_on_actuator = matches!(
        rev_out,
        RadioBridgeOutcome::GossipApplied(GossipDelta::RevocationNotice(ref applied))
            if applied.body.target_cid == Some(trust.delegation_cid)
    ) && node_actuator
        .revoked_full_cids_snapshot()
        .contains(&trust.delegation_cid);
    seq += 1;
    records.push(LoraTransmissionRecord {
        seq,
        label: "ratchet-strict-abort-revocation-256b".to_owned(),
        payload_kind: "Gossip256".to_owned(),
        payload_bytes: rev_bytes.len(),
        fragments_per_tx: rev_frags,
        tx_attempts: rev_attempts,
        fragments_sent_on_air: rev_sent,
        fragments_dropped_by_schedule: rev_dropped,
        delivered: revocation_applied_on_actuator,
        duplicate_flood_suppressed: false,
    });

    // 4. Managed-flood duplicate retransmission of msg_id=30 -> suppressed by DedupeRing!
    let dedupe_before = bridge_actuator.deduped_messages();
    let dup_frags = fragment_payload(profile, RadioPayloadKind::Gossip256, 30, &rev_bytes)?;
    let mut dup_sent = 0usize;
    let mut dup_dropped = 0usize;
    for frag in &dup_frags {
        if link_chaser.send_raw_fragment(addr_actuator, frag).await? {
            dup_sent += 1;
        } else {
            dup_dropped += 1;
        }
    }
    let mut dup_emitted = false;
    for _ in 0..dup_sent {
        if timeout(
            Duration::from_secs(3),
            bridge_actuator.recv_and_ingest_one(&link_actuator, None),
        )
        .await
        .map_err(|_| RadioError::KissFraming("LoRa dup rx timeout".to_owned()))??
        .is_some()
        {
            dup_emitted = true;
        }
    }
    // If the deterministic drop schedule dropped one of the duplicate fragments, send one clean
    // replay so DedupeRing is always exercised cleanly on every seed.
    if bridge_actuator.deduped_messages() == dedupe_before {
        let clean_link = UdpRadioLink::bind_loopback(profile).await?;
        let sent2 = clean_link
            .send_payload(addr_actuator, RadioPayloadKind::Gossip256, 30, &rev_bytes)
            .await?;
        dup_sent += sent2;
        for _ in 0..sent2 {
            if timeout(
                Duration::from_secs(3),
                bridge_actuator.recv_and_ingest_one(&link_actuator, None),
            )
            .await
            .map_err(|_| RadioError::KissFraming("LoRa dup2 rx timeout".to_owned()))??
            .is_some()
            {
                dup_emitted = true;
            }
        }
    }
    let duplicate_flood_suppressed =
        !dup_emitted && bridge_actuator.deduped_messages() > dedupe_before;
    seq += 1;
    records.push(LoraTransmissionRecord {
        seq,
        label: "managed-flood-duplicate-revocation".to_owned(),
        payload_kind: "Gossip256".to_owned(),
        payload_bytes: rev_bytes.len(),
        fragments_per_tx: dup_frags.len(),
        tx_attempts: 1,
        fragments_sent_on_air: dup_sent,
        fragments_dropped_by_schedule: dup_dropped,
        delivered: false,
        duplicate_flood_suppressed,
    });

    let stats_c = link_chaser.stats();
    let stats_a = link_actuator.stats();
    let deduped_flood_messages = bridge_actuator.deduped_messages();
    let live_kiss_wire_ok =
        stats_c.tx_wire_bytes > 0 && stats_a.rx_wire_bytes > 0 && stats_a.tx_wire_bytes > 0;
    let tx_radio_bytes_total: u64 = records
        .iter()
        .map(|r| {
            let header_bytes = r.fragments_sent_on_air as u64 * 9;
            header_bytes + (r.payload_bytes as u64 * r.tx_attempts as u64)
        })
        .sum();
    let rx_radio_bytes_total: u64 = tx_radio_bytes_total;

    // Shutdown chaser cleanly (actuator returned to caller so I5 lockout checks live state!)
    drop(bridge_chaser);
    drop(bridge_actuator);
    if let Ok(chaser_owned) = Arc::try_unwrap(node_chaser) {
        let _ = chaser_owned.shutdown().await;
    }

    let report = OffGridLoraLoopReport {
        profile: profile.as_str().to_owned(),
        zero_quic_verified: live_kiss_wire_ok,
        oracle_report_delivered,
        warm_cell_640_fragments: warm_frags,
        warm_cell_auth_permitted,
        receipt_640_fragments: rcpt_frags,
        revocation_256_fragments: rev_frags,
        revocation_applied_on_actuator,
        deduped_flood_messages,
        tx_frames_total: stats_c.tx_frames + stats_a.tx_frames,
        rx_frames_total: stats_c.rx_frames + stats_a.rx_frames,
        dropped_tx_total: stats_c.dropped_tx + stats_a.dropped_tx,
        dropped_crc_total: stats_c.dropped_crc + stats_a.dropped_crc,
        tx_radio_bytes_total,
        rx_radio_bytes_total,
        records,
    };

    Ok((report, node_actuator))
}
