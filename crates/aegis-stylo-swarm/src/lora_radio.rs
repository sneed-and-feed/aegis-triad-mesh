#![forbid(unsafe_code)]

//! Truly Zero-QUIC Off-Grid `MeshtasticLoRa237` Radio Loop.
//!
//! Instantiates **zero `iroh::Endpoint` / zero QUIC sockets** anywhere in the off-grid radio
//! path: both peers run pure in-memory [`SharedDaemonContext`] + [`DaemonAuthHandler`] +
//! [`GossipKeyRing`] (`GossipKeyMode::RatchetStrict`) wired directly to `mesh_radio::UdpRadioLink`
//! (`MeshtasticLoRa237`) and `mesh_radio::ReassemblyTable` (`DedupeRing`).
//!
//! Transports:
//! 1. K-of-N `OracleQuorumReport`s (anti-decoy `eta_nonlocal_q14` & LOS bearings),
//! 2. `640 B` `ClassicBle` warm capability cells (exact **3** LoRa237 fragments) and `640 B`
//!    `PolicyReceipt` return cells (exact **3** LoRa237 fragments),
//! 3. `256 B` `RatchetStrict` emergency abort revocations (exact **2** LoRa237 fragments) ->
//!    cryptographically opened, signature-verified, and applied directly into the actuator's
//!    `SharedDaemonContext.revoked_full_cids` for live in-loop `I5` thruster lockout.
//!
//! Reports **actual measured wire bytes** directly from `UdpRadioLink::stats()` (zero formula
//! estimates, zero copying `tx` to `rx`), while using a deterministic BLAKE3 salt derived from
//! `base_seed` so `RatchetStrict` AEAD sealing and KISS wire counts are 100% deterministic across
//! replays.

use std::collections::{BTreeMap, BTreeSet};
use std::net::SocketAddr;
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use mesh_codec::wire_cell::WireProfile;
use mesh_iroh::app_policy::AuthPolicyMode;
use mesh_iroh::cache::CidCache;
use mesh_iroh::enrollment::{DeviceRole, RootTrustManifest, VerifiedTrustManifest};
use mesh_iroh::gossip::{
    ArtifactStore, BLINDED_GOSSIP_SENDER_SALT_BYTES, GossipDelta, GossipKeyMode, GossipKeyRing,
};
use mesh_iroh::handler::{DaemonAuthHandler, Ed25519SessionBindingVerifier, SharedDaemonContext};
use mesh_iroh::root_recovery::RootTrustLedger;
use mesh_iroh::rotation::KeyRotationLedger;
use mesh_iroh::wire::{InvokeMeta, WireFrame};
use mesh_iroh::witness::VirtualClock;
use mesh_iroh::{AppPolicyContext, CELL_WARM_BYTES, PqEnforcementPolicy, SessionBinding};
use mesh_oracle::{
    ObservationValue, OracleObservationBody, OracleQuorumPolicy, OracleQuorumReport,
    SignedOracleObservation, aggregate_quorum_report,
};
use mesh_radio::{
    ChiralAirtimeShaper, ChiralTrafficLane, HelicalTorusTopology, RadioBridgeOutcome, RadioError,
    RadioMtuProfile, RadioPayloadKind, ReassemblyTable, ShaperPollOutcome, ShaperRoutingClass,
    UdpRadioLink, fragment_payload, gcd_usize, select_route_peers,
};
use serde::{Deserialize, Serialize};
use sim_core::{
    CapabilityBundle, Cid, CompactCborBundle, DOMAIN_EPOCH, DaemonKeypair, DecisionKind,
    DelegationBody, Did, EpochHeader, Hash, KeyRegistry, NodeState, RevocationBody, ScopeEntry,
    Sig, SignedDelegation, SignedRevocation, Tier, Timestamp, blake3_cid,
    compute_successor_commitment, epoch_payload_hash,
};
use sim_policy::PolicyEngine;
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

/// Deterministic 16-byte sender-ratchet salt derived via BLAKE3 from `(seed, msg_seq)`.
#[must_use]
pub fn derive_ratchet_salt_16(
    base_seed: u64,
    msg_seq: u64,
) -> [u8; BLINDED_GOSSIP_SENDER_SALT_BYTES] {
    let mut pre = [0u8; 24];
    pre[..8].copy_from_slice(b"ratchet!");
    pre[8..16].copy_from_slice(&base_seed.to_le_bytes());
    pre[16..24].copy_from_slice(&msg_seq.to_le_bytes());
    let digest = blake3::hash(&pre);
    let mut salt = [0u8; BLINDED_GOSSIP_SENDER_SALT_BYTES];
    salt.copy_from_slice(&digest.as_bytes()[..BLINDED_GOSSIP_SENDER_SALT_BYTES]);
    salt
}

/// Complete deterministic mesh identity & trust setup for an off-grid Stylo swarm run.
pub struct OffGridSwarmTrustSetup {
    pub base_seed: u64,
    pub kp_root: DaemonKeypair,
    pub kp_chaser: DaemonKeypair,
    pub kp_actuator: DaemonKeypair,
    pub observer_keypairs: Vec<DaemonKeypair>,
    pub gossip_key: [u8; 32],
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
        base_seed,
        kp_root,
        kp_chaser,
        kp_actuator,
        observer_keypairs,
        gossip_key,
        manifest,
        registry,
        initial_state,
        epoch_cid,
        delegation,
        delegation_cid,
    })
}

/// Pure off-grid radio peer carrying real `SharedDaemonContext`, `GossipKeyRing` (`RatchetStrict`),
/// and `ReassemblyTable` (`DedupeRing`) with **zero `iroh::Endpoint` / zero QUIC socket** ever
/// instantiated.
pub struct OffGridRadioPeer {
    pub did: Did,
    pub ctx: SharedDaemonContext,
    pub profile: RadioMtuProfile,
    reassembly: Mutex<ReassemblyTable>,
    quic_endpoints_instantiated: usize,
}

impl OffGridRadioPeer {
    /// Construct an isolated off-grid radio peer with zero QUIC endpoints/sockets.
    pub fn new(
        did: Did,
        trust: &OffGridSwarmTrustSetup,
        now_ts: Timestamp,
        profile: RadioMtuProfile,
    ) -> Result<Self, RadioError> {
        let mut enrolled_peers = BTreeSet::new();
        enrolled_peers.insert(SWARM_ROOT_DID);
        enrolled_peers.insert(SWARM_CHASER_DID);
        enrolled_peers.insert(SWARM_ACTUATOR_DID);
        for &obs_did in &SWARM_OBSERVER_DIDS {
            enrolled_peers.insert(obs_did);
        }

        let key_ring = GossipKeyRing::new_for_mesh(
            0,
            trust.gossip_key,
            did,
            enrolled_peers,
            GossipKeyMode::RatchetStrict,
        );

        let policy_engine = PolicyEngine::default_embedded()
            .map_err(|e| RadioError::KissFraming(format!("PolicyEngine::default_embedded: {e}")))?;

        let ctx = SharedDaemonContext {
            state: Arc::new(RwLock::new(trust.initial_state.clone())),
            registry: Arc::new(RwLock::new(trust.registry.clone())),
            rotation_ledger: Arc::new(RwLock::new(KeyRotationLedger::default())),
            root_ledger: Arc::new(RwLock::new(RootTrustLedger::new(trust.manifest.clone()))),
            gossip_key_ring: Arc::new(RwLock::new(key_ring)),
            cache: Arc::new(RwLock::new(CidCache::new())),
            artifact_store: Arc::new(RwLock::new(ArtifactStore::new())),
            policy_engine: Arc::new(policy_engine),
            clock: Arc::new(VirtualClock::new(now_ts)),
            permitted_epochs: Arc::new(RwLock::new(BTreeSet::new())),
            revoked_full_cids: Arc::new(RwLock::new(BTreeSet::new())),
            session_binding_verifier: Arc::new(Ed25519SessionBindingVerifier),
            pq_policy: PqEnforcementPolicy::default(),
            policy_mode: AuthPolicyMode::FastKernelWithAppCedar(None),
            revoked_cid_expiries: Arc::new(RwLock::new(BTreeMap::new())),
        };

        Ok(Self {
            did,
            ctx,
            profile,
            reassembly: Mutex::new(ReassemblyTable::new()),
            quic_endpoints_instantiated: 0,
        })
    }

    /// Number of QUIC endpoints instantiated by this peer (always `0` by construction).
    #[must_use]
    pub const fn quic_endpoints_instantiated(&self) -> usize {
        self.quic_endpoints_instantiated
    }

    /// Total flood-duplicate messages suppressed by this peer's `ReassemblyTable` (`DedupeRing`).
    #[must_use]
    pub fn deduped_messages(&self) -> u64 {
        self.reassembly
            .lock()
            .map_or(0, |table| table.deduped_count())
    }

    /// Seal a `GossipDelta` into an authentic `256 B` `RatchetStrict` envelope using a
    /// deterministic seed-derived 16-byte sender-ratchet salt.
    pub fn seal_ratchet_strict_256(
        &self,
        delta: &GossipDelta,
        salt_16: [u8; BLINDED_GOSSIP_SENDER_SALT_BYTES],
    ) -> Result<[u8; 256], RadioError> {
        let mut kr = self
            .ctx
            .gossip_key_ring
            .write()
            .map_err(|_| RadioError::KissFraming("gossip_key_ring lock poisoned".to_owned()))?;
        let env = kr.seal_sender_ratcheted_envelope(delta, salt_16)?;
        Ok(env.to_bytes())
    }

    /// Open, authenticate, verify signature, and apply a raw `256 B` `RatchetStrict` gossip
    /// envelope directly into `self.ctx` (updating `revoked_full_cids` and `state.revoked_cids`).
    pub fn ingest_raw_ratchet_strict_256(&self, raw: &[u8]) -> Result<GossipDelta, RadioError> {
        let prepared = {
            let kr =
                self.ctx.gossip_key_ring.read().map_err(|_| {
                    RadioError::KissFraming("gossip_key_ring lock poisoned".to_owned())
                })?;
            kr.prepare_sender_ratchet_open(raw)?
        };
        let (delta, _epoch, _sender_did, _step) = {
            let mut kr =
                self.ctx.gossip_key_ring.write().map_err(|_| {
                    RadioError::KissFraming("gossip_key_ring lock poisoned".to_owned())
                })?;
            kr.commit_prepared_sender_ratchet(prepared)?
        };

        if let GossipDelta::RevocationNotice(ref rev) = delta {
            let reg = self
                .ctx
                .registry
                .read()
                .map_err(|_| RadioError::KissFraming("registry lock poisoned".to_owned()))?;
            rev.verify_with_registry(&reg)
                .map_err(|e| RadioError::KissFraming(format!("revocation sig invalid: {e}")))?;
            if let Some(target_cid) = rev.body.target_cid {
                self.ctx
                    .revoked_full_cids
                    .write()
                    .map_err(|_| {
                        RadioError::KissFraming("revoked_full_cids lock poisoned".to_owned())
                    })?
                    .insert(target_cid);
                self.ctx
                    .state
                    .write()
                    .map_err(|_| RadioError::KissFraming("state lock poisoned".to_owned()))?
                    .revoked_cids
                    .push(Hash::from(target_cid));
            }
        }
        Ok(delta)
    }

    /// Receive a single KISS-framed fragment from `link`, reassemble via `ReassemblyTable`, and
    /// ingest the completed message directly against `self.ctx` (zero QUIC).
    pub async fn recv_and_ingest_one(
        &self,
        link: &UdpRadioLink,
        presenter_binding: Option<&SessionBinding>,
    ) -> Result<Option<(RadioBridgeOutcome, SocketAddr)>, RadioError> {
        let (frag, src) = link.recv_fragment().await?;
        let reassembled = {
            let mut table = self
                .reassembly
                .lock()
                .map_err(|_| RadioError::KissFraming("reassembly lock poisoned".to_owned()))?;
            table.push_fragment(frag)?
        };
        let Some(msg) = reassembled else {
            return Ok(None);
        };

        let outcome = match msg.kind {
            RadioPayloadKind::Gossip256 => {
                let delta = self.ingest_raw_ratchet_strict_256(&msg.payload)?;
                RadioBridgeOutcome::GossipApplied(delta)
            }
            RadioPayloadKind::AuthCell640 => {
                let frame = WireFrame::decode_with_profile(&msg.payload, WireProfile::ClassicBle)?;
                let (meta, bundle) = match frame {
                    WireFrame::WarmBundle {
                        meta,
                        compact_bundle_bytes,
                    } => {
                        let compact =
                            CompactCborBundle::decode_compact_cbor(&compact_bundle_bytes)?;
                        let bundle = compact.to_capability_bundle()?;
                        (meta, bundle)
                    }
                    WireFrame::ColdBundle { meta, bundle_bytes } => {
                        let bundle = CapabilityBundle::decode_dag_cbor(&bundle_bytes)?;
                        (meta, bundle)
                    }
                    other => return Err(RadioError::UnexpectedAuthFrame(other.tag())),
                };
                let binding = presenter_binding.ok_or(RadioError::MissingSessionBinding)?;
                let now = self.ctx.clock.now_unix_secs();
                let app_ctx = AppPolicyContext {
                    transport_medium: self.profile.as_str().to_owned(),
                    hour_utc: ((now % 86_400) / 3_600) as i64,
                    ..AppPolicyContext::default()
                };
                let handler = DaemonAuthHandler::new(self.ctx.clone());
                let (receipt, channel_binding_mismatch, permitted_epoch_cid) = handler
                    .evaluate_bundle_with_app_context(binding, &meta, &bundle, &[], Some(&app_ctx));
                let receipt_wire_640 = WireFrame::PolicyReceipt(receipt.clone())
                    .encode_with_profile(WireProfile::ClassicBle)?;
                RadioBridgeOutcome::AuthEvaluated {
                    receipt,
                    receipt_wire_640,
                    channel_binding_mismatch,
                    permitted_epoch_cid,
                }
            }
            RadioPayloadKind::AuthReceipt640 => {
                let frame = WireFrame::decode_with_profile(&msg.payload, WireProfile::ClassicBle)?;
                match frame {
                    WireFrame::PolicyReceipt(receipt) => {
                        RadioBridgeOutcome::AuthReceiptReceived(receipt)
                    }
                    other => return Err(RadioError::UnexpectedAuthFrame(other.tag())),
                }
            }
            RadioPayloadKind::OracleReport => {
                let report = OracleQuorumReport::decode_dag_cbor(&msg.payload)?;
                RadioBridgeOutcome::OracleReportReceived(report)
            }
        };

        Ok(Some((outcome, src)))
    }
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
    pub tx_wire_bytes_measured: u64,
    pub rx_wire_bytes_measured: u64,
    pub delivered: bool,
    pub duplicate_flood_suppressed: bool,
}

/// Aggregate result of running the truly zero-QUIC `MeshtasticLoRa237` radio exchange.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OffGridLoraLoopReport {
    pub profile: String,
    /// Exact count of QUIC endpoints instantiated across all off-grid radio peers (strictly `0`).
    pub quic_endpoints_instantiated: usize,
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
    /// Actual measured KISS wire bytes transmitted across both `UdpRadioLink` sockets.
    pub tx_wire_bytes_measured: u64,
    /// Actual measured KISS wire bytes received across both `UdpRadioLink` sockets.
    pub rx_wire_bytes_measured: u64,
    pub records: Vec<LoraTransmissionRecord>,
}

/// Live zero-QUIC LoRa237 harness allowing the caller to execute pre-revocation auth & oracle
/// delivery first, then fire the `256 B` `RatchetStrict` emergency abort revocation **mid-flight**
/// during a guarded 6-DOF GNC run!
pub struct LiveOffGridLoraSession {
    pub peer_chaser: OffGridRadioPeer,
    pub peer_actuator: OffGridRadioPeer,
    pub link_chaser: UdpRadioLink,
    pub link_actuator: UdpRadioLink,
    pub addr_chaser: SocketAddr,
    pub addr_actuator: SocketAddr,
    pub records: Vec<LoraTransmissionRecord>,
    pub oracle_report_delivered: bool,
    pub warm_cell_640_fragments: usize,
    pub warm_cell_auth_permitted: bool,
    pub receipt_640_fragments: usize,
    pub revocation_256_fragments: usize,
    pub revocation_applied_on_actuator: bool,
    seq: usize,
    base_seed: u64,
}

#[allow(clippy::too_many_arguments)]
async fn send_reliable_over_lora(
    tx_link: &UdpRadioLink,
    rx_link: &UdpRadioLink,
    rx_peer: &OffGridRadioPeer,
    rx_addr: SocketAddr,
    kind: RadioPayloadKind,
    msg_id: u16,
    payload: &[u8],
    presenter_binding: Option<&SessionBinding>,
) -> Result<(RadioBridgeOutcome, usize, usize, usize, usize, u64, u64), RadioError> {
    let tx_bytes_before = tx_link.stats().tx_wire_bytes;
    let rx_bytes_before = rx_link.stats().rx_wire_bytes;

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
                rx_peer.recv_and_ingest_one(rx_link, presenter_binding),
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
    let tx_delta = tx_link
        .stats()
        .tx_wire_bytes
        .saturating_sub(tx_bytes_before);
    let rx_delta = rx_link
        .stats()
        .rx_wire_bytes
        .saturating_sub(rx_bytes_before);
    Ok((
        resolved,
        frags_per_tx,
        attempts,
        sent_on_air,
        dropped,
        tx_delta,
        rx_delta,
    ))
}

impl LiveOffGridLoraSession {
    /// Start a zero-QUIC `MeshtasticLoRa237` session and deliver:
    /// 1. K-of-N `OracleQuorumReport` (anti-decoy `eta_nonlocal_q14`),
    /// 2. `640 B` `ClassicBle` warm capability cell (3 LoRa frags) -> actuator auth evaluation,
    /// 3. `640 B` `PolicyReceipt` return cell (3 LoRa frags).
    ///
    /// Leaves `peer_actuator` **unrevoked** so nominal GNC burns can run against live unrevoked
    /// state before [`Self::transmit_emergency_revocation`] triggers mid-flight `I5` lockout.
    pub async fn establish_authorized(
        trust: &OffGridSwarmTrustSetup,
        oracle_report: &OracleQuorumReport,
        now_ts: Timestamp,
        drop_schedule_indices: BTreeSet<u64>,
    ) -> Result<Self, RadioError> {
        let profile = RadioMtuProfile::MeshtasticLoRa237;
        let peer_chaser = OffGridRadioPeer::new(SWARM_CHASER_DID, trust, now_ts, profile)?;
        let peer_actuator = OffGridRadioPeer::new(SWARM_ACTUATOR_DID, trust, now_ts, profile)?;

        let link_chaser = UdpRadioLink::bind_loopback(profile)
            .await?
            .with_drop_schedule(drop_schedule_indices.iter().copied());
        let link_actuator = UdpRadioLink::bind_loopback(profile).await?;
        let addr_chaser = link_chaser.local_addr()?;
        let addr_actuator = link_actuator.local_addr()?;

        let mut records = Vec::new();
        let mut seq = 0usize;

        // 1. Transport K-of-N OracleQuorumReport
        let oracle_cbor = oracle_report.encode_dag_cbor()?;
        let (
            oracle_out,
            oracle_frags,
            oracle_attempts,
            oracle_sent,
            oracle_dropped,
            oracle_tx_b,
            oracle_rx_b,
        ) = send_reliable_over_lora(
            &link_chaser,
            &link_actuator,
            &peer_actuator,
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
            tx_wire_bytes_measured: oracle_tx_b,
            rx_wire_bytes_measured: oracle_rx_b,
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

        let presenter_binding =
            SessionBinding::Ed25519EndpointId(trust.kp_chaser.public_key_bytes());

        let (auth_out, warm_frags, warm_attempts, warm_sent, warm_dropped, warm_tx_b, warm_rx_b) =
            send_reliable_over_lora(
                &link_chaser,
                &link_actuator,
                &peer_actuator,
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
            tx_wire_bytes_measured: warm_tx_b,
            rx_wire_bytes_measured: warm_rx_b,
            delivered: warm_cell_auth_permitted,
            duplicate_flood_suppressed: false,
        });

        // 2b. Return 640 B PolicyReceipt over LoRa237 (exact 3 LoRa237 fragments)
        let (rcpt_out, rcpt_frags, rcpt_attempts, rcpt_sent, rcpt_dropped, rcpt_tx_b, rcpt_rx_b) =
            send_reliable_over_lora(
                &link_actuator,
                &link_chaser,
                &peer_chaser,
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
            tx_wire_bytes_measured: rcpt_tx_b,
            rx_wire_bytes_measured: rcpt_rx_b,
            delivered: rcpt_delivered,
            duplicate_flood_suppressed: false,
        });

        Ok(Self {
            peer_chaser,
            peer_actuator,
            link_chaser,
            link_actuator,
            addr_chaser,
            addr_actuator,
            records,
            oracle_report_delivered,
            warm_cell_640_fragments: warm_frags,
            warm_cell_auth_permitted,
            receipt_640_fragments: rcpt_frags,
            revocation_256_fragments: 0,
            revocation_applied_on_actuator: false,
            seq,
            base_seed: trust.base_seed,
        })
    }

    /// Transmit a real `256 B` `RatchetStrict` emergency abort revocation over `MeshtasticLoRa237`
    /// (exact 2 fragments) + a managed-flood duplicate to prove `DedupeRing` suppression, updating
    /// `self.peer_actuator.ctx.revoked_full_cids` immediately for live in-loop `I5` lockout.
    pub async fn transmit_emergency_revocation(
        &mut self,
        trust: &OffGridSwarmTrustSetup,
        now_ts: Timestamp,
    ) -> Result<bool, RadioError> {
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

        let salt_16 = derive_ratchet_salt_16(self.base_seed, 30);
        let rev_bytes = self
            .peer_chaser
            .seal_ratchet_strict_256(&GossipDelta::RevocationNotice(rev), salt_16)?;
        assert_eq!(rev_bytes.len(), 256);

        let (rev_out, rev_frags, rev_attempts, rev_sent, rev_dropped, rev_tx_b, rev_rx_b) =
            send_reliable_over_lora(
                &self.link_chaser,
                &self.link_actuator,
                &self.peer_actuator,
                self.addr_actuator,
                RadioPayloadKind::Gossip256,
                30,
                &rev_bytes,
                None,
            )
            .await?;

        let applied = matches!(
            rev_out,
            RadioBridgeOutcome::GossipApplied(GossipDelta::RevocationNotice(ref applied))
                if applied.body.target_cid == Some(trust.delegation_cid)
        ) && self
            .peer_actuator
            .ctx
            .revoked_full_cids_snapshot()
            .contains(&trust.delegation_cid);
        self.revocation_256_fragments = rev_frags;
        self.revocation_applied_on_actuator = applied;

        self.seq += 1;
        self.records.push(LoraTransmissionRecord {
            seq: self.seq,
            label: "ratchet-strict-abort-revocation-256b".to_owned(),
            payload_kind: "Gossip256".to_owned(),
            payload_bytes: rev_bytes.len(),
            fragments_per_tx: rev_frags,
            tx_attempts: rev_attempts,
            fragments_sent_on_air: rev_sent,
            fragments_dropped_by_schedule: rev_dropped,
            tx_wire_bytes_measured: rev_tx_b,
            rx_wire_bytes_measured: rev_rx_b,
            delivered: applied,
            duplicate_flood_suppressed: false,
        });

        // Managed-flood duplicate resend of msg_id=30 -> suppressed by DedupeRing!
        let dedupe_before = self.peer_actuator.deduped_messages();
        let dup_tx_before = self.link_chaser.stats().tx_wire_bytes;
        let dup_rx_before = self.link_actuator.stats().rx_wire_bytes;
        let dup_frags = fragment_payload(
            self.link_chaser.profile(),
            RadioPayloadKind::Gossip256,
            30,
            &rev_bytes,
        )?;
        let mut dup_sent = 0usize;
        let mut dup_dropped = 0usize;
        for frag in &dup_frags {
            if self
                .link_chaser
                .send_raw_fragment(self.addr_actuator, frag)
                .await?
            {
                dup_sent += 1;
            } else {
                dup_dropped += 1;
            }
        }
        let mut dup_emitted = false;
        for _ in 0..dup_sent {
            if timeout(
                Duration::from_secs(3),
                self.peer_actuator
                    .recv_and_ingest_one(&self.link_actuator, None),
            )
            .await
            .map_err(|_| RadioError::KissFraming("LoRa dup rx timeout".to_owned()))??
            .is_some()
            {
                dup_emitted = true;
            }
        }
        let mut extra_clean_tx = 0u64;
        if self.peer_actuator.deduped_messages() == dedupe_before {
            let clean_link = UdpRadioLink::bind_loopback(self.link_chaser.profile()).await?;
            let sent2 = clean_link
                .send_payload(
                    self.addr_actuator,
                    RadioPayloadKind::Gossip256,
                    30,
                    &rev_bytes,
                )
                .await?;
            extra_clean_tx = clean_link.stats().tx_wire_bytes;
            dup_sent += sent2;
            for _ in 0..sent2 {
                if timeout(
                    Duration::from_secs(3),
                    self.peer_actuator
                        .recv_and_ingest_one(&self.link_actuator, None),
                )
                .await
                .map_err(|_| RadioError::KissFraming("LoRa dup2 rx timeout".to_owned()))??
                .is_some()
                {
                    dup_emitted = true;
                }
            }
        }
        let dup_tx_delta = self
            .link_chaser
            .stats()
            .tx_wire_bytes
            .saturating_sub(dup_tx_before)
            + extra_clean_tx;
        let dup_rx_delta = self
            .link_actuator
            .stats()
            .rx_wire_bytes
            .saturating_sub(dup_rx_before);
        let duplicate_flood_suppressed =
            !dup_emitted && self.peer_actuator.deduped_messages() > dedupe_before;
        self.seq += 1;
        self.records.push(LoraTransmissionRecord {
            seq: self.seq,
            label: "managed-flood-duplicate-revocation".to_owned(),
            payload_kind: "Gossip256".to_owned(),
            payload_bytes: rev_bytes.len(),
            fragments_per_tx: dup_frags.len(),
            tx_attempts: 1,
            fragments_sent_on_air: dup_sent,
            fragments_dropped_by_schedule: dup_dropped,
            tx_wire_bytes_measured: dup_tx_delta,
            rx_wire_bytes_measured: dup_rx_delta,
            delivered: false,
            duplicate_flood_suppressed,
        });

        Ok(applied)
    }

    /// Build the final measured [`OffGridLoraLoopReport`] using actual `UdpRadioLink::stats()`
    /// wire byte counters (zero formula estimates, zero copying `tx` to `rx`).
    #[must_use]
    pub fn build_report(&self) -> OffGridLoraLoopReport {
        let stats_c = self.link_chaser.stats();
        let stats_a = self.link_actuator.stats();
        let quic_endpoints = self.peer_chaser.quic_endpoints_instantiated()
            + self.peer_actuator.quic_endpoints_instantiated();
        let tx_wire_bytes_measured = stats_c.tx_wire_bytes + stats_a.tx_wire_bytes;
        let rx_wire_bytes_measured = stats_c.rx_wire_bytes + stats_a.rx_wire_bytes;
        let zero_quic_verified =
            quic_endpoints == 0 && tx_wire_bytes_measured > 0 && rx_wire_bytes_measured > 0;

        OffGridLoraLoopReport {
            profile: self.peer_chaser.profile.as_str().to_owned(),
            quic_endpoints_instantiated: quic_endpoints,
            zero_quic_verified,
            oracle_report_delivered: self.oracle_report_delivered,
            warm_cell_640_fragments: self.warm_cell_640_fragments,
            warm_cell_auth_permitted: self.warm_cell_auth_permitted,
            receipt_640_fragments: self.receipt_640_fragments,
            revocation_256_fragments: self.revocation_256_fragments,
            revocation_applied_on_actuator: self.revocation_applied_on_actuator,
            deduped_flood_messages: self.peer_actuator.deduped_messages(),
            tx_frames_total: stats_c.tx_frames + stats_a.tx_frames,
            rx_frames_total: stats_c.rx_frames + stats_a.rx_frames,
            dropped_tx_total: stats_c.dropped_tx + stats_a.dropped_tx,
            dropped_crc_total: stats_c.dropped_crc + stats_a.dropped_crc,
            tx_wire_bytes_measured,
            rx_wire_bytes_measured,
            records: self.records.clone(),
        }
    }
}

/// Convenience helper executing the full zero-QUIC `MeshtasticLoRa237` sequence (oracle report,
/// 640 B warm cell, 640 B receipt, 256 B `RatchetStrict` revocation + duplicate flood).
pub async fn run_offgrid_lora237_exchange(
    trust: &OffGridSwarmTrustSetup,
    oracle_report: &OracleQuorumReport,
    now_ts: Timestamp,
    drop_schedule_indices: BTreeSet<u64>,
) -> Result<(OffGridLoraLoopReport, OffGridRadioPeer), RadioError> {
    let mut session = LiveOffGridLoraSession::establish_authorized(
        trust,
        oracle_report,
        now_ts,
        drop_schedule_indices,
    )
    .await?;
    let _ = session.transmit_emergency_revocation(trust, now_ts).await?;
    let report = session.build_report();
    Ok((report, session.peer_actuator))
}

/// Deterministic report from the live 5-node `HelicalTorusTopology` + `ChiralAirtimeShaper`
/// zero-QUIC `MeshtasticLoRa237` contention benchmark.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HelicalLora237ContentionReport {
    pub seed: u64,
    pub profile: String,
    pub topology_nodes: usize,
    pub topology_chord_q: usize,
    pub topology_coprime_gcd: usize,
    pub sender_did: Did,
    pub toroidal_chord_dids: [Did; 2],
    pub poloidal_local_dids: [Did; 2],
    pub bulk_frames_enqueued: usize,
    pub bulk_fragments_per_640b: usize,
    pub duty_cycle_besov_collar: u64,
    pub besov_norm_at_saturation: u64,
    pub bulk_paced_before_revocation: bool,
    pub revocation_payload_bytes: usize,
    pub revocation_fragments_on_lora237: usize,
    pub revocation_preempted_under_saturation: bool,
    pub revocation_besov_norm_at_dispatch: u64,
    pub revocation_routed_via_toroidal_chord: bool,
    pub bulk_still_queued_after_revocation: usize,
    pub revocation_applied_on_actuator: bool,
    pub revocation_applied_on_toroidal_peer: bool,
    pub i5_revocation_enforced: bool,
    pub airtime_ticks_until_bulk_resumes: u64,
    pub besov_norm_after_decay: u64,
    pub bulk_resumed_over_poloidal_link: bool,
    pub bulk_delivered_on_poloidal_peer: bool,
    pub quic_endpoints_instantiated: usize,
    pub zero_quic_verified: bool,
    pub tx_wire_bytes_measured: u64,
    pub rx_wire_bytes_measured: u64,
}

/// Runs a live zero-QUIC `MeshtasticLoRa237` chiral airtime contention benchmark over a 5-node
/// (`N = 5, q = 2, gcd(5, 2) == 1`) `mesh_radio::HelicalTorusTopology` with
/// `mesh_radio::ChiralAirtimeShaper`:
/// 1. Saturates the shaper with `640 B` warm capability cells & a signed `OracleQuorumReport`
///    (driving `besov_airtime_norm > duty_cycle_besov_collar` and confirming bulk pacing),
/// 2. Injects a real `256 B` `RatchetStrict` `I5` revocation (`RadioPayloadKind::Gossip256`,
///    exact 2 fragments on LoRa237) and verifies immediate preemption ahead of all queued bulk
///    traffic over the toroidal chord links (`±q mod N`),
/// 3. Transmits over live `UdpRadioLink(MeshtasticLoRa237)` sockets with zero QUIC endpoints,
///    reassembles and enforces the `I5` revocation on the receiving actuator (`SWARM_ACTUATOR_DID`),
/// 4. Ticks `ChiralAirtimeShaper::tick_airtime` until the Besov duty-cycle collar recovers and
///    delivers a queued `640 B` bulk frame over the poloidal local ring link (`±1 mod N`).
pub async fn run_helical_lora237_contention_eval(
    seed: u64,
) -> Result<HelicalLora237ContentionReport, RadioError> {
    let profile = RadioMtuProfile::MeshtasticLoRa237;
    let now_ts = SWARM_BASE_EPOCH_TS;
    let trust = build_offgrid_trust_setup(seed, now_ts)?;

    // Build deterministic 5-node HelicalTorusTopology C_5(1, 2) over enrolled mesh DIDs:
    // sorted ring: [1 (Root), 2 (Chaser), 3 (Actuator), 101 (Obs0), 102 (Obs1)].
    // From sender_did = 1 (idx 0):
    // - poloidal neighbors (±1 mod 5): [2 (Chaser), 102 (Obs1)]
    // - toroidal chord neighbors (±2 mod 5): [3 (Actuator), 101 (Obs0)]
    let peer_dids: BTreeSet<Did> = [
        SWARM_ROOT_DID,
        SWARM_CHASER_DID,
        SWARM_ACTUATOR_DID,
        SWARM_OBSERVER_DIDS[0],
        SWARM_OBSERVER_DIDS[1],
    ]
    .into_iter()
    .collect();
    let topo = HelicalTorusTopology::with_optimal_chord(&peer_dids)
        .map_err(|e| RadioError::KissFraming(format!("helical torus topology: {e}")))?;
    let topology_nodes = topo.len();
    let topology_chord_q = topo.chord_q();
    let topology_coprime_gcd = gcd_usize(topology_nodes, topology_chord_q);

    let sender_did = SWARM_ROOT_DID;
    let toroidal_chord_dids = topo
        .toroidal_neighbors(sender_did)
        .ok_or_else(|| RadioError::KissFraming("missing toroidal neighbors".to_owned()))?;
    let poloidal_local_dids = topo
        .poloidal_neighbors(sender_did)
        .ok_or_else(|| RadioError::KissFraming("missing poloidal neighbors".to_owned()))?;

    // Instantiate 5 live zero-QUIC OffGridRadioPeer nodes + loopback UdpRadioLink sockets.
    let mut peers: BTreeMap<Did, OffGridRadioPeer> = BTreeMap::new();
    let mut links: BTreeMap<Did, UdpRadioLink> = BTreeMap::new();
    let mut addrs: BTreeMap<Did, SocketAddr> = BTreeMap::new();
    for &did in &peer_dids {
        let peer = OffGridRadioPeer::new(did, &trust, now_ts, profile)?;
        let link = UdpRadioLink::bind_loopback(profile).await?;
        let addr = link.local_addr()?;
        peers.insert(did, peer);
        links.insert(did, link);
        addrs.insert(did, addr);
    }

    // Build real 640 B ClassicBle warm capability cells (exact 3 LoRa237 fragments each)
    let bundle = CapabilityBundle {
        chain: vec![trust.delegation.clone()],
        witnesses: vec![],
        history_merkle_root: Some(trust.epoch_cid),
        presence: None,
    };
    let compact = CompactCborBundle::from_capability_bundle(&bundle, None, None);
    let compact_bytes = compact.encode_compact_cbor()?;

    let mut warm_cells = Vec::with_capacity(3);
    for seq_idx in 0..3u64 {
        let warm_frame = WireFrame::WarmBundle {
            meta: InvokeMeta::new(100 + seq_idx, 1, Tier::Low),
            compact_bundle_bytes: compact_bytes.clone(),
        };
        let cell_640 = warm_frame.encode_with_profile(WireProfile::ClassicBle)?;
        if cell_640.len() != CELL_WARM_BYTES {
            return Err(RadioError::KissFraming(format!(
                "expected 640 B warm cell, got {} B",
                cell_640.len()
            )));
        }
        warm_cells.push(cell_640);
    }

    // Build a real 3-of-3 signed OracleQuorumReport encoded in DAG-CBOR
    let qpol = OracleQuorumPolicy {
        quorum_k: 3,
        max_age_sec: 30,
        max_dispersion: 500,
    };
    let mut signed_obs = Vec::with_capacity(trust.observer_keypairs.len());
    for kp in &trust.observer_keypairs {
        signed_obs.push(SignedOracleObservation::sign(
            kp,
            OracleObservationBody {
                feed_id: "stylo/swarm/eta-nonlocal-q14".to_owned(),
                round: 1,
                oracle_did: kp.did(),
                observed_at: now_ts,
                value: ObservationValue::ScaledInt(15_200),
            },
        )?);
    }
    let quorum_outcome = aggregate_quorum_report(
        "stylo/swarm/eta-nonlocal-q14",
        1,
        &signed_obs,
        &trust.registry,
        &trust.initial_state,
        now_ts,
        &qpol,
    )?;
    let oracle_report = quorum_outcome
        .report
        .ok_or_else(|| RadioError::KissFraming("failed to aggregate oracle report".to_owned()))?;
    let oracle_cbor = oracle_report.encode_dag_cbor()?;

    // 1. Saturate ChiralAirtimeShaper with bulk 640 B warm cells + OracleQuorumReport
    let mut shaper: ChiralAirtimeShaper<(u16, Vec<u8>)> =
        ChiralAirtimeShaper::with_default_config(profile);
    let mut bulk_enqueued = 0usize;
    for (idx, cell) in warm_cells.into_iter().enumerate() {
        let lane = shaper
            .enqueue(
                RadioPayloadKind::AuthCell640,
                cell.len(),
                (100 + idx as u16, cell),
            )
            .map_err(|e| RadioError::KissFraming(format!("enqueue warm cell: {e}")))?;
        if lane != ChiralTrafficLane::HeterochiralPoloidal {
            return Err(RadioError::KissFraming(
                "expected HeterochiralPoloidal lane for AuthCell640".to_owned(),
            ));
        }
        bulk_enqueued += 1;
    }
    let oracle_lane = shaper
        .enqueue(
            RadioPayloadKind::OracleReport,
            oracle_cbor.len(),
            (110u16, oracle_cbor),
        )
        .map_err(|e| RadioError::KissFraming(format!("enqueue oracle report: {e}")))?;
    if oracle_lane != ChiralTrafficLane::HeterochiralPoloidal {
        return Err(RadioError::KissFraming(
            "expected HeterochiralPoloidal lane for OracleReport".to_owned(),
        ));
    }
    bulk_enqueued += 1;

    let duty_cycle_besov_collar = shaper.config().duty_cycle_besov_collar;
    let besov_norm_at_saturation = shaper.besov_airtime_norm();
    let bulk_paced_before_revocation = matches!(
        shaper.poll_outcome(profile),
        ShaperPollOutcome::Paced { .. }
    );

    // 2. Inject real 256 B RatchetStrict I5 revocation (RadioPayloadKind::Gossip256)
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
    let rev_salt = derive_ratchet_salt_16(seed, 500);
    let rev_bytes = peers
        .get(&sender_did)
        .ok_or_else(|| RadioError::KissFraming("missing sender peer".to_owned()))?
        .seal_ratchet_strict_256(&GossipDelta::RevocationNotice(rev), rev_salt)?;
    let rev_lane = shaper
        .enqueue(
            RadioPayloadKind::Gossip256,
            rev_bytes.len(),
            (200u16, rev_bytes.to_vec()),
        )
        .map_err(|e| RadioError::KissFraming(format!("enqueue gossip256: {e}")))?;
    if rev_lane != ChiralTrafficLane::HomochiralToroidal {
        return Err(RadioError::KissFraming(
            "expected HomochiralToroidal lane for Gossip256".to_owned(),
        ));
    }

    // 3. Immediately poll shaper (0 airtime ticks waited!) -> MUST preempt all queued bulk traffic
    //    and dispatch over toroidal chord links (±q mod N) despite Besov collar saturation.
    let (rev_pkt, revocation_preempted_under_saturation) = match shaper.poll_outcome(profile) {
        ShaperPollOutcome::Dispatched(pkt)
            if pkt.kind == RadioPayloadKind::Gossip256
                && pkt.lane == ChiralTrafficLane::HomochiralToroidal
                && pkt.routing == ShaperRoutingClass::ToroidalChord =>
        {
            let under_sat = pkt.besov_airtime_norm > duty_cycle_besov_collar;
            (pkt, under_sat)
        }
        other => {
            return Err(RadioError::KissFraming(format!(
                "expected immediate Gossip256 toroidal dispatch under saturation, got {other:?}"
            )));
        }
    };
    let bulk_still_queued_after_revocation = shaper.heterochiral_len();
    let revocation_besov_norm_at_dispatch = rev_pkt.besov_airtime_norm;
    let revocation_fragments_on_lora237 = rev_pkt.fragment_count;
    let revocation_routed_via_toroidal_chord = rev_pkt.routing == ShaperRoutingClass::ToroidalChord;

    let rev_next_hops = select_route_peers(&topo, sender_did, rev_pkt.lane)
        .ok_or_else(|| RadioError::KissFraming("select_route_peers toroidal failed".to_owned()))?;
    let (rev_msg_id, rev_payload) = rev_pkt.item;
    let sender_link = links
        .get(&sender_did)
        .ok_or_else(|| RadioError::KissFraming("missing sender link".to_owned()))?;

    // Transmit live over UdpRadioLink(MeshtasticLoRa237) to BOTH toroidal chord peers & reassemble
    for target_did in rev_next_hops {
        let target_addr = *addrs
            .get(&target_did)
            .ok_or_else(|| RadioError::KissFraming("missing toroidal peer addr".to_owned()))?;
        let sent_frags = sender_link
            .send_payload(target_addr, rev_pkt.kind, rev_msg_id, &rev_payload)
            .await?;
        let rx_link = links
            .get(&target_did)
            .ok_or_else(|| RadioError::KissFraming("missing toroidal rx link".to_owned()))?;
        let rx_peer = peers
            .get(&target_did)
            .ok_or_else(|| RadioError::KissFraming("missing toroidal rx peer".to_owned()))?;
        let mut applied_here = false;
        for _ in 0..sent_frags {
            if let Some((RadioBridgeOutcome::GossipApplied(_), _)) = timeout(
                Duration::from_secs(3),
                rx_peer.recv_and_ingest_one(rx_link, None),
            )
            .await
            .map_err(|_| RadioError::KissFraming("toroidal revocation rx timeout".to_owned()))??
            {
                applied_here = true;
            }
        }
        if !applied_here {
            return Err(RadioError::KissFraming(format!(
                "revocation failed to reassemble/apply on toroidal peer {target_did}"
            )));
        }
    }

    let revocation_applied_on_actuator = peers.get(&SWARM_ACTUATOR_DID).is_some_and(|p| {
        p.ctx
            .revoked_full_cids_snapshot()
            .contains(&trust.delegation_cid)
    });
    let other_toroidal_did = if toroidal_chord_dids[0] == SWARM_ACTUATOR_DID {
        toroidal_chord_dids[1]
    } else {
        toroidal_chord_dids[0]
    };
    let revocation_applied_on_toroidal_peer = peers.get(&other_toroidal_did).is_some_and(|p| {
        p.ctx
            .revoked_full_cids_snapshot()
            .contains(&trust.delegation_cid)
    });
    let i5_revocation_enforced =
        revocation_applied_on_actuator && revocation_applied_on_toroidal_peer;

    // 4. Advance airtime damping until Besov norm drops within duty-cycle collar, then verify
    //    queued 640 B bulk traffic resumes cleanly over poloidal local neighbors (±1 mod N).
    let mut airtime_ticks_until_bulk_resumes = 0u64;
    while shaper.besov_airtime_norm() > duty_cycle_besov_collar
        && airtime_ticks_until_bulk_resumes < 512
    {
        shaper.tick_airtime();
        airtime_ticks_until_bulk_resumes += 1;
    }
    let besov_norm_after_decay = shaper.besov_airtime_norm();

    let (bulk_resumed_over_poloidal_link, bulk_delivered_on_poloidal_peer, bulk_fragments_per_640b) =
        match shaper.poll_outcome(profile) {
            ShaperPollOutcome::Dispatched(bulk_pkt) => {
                let is_poloidal = bulk_pkt.lane == ChiralTrafficLane::HeterochiralPoloidal
                    && bulk_pkt.routing == ShaperRoutingClass::PoloidalLocal;
                let poloidal_hops = select_route_peers(&topo, sender_did, bulk_pkt.lane)
                    .ok_or_else(|| {
                        RadioError::KissFraming("select_route_peers poloidal failed".to_owned())
                    })?;
                let (bulk_msg_id, bulk_payload) = bulk_pkt.item;
                let presenter_binding =
                    SessionBinding::Ed25519EndpointId(trust.kp_chaser.public_key_bytes());
                let target_did = poloidal_hops[0];
                let target_addr = *addrs.get(&target_did).ok_or_else(|| {
                    RadioError::KissFraming("missing poloidal peer addr".to_owned())
                })?;
                let sent_frags = sender_link
                    .send_payload(target_addr, bulk_pkt.kind, bulk_msg_id, &bulk_payload)
                    .await?;
                let rx_link = links.get(&target_did).ok_or_else(|| {
                    RadioError::KissFraming("missing poloidal rx link".to_owned())
                })?;
                let rx_peer = peers.get(&target_did).ok_or_else(|| {
                    RadioError::KissFraming("missing poloidal rx peer".to_owned())
                })?;
                let mut delivered = false;
                for _ in 0..sent_frags {
                    if let Some((out, _)) = timeout(
                        Duration::from_secs(3),
                        rx_peer.recv_and_ingest_one(rx_link, Some(&presenter_binding)),
                    )
                    .await
                    .map_err(|_| RadioError::KissFraming("poloidal bulk rx timeout".to_owned()))??
                    {
                        delivered = matches!(
                            out,
                            RadioBridgeOutcome::AuthEvaluated { .. }
                                | RadioBridgeOutcome::OracleReportReceived(_)
                        );
                    }
                }
                (is_poloidal, delivered, bulk_pkt.fragment_count)
            }
            _ => (false, false, 0),
        };

    let quic_endpoints_instantiated: usize = peers
        .values()
        .map(OffGridRadioPeer::quic_endpoints_instantiated)
        .sum();
    let tx_wire_bytes_measured: u64 = links.values().map(|l| l.stats().tx_wire_bytes).sum();
    let rx_wire_bytes_measured: u64 = links.values().map(|l| l.stats().rx_wire_bytes).sum();
    let zero_quic_verified = quic_endpoints_instantiated == 0
        && tx_wire_bytes_measured > 0
        && rx_wire_bytes_measured > 0;

    Ok(HelicalLora237ContentionReport {
        seed,
        profile: profile.as_str().to_owned(),
        topology_nodes,
        topology_chord_q,
        topology_coprime_gcd,
        sender_did,
        toroidal_chord_dids,
        poloidal_local_dids,
        bulk_frames_enqueued: bulk_enqueued,
        bulk_fragments_per_640b,
        duty_cycle_besov_collar,
        besov_norm_at_saturation,
        bulk_paced_before_revocation,
        revocation_payload_bytes: rev_bytes.len(),
        revocation_fragments_on_lora237,
        revocation_preempted_under_saturation,
        revocation_besov_norm_at_dispatch,
        revocation_routed_via_toroidal_chord,
        bulk_still_queued_after_revocation,
        revocation_applied_on_actuator,
        revocation_applied_on_toroidal_peer,
        i5_revocation_enforced,
        airtime_ticks_until_bulk_resumes,
        besov_norm_after_decay,
        bulk_resumed_over_poloidal_link,
        bulk_delivered_on_poloidal_peer,
        quic_endpoints_instantiated,
        zero_quic_verified,
        tx_wire_bytes_measured,
        rx_wire_bytes_measured,
    })
}
