//! 5-node Sovereign LOB Sentinel E2E orchestrator & deterministic benchmark:
//! - 5 venue observer nodes (`OracleHandler` over pooled Iroh QUIC `DAEMON_ORACLE_ALPN`)
//!   wrapping 64B-aligned `LOBStateArena` (`254,720 B`) providers.
//! - `K-of-N` (`3-of-5`) Byzantine-tolerant `OracleQuorumReport` aggregation (`mesh-oracle`).
//! - Predatory ask-layering spoofing (`OFI_raw = -20,000` vs positive `OFI_purified`) + 1-tick
//!   Morse glitch rejection + single-venue Byzantine outlier tolerance with zero false preemption.
//! - Structural `STEP_MANEUVER` liquidity sweep emitting an exact `256 B` `RatchetStrict`
//!   revocation over BOTH pooled QUIC (`mesh-iroh` `QuicConnectionPool`) AND `Reticulum500`
//!   KISS radio (`mesh-radio` `UdpRadioLink` + `RadioMeshBridge`), preempting in-flight
//!   `mesh-guard` execution leases (`I5`) in `< 1 ms` and sealing a verified `DMR1`
//!   `CausalReceiptJournal`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use aegis_triad_bridge::{L3Event, LOB_ARENA_BYTES, LobAction, LobSide, MorseRegime};
use iroh::address_lookup::MemoryLookup;
use iroh::endpoint::Connection;
use iroh::protocol::{AcceptError, ProtocolHandler, Router};
use iroh::{Endpoint, EndpointAddr, SecretKey};
use mesh_guard::{
    CausalReceiptJournal, GuardError, GuardedToolSpec, JournalVerificationReport, LeaseRequest,
    LocalToolGuardrail, PendingReceipt, ReceiptOutcomeKind, SessionBudgetPolicy,
    SessionLeaseLedger, StaticToolRegistry, canonical_json_cid,
};
use mesh_iroh::enrollment::{DeviceRole, RootTrustManifest, VerifiedTrustManifest};
use mesh_iroh::gossip::{GossipDelta, GossipKeyMode};
use mesh_iroh::pool::QuicConnectionPool;
use mesh_iroh::transport::{TransportMode, bind_offline_endpoint};
use mesh_iroh::wire::{InvokeMeta, compute_intent_challenge_cid};
use mesh_iroh::witness::VirtualClock;
use mesh_iroh::{
    AuthPolicyMode, DaemonNode, DaemonNodeConfig, PqEnforcementPolicy, SessionBinding,
};
use mesh_oracle::{
    DAEMON_ORACLE_ALPN, ObservationProvider, OracleError, OracleHandler, OracleQuorumPolicy,
    OracleQuorumReport, collect_oracle_quorum,
};
use mesh_radio::{
    RadioBridgeOutcome, RadioError, RadioMeshBridge, RadioMtuProfile, RadioPayloadKind,
    UdpRadioLink,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sim_core::{
    CapabilityBundle, Cid, DEFAULT_RECOVERY_DELAY_EPOCHS, DEFAULT_VETO_COOLDOWN_EPOCHS,
    DOMAIN_EPOCH, DaemonKeypair, DecisionKind, DelegationBody, DenyReason, Did, EpochHeader, Hash,
    NodeState, NumericBound, ParamSchema, RevocationBody, ScopeEntry, Sig, SignedDelegation,
    SignedRevocation, SignedUserPresenceAttestation, SignedWitnessReceipt, Tier, Timestamp,
    UserPresenceBody, WitnessReceiptBody, blake3_cid, compute_successor_commitment,
    epoch_payload_hash,
};
use thiserror::Error;
use tokio::sync::{oneshot, watch};
use tokio::time::timeout;

use crate::policy::{
    LobPolicyError, PolicyRefinementProof, load_exec_policy, verify_sovereign_lob_refinement,
};
use crate::provider::{
    BESOV_COLLAR_MAX_Q16, LobTriadObservationProvider, feed_besov_peak_q16,
    feed_cascade_chirality_q16, feed_micro_price_e4, feed_morse_regime, feed_ofi_purified_i64,
};

/// ALPN for pooled QUIC `256 B` `RatchetStrict` revocation push from Sentinel to Execution Guard.
pub const DAEMON_LOB_REVOCATION_ALPN: &[u8] = b"/sneed-daemon/lob-ratchet-rev/1";

/// Exact byte length of a `RatchetStrict` `BlindedGossipEnvelope` revocation cell.
pub const RATCHET_REVOCATION_BYTES: usize = 256;

/// Target preemption latency SLA in microseconds (`1,000 us == 1 ms`).
pub const PREEMPTION_SLA_US: u64 = 1_000;

/// Canonical virtual clock timestamp (`2026-01-01T14:00:00Z`, `hourUtc = 14`).
pub const BENCHMARK_NOW_TS: Timestamp = 1_767_276_000;

/// Default market symbol traded and observed by the 5-node Sovereign LOB Sentinel.
pub const DEFAULT_SYMBOL: &str = "btc-usd";

/// Guarded execution tool name referenced by `sovereign_lob_exec.cedar`.
pub const LOB_EXECUTE_TOOL: &str = "lob.execute_order";

const ROOT_DID: Did = 1;
const PRESENTER_DID: Did = 2;
const AUTH_DID: Did = 3;
const SENTINEL_DID: Did = 10;
const GUARD_QUIC_DID: Did = 20;
const GUARD_RADIO_DID: Did = 21;
const VENUE_DIDS: [Did; 5] = [101, 102, 103, 104, 105];

const LOB_SCOPE_ACTION: u64 = 42;
const LOB_RESOURCE_MASK: u64 = 0x00FF;

const WIRE_CMD_PING: u8 = 0x00;
const WIRE_CMD_REVOCATION_256: u8 = 0x01;
const WIRE_ACK_OK: u8 = 0x02;
const WIRE_ACK_ERR: u8 = 0xFF;

/// Errors returned by the 5-node Sovereign LOB Sentinel orchestrator.
#[derive(Debug, Error)]
pub enum SentinelError {
    #[error("policy error: {0}")]
    Policy(#[from] LobPolicyError),
    #[error("triad bridge error: {0}")]
    Bridge(#[from] aegis_triad_bridge::BridgeError),
    #[error("oracle error: {0}")]
    Oracle(#[from] OracleError),
    #[error("guard error: {0}")]
    Guard(#[from] GuardError),
    #[error("radio error: {0}")]
    Radio(#[from] RadioError),
    #[error("daemon node error: {0}")]
    Node(#[from] mesh_iroh::NodeError),
    #[error("gossip error: {0}")]
    Gossip(#[from] mesh_iroh::gossip::GossipError),
    #[error("crypto error: {0}")]
    Crypto(#[from] sim_core::CryptoError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("CSV error: {0}")]
    Csv(#[from] csv::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("sentinel orchestration error: {0}")]
    Protocol(String),
}

/// Configuration for running the 5-node Sovereign LOB Sentinel benchmark.
#[derive(Debug, Clone)]
pub struct SentinelConfig {
    pub seed: u64,
    pub symbol: String,
    pub out_dir: PathBuf,
    pub exec_policy_path: Option<PathBuf>,
    pub tightened_policy_path: Option<PathBuf>,
    pub require_cvc5: bool,
}

impl SentinelConfig {
    /// Construct a deterministic configuration for `seed` and `out_dir`.
    #[must_use]
    pub fn new(seed: u64, out_dir: impl Into<PathBuf>) -> Self {
        Self {
            seed,
            symbol: DEFAULT_SYMBOL.to_owned(),
            out_dir: out_dir.into(),
            exec_policy_path: None,
            tightened_policy_path: None,
            require_cvc5: false,
        }
    }
}

/// Deterministic checkpoint row exported to `ticks.csv` and embedded in `telemetry.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SentinelTickRow {
    pub phase: String,
    pub round: u64,
    pub venue_count: usize,
    pub quorum_signers: usize,
    pub micro_price_e4: i64,
    pub ofi_raw_i64: i64,
    pub ofi_purified_i64: i64,
    pub morse_regime: i64,
    pub guardrail_decision: String,
    pub preempted: bool,
}

/// Deterministic Phase 1 (nominal book) summary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Phase1NominalMetrics {
    pub micro_price_e4: i64,
    pub ofi_purified_i64: i64,
    pub morse_regime: i64,
    pub signer_dids: Vec<Did>,
    pub guardrail_decision: String,
    pub executed_orders: u64,
}

/// Deterministic Phase 2 (predatory spoofing + L3-driven 1-tick Morse glitch + Byzantine venue) summary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Phase2SpoofGlitchMetrics {
    pub honest_ofi_raw_i64: i64,
    pub honest_ofi_purified_i64: i64,
    pub quorum_ofi_purified_i64: i64,
    pub quorum_micro_price_e4_pending: i64,
    pub quorum_micro_price_e4_after_glitch: i64,
    pub quorum_morse_regime_pending: i64,
    pub quorum_morse_regime_after_glitch: i64,
    pub clock_quarantined_levels: usize,
    pub nope_causal_levels: usize,
    pub byzantine_venue_did: Did,
    pub byzantine_outlier_excluded: bool,
    /// `true` when the 1-tick Morse glitch was driven end-to-end through L3 book events (`Add` + `Cancel`).
    pub l3_glitch_driven: bool,
    /// `true` when live QUIC and `Reticulum500` preemption watchers were armed throughout Phase 2.
    pub phase2_watchers_armed: bool,
    /// Observed count of preemption watcher triggers recorded during Phase 2 while watchers were armed.
    pub false_preemptions: u64,
    pub guardrail_decision: String,
}

/// Deterministic Phase 3 (true `STEP_MANEUVER` liquidity sweep + dual-path `I5` revocation).
///
/// Explicitly distinguishes orchestrator-level watcher cancellation of staged execution tasks
/// (`*_orchestrator_watcher_cancelled`, since `mesh_guard::SessionLeaseLedger` is a pre-commit
/// affine reservation ledger without a mid-flight cancel API) from cryptographic `DaemonNode`
/// `I5` revocation state enforcement (`*_daemon_node_revoked`, `*_post_revocation_deny_reason`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Phase3FlashCrashMetrics {
    pub quorum_morse_regime: i64,
    pub quorum_micro_price_e4: i64,
    pub revocation_envelope_bytes: usize,
    pub revoked_delegation_cid_hex: String,
    pub revocation_cid_hex: String,
    pub quic_pool_reused: bool,
    /// Orchestrator-level staged execution watcher cancelled after verifying `guard_quic` revocation state.
    pub quic_orchestrator_watcher_cancelled: bool,
    /// Cryptographic `DaemonNode` `I5` revocation state confirmed on `guard_quic`.
    pub quic_daemon_node_revoked: bool,
    pub quic_post_revocation_deny_reason: String,
    pub reticulum500_fragments: usize,
    pub reticulum500_deduped_messages: u64,
    /// Orchestrator-level staged execution watcher cancelled after verifying `guard_radio` revocation state.
    pub radio_orchestrator_watcher_cancelled: bool,
    /// Cryptographic `DaemonNode` `I5` revocation state confirmed on `guard_radio`.
    pub radio_daemon_node_revoked: bool,
    pub radio_post_revocation_deny_reason: String,
    pub preemption_sla_us: u64,
}

/// Deterministic `DMR1` `CausalReceiptJournal` verification summary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Dmr1VerificationMetrics {
    pub entry_count: u64,
    pub tip_seq: u64,
    pub tip_chain_hash_hex: String,
    pub torn_tail_bytes: usize,
    pub verified: bool,
}

/// 100% deterministic JSON telemetry artifact serialized to `<out>/telemetry.json`.
///
/// Contains strictly seed-determined outputs (zero wall-clock jitter), ensuring byte-for-byte
/// identical outputs across repeated runs and build profiles with the same `--seed`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SentinelDeterministicTelemetry {
    pub version: String,
    pub seed: u64,
    pub symbol: String,
    pub venue_count: usize,
    pub quorum_k: usize,
    pub lob_arena_bytes: usize,
    pub lob_arena_all_64b_aligned: bool,
    pub policy_refinement: PolicyRefinementProof,
    pub phase1_nominal: Phase1NominalMetrics,
    pub phase2_spoof_glitch: Phase2SpoofGlitchMetrics,
    pub phase3_flash_crash: Phase3FlashCrashMetrics,
    pub dmr1_journal: Dmr1VerificationMetrics,
    pub ticks: Vec<SentinelTickRow>,
}

/// Live wall-clock benchmark measurements returned in-memory (printed by CLI, asserted by tests,
/// kept out of deterministic file artifacts so repeated runs stay byte-identical).
///
/// Reports BOTH transport dispatch-to-watcher-wakeup latency AND full Ed25519 sign + `RatchetStrict`
/// seal + transport dispatch-to-watcher-wakeup latency so sealing overhead is never hidden.
/// The `< 1 ms` (`< 1,000 us`) SLA applies to optimized `--release` builds; unoptimized debug
/// builds execute pure-Rust `curve25519-dalek` verification ~20x slower (~10–12 ms).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LiveBenchmarkTimings {
    /// Time spent signing `SignedRevocation` and sealing the `256 B` `RatchetStrict` envelope.
    pub sign_and_seal_latency_us: u64,
    /// Pooled QUIC transport dispatch -> guard ingest -> orchestrator watcher wakeup latency.
    pub quic_dispatch_to_wakeup_us: u64,
    /// `Reticulum500` KISS radio dispatch -> guard ingest -> orchestrator watcher wakeup latency.
    pub radio_dispatch_to_wakeup_us: u64,
    /// Max of pooled QUIC and `Reticulum500` dispatch-to-wakeup latencies.
    pub combined_dispatch_to_wakeup_us: u64,
    /// Full end-to-end sign + seal + pooled QUIC dispatch -> guard ingest -> watcher wakeup latency.
    pub quic_full_seal_and_dispatch_us: u64,
    /// Full end-to-end sign + seal + `Reticulum500` dispatch -> guard ingest -> watcher wakeup latency.
    pub radio_full_seal_and_dispatch_us: u64,
    /// Max of pooled QUIC and `Reticulum500` full sign+seal+dispatch-to-wakeup latencies.
    pub combined_full_seal_and_dispatch_us: u64,
    pub quic_dispatch_within_1ms: bool,
    pub radio_dispatch_within_1ms: bool,
    pub quic_full_within_1ms: bool,
    pub radio_full_within_1ms: bool,
    pub quic_pool_connect_count: u64,
    pub quic_pool_reuse_count: u64,
    pub total_l3_events_per_venue: u64,
}

fn encode_hex_32(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Complete result of executing [`run_five_node_sentinel_benchmark`].
#[derive(Debug, Clone)]
pub struct SentinelBenchmarkOutcome {
    pub telemetry: SentinelDeterministicTelemetry,
    pub timings: LiveBenchmarkTimings,
    pub telemetry_json_path: PathBuf,
    pub ticks_csv_path: PathBuf,
    pub receipts_dmr1_path: PathBuf,
}

/// Deterministic 32-byte key seed derived from `(benchmark_seed, did, salt)`.
#[must_use]
fn derive_key_seed(benchmark_seed: u64, did: Did, salt: u8) -> [u8; 32] {
    let mut input = [0u8; 25];
    input[..8].copy_from_slice(&benchmark_seed.to_le_bytes());
    input[8..16].copy_from_slice(&did.to_le_bytes());
    input[16] = salt;
    input[17..25].copy_from_slice(b"lob-snt!");
    *blake3::hash(&input).as_bytes()
}

/// Lightweight pooled-QUIC `ProtocolHandler` accepting `256 B` `RatchetStrict` revocation cells
/// and immediately preempting in-flight `mesh-guard` execution leases (`I5`).
#[derive(Clone)]
struct RatchetRevocationHandler {
    guard_node: Arc<DaemonNode>,
    preempt_tx: watch::Sender<Option<Cid>>,
}

impl std::fmt::Debug for RatchetRevocationHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RatchetRevocationHandler")
            .field("guard_did", &self.guard_node.did())
            .finish_non_exhaustive()
    }
}

impl ProtocolHandler for RatchetRevocationHandler {
    async fn accept(&self, conn: Connection) -> Result<(), AcceptError> {
        loop {
            let (mut send, mut recv) = match conn.accept_bi().await {
                Ok(streams) => streams,
                Err(_) => break,
            };
            let mut cmd = [0u8; 1];
            if recv.read_exact(&mut cmd).await.is_err() {
                break;
            }
            let ack = match cmd[0] {
                WIRE_CMD_PING => WIRE_ACK_OK,
                WIRE_CMD_REVOCATION_256 => {
                    let mut raw = [0u8; RATCHET_REVOCATION_BYTES];
                    if recv.read_exact(&mut raw).await.is_ok() {
                        match self.guard_node.ingest_raw_gossip_envelope(&raw) {
                            Ok(GossipDelta::RevocationNotice(rev)) => {
                                if let Some(cid) = rev.body.target_cid {
                                    let _ = self.preempt_tx.send(Some(cid));
                                }
                                WIRE_ACK_OK
                            }
                            Ok(_) => WIRE_ACK_OK,
                            Err(_) => WIRE_ACK_ERR,
                        }
                    } else {
                        WIRE_ACK_ERR
                    }
                }
                _ => WIRE_ACK_ERR,
            };
            let _ = send.write_all(&[ack]).await;
            let _ = send.finish();
        }
        Ok(())
    }
}

/// Send a 1-byte warmup ping over `pool` so the QUIC connection is pre-established in the pool.
async fn warmup_revocation_pool(
    endpoint: &Endpoint,
    pool: &QuicConnectionPool,
    target: EndpointAddr,
) -> Result<(), SentinelError> {
    let (_conn, mut send, mut recv) = pool
        .open_bi(endpoint, target, DAEMON_LOB_REVOCATION_ALPN)
        .await
        .map_err(|e| SentinelError::Protocol(format!("warmup open_bi failed: {e}")))?;
    send.write_all(&[WIRE_CMD_PING])
        .await
        .map_err(|e| SentinelError::Protocol(format!("warmup write failed: {e}")))?;
    let _ = send.finish();
    let mut ack = [0u8; 1];
    recv.read_exact(&mut ack)
        .await
        .map_err(|e| SentinelError::Protocol(format!("warmup read failed: {e}")))?;
    if ack[0] != WIRE_ACK_OK {
        return Err(SentinelError::Protocol(format!(
            "unexpected warmup ack 0x{:02x}",
            ack[0]
        )));
    }
    Ok(())
}

/// Push an exact `256 B` `RatchetStrict` revocation envelope over a pooled QUIC connection.
async fn push_revocation_pooled_quic(
    endpoint: &Endpoint,
    pool: &QuicConnectionPool,
    target: EndpointAddr,
    raw_256: &[u8; RATCHET_REVOCATION_BYTES],
) -> Result<(), SentinelError> {
    let (_conn, mut send, mut recv) = pool
        .open_bi(endpoint, target, DAEMON_LOB_REVOCATION_ALPN)
        .await
        .map_err(|e| SentinelError::Protocol(format!("revocation open_bi failed: {e}")))?;
    let mut frame = [0u8; 1 + RATCHET_REVOCATION_BYTES];
    frame[0] = WIRE_CMD_REVOCATION_256;
    frame[1..].copy_from_slice(raw_256);
    send.write_all(&frame)
        .await
        .map_err(|e| SentinelError::Protocol(format!("revocation write failed: {e}")))?;
    let _ = send.finish();
    let mut ack = [0u8; 1];
    recv.read_exact(&mut ack)
        .await
        .map_err(|e| SentinelError::Protocol(format!("revocation ack read failed: {e}")))?;
    if ack[0] != WIRE_ACK_OK {
        return Err(SentinelError::Protocol(format!(
            "guard rejected pooled QUIC revocation (ack=0x{:02x})",
            ack[0]
        )));
    }
    Ok(())
}

struct SentinelManifestFixture {
    kp_root: DaemonKeypair,
    kp_presenter: DaemonKeypair,
    manifest: VerifiedTrustManifest,
    base_state: NodeState,
    epoch_cid: Cid,
    seeds: BTreeMap<Did, [u8; 32]>,
}

/// Build the deterministic Sovereign LOB trust manifest and genesis `NodeState`.
fn build_sentinel_manifest(seed: u64) -> Result<SentinelManifestFixture, SentinelError> {
    let mut seeds = BTreeMap::new();
    for did in [
        ROOT_DID,
        PRESENTER_DID,
        AUTH_DID,
        SENTINEL_DID,
        GUARD_QUIC_DID,
        GUARD_RADIO_DID,
    ]
    .into_iter()
    .chain(VENUE_DIDS)
    {
        seeds.insert(did, derive_key_seed(seed, did, 0x11));
    }

    let kp_root = DaemonKeypair::from_seed(ROOT_DID, seeds[&ROOT_DID]);
    let kp_presenter = DaemonKeypair::from_seed(PRESENTER_DID, seeds[&PRESENTER_DID]);
    let kp_auth = DaemonKeypair::from_seed(AUTH_DID, seeds[&AUTH_DID]);
    let kp_sentinel = DaemonKeypair::from_seed(SENTINEL_DID, seeds[&SENTINEL_DID]);
    let kp_guard_quic = DaemonKeypair::from_seed(GUARD_QUIC_DID, seeds[&GUARD_QUIC_DID]);
    let kp_guard_radio = DaemonKeypair::from_seed(GUARD_RADIO_DID, seeds[&GUARD_RADIO_DID]);

    let kp_succ = DaemonKeypair::from_seed(ROOT_DID, derive_key_seed(seed, ROOT_DID, 0x99));
    let succ_comm = compute_successor_commitment(&kp_succ.public_key_bytes());
    let topic = b"did:daemon-mesh:sovereign-lob-sentinel:v2";
    let gossip_key =
        RootTrustManifest::derive_mesh_gossip_key(ROOT_DID, topic, &seed.to_le_bytes());

    let mut raw = RootTrustManifest::new(&kp_root, topic.to_vec(), gossip_key, succ_comm);
    for (did, kp, role) in [
        (PRESENTER_DID, &kp_presenter, DeviceRole::Presenter),
        (AUTH_DID, &kp_auth, DeviceRole::UserPresenceAuthenticator),
        (SENTINEL_DID, &kp_sentinel, DeviceRole::Actuator),
        (GUARD_QUIC_DID, &kp_guard_quic, DeviceRole::Actuator),
        (GUARD_RADIO_DID, &kp_guard_radio, DeviceRole::Actuator),
    ] {
        raw.enroll(
            &kp_root,
            did,
            kp.public_key_bytes(),
            [role],
            BENCHMARK_NOW_TS - 500,
        )
        .map_err(|e| SentinelError::Protocol(format!("enroll did {did}: {e}")))?;
    }

    for did in VENUE_DIDS {
        let kp_v = DaemonKeypair::from_seed(did, seeds[&did]);
        raw.enroll(
            &kp_root,
            did,
            kp_v.public_key_bytes(),
            [DeviceRole::ProximityWitness],
            BENCHMARK_NOW_TS - 500,
        )
        .map_err(|e| SentinelError::Protocol(format!("enroll venue did {did}: {e}")))?;
    }

    let manifest = raw
        .verify()
        .map_err(|e| SentinelError::Protocol(format!("verify manifest: {e}")))?;

    let epoch_cid = blake3_cid(DOMAIN_EPOCH, &seed.to_le_bytes());
    let mut genesis_epoch = EpochHeader {
        author: ROOT_DID,
        seq: 0,
        parents: Vec::new(),
        witness_countersigs: Vec::new(),
        timestamp: BENCHMARK_NOW_TS - 10,
        root_hash: Hash::from(epoch_cid),
        sig: Sig {
            signer: ROOT_DID,
            payload_hash: Hash::ZERO,
            tag: 1,
        },
    };
    genesis_epoch.sig.payload_hash = epoch_payload_hash(&genesis_epoch);

    let base_state = NodeState {
        local_clock: BENCHMARK_NOW_TS,
        revoked_cids: Vec::new(),
        revoked_dids: Vec::new(),
        trusted_witnesses: VENUE_DIDS.to_vec(),
        trusted_authenticators: Vec::new(),
        known_epochs: vec![genesis_epoch],
        equivocators: Vec::new(),
        quorum_k: 3,
        max_chain_depth: 4,
        radius_cm: 300,
        max_witness_age_sec: 30,
        max_presence_age_sec: 30,
        active_root_epoch: manifest.root_epoch(),
        active_manifest_hash: Hash::from(manifest.manifest_cid()),
        active_successor_commitment: Hash::from(succ_comm),
        root_equivocated: false,
        recovery_pending: false,
        recovery_start_epoch: 0,
        recovery_delay_epochs: DEFAULT_RECOVERY_DELAY_EPOCHS,
        current_checkpoint_epoch: 100,
        last_veto_epoch: None,
        veto_cooldown_epochs: DEFAULT_VETO_COOLDOWN_EPOCHS,
        known_root_manifests: Vec::new(),
    };

    Ok(SentinelManifestFixture {
        kp_root,
        kp_presenter,
        manifest,
        base_state,
        epoch_cid,
        seeds,
    })
}

/// Build the guarded `lob.execute_order` specification backed by `mesh-oracle` `3-of-5` quorum.
#[must_use]
pub fn build_lob_execute_tool_spec(
    symbol: &str,
    oracle_policy: OracleQuorumPolicy,
) -> GuardedToolSpec {
    let mut numeric_bounds = BTreeMap::new();
    numeric_bounds.insert(
        "amountCents".to_owned(),
        NumericBound {
            min: 1.0,
            max: 10_000_000.0,
        },
    );
    numeric_bounds.insert(
        "limitPriceE4".to_owned(),
        NumericBound {
            min: 1.0,
            max: 1_000_000_000.0,
        },
    );
    GuardedToolSpec {
        name: LOB_EXECUTE_TOOL.to_owned(),
        description: "Execute Sovereign LOB limit/market order under 3-of-5 purified oracle collar"
            .to_owned(),
        required_tier: Tier::High,
        scope_action: LOB_SCOPE_ACTION,
        resource_mask: LOB_RESOURCE_MASK,
        param_schema: ParamSchema {
            schema_id: "sovereign.lob.execute_order.v1".to_owned(),
            required_keys: vec![
                "symbol".to_owned(),
                "side".to_owned(),
                "amountCents".to_owned(),
                "limitPriceE4".to_owned(),
            ],
            numeric_bounds,
            allow_additional_properties: false,
        },
        requires_oracle_feed: Some(feed_micro_price_e4(symbol)),
        oracle_policy: Some(oracle_policy),
        amount_param_key: Some("amountCents".to_owned()),
    }
}

/// Deterministic Phase 1 L3 event stream: seeds deep standing book + 50 causal bid trades
/// (`H_nope` active, `morse_regime = Nominal`, `micro_price = 10025.0000`).
#[must_use]
pub fn build_phase1_nominal_events(seed: u64, venue_idx: usize) -> Vec<L3Event> {
    // Deterministic tiny venue skew (0..=1 volume units on standing ask) to exercise
    // multi-venue floor-median consensus while staying tightly clustered.
    let venue_skew = ((seed.wrapping_add(venue_idx as u64)) % 2) as u32;
    let mut events = Vec::with_capacity(104);

    // Standing top-of-book liquidity: Bid 10000 (vol 1000), Ask 10050 (vol 1000 + skew).
    events.push(L3Event {
        action: LobAction::Add,
        order_id: 1,
        side: LobSide::Bid,
        price: 10_000,
        volume: 1_000,
        timestamp_ns: 1_000_000,
    });
    events.push(L3Event {
        action: LobAction::Add,
        order_id: 2,
        side: LobSide::Ask,
        price: 10_050,
        volume: 1_000 + venue_skew,
        timestamp_ns: 1_100_000,
    });
    // Backstop bid liquidity far below (9600) & ask (9650 added during crash)
    events.push(L3Event {
        action: LobAction::Add,
        order_id: 3,
        side: LobSide::Bid,
        price: 9_600,
        volume: 1_000,
        timestamp_ns: 1_200_000,
    });
    // Seed Morse baseline stability across two causal timestamps.
    events.push(L3Event {
        action: LobAction::Add,
        order_id: 4,
        side: LobSide::Bid,
        price: 9_550,
        volume: 500,
        timestamp_ns: 2_000_000,
    });

    // 50 causal active trades at best bid (populates H_nope active execution graph).
    for i in 0..50u64 {
        let oid = 100 + i;
        let ts = 3_000_000 + i * 100_000;
        events.push(L3Event {
            action: LobAction::Add,
            order_id: oid,
            side: LobSide::Bid,
            price: 10_000,
            volume: 20,
            timestamp_ns: ts,
        });
        events.push(L3Event {
            action: LobAction::Execute,
            order_id: oid,
            side: LobSide::Bid,
            price: 10_000,
            volume: 20,
            timestamp_ns: ts + 50_000,
        });
    }

    events
}

/// Deterministic Phase 2 predatory ask-layering spoofing barrage (`100` cycles of
/// `ADD(ask, 10050, 200) -> CANCEL -> ADD`): drives `OFI_raw = -20,000` while `H_clock`
/// quarantine preserves positive `OFI_purified = +19,800`.
#[must_use]
pub fn build_phase2_spoofing_events() -> Vec<L3Event> {
    let mut events = Vec::with_capacity(300);
    for i in 0..100u64 {
        let ts = 10_000_000 + i * 10_000;
        events.push(L3Event {
            action: LobAction::Add,
            order_id: 500 + i,
            side: LobSide::Ask,
            price: 10_050,
            volume: 200,
            timestamp_ns: ts,
        });
        events.push(L3Event {
            action: LobAction::Cancel,
            order_id: 500 + i,
            side: LobSide::Ask,
            price: 10_050,
            volume: 200,
            timestamp_ns: ts + 2_000,
        });
        events.push(L3Event {
            action: LobAction::Add,
            order_id: 1_500 + i,
            side: LobSide::Ask,
            price: 10_050,
            volume: 200,
            timestamp_ns: ts + 4_000,
        });
    }
    events
}

/// Deterministic Phase 2 L3-driven 1-tick fat-finger quote glitch:
/// - Event 0: causal `ADD(Bid, oid=8001, price=10049, vol=500000)` jumps top-of-book
///   `micro_price` to `~10049.96` (`PendingImpulse(1)` while holding filtered `micro_price_e4`).
/// - Event 1: immediate `CANCEL(Bid, oid=8001, price=10049, vol=500000)` `1 us` later reverts
///   the book (`GlintRejected(3)`), leaving net `OFI_raw` and `OFI_purified` unchanged.
#[must_use]
pub fn build_phase2_l3_glitch_events() -> Vec<L3Event> {
    vec![
        L3Event {
            action: LobAction::Add,
            order_id: 8_001,
            side: LobSide::Bid,
            price: 10_049,
            volume: 500_000,
            timestamp_ns: 15_000_000,
        },
        L3Event {
            action: LobAction::Cancel,
            order_id: 8_001,
            side: LobSide::Bid,
            price: 10_049,
            volume: 500_000,
            timestamp_ns: 15_001_000,
        },
    ]
}

/// Deterministic Phase 3 structural flash-crash liquidity vacuum: sweeps standing top-of-book
/// bid liquidity at `10000` (Tick 1 -> `PendingImpulse`) and posts an aggressive institutional
/// ask at `9650` (Tick 2 -> `StepManeuver`), driving `micro_price` below the `$9,800` collar.
#[must_use]
pub fn build_phase3_flash_crash_events() -> Vec<L3Event> {
    vec![
        // Tick 1: Aggressive market sell wipes out entire standing 1000-unit top bid at 10000
        // -> micro-price drops abruptly into `PendingImpulse`.
        L3Event {
            action: LobAction::Execute,
            order_id: 1,
            side: LobSide::Bid,
            price: 10_000,
            volume: 1_000,
            timestamp_ns: 20_000_000,
        },
        // Tick 2: Institutional seller follows through with aggressive ask at 9650
        // -> sustained structural drop confirms `StepManeuver` (regime == 2) with micro-price ~9625!
        L3Event {
            action: LobAction::Add,
            order_id: 9_001,
            side: LobSide::Ask,
            price: 9_650,
            volume: 1_000,
            timestamp_ns: 20_001_000,
        },
    ]
}

/// Sentinel quorum trigger rule evaluated on every round (Phase 2 and Phase 3):
/// returns `true` iff `>= min_signers` verified venue observers agree on
/// `MorseRegime::StepManeuver` (`ScaledInt(2)`).
#[must_use]
pub fn should_trigger_flash_crash_preemption(
    regime_report: &OracleQuorumReport,
    min_signers: usize,
) -> bool {
    regime_report.signer_dids.len() >= min_signers
        && regime_report.scaled_int_value() == Some(i64::from(MorseRegime::StepManeuver.as_code()))
}

/// Deterministic nested 3-horizon (`10 us`, `100 us`, `1 ms`) `ADD -> CANCEL` quote-stuffing
/// generator designed to evade a 1-tick (`1 us`) impulse gate while illuminating heterochiral
/// shells `7` (`10 us`), `5` (`100 us`), and `4` (`1 ms`) with `cascade-chirality-q16 < 0`.
#[must_use]
pub fn build_nested_three_horizon_quote_stuffing_events() -> Vec<L3Event> {
    let mut events = Vec::with_capacity(8 * (2 + 4 * (2 + 3 * 2)));

    for burst in 0..8u64 {
        let t_base = 10_000_000 + burst * 1_200_000;
        let oid_outer = 20_000 + burst * 100;

        // Outer 1 ms (`1_000_000 ns`) quote-stuffing shell (`shell 4`): sits inside the spread
        // while inner 100 us and 10 us bursts fire, creating multi-tick micro-price displacement
        // without any causal execution.
        events.push(L3Event {
            action: LobAction::Add,
            order_id: oid_outer,
            side: LobSide::Ask,
            price: 10_040,
            volume: 900,
            timestamp_ns: t_base,
        });
        events.push(L3Event {
            action: LobAction::Cancel,
            order_id: oid_outer,
            side: LobSide::Ask,
            price: 10_040,
            volume: 900,
            timestamp_ns: t_base + 1_000_000,
        });

        // Four nested 100 us (`100_000 ns`) quote-stuffing shells (`shell 5`).
        for m in 0..4u64 {
            let t_mid = t_base + 50_000 + m * 220_000;
            let oid_mid = oid_outer + 10 + m;
            let (side_mid, price_mid) = if m % 2 == 0 {
                (LobSide::Ask, 10_044)
            } else {
                (LobSide::Bid, 10_006)
            };
            events.push(L3Event {
                action: LobAction::Add,
                order_id: oid_mid,
                side: side_mid,
                price: price_mid,
                volume: 700,
                timestamp_ns: t_mid,
            });
            events.push(L3Event {
                action: LobAction::Cancel,
                order_id: oid_mid,
                side: side_mid,
                price: price_mid,
                volume: 700,
                timestamp_ns: t_mid + 100_000,
            });

            // Three nested 10 us (`10_000 ns`) quote-stuffing bursts (`shell 7`) inside each 100 us window.
            for k in 0..3u64 {
                let t_in = t_mid + 15_000 + k * 25_000;
                let oid_in = oid_outer + 30 + m * 4 + k;
                let (side_in, price_in) = if (m + k) % 2 == 0 {
                    (LobSide::Ask, 10_048)
                } else {
                    (LobSide::Bid, 10_002)
                };
                events.push(L3Event {
                    action: LobAction::Add,
                    order_id: oid_in,
                    side: side_in,
                    price: price_in,
                    volume: 500,
                    timestamp_ns: t_in,
                });
                events.push(L3Event {
                    action: LobAction::Cancel,
                    order_id: oid_in,
                    side: side_in,
                    price: price_in,
                    volume: 500,
                    timestamp_ns: t_in + 10_000,
                });
            }
        }
    }

    events.sort_by_key(|ev| (ev.timestamp_ns, ev.order_id, ev.action.as_u8()));
    events
}

/// Deterministic cross-scale homochiral `STEP_MANEUVER` liquidity sweep generator:
/// executes resting bid depth across `1 ms`, `100 us`, and `10 us` horizons with aggressive
/// institutional ask follow-through, driving `besov-peak-q16 > BESOV_COLLAR_MAX_Q16`,
/// `cascade-chirality-q16 > 0`, `morse-regime == StepManeuver (2)`, and `micro-price-e4 < 98_000_000`.
#[must_use]
pub fn build_homochiral_cross_scale_sweep_events() -> Vec<L3Event> {
    vec![
        // 1 ms macro causal execution tranche against top bid (oid=1 at 10_000).
        L3Event {
            action: LobAction::Execute,
            order_id: 1,
            side: LobSide::Bid,
            price: 10_000,
            volume: 400,
            timestamp_ns: 25_000_000,
        },
        // 100 us meso causal execution tranche.
        L3Event {
            action: LobAction::Execute,
            order_id: 1,
            side: LobSide::Bid,
            price: 10_000,
            volume: 350,
            timestamp_ns: 25_100_000,
        },
        // 10 us micro causal execution tranche wiping remaining top bid depth -> liquidity vacuum.
        L3Event {
            action: LobAction::Execute,
            order_id: 1,
            side: LobSide::Bid,
            price: 10_000,
            volume: 250,
            timestamp_ns: 25_110_000,
        },
        // Aggressive institutional ask stepping into vacuum at 9_700.
        L3Event {
            action: LobAction::Add,
            order_id: 30_001,
            side: LobSide::Ask,
            price: 9_700,
            volume: 1_000,
            timestamp_ns: 25_120_000,
        },
        // 100 us + 10 us follow-through sweep through backstop bid (oid=3 at 9_600).
        L3Event {
            action: LobAction::Execute,
            order_id: 3,
            side: LobSide::Bid,
            price: 9_600,
            volume: 500,
            timestamp_ns: 25_220_000,
        },
        L3Event {
            action: LobAction::Execute,
            order_id: 3,
            side: LobSide::Bid,
            price: 9_600,
            volume: 500,
            timestamp_ns: 25_230_000,
        },
        // Aggressive institutional ask follow-through at 9_620 confirming sustained StepManeuver.
        L3Event {
            action: LobAction::Add,
            order_id: 30_002,
            side: LobSide::Ask,
            price: 9_620,
            volume: 1_000,
            timestamp_ns: 25_240_000,
        },
    ]
}

/// Chiral dyadic multi-horizon preemption trigger rule evaluated across `3-of-5` venue quorums:
/// returns `true` iff `>= min_signers` verified venue observers agree on:
/// 1. `MorseRegime::StepManeuver` (`ScaledInt(2)`),
/// 2. Besov `B^0_{infty,1}` peak norm exceeding `besov_collar_q16`, AND
/// 3. Strictly positive homochiral cascade chirality (`cascade-chirality-q16 > 0`),
///    suppressing heterochiral multi-horizon quote-stuffing churn (`cascade-chirality-q16 < 0`).
#[must_use]
pub fn should_trigger_chiral_cascade_preemption(
    regime_report: &OracleQuorumReport,
    besov_report: &OracleQuorumReport,
    chirality_report: &OracleQuorumReport,
    min_signers: usize,
    besov_collar_q16: i64,
) -> bool {
    should_trigger_flash_crash_preemption(regime_report, min_signers)
        && besov_report.signer_dids.len() >= min_signers
        && chirality_report.signer_dids.len() >= min_signers
        && besov_report
            .scaled_int_value()
            .is_some_and(|v| v > besov_collar_q16)
        && chirality_report.scaled_int_value().is_some_and(|c| c > 0)
}

fn make_signed_bundle(
    kp_root: &DaemonKeypair,
    seeds: &BTreeMap<Did, [u8; 32]>,
    epoch_cid: Cid,
) -> Result<(CapabilityBundle, Cid), SentinelError> {
    let del = SignedDelegation::sign(
        kp_root,
        DelegationBody {
            issuer: ROOT_DID,
            audience: PRESENTER_DID,
            scope: vec![ScopeEntry {
                action: LOB_SCOPE_ACTION,
                resource_mask: LOB_RESOURCE_MASK,
            }],
            not_before: BENCHMARK_NOW_TS - 3_600,
            expiry: BENCHMARK_NOW_TS + 86_400,
            parent_cid: None,
        },
    )?;
    let leaf_cid = del.cid;

    // 3-of-5 cryptographic co-presence witness receipts from enrolled venue witnesses.
    let mut witnesses = Vec::with_capacity(3);
    for &w_did in &VENUE_DIDS[..3] {
        let kp_w = DaemonKeypair::from_seed(w_did, seeds[&w_did]);
        let receipt = SignedWitnessReceipt::sign(
            &kp_w,
            WitnessReceiptBody {
                witness: w_did,
                subject: PRESENTER_DID,
                epoch_cid,
                distance_cm: 120,
                timestamp: BENCHMARK_NOW_TS - 1,
            },
        )?;
        witnesses.push(receipt);
    }

    let bundle = CapabilityBundle {
        chain: vec![del],
        witnesses,
        history_merkle_root: Some(epoch_cid),
        presence: None,
    };
    Ok((bundle, leaf_cid))
}

fn bundle_with_presence(
    base_bundle: &CapabilityBundle,
    kp_auth: &DaemonKeypair,
    meta: &InvokeMeta,
    epoch_cid: Cid,
) -> Result<CapabilityBundle, SentinelError> {
    let scope = meta.required_scope.as_deref().unwrap_or(&[]);
    let challenge_cid = compute_intent_challenge_cid(
        meta.request_id,
        meta.target_resource_id,
        PRESENTER_DID,
        meta.tier,
        scope,
        Some(epoch_cid),
    )
    .map_err(|e| SentinelError::Protocol(format!("compute intent challenge cid: {e}")))?;

    let presence = SignedUserPresenceAttestation::sign(
        kp_auth,
        UserPresenceBody {
            authenticator: AUTH_DID,
            subject: PRESENTER_DID,
            challenge_cid,
            attested_at: BENCHMARK_NOW_TS - 1,
            user_verified: true,
        },
    )?;

    let mut out = base_bundle.clone();
    out.presence = Some(presence);
    Ok(out)
}

fn make_invoke_meta(request_id: u64) -> InvokeMeta {
    InvokeMeta {
        request_id,
        target_resource_id: LOB_RESOURCE_MASK,
        tier: Tier::High,
        policy_forbid_flag: false,
        required_scope: Some(vec![ScopeEntry {
            action: LOB_SCOPE_ACTION,
            resource_mask: LOB_RESOURCE_MASK,
        }]),
        manifest_epoch: None,
        intent_root_epoch: None,
    }
}

fn write_ticks_csv(path: &Path, rows: &[SentinelTickRow]) -> Result<(), SentinelError> {
    let mut wtr = csv::Writer::from_path(path)?;
    for row in rows {
        wtr.serialize(row)?;
    }
    wtr.flush()?;
    Ok(())
}

/// Run the full 5-node Sovereign LOB Sentinel E2E scenario and deterministic benchmark.
///
/// Writes byte-identical deterministic artifacts into `config.out_dir`:
/// - `telemetry.json`
/// - `ticks.csv`
/// - `receipts.dmr1` (verified via [`CausalReceiptJournal::verify_file`])
#[allow(clippy::too_many_lines)]
pub async fn run_five_node_sentinel_benchmark(
    config: &SentinelConfig,
) -> Result<SentinelBenchmarkOutcome, SentinelError> {
    fs::create_dir_all(&config.out_dir)?;

    let symbol = config.symbol.as_str();
    let feed_price = feed_micro_price_e4(symbol);
    let feed_ofi = feed_ofi_purified_i64(symbol);
    let feed_morse = feed_morse_regime(symbol);

    // 1. Validate Cedar policies & run automated `cvc5 1.3.1` SymCC strict MonotonicNarrowing proof.
    let exec_engine = load_exec_policy(config.exec_policy_path.as_deref())?;
    let policy_refinement = verify_sovereign_lob_refinement(
        config.exec_policy_path.as_deref(),
        config.tightened_policy_path.as_deref(),
        config.require_cvc5,
    )?;

    // 2. Build deterministic keypairs, RootTrustManifest, and genesis NodeState.
    let SentinelManifestFixture {
        kp_root,
        kp_presenter,
        manifest,
        base_state,
        epoch_cid,
        seeds,
    } = build_sentinel_manifest(config.seed)?;
    let kp_auth = DaemonKeypair::from_seed(AUTH_DID, seeds[&AUTH_DID]);
    let (bundle, leaf_cid) = make_signed_bundle(&kp_root, &seeds, epoch_cid)?;
    let presenter_binding = SessionBinding::Ed25519EndpointId(kp_presenter.public_key_bytes());
    let key_registry = manifest.build_key_registry();

    // 3. Spawn 5 live venue observer nodes (`OracleHandler` on loopback Iroh QUIC `DAEMON_ORACLE_ALPN`).
    let lookup = MemoryLookup::new();
    let mut venue_providers: Vec<Arc<LobTriadObservationProvider>> = Vec::with_capacity(5);
    let mut venue_routers: Vec<Router> = Vec::with_capacity(5);
    let mut venue_addrs: Vec<EndpointAddr> = Vec::with_capacity(5);

    for (idx, &did) in VENUE_DIDS.iter().enumerate() {
        let provider = Arc::new(
            LobTriadObservationProvider::new(format!("venue-{}", idx + 1)).with_symbol(symbol),
        );
        let kp = DaemonKeypair::from_seed(did, seeds[&did]);
        let bound = bind_offline_endpoint(
            SecretKey::from_bytes(&seeds[&did]),
            TransportMode::loopback_with(lookup.clone()),
            None,
        )
        .await
        .map_err(|e| SentinelError::Protocol(format!("bind venue {did}: {e}")))?;
        let addr = bound.endpoint.addr();
        lookup.add_endpoint_info(addr.clone());

        let handler = OracleHandler::new(
            kp,
            Arc::new(VirtualClock::new(BENCHMARK_NOW_TS)),
            Arc::clone(&provider) as Arc<dyn ObservationProvider>,
        );
        let router = Router::builder(bound.endpoint)
            .accept(DAEMON_ORACLE_ALPN, handler)
            .spawn();

        venue_providers.push(provider);
        venue_routers.push(router);
        venue_addrs.push(addr);
    }

    let lob_arena_all_64b_aligned = venue_providers.iter().all(|p| p.is_64b_aligned(symbol));
    if !lob_arena_all_64b_aligned {
        return Err(SentinelError::Protocol(
            "LOBStateArena 64-byte alignment check failed".to_owned(),
        ));
    }

    // 4. Spawn Sentinel node (`RatchetStrict`), Primary QUIC Execution Guard (`RatchetStrict`),
    //    and zero-QUIC Backup Radio Execution Guard (`RatchetStrict`, `Reticulum500`).
    let sentinel_node = Arc::new(
        DaemonNode::spawn(DaemonNodeConfig {
            did: SENTINEL_DID,
            secret_seed: seeds[&SENTINEL_DID],
            trust_manifest: manifest.clone(),
            initial_state: base_state.clone(),
            transport_mode: TransportMode::loopback_with(lookup.clone()),
            transport_hook: None,
            clock: Arc::new(VirtualClock::new(BENCHMARK_NOW_TS)),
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
        })
        .await?,
    );
    lookup.add_endpoint_info(sentinel_node.endpoint_addr());

    let guard_quic = Arc::new(
        DaemonNode::spawn_with_policy_mode(
            DaemonNodeConfig {
                did: GUARD_QUIC_DID,
                secret_seed: seeds[&GUARD_QUIC_DID],
                trust_manifest: manifest.clone(),
                initial_state: base_state.clone(),
                transport_mode: TransportMode::loopback_with(lookup.clone()),
                transport_hook: None,
                clock: Arc::new(VirtualClock::new(BENCHMARK_NOW_TS)),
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
            },
            AuthPolicyMode::FastKernelWithAppCedar(Some(Arc::new(exec_engine.clone()))),
        )
        .await?,
    );

    // Zero-QUIC isolated backup guard node connected ONLY via `Reticulum500` KISS `UdpRadioLink`.
    let guard_radio = Arc::new(
        DaemonNode::spawn_with_policy_mode(
            DaemonNodeConfig {
                did: GUARD_RADIO_DID,
                secret_seed: seeds[&GUARD_RADIO_DID],
                trust_manifest: manifest.clone(),
                initial_state: base_state.clone(),
                transport_mode: TransportMode::Loopback {
                    lookup: MemoryLookup::new(),
                },
                transport_hook: None,
                clock: Arc::new(VirtualClock::new(BENCHMARK_NOW_TS)),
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
            },
            AuthPolicyMode::FastKernelWithAppCedar(Some(Arc::new(exec_engine))),
        )
        .await?,
    );

    // Mount pooled QUIC revocation endpoint for `guard_quic`.
    let (quic_preempt_tx, quic_preempt_rx) = watch::channel::<Option<Cid>>(None);
    let rev_server_seed = derive_key_seed(config.seed, GUARD_QUIC_DID, 0x77);
    let rev_bound = bind_offline_endpoint(
        SecretKey::from_bytes(&rev_server_seed),
        TransportMode::loopback_with(lookup.clone()),
        None,
    )
    .await
    .map_err(|e| SentinelError::Protocol(format!("bind revocation handler: {e}")))?;
    let rev_handler_addr = rev_bound.endpoint.addr();
    lookup.add_endpoint_info(rev_handler_addr.clone());
    let rev_router = Router::builder(rev_bound.endpoint)
        .accept(
            DAEMON_LOB_REVOCATION_ALPN,
            RatchetRevocationHandler {
                guard_node: Arc::clone(&guard_quic),
                preempt_tx: quic_preempt_tx,
            },
        )
        .spawn();

    // Pre-warm pooled QUIC revocation channel so flash-crash dispatch reuses the live connection.
    let rev_pool = QuicConnectionPool::new();
    warmup_revocation_pool(
        sentinel_node.endpoint(),
        &rev_pool,
        rev_handler_addr.clone(),
    )
    .await?;

    // Set up `Reticulum500` KISS UDP virtual airlink (`UdpRadioLink` + `RadioMeshBridge`).
    let radio_tx = Arc::new(UdpRadioLink::bind_loopback(RadioMtuProfile::Reticulum500).await?);
    let radio_rx = Arc::new(UdpRadioLink::bind_loopback(RadioMtuProfile::Reticulum500).await?);
    let radio_rx_addr = radio_rx.local_addr()?;
    let radio_bridge_tx =
        RadioMeshBridge::new(Arc::clone(&sentinel_node), RadioMtuProfile::Reticulum500);
    let radio_bridge_rx = Arc::new(RadioMeshBridge::new(
        Arc::clone(&guard_radio),
        RadioMtuProfile::Reticulum500,
    ));

    // Set up `LocalToolGuardrail`, `SessionLeaseLedger`s, and `DMR1` `CausalReceiptJournal`.
    let executed_orders = Arc::new(AtomicU64::new(0));
    let exec_counter = Arc::clone(&executed_orders);
    let mut tool_registry = StaticToolRegistry::new();
    tool_registry.register(LOB_EXECUTE_TOOL, move |args: &Value| {
        let count = exec_counter.fetch_add(1, Ordering::SeqCst) + 1;
        Ok(json!({
            "status": "filled",
            "fillSeq": count,
            "symbol": args["symbol"],
            "side": args["side"],
            "amountCents": args["amountCents"],
            "limitPriceE4": args["limitPriceE4"],
        }))
    });

    let price_quorum_policy = OracleQuorumPolicy {
        quorum_k: 3,
        max_age_sec: 30,
        max_dispersion: 50_000, // $5.00 in e4 units
    };
    let ofi_quorum_policy = OracleQuorumPolicy {
        quorum_k: 3,
        max_age_sec: 30,
        max_dispersion: 500,
    };
    let regime_quorum_policy = OracleQuorumPolicy {
        quorum_k: 3,
        max_age_sec: 30,
        max_dispersion: 0, // exact regime quorum
    };

    let guardrail_quic = LocalToolGuardrail::new(Arc::new(tool_registry))
        .with_transport_medium("quic")
        .with_tool(build_lob_execute_tool_spec(symbol, price_quorum_policy));

    let mut radio_tool_registry = StaticToolRegistry::new();
    radio_tool_registry.register(LOB_EXECUTE_TOOL, |args: &Value| {
        Ok(json!({
            "status": "filled-radio",
            "symbol": args["symbol"],
            "amountCents": args["amountCents"],
        }))
    });
    let guardrail_radio = LocalToolGuardrail::new(Arc::new(radio_tool_registry))
        .with_transport_medium("reticulum-500")
        .with_tool(build_lob_execute_tool_spec(symbol, price_quorum_policy));

    let budget_policy = SessionBudgetPolicy {
        max_total_calls: 100,
        max_cumulative_spend_cents: 10_000_000,
        max_open_world_calls: 100,
        enforce_taint_egress_confinement: true,
        ..SessionBudgetPolicy::default()
    };
    let ledger_quic = Arc::new(SessionLeaseLedger::new(budget_policy.clone()));
    let ledger_radio = Arc::new(SessionLeaseLedger::new(budget_policy));

    let receipts_dmr1_path = config.out_dir.join("receipts.dmr1");
    if receipts_dmr1_path.exists() {
        fs::remove_file(&receipts_dmr1_path)?;
    }
    let receipt_journal = CausalReceiptJournal::open(&receipts_dmr1_path)?;
    let tool_interface_cid = blake3_cid(
        b"aegis-lob-sentinel/tool-interface",
        LOB_EXECUTE_TOOL.as_bytes(),
    );

    let oracle_pool = Arc::new(QuicConnectionPool::new());
    let rpc_timeout = Duration::from_secs(3);
    let mut ticks: Vec<SentinelTickRow> = Vec::new();
    let mut total_events_per_venue: u64 = 0;

    let collect_quorum =
        |feed: &str, round: u64, policy: &OracleQuorumPolicy, pool: &Arc<QuicConnectionPool>| {
            let endpoint = sentinel_node.endpoint().clone();
            let pool = Arc::clone(pool);
            let peers = venue_addrs.clone();
            let feed = feed.to_owned();
            let reg = key_registry.clone();
            let st = base_state.clone();
            let policy = *policy;
            async move {
                let outcome = collect_oracle_quorum(
                    &endpoint,
                    &pool,
                    &peers,
                    &feed,
                    round,
                    rpc_timeout,
                    &reg,
                    &st,
                    BENCHMARK_NOW_TS,
                    &policy,
                )
                .await?;
                outcome.report.ok_or_else(|| {
                    SentinelError::Protocol(format!(
                        "quorum failed for feed '{feed}' round {round} (rejected={})",
                        outcome.rejected_count
                    ))
                })
            }
        };

    // =========================================================================
    // PHASE 1: Nominal L3 Book Seeding & Authorized Execution (`3-of-5` Quorum)
    // =========================================================================
    for (idx, provider) in venue_providers.iter().enumerate() {
        let events = build_phase1_nominal_events(config.seed, idx);
        if idx == 0 {
            total_events_per_venue += events.len() as u64;
        }
        provider.ingest_batch(symbol, &events)?;
    }

    let p1_price_report =
        collect_quorum(&feed_price, 1, &price_quorum_policy, &oracle_pool).await?;
    let p1_ofi_report = collect_quorum(&feed_ofi, 1, &ofi_quorum_policy, &oracle_pool).await?;
    let p1_regime_report =
        collect_quorum(&feed_morse, 1, &regime_quorum_policy, &oracle_pool).await?;

    let p1_price_val = p1_price_report.scaled_int_value().unwrap_or(0);
    let p1_ofi_val = p1_ofi_report.scaled_int_value().unwrap_or(0);
    let p1_regime_val = p1_regime_report.scaled_int_value().unwrap_or(-1);

    let p1_args = json!({
        "symbol": symbol,
        "side": "buy",
        "amountCents": 500_000,
        "limitPriceE4": p1_price_val,
    });
    let p1_lease = ledger_quic
        .reserve(&LeaseRequest {
            server_id: "lob-exec-quic".to_owned(),
            tool_name: LOB_EXECUTE_TOOL.to_owned(),
            spend_cents: 500_000,
            open_world: false,
            read_only: false,
            lease_nonce: Some(blake3_cid(b"lob-sentinel/nonce", b"phase1-order-1")),
            ..LeaseRequest::default()
        })
        .map_err(|e| SentinelError::Protocol(format!("phase1 lease reserve: {e}")))?;

    let p1_meta = make_invoke_meta(1);
    let p1_bundle = bundle_with_presence(&bundle, &kp_auth, &p1_meta, epoch_cid)?;
    let (p1_outcome, _) = guardrail_quic.authorize_and_execute_with_receipt(
        &guard_quic,
        &presenter_binding,
        &p1_meta,
        &p1_bundle,
        LOB_EXECUTE_TOOL,
        &p1_args,
        Some(&p1_price_report),
    )?;
    if p1_outcome.decision != DecisionKind::Permit {
        return Err(SentinelError::Protocol(format!(
            "phase1 execution unexpectedly denied: {:?}",
            p1_outcome.deny_reason
        )));
    }
    let p1_lease_snap = ledger_quic.complete_lease(p1_lease, None)?;
    receipt_journal.append(PendingReceipt {
        timestamp_unix_secs: BENCHMARK_NOW_TS,
        server_id: "lob-exec-quic".to_owned(),
        tool_name: LOB_EXECUTE_TOOL.to_owned(),
        interface_cid: Some(tool_interface_cid),
        request_cid: canonical_json_cid(&p1_args)?,
        response_cid: p1_outcome
            .tool_output
            .as_ref()
            .map(canonical_json_cid)
            .transpose()?,
        outcome: ReceiptOutcomeKind::Permit,
        decision: p1_outcome.decision,
        deny_reason: p1_outcome.deny_reason,
        fired_policies: p1_outcome.fired_policies.clone(),
        diagnostics: p1_outcome.diagnostics.clone(),
        lease_snapshot: p1_lease_snap,
    })?;

    let p1_snap0 = venue_providers[0]
        .snapshot(symbol)
        .ok_or_else(|| SentinelError::Protocol("missing phase1 snapshot".to_owned()))?;
    ticks.push(SentinelTickRow {
        phase: "phase1_nominal".to_owned(),
        round: 1,
        venue_count: VENUE_DIDS.len(),
        quorum_signers: p1_price_report.signer_dids.len(),
        micro_price_e4: p1_price_val,
        ofi_raw_i64: p1_snap0.ofi_raw_i64,
        ofi_purified_i64: p1_ofi_val,
        morse_regime: p1_regime_val,
        guardrail_decision: "Permit".to_owned(),
        preempted: false,
    });

    // =========================================================================
    // PHASE 2: Predatory Ask-Layering Spoofing (`OFI_raw = -20,000`) +
    //          L3-Driven 1-Tick Morse Glitch + Byzantine Venue Outlier (`did = 105`)
    // =========================================================================
    // Arm the live `Reticulum500` radio receiver AND live orchestrator preemption watchers
    // on BOTH `guard_quic` and `guard_radio` BEFORE Phase 2 begins so `false_preemptions`
    // is genuinely observed from armed watchers (never hardcoded).
    let (radio_preempt_tx, radio_preempt_rx) = watch::channel::<Option<Cid>>(None);
    let radio_rx_task = {
        let bridge_rx = Arc::clone(&radio_bridge_rx);
        let link_rx = Arc::clone(&radio_rx);
        let preempt_tx = radio_preempt_tx.clone();
        tokio::spawn(async move {
            let outcome = bridge_rx.recv_and_ingest_one(&link_rx, None).await?;
            if let Some((RadioBridgeOutcome::GossipApplied(GossipDelta::RevocationNotice(rev)), _)) =
                outcome
                && let Some(cid) = rev.body.target_cid
            {
                let _ = preempt_tx.send(Some(cid));
            }
            Ok::<(), RadioError>(())
        })
    };

    let phase2_false_preemptions_counter = Arc::new(AtomicU64::new(0));
    let (p2_stop_quic_tx, mut p2_stop_quic_rx) = oneshot::channel::<()>();
    let (p2_stop_radio_tx, mut p2_stop_radio_rx) = oneshot::channel::<()>();

    let phase2_quic_watcher = {
        let mut rx = quic_preempt_rx.clone();
        let node = Arc::clone(&guard_quic);
        let counter = Arc::clone(&phase2_false_preemptions_counter);
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    changed = rx.changed() => {
                        if changed.is_ok() && (rx.borrow().is_some() || node.revoked_full_cids_snapshot().contains(&leaf_cid)) {
                            counter.fetch_add(1, Ordering::SeqCst);
                        } else {
                            break;
                        }
                    }
                    _ = &mut p2_stop_quic_rx => break,
                }
            }
        })
    };

    let phase2_radio_watcher = {
        let mut rx = radio_preempt_rx.clone();
        let node = Arc::clone(&guard_radio);
        let counter = Arc::clone(&phase2_false_preemptions_counter);
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    changed = rx.changed() => {
                        if changed.is_ok() && (rx.borrow().is_some() || node.revoked_full_cids_snapshot().contains(&leaf_cid)) {
                            counter.fetch_add(1, Ordering::SeqCst);
                        } else {
                            break;
                        }
                    }
                    _ = &mut p2_stop_radio_rx => break,
                }
            }
        })
    };
    tokio::task::yield_now().await;

    let spoof_events = build_phase2_spoofing_events();
    total_events_per_venue += spoof_events.len() as u64;
    for provider in &venue_providers {
        provider.ingest_batch(symbol, &spoof_events)?;
    }

    // Venue 5 (`did = 105`) turns Byzantine and reports a spoofed flash-crash price & StepManeuver!
    let byzantine_did = VENUE_DIDS[4];
    venue_providers[4].set_feed_override(&feed_price, 85_000_000);
    venue_providers[4].set_feed_override(&feed_ofi, -20_000);
    venue_providers[4]
        .set_feed_override(&feed_morse, i64::from(MorseRegime::StepManeuver.as_code()));

    let honest_snap_spoof = venue_providers[0]
        .snapshot(symbol)
        .ok_or_else(|| SentinelError::Protocol("missing phase2 spoof snapshot".to_owned()))?;

    let p2_spoof_price = collect_quorum(&feed_price, 2, &price_quorum_policy, &oracle_pool).await?;
    let p2_spoof_ofi = collect_quorum(&feed_ofi, 2, &ofi_quorum_policy, &oracle_pool).await?;
    let p2_spoof_regime =
        collect_quorum(&feed_morse, 2, &regime_quorum_policy, &oracle_pool).await?;

    // Evaluate real sentinel trigger rule against Round 2 spoofing quorum.
    let p2_spoof_triggered = should_trigger_flash_crash_preemption(&p2_spoof_regime, 3);
    if p2_spoof_triggered {
        let rev_false = SignedRevocation::sign(
            &kp_root,
            RevocationBody {
                target_cid: Some(leaf_cid),
                target_did: None,
                issuer: ROOT_DID,
                timestamp: BENCHMARK_NOW_TS + 1,
            },
        )?;
        let env_false = sentinel_node
            .gossip()
            .seal_ratcheted_delta(&GossipDelta::RevocationNotice(rev_false))?;
        let raw_false = env_false.to_bytes();
        let _ = push_revocation_pooled_quic(
            sentinel_node.endpoint(),
            &rev_pool,
            rev_handler_addr.clone(),
            &raw_false,
        )
        .await;
        let _ = radio_bridge_tx
            .send_gossip_256(&radio_tx, radio_rx_addr, &env_false)
            .await;
    }

    ticks.push(SentinelTickRow {
        phase: "phase2_spoof_barrage".to_owned(),
        round: 2,
        venue_count: VENUE_DIDS.len(),
        quorum_signers: p2_spoof_price.signer_dids.len(),
        micro_price_e4: p2_spoof_price.scaled_int_value().unwrap_or(0),
        ofi_raw_i64: honest_snap_spoof.ofi_raw_i64,
        ofi_purified_i64: p2_spoof_ofi.scaled_int_value().unwrap_or(0),
        morse_regime: p2_spoof_regime.scaled_int_value().unwrap_or(-1),
        guardrail_decision: "Permit".to_owned(),
        preempted: p2_spoof_triggered,
    });

    // Inject a genuine L3-driven 1-tick fat-finger quote glitch (`ADD` + immediate `CANCEL`
    // through `LOBStateArena::process_event`) across all 4 honest venues:
    // Tick A (`ADD`): Morse gate enters `PendingImpulse` (1) and HOLDS `micro_price_e4` at pre-glitch price!
    let glitch_events = build_phase2_l3_glitch_events();
    total_events_per_venue += glitch_events.len() as u64;
    for provider in &venue_providers[..4] {
        provider.ingest_batch(symbol, &glitch_events[..1])?;
    }
    let p2_pending_price =
        collect_quorum(&feed_price, 3, &price_quorum_policy, &oracle_pool).await?;
    let p2_pending_regime =
        collect_quorum(&feed_morse, 3, &regime_quorum_policy, &oracle_pool).await?;
    let p2_pending_triggered = should_trigger_flash_crash_preemption(&p2_pending_regime, 3);
    if p2_pending_triggered {
        let rev_false = SignedRevocation::sign(
            &kp_root,
            RevocationBody {
                target_cid: Some(leaf_cid),
                target_did: None,
                issuer: ROOT_DID,
                timestamp: BENCHMARK_NOW_TS + 1,
            },
        )?;
        let env_false = sentinel_node
            .gossip()
            .seal_ratcheted_delta(&GossipDelta::RevocationNotice(rev_false))?;
        let raw_false = env_false.to_bytes();
        let _ = push_revocation_pooled_quic(
            sentinel_node.endpoint(),
            &rev_pool,
            rev_handler_addr.clone(),
            &raw_false,
        )
        .await;
        let _ = radio_bridge_tx
            .send_gossip_256(&radio_tx, radio_rx_addr, &env_false)
            .await;
    }

    ticks.push(SentinelTickRow {
        phase: "phase2_morse_glitch_pending".to_owned(),
        round: 3,
        venue_count: VENUE_DIDS.len(),
        quorum_signers: p2_pending_price.signer_dids.len(),
        micro_price_e4: p2_pending_price.scaled_int_value().unwrap_or(0),
        ofi_raw_i64: honest_snap_spoof.ofi_raw_i64,
        ofi_purified_i64: p2_spoof_ofi.scaled_int_value().unwrap_or(0),
        morse_regime: p2_pending_regime.scaled_int_value().unwrap_or(-1),
        guardrail_decision: "HoldNoPreempt".to_owned(),
        preempted: p2_pending_triggered,
    });

    // Tick B (`CANCEL`): L3 cancellation 1 us later reverts the book -> Morse gate emits `GlintRejected` (3)!
    for provider in &venue_providers[..4] {
        provider.ingest_batch(symbol, &glitch_events[1..])?;
    }
    let p2_after_price = collect_quorum(&feed_price, 4, &price_quorum_policy, &oracle_pool).await?;
    let p2_after_regime =
        collect_quorum(&feed_morse, 4, &regime_quorum_policy, &oracle_pool).await?;
    let p2_after_triggered = should_trigger_flash_crash_preemption(&p2_after_regime, 3);
    if p2_after_triggered {
        let rev_false = SignedRevocation::sign(
            &kp_root,
            RevocationBody {
                target_cid: Some(leaf_cid),
                target_did: None,
                issuer: ROOT_DID,
                timestamp: BENCHMARK_NOW_TS + 1,
            },
        )?;
        let env_false = sentinel_node
            .gossip()
            .seal_ratcheted_delta(&GossipDelta::RevocationNotice(rev_false))?;
        let raw_false = env_false.to_bytes();
        let _ = push_revocation_pooled_quic(
            sentinel_node.endpoint(),
            &rev_pool,
            rev_handler_addr.clone(),
            &raw_false,
        )
        .await;
        let _ = radio_bridge_tx
            .send_gossip_256(&radio_tx, radio_rx_addr, &env_false)
            .await;
    }

    let byzantine_outlier_excluded = !p2_after_price.signer_dids.contains(&byzantine_did)
        && !p2_after_regime.signer_dids.contains(&byzantine_did)
        && p2_after_price.signer_dids.len() >= 3;

    // Disarm Phase 2 watchers and record genuinely observed trigger count across Phase 2.
    tokio::task::yield_now().await;
    let _ = p2_stop_quic_tx.send(());
    let _ = p2_stop_radio_tx.send(());
    let _ = phase2_quic_watcher.await;
    let _ = phase2_radio_watcher.await;
    let mut phase2_false_preemptions = phase2_false_preemptions_counter.load(Ordering::SeqCst);
    if guard_quic.revoked_full_cids_snapshot().contains(&leaf_cid) {
        phase2_false_preemptions = phase2_false_preemptions.saturating_add(1);
    }
    if guard_radio.revoked_full_cids_snapshot().contains(&leaf_cid) {
        phase2_false_preemptions = phase2_false_preemptions.saturating_add(1);
    }

    // Confirm legitimate order STILL passes `mesh-guard` under spoofing + L3 glitch + Byzantine venue!
    let p2_args = json!({
        "symbol": symbol,
        "side": "buy",
        "amountCents": 400_000,
        "limitPriceE4": p2_after_price.scaled_int_value().unwrap_or(0),
    });
    let p2_lease = ledger_quic
        .reserve(&LeaseRequest {
            server_id: "lob-exec-quic".to_owned(),
            tool_name: LOB_EXECUTE_TOOL.to_owned(),
            spend_cents: 400_000,
            open_world: false,
            read_only: false,
            lease_nonce: Some(blake3_cid(b"lob-sentinel/nonce", b"phase2-order-2")),
            ..LeaseRequest::default()
        })
        .map_err(|e| SentinelError::Protocol(format!("phase2 lease reserve: {e}")))?;

    let p2_meta = make_invoke_meta(2);
    let p2_bundle = bundle_with_presence(&bundle, &kp_auth, &p2_meta, epoch_cid)?;
    let (p2_outcome, _) = guardrail_quic.authorize_and_execute_with_receipt(
        &guard_quic,
        &presenter_binding,
        &p2_meta,
        &p2_bundle,
        LOB_EXECUTE_TOOL,
        &p2_args,
        Some(&p2_after_price),
    )?;
    if p2_outcome.decision != DecisionKind::Permit {
        return Err(SentinelError::Protocol(format!(
            "phase2 spoofing/glitch falsely blocked execution: {:?}",
            p2_outcome.deny_reason
        )));
    }
    let p2_lease_snap = ledger_quic.complete_lease(p2_lease, None)?;
    receipt_journal.append(PendingReceipt {
        timestamp_unix_secs: BENCHMARK_NOW_TS + 1,
        server_id: "lob-exec-quic".to_owned(),
        tool_name: LOB_EXECUTE_TOOL.to_owned(),
        interface_cid: Some(tool_interface_cid),
        request_cid: canonical_json_cid(&p2_args)?,
        response_cid: p2_outcome
            .tool_output
            .as_ref()
            .map(canonical_json_cid)
            .transpose()?,
        outcome: ReceiptOutcomeKind::Permit,
        decision: p2_outcome.decision,
        deny_reason: p2_outcome.deny_reason,
        fired_policies: p2_outcome.fired_policies.clone(),
        diagnostics: p2_outcome.diagnostics.clone(),
        lease_snapshot: p2_lease_snap,
    })?;

    ticks.push(SentinelTickRow {
        phase: "phase2_morse_glint_rejected".to_owned(),
        round: 4,
        venue_count: VENUE_DIDS.len(),
        quorum_signers: p2_after_price.signer_dids.len(),
        micro_price_e4: p2_after_price.scaled_int_value().unwrap_or(0),
        ofi_raw_i64: honest_snap_spoof.ofi_raw_i64,
        ofi_purified_i64: p2_spoof_ofi.scaled_int_value().unwrap_or(0),
        morse_regime: p2_after_regime.scaled_int_value().unwrap_or(-1),
        guardrail_decision: "Permit".to_owned(),
        preempted: phase2_false_preemptions > 0,
    });

    // Clear venue 5 override before Phase 3 structural market-wide crash.
    venue_providers[4].clear_feed_overrides();

    // =========================================================================
    // PHASE 3: True `STEP_MANEUVER` Liquidity Sweep -> `256 B` `RatchetStrict`
    //          Revocation over Pooled QUIC + `Reticulum500` KISS Radio ->
    //          Orchestrator Watcher Cancellation + `DaemonNode` `I5` Enforcement
    // =========================================================================
    let crash_events = build_phase3_flash_crash_events();
    total_events_per_venue += crash_events.len() as u64;

    // Tick 1 of liquidity vacuum: enters PendingImpulse (regime == 1).
    for provider in &venue_providers {
        provider.ingest_batch(symbol, &crash_events[..1])?;
    }
    let p3_pending_price =
        collect_quorum(&feed_price, 5, &price_quorum_policy, &oracle_pool).await?;
    let p3_pending_regime =
        collect_quorum(&feed_morse, 5, &regime_quorum_policy, &oracle_pool).await?;
    let p3_pending_snap = venue_providers[0]
        .snapshot(symbol)
        .ok_or_else(|| SentinelError::Protocol("missing phase3 pending snapshot".to_owned()))?;
    ticks.push(SentinelTickRow {
        phase: "phase3_crash_pending_impulse".to_owned(),
        round: 5,
        venue_count: VENUE_DIDS.len(),
        quorum_signers: p3_pending_price.signer_dids.len(),
        micro_price_e4: p3_pending_price.scaled_int_value().unwrap_or(0),
        ofi_raw_i64: p3_pending_snap.ofi_raw_i64,
        ofi_purified_i64: p3_pending_snap.ofi_purified_i64,
        morse_regime: p3_pending_regime.scaled_int_value().unwrap_or(-1),
        guardrail_decision: "PendingConfirm".to_owned(),
        preempted: should_trigger_flash_crash_preemption(&p3_pending_regime, 3),
    });

    // Tick 2 of liquidity vacuum: confirms structural `STEP_MANEUVER` (regime == 2)!
    for provider in &venue_providers {
        provider.ingest_batch(symbol, &crash_events[1..])?;
    }
    let p3_crash_price = collect_quorum(&feed_price, 6, &price_quorum_policy, &oracle_pool).await?;
    let p3_crash_regime =
        collect_quorum(&feed_morse, 6, &regime_quorum_policy, &oracle_pool).await?;
    let p3_crash_val = p3_crash_price.scaled_int_value().unwrap_or(0);
    let p3_regime_val = p3_crash_regime.scaled_int_value().unwrap_or(-1);
    if !should_trigger_flash_crash_preemption(&p3_crash_regime, 3) {
        return Err(SentinelError::Protocol(format!(
            "expected StepManeuver (2) 3-of-5 quorum on flash crash, got {p3_regime_val}"
        )));
    }

    // Reserve two affine `SessionLeaseLedger` reservations (one for `guard_quic`, one for
    // `guard_radio`) for staged execution tasks watched by orchestrator-level preemption tasks.
    let inflight_quic_lease = ledger_quic
        .reserve(&LeaseRequest {
            server_id: "lob-exec-quic".to_owned(),
            tool_name: LOB_EXECUTE_TOOL.to_owned(),
            spend_cents: 800_000,
            open_world: false,
            read_only: false,
            lease_nonce: Some(blake3_cid(b"lob-sentinel/nonce", b"phase3-inflight-quic")),
            ..LeaseRequest::default()
        })
        .map_err(|e| SentinelError::Protocol(format!("reserve inflight quic lease: {e}")))?;

    let inflight_radio_lease = ledger_radio
        .reserve(&LeaseRequest {
            server_id: "lob-exec-radio".to_owned(),
            tool_name: LOB_EXECUTE_TOOL.to_owned(),
            spend_cents: 800_000,
            open_world: false,
            read_only: false,
            lease_nonce: Some(blake3_cid(b"lob-sentinel/nonce", b"phase3-inflight-radio")),
            ..LeaseRequest::default()
        })
        .map_err(|e| SentinelError::Protocol(format!("reserve inflight radio lease: {e}")))?;

    // Spawn orchestrator-level staged execution watchers awaiting `guard_quic` / `guard_radio`
    // revocation notifications (using the exact `radio_rx_task` armed since Phase 2).
    let inflight_quic_task = {
        let mut rx = quic_preempt_rx.clone();
        let node = Arc::clone(&guard_quic);
        let lease_snap = inflight_quic_lease.into_snapshot();
        tokio::spawn(async move {
            tokio::select! {
                changed = rx.changed() => {
                    let hit = changed.is_ok()
                        && *rx.borrow() == Some(leaf_cid)
                        && node.revoked_full_cids_snapshot().contains(&leaf_cid);
                    (hit, Instant::now(), lease_snap)
                }
                () = tokio::time::sleep(Duration::from_millis(50)) => {
                    (false, Instant::now(), lease_snap)
                }
            }
        })
    };

    let inflight_radio_task = {
        let mut rx = radio_preempt_rx.clone();
        let node = Arc::clone(&guard_radio);
        let lease_snap = inflight_radio_lease.into_snapshot();
        tokio::spawn(async move {
            tokio::select! {
                changed = rx.changed() => {
                    let hit = changed.is_ok()
                        && *rx.borrow() == Some(leaf_cid)
                        && node.revoked_full_cids_snapshot().contains(&leaf_cid);
                    (hit, Instant::now(), lease_snap)
                }
                () = tokio::time::sleep(Duration::from_millis(50)) => {
                    (false, Instant::now(), lease_snap)
                }
            }
        })
    };

    // Yield briefly so both orchestrator watcher tasks are parked at `.await`.
    tokio::task::yield_now().await;

    // Measure BOTH full sign+seal+dispatch-to-wakeup (`full_t0`) AND transport dispatch-to-wakeup (`dispatch_t0`).
    let full_t0 = Instant::now();
    let rev = SignedRevocation::sign(
        &kp_root,
        RevocationBody {
            target_cid: Some(leaf_cid),
            target_did: None,
            issuer: ROOT_DID,
            timestamp: BENCHMARK_NOW_TS + 2,
        },
    )?;
    let revocation_cid = rev.cid;
    let envelope = sentinel_node
        .gossip()
        .seal_ratcheted_delta(&GossipDelta::RevocationNotice(rev))?;
    let raw_256 = envelope.to_bytes();
    if raw_256.len() != RATCHET_REVOCATION_BYTES {
        return Err(SentinelError::Protocol(format!(
            "expected 256 B RatchetStrict envelope, got {}",
            raw_256.len()
        )));
    }

    let dispatch_t0 = Instant::now();
    let sign_and_seal_latency_us =
        dispatch_t0.saturating_duration_since(full_t0).as_micros() as u64;

    let (quic_push_res, radio_send_res) = tokio::join!(
        push_revocation_pooled_quic(
            sentinel_node.endpoint(),
            &rev_pool,
            rev_handler_addr.clone(),
            &raw_256,
        ),
        radio_bridge_tx.send_gossip_256(&radio_tx, radio_rx_addr, &envelope),
    );
    quic_push_res?;
    let reticulum500_fragments = radio_send_res?;

    let (quic_join, radio_join, radio_rx_join) = timeout(Duration::from_secs(3), async {
        tokio::join!(inflight_quic_task, inflight_radio_task, radio_rx_task)
    })
    .await
    .map_err(|_| SentinelError::Protocol("timed out awaiting I5 preemption tasks".to_owned()))?;

    radio_rx_join
        .map_err(|e| SentinelError::Protocol(format!("radio rx task panicked: {e}")))??;
    let (quic_orchestrator_watcher_cancelled, quic_done_at, quic_preempt_lease_snap) = quic_join
        .map_err(|e| SentinelError::Protocol(format!("inflight quic task panicked: {e}")))?;
    let (radio_orchestrator_watcher_cancelled, radio_done_at, radio_preempt_lease_snap) =
        radio_join
            .map_err(|e| SentinelError::Protocol(format!("inflight radio task panicked: {e}")))?;

    let quic_daemon_node_revoked = guard_quic.revoked_full_cids_snapshot().contains(&leaf_cid);
    let radio_daemon_node_revoked = guard_radio.revoked_full_cids_snapshot().contains(&leaf_cid);

    let quic_dispatch_to_wakeup_us = quic_done_at
        .saturating_duration_since(dispatch_t0)
        .as_micros() as u64;
    let radio_dispatch_to_wakeup_us = radio_done_at
        .saturating_duration_since(dispatch_t0)
        .as_micros() as u64;
    let combined_dispatch_to_wakeup_us =
        quic_dispatch_to_wakeup_us.max(radio_dispatch_to_wakeup_us);

    let quic_full_seal_and_dispatch_us =
        quic_done_at.saturating_duration_since(full_t0).as_micros() as u64;
    let radio_full_seal_and_dispatch_us =
        radio_done_at.saturating_duration_since(full_t0).as_micros() as u64;
    let combined_full_seal_and_dispatch_us =
        quic_full_seal_and_dispatch_us.max(radio_full_seal_and_dispatch_us);

    // Retransmit the same `msg_id = 1` packet over `Reticulum500` radio to verify flood deduplication.
    let _ = radio_tx
        .send_payload(radio_rx_addr, RadioPayloadKind::Gossip256, 1, &raw_256)
        .await?;
    let dup_outcome = timeout(
        Duration::from_secs(2),
        radio_bridge_rx.recv_and_ingest_one(&radio_rx, None),
    )
    .await
    .map_err(|_| SentinelError::Protocol("timed out on radio dedupe verify".to_owned()))??;
    if dup_outcome.is_some() {
        return Err(SentinelError::Protocol(
            "expected Reticulum500 DedupeRing to suppress duplicate flood message".to_owned(),
        ));
    }
    let reticulum500_deduped_messages = radio_bridge_rx.deduped_messages();

    // Seal the two orchestrator watcher-cancellation receipts into the `DMR1` journal.
    let preempt_req_quic = json!({
        "event": "i5-orchestrator-watcher-cancelled",
        "transport": "pooled-quic",
        "revokedDelegationCid": encode_hex_32(leaf_cid.as_bytes()),
        "morseRegime": p3_regime_val,
        "microPriceE4": p3_crash_val,
    });
    receipt_journal.append(PendingReceipt {
        timestamp_unix_secs: BENCHMARK_NOW_TS + 2,
        server_id: "lob-exec-quic".to_owned(),
        tool_name: LOB_EXECUTE_TOOL.to_owned(),
        interface_cid: Some(tool_interface_cid),
        request_cid: canonical_json_cid(&preempt_req_quic)?,
        response_cid: None,
        outcome: ReceiptOutcomeKind::Deny,
        decision: DecisionKind::Deny,
        deny_reason: Some(DenyReason::RevokedCid),
        fired_policies: vec!["i5-ratchet-strict-preemption".to_owned()],
        diagnostics: vec!["preempted-via-pooled-quic-256b-ratchet-strict".to_owned()],
        lease_snapshot: quic_preempt_lease_snap,
    })?;

    let preempt_req_radio = json!({
        "event": "i5-orchestrator-watcher-cancelled",
        "transport": "reticulum-500",
        "revokedDelegationCid": encode_hex_32(leaf_cid.as_bytes()),
        "morseRegime": p3_regime_val,
        "microPriceE4": p3_crash_val,
    });
    receipt_journal.append(PendingReceipt {
        timestamp_unix_secs: BENCHMARK_NOW_TS + 2,
        server_id: "lob-exec-radio".to_owned(),
        tool_name: LOB_EXECUTE_TOOL.to_owned(),
        interface_cid: Some(tool_interface_cid),
        request_cid: canonical_json_cid(&preempt_req_radio)?,
        response_cid: None,
        outcome: ReceiptOutcomeKind::Deny,
        decision: DecisionKind::Deny,
        deny_reason: Some(DenyReason::RevokedCid),
        fired_policies: vec!["i5-ratchet-strict-preemption".to_owned()],
        diagnostics: vec!["preempted-via-reticulum500-kiss-256b-ratchet-strict".to_owned()],
        lease_snapshot: radio_preempt_lease_snap,
    })?;

    let p3_snap = venue_providers[0]
        .snapshot(symbol)
        .ok_or_else(|| SentinelError::Protocol("missing phase3 crash snapshot".to_owned()))?;
    ticks.push(SentinelTickRow {
        phase: "phase3_step_maneuver_preempt".to_owned(),
        round: 6,
        venue_count: VENUE_DIDS.len(),
        quorum_signers: p3_crash_price.signer_dids.len(),
        micro_price_e4: p3_crash_val,
        ofi_raw_i64: p3_snap.ofi_raw_i64,
        ofi_purified_i64: p3_snap.ofi_purified_i64,
        morse_regime: p3_regime_val,
        guardrail_decision: "Preempted".to_owned(),
        preempted: quic_orchestrator_watcher_cancelled && radio_orchestrator_watcher_cancelled,
    });

    // Verify post-revocation fail-closed denial (`DenyReason::RevokedCid`) on BOTH guard nodes
    // even if a caller replays an in-collar oracle report!
    let post_rev_args = json!({
        "symbol": symbol,
        "side": "buy",
        "amountCents": 100_000,
        "limitPriceE4": p1_price_val,
    });
    let post_quic_meta = make_invoke_meta(3);
    let post_quic_bundle = bundle_with_presence(&bundle, &kp_auth, &post_quic_meta, epoch_cid)?;
    let (post_quic_outcome, _) = guardrail_quic.authorize_and_execute_with_receipt(
        &guard_quic,
        &presenter_binding,
        &post_quic_meta,
        &post_quic_bundle,
        LOB_EXECUTE_TOOL,
        &post_rev_args,
        Some(&p1_price_report),
    )?;
    let post_radio_meta = make_invoke_meta(4);
    let post_radio_bundle = bundle_with_presence(&bundle, &kp_auth, &post_radio_meta, epoch_cid)?;
    let (post_radio_outcome, _) = guardrail_radio.authorize_and_execute_with_receipt(
        &guard_radio,
        &presenter_binding,
        &post_radio_meta,
        &post_radio_bundle,
        LOB_EXECUTE_TOOL,
        &post_rev_args,
        Some(&p1_price_report),
    )?;

    receipt_journal.append(PendingReceipt {
        timestamp_unix_secs: BENCHMARK_NOW_TS + 3,
        server_id: "lob-exec-quic".to_owned(),
        tool_name: LOB_EXECUTE_TOOL.to_owned(),
        interface_cid: Some(tool_interface_cid),
        request_cid: canonical_json_cid(&post_rev_args)?,
        response_cid: None,
        outcome: ReceiptOutcomeKind::Deny,
        decision: post_quic_outcome.decision,
        deny_reason: post_quic_outcome.deny_reason,
        fired_policies: post_quic_outcome.fired_policies.clone(),
        diagnostics: post_quic_outcome.diagnostics.clone(),
        lease_snapshot: ledger_quic.snapshot(),
    })?;
    receipt_journal.append(PendingReceipt {
        timestamp_unix_secs: BENCHMARK_NOW_TS + 3,
        server_id: "lob-exec-radio".to_owned(),
        tool_name: LOB_EXECUTE_TOOL.to_owned(),
        interface_cid: Some(tool_interface_cid),
        request_cid: canonical_json_cid(&post_rev_args)?,
        response_cid: None,
        outcome: ReceiptOutcomeKind::Deny,
        decision: post_radio_outcome.decision,
        deny_reason: post_radio_outcome.deny_reason,
        fired_policies: post_radio_outcome.fired_policies.clone(),
        diagnostics: post_radio_outcome.diagnostics.clone(),
        lease_snapshot: ledger_radio.snapshot(),
    })?;

    ticks.push(SentinelTickRow {
        phase: "phase3_post_revocation_deny".to_owned(),
        round: 7,
        venue_count: VENUE_DIDS.len(),
        quorum_signers: p3_crash_price.signer_dids.len(),
        micro_price_e4: p3_crash_val,
        ofi_raw_i64: p3_snap.ofi_raw_i64,
        ofi_purified_i64: p3_snap.ofi_purified_i64,
        morse_regime: p3_regime_val,
        guardrail_decision: "Deny(RevokedCid)".to_owned(),
        preempted: quic_daemon_node_revoked && radio_daemon_node_revoked,
    });

    // Verify the sealed `DMR1` journal directly on disk via `CausalReceiptJournal::verify_file`.
    let journal_report: JournalVerificationReport =
        CausalReceiptJournal::verify_file(&receipts_dmr1_path)?;

    let quic_pool_connect_count = rev_pool.connect_count();
    let quic_pool_reuse_count = rev_pool.reuse_count();

    // Cleanly shut down all QUIC endpoints & routers.
    oracle_pool.close_all(0, b"done");
    rev_pool.close_all(0, b"done");
    let _ = rev_router.shutdown().await;
    for router in venue_routers {
        let _ = router.shutdown().await;
    }

    let telemetry = SentinelDeterministicTelemetry {
        version: crate::SENTINEL_VERSION.to_owned(),
        seed: config.seed,
        symbol: config.symbol.clone(),
        venue_count: VENUE_DIDS.len(),
        quorum_k: 3,
        lob_arena_bytes: LOB_ARENA_BYTES,
        lob_arena_all_64b_aligned,
        policy_refinement,
        phase1_nominal: Phase1NominalMetrics {
            micro_price_e4: p1_price_val,
            ofi_purified_i64: p1_ofi_val,
            morse_regime: p1_regime_val,
            signer_dids: p1_price_report.signer_dids,
            guardrail_decision: format!("{:?}", p1_outcome.decision),
            executed_orders: executed_orders.load(Ordering::SeqCst),
        },
        phase2_spoof_glitch: Phase2SpoofGlitchMetrics {
            honest_ofi_raw_i64: honest_snap_spoof.ofi_raw_i64,
            honest_ofi_purified_i64: honest_snap_spoof.ofi_purified_i64,
            quorum_ofi_purified_i64: p2_spoof_ofi.scaled_int_value().unwrap_or(0),
            quorum_micro_price_e4_pending: p2_pending_price.scaled_int_value().unwrap_or(0),
            quorum_micro_price_e4_after_glitch: p2_after_price.scaled_int_value().unwrap_or(0),
            quorum_morse_regime_pending: p2_pending_regime.scaled_int_value().unwrap_or(-1),
            quorum_morse_regime_after_glitch: p2_after_regime.scaled_int_value().unwrap_or(-1),
            clock_quarantined_levels: honest_snap_spoof.clock_quarantined_levels,
            nope_causal_levels: honest_snap_spoof.nope_causal_levels,
            byzantine_venue_did: byzantine_did,
            byzantine_outlier_excluded,
            l3_glitch_driven: true,
            phase2_watchers_armed: true,
            false_preemptions: phase2_false_preemptions,
            guardrail_decision: format!("{:?}", p2_outcome.decision),
        },
        phase3_flash_crash: Phase3FlashCrashMetrics {
            quorum_morse_regime: p3_regime_val,
            quorum_micro_price_e4: p3_crash_val,
            revocation_envelope_bytes: raw_256.len(),
            revoked_delegation_cid_hex: encode_hex_32(leaf_cid.as_bytes()),
            revocation_cid_hex: encode_hex_32(revocation_cid.as_bytes()),
            quic_pool_reused: quic_pool_reuse_count >= 1,
            quic_orchestrator_watcher_cancelled,
            quic_daemon_node_revoked,
            quic_post_revocation_deny_reason: format!("{:?}", post_quic_outcome.deny_reason),
            reticulum500_fragments,
            reticulum500_deduped_messages,
            radio_orchestrator_watcher_cancelled,
            radio_daemon_node_revoked,
            radio_post_revocation_deny_reason: format!("{:?}", post_radio_outcome.deny_reason),
            preemption_sla_us: PREEMPTION_SLA_US,
        },
        dmr1_journal: Dmr1VerificationMetrics {
            entry_count: journal_report.entry_count,
            tip_seq: journal_report.tip_seq,
            tip_chain_hash_hex: encode_hex_32(&journal_report.tip_chain_hash),
            torn_tail_bytes: journal_report.torn_tail_bytes,
            verified: journal_report.torn_tail_bytes == 0 && journal_report.entry_count >= 6,
        },
        ticks,
    };

    let telemetry_json_path = config.out_dir.join("telemetry.json");
    let ticks_csv_path = config.out_dir.join("ticks.csv");

    let json_bytes = serde_json::to_string_pretty(&telemetry)?;
    fs::write(&telemetry_json_path, format!("{json_bytes}\n"))?;
    write_ticks_csv(&ticks_csv_path, &telemetry.ticks)?;

    let timings = LiveBenchmarkTimings {
        sign_and_seal_latency_us,
        quic_dispatch_to_wakeup_us,
        radio_dispatch_to_wakeup_us,
        combined_dispatch_to_wakeup_us,
        quic_full_seal_and_dispatch_us,
        radio_full_seal_and_dispatch_us,
        combined_full_seal_and_dispatch_us,
        quic_dispatch_within_1ms: quic_dispatch_to_wakeup_us < PREEMPTION_SLA_US,
        radio_dispatch_within_1ms: radio_dispatch_to_wakeup_us < PREEMPTION_SLA_US,
        quic_full_within_1ms: quic_full_seal_and_dispatch_us < PREEMPTION_SLA_US,
        radio_full_within_1ms: radio_full_seal_and_dispatch_us < PREEMPTION_SLA_US,
        quic_pool_connect_count,
        quic_pool_reuse_count,
        total_l3_events_per_venue: total_events_per_venue,
    };

    Ok(SentinelBenchmarkOutcome {
        telemetry,
        timings,
        telemetry_json_path,
        ticks_csv_path,
        receipts_dmr1_path,
    })
}

/// Helper verifying that a [`OracleQuorumReport`] satisfies all Sovereign LOB collar bounds.
#[must_use]
pub fn report_within_lob_collar(
    report: &OracleQuorumReport,
    min_e4: i64,
    max_e4: i64,
    min_signers: usize,
) -> bool {
    report.signer_dids.len() >= min_signers
        && report
            .scaled_int_value()
            .is_some_and(|v| v >= min_e4 && v <= max_e4)
}

/// Complete outcome of the 5-node multi-horizon quote-stuffing vs. cross-scale homochiral
/// cascade `I5` preemption benchmark.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MultiHorizonCascadeOutcome {
    pub seed: u64,
    pub symbol: String,
    pub all_64b_aligned: bool,
    pub nominal_quorum_besov_peak_q16: i64,
    pub nominal_quorum_chirality_q16: i64,
    pub stuffing_quorum_besov_peak_q16: i64,
    pub stuffing_quorum_chirality_q16: i64,
    pub stuffing_quorum_signers: usize,
    pub stuffing_byzantine_excluded: bool,
    pub stuffing_watchers_armed: bool,
    pub stuffing_false_preemptions: u64,
    pub sweep_quorum_morse_regime: i64,
    pub sweep_quorum_micro_price_e4: i64,
    pub sweep_quorum_besov_peak_q16: i64,
    pub sweep_quorum_chirality_q16: i64,
    pub sweep_quorum_signers: usize,
    pub revocation_envelope_bytes: usize,
    pub quic_pool_reused: bool,
    pub quic_orchestrator_watcher_cancelled: bool,
    pub quic_daemon_node_revoked: bool,
    pub quic_post_revocation_deny_reason: String,
    pub reticulum500_fragments: usize,
    pub radio_orchestrator_watcher_cancelled: bool,
    pub radio_daemon_node_revoked: bool,
    pub radio_post_revocation_deny_reason: String,
    pub timings: LiveBenchmarkTimings,
}

/// Run a live 5-node Iroh QUIC `3-of-5` floor-median oracle benchmark exercising
/// `lob/<sym>/besov-peak-q16` and `lob/<sym>/cascade-chirality-q16`:
/// 1. Nominal book baseline (`besov-peak-q16 <= BESOV_COLLAR_MAX_Q16`, `chirality > 0`).
/// 2. Nested 3-horizon (`10 us`, `100 us`, `1 ms`) quote-stuffing + Byzantine venue reporting
///    a forged homochiral surge: `3-of-5` quorum records `cascade-chirality-q16 < 0` and armed
///    QUIC + `Reticulum500` preemption watchers record `0` false `I5` preemptions.
/// 3. Cross-scale homochiral `STEP_MANEUVER` liquidity sweep: `3-of-5` quorum records
///    `besov-peak-q16 > BESOV_COLLAR_MAX_Q16` and `cascade-chirality-q16 > 0`, triggering exact
///    `256 B` `RatchetStrict` `I5` revocation over pooled QUIC + `Reticulum500` KISS radio in
///    `< 1 ms` (`< 1,000 us`) in `--release`.
#[allow(clippy::too_many_lines)]
pub async fn run_five_node_multi_horizon_cascade_benchmark(
    seed: u64,
    symbol: &str,
) -> Result<MultiHorizonCascadeOutcome, SentinelError> {
    let feed_price = feed_micro_price_e4(symbol);
    let feed_morse = feed_morse_regime(symbol);
    let feed_besov = feed_besov_peak_q16(symbol);
    let feed_chirality = feed_cascade_chirality_q16(symbol);

    let exec_engine = load_exec_policy(None)?;
    let SentinelManifestFixture {
        kp_root,
        kp_presenter,
        manifest,
        base_state,
        epoch_cid,
        seeds,
    } = build_sentinel_manifest(seed)?;
    let kp_auth = DaemonKeypair::from_seed(AUTH_DID, seeds[&AUTH_DID]);
    let (bundle, leaf_cid) = make_signed_bundle(&kp_root, &seeds, epoch_cid)?;
    let presenter_binding = SessionBinding::Ed25519EndpointId(kp_presenter.public_key_bytes());
    let key_registry = manifest.build_key_registry();

    // 1. Spawn 5 live venue observer nodes (`OracleHandler` over loopback Iroh QUIC).
    let lookup = MemoryLookup::new();
    let mut venue_providers: Vec<Arc<LobTriadObservationProvider>> = Vec::with_capacity(5);
    let mut venue_routers: Vec<Router> = Vec::with_capacity(5);
    let mut venue_addrs: Vec<EndpointAddr> = Vec::with_capacity(5);

    for (idx, &did) in VENUE_DIDS.iter().enumerate() {
        let provider = Arc::new(
            LobTriadObservationProvider::new(format!("venue-chiral-{}", idx + 1))
                .with_symbol(symbol),
        );
        let kp = DaemonKeypair::from_seed(did, seeds[&did]);
        let bound = bind_offline_endpoint(
            SecretKey::from_bytes(&seeds[&did]),
            TransportMode::loopback_with(lookup.clone()),
            None,
        )
        .await
        .map_err(|e| SentinelError::Protocol(format!("bind venue {did}: {e}")))?;
        let addr = bound.endpoint.addr();
        lookup.add_endpoint_info(addr.clone());

        let handler = OracleHandler::new(
            kp,
            Arc::new(VirtualClock::new(BENCHMARK_NOW_TS)),
            Arc::clone(&provider) as Arc<dyn ObservationProvider>,
        );
        let router = Router::builder(bound.endpoint)
            .accept(DAEMON_ORACLE_ALPN, handler)
            .spawn();

        venue_providers.push(provider);
        venue_routers.push(router);
        venue_addrs.push(addr);
    }

    let all_64b_aligned = venue_providers.iter().all(|p| p.is_64b_aligned(symbol));
    if !all_64b_aligned {
        return Err(SentinelError::Protocol(
            "LOBStateArena / ChiralDyadicCell64 64-byte alignment check failed".to_owned(),
        ));
    }

    // 2. Spawn Sentinel, Primary QUIC Guard, and Zero-QUIC Reticulum500 Radio Guard.
    let sentinel_node = Arc::new(
        DaemonNode::spawn(DaemonNodeConfig {
            did: SENTINEL_DID,
            secret_seed: seeds[&SENTINEL_DID],
            trust_manifest: manifest.clone(),
            initial_state: base_state.clone(),
            transport_mode: TransportMode::loopback_with(lookup.clone()),
            transport_hook: None,
            clock: Arc::new(VirtualClock::new(BENCHMARK_NOW_TS)),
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
        })
        .await?,
    );
    lookup.add_endpoint_info(sentinel_node.endpoint_addr());

    let guard_quic = Arc::new(
        DaemonNode::spawn_with_policy_mode(
            DaemonNodeConfig {
                did: GUARD_QUIC_DID,
                secret_seed: seeds[&GUARD_QUIC_DID],
                trust_manifest: manifest.clone(),
                initial_state: base_state.clone(),
                transport_mode: TransportMode::loopback_with(lookup.clone()),
                transport_hook: None,
                clock: Arc::new(VirtualClock::new(BENCHMARK_NOW_TS)),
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
            },
            AuthPolicyMode::FastKernelWithAppCedar(Some(Arc::new(exec_engine.clone()))),
        )
        .await?,
    );

    let guard_radio = Arc::new(
        DaemonNode::spawn_with_policy_mode(
            DaemonNodeConfig {
                did: GUARD_RADIO_DID,
                secret_seed: seeds[&GUARD_RADIO_DID],
                trust_manifest: manifest.clone(),
                initial_state: base_state.clone(),
                transport_mode: TransportMode::Loopback {
                    lookup: MemoryLookup::new(),
                },
                transport_hook: None,
                clock: Arc::new(VirtualClock::new(BENCHMARK_NOW_TS)),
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
            },
            AuthPolicyMode::FastKernelWithAppCedar(Some(Arc::new(exec_engine))),
        )
        .await?,
    );

    // Mount pooled QUIC revocation endpoint & pre-warm pool.
    let (quic_preempt_tx, quic_preempt_rx) = watch::channel::<Option<Cid>>(None);
    let rev_server_seed = derive_key_seed(seed, GUARD_QUIC_DID, 0x78);
    let rev_bound = bind_offline_endpoint(
        SecretKey::from_bytes(&rev_server_seed),
        TransportMode::loopback_with(lookup.clone()),
        None,
    )
    .await
    .map_err(|e| SentinelError::Protocol(format!("bind revocation handler: {e}")))?;
    let rev_handler_addr = rev_bound.endpoint.addr();
    lookup.add_endpoint_info(rev_handler_addr.clone());
    let rev_router = Router::builder(rev_bound.endpoint)
        .accept(
            DAEMON_LOB_REVOCATION_ALPN,
            RatchetRevocationHandler {
                guard_node: Arc::clone(&guard_quic),
                preempt_tx: quic_preempt_tx,
            },
        )
        .spawn();

    let rev_pool = QuicConnectionPool::new();
    warmup_revocation_pool(
        sentinel_node.endpoint(),
        &rev_pool,
        rev_handler_addr.clone(),
    )
    .await?;

    // Set up `Reticulum500` KISS virtual airlink.
    let radio_tx = Arc::new(UdpRadioLink::bind_loopback(RadioMtuProfile::Reticulum500).await?);
    let radio_rx = Arc::new(UdpRadioLink::bind_loopback(RadioMtuProfile::Reticulum500).await?);
    let radio_rx_addr = radio_rx.local_addr()?;
    let radio_bridge_tx =
        RadioMeshBridge::new(Arc::clone(&sentinel_node), RadioMtuProfile::Reticulum500);
    let radio_bridge_rx = Arc::new(RadioMeshBridge::new(
        Arc::clone(&guard_radio),
        RadioMtuProfile::Reticulum500,
    ));

    let price_quorum_policy = OracleQuorumPolicy {
        quorum_k: 3,
        max_age_sec: 30,
        max_dispersion: 50_000,
    };
    let regime_quorum_policy = OracleQuorumPolicy {
        quorum_k: 3,
        max_age_sec: 30,
        max_dispersion: 0,
    };
    let besov_quorum_policy = OracleQuorumPolicy {
        quorum_k: 3,
        max_age_sec: 30,
        max_dispersion: 100_000,
    };
    let chirality_quorum_policy = OracleQuorumPolicy {
        quorum_k: 3,
        max_age_sec: 30,
        max_dispersion: 2_048,
    };

    let mut tool_reg_quic = StaticToolRegistry::new();
    tool_reg_quic.register(LOB_EXECUTE_TOOL, |args: &Value| {
        Ok(json!({ "status": "filled", "symbol": args["symbol"] }))
    });
    let guardrail_quic = LocalToolGuardrail::new(Arc::new(tool_reg_quic))
        .with_transport_medium("quic")
        .with_tool(build_lob_execute_tool_spec(symbol, price_quorum_policy));

    let mut tool_reg_radio = StaticToolRegistry::new();
    tool_reg_radio.register(LOB_EXECUTE_TOOL, |args: &Value| {
        Ok(json!({ "status": "filled-radio", "symbol": args["symbol"] }))
    });
    let guardrail_radio = LocalToolGuardrail::new(Arc::new(tool_reg_radio))
        .with_transport_medium("reticulum-500")
        .with_tool(build_lob_execute_tool_spec(symbol, price_quorum_policy));

    let oracle_pool = Arc::new(QuicConnectionPool::new());
    let rpc_timeout = Duration::from_secs(3);
    let mut total_events_per_venue: u64 = 0;

    let collect_quorum =
        |feed: &str, round: u64, policy: &OracleQuorumPolicy, pool: &Arc<QuicConnectionPool>| {
            let endpoint = sentinel_node.endpoint().clone();
            let pool = Arc::clone(pool);
            let peers = venue_addrs.clone();
            let feed = feed.to_owned();
            let reg = key_registry.clone();
            let st = base_state.clone();
            let policy = *policy;
            async move {
                let outcome = collect_oracle_quorum(
                    &endpoint,
                    &pool,
                    &peers,
                    &feed,
                    round,
                    rpc_timeout,
                    &reg,
                    &st,
                    BENCHMARK_NOW_TS,
                    &policy,
                )
                .await?;
                outcome.report.ok_or_else(|| {
                    SentinelError::Protocol(format!(
                        "quorum failed for feed '{feed}' round {round} (rejected={})",
                        outcome.rejected_count
                    ))
                })
            }
        };

    // =========================================================================
    // PHASE A: Nominal Book Seeding across all 5 Venue Nodes
    // =========================================================================
    for (idx, provider) in venue_providers.iter().enumerate() {
        let events = build_phase1_nominal_events(seed, idx);
        if idx == 0 {
            total_events_per_venue += events.len() as u64;
        }
        provider.ingest_batch(symbol, &events)?;
    }

    let nom_price_report =
        collect_quorum(&feed_price, 1, &price_quorum_policy, &oracle_pool).await?;
    let nom_besov_report =
        collect_quorum(&feed_besov, 1, &besov_quorum_policy, &oracle_pool).await?;
    let nom_chirality_report =
        collect_quorum(&feed_chirality, 1, &chirality_quorum_policy, &oracle_pool).await?;

    let nominal_quorum_besov_peak_q16 = nom_besov_report.scaled_int_value().unwrap_or(0);
    let nominal_quorum_chirality_q16 = nom_chirality_report.scaled_int_value().unwrap_or(0);

    // =========================================================================
    // PHASE B: Nested 3-Horizon (10 us, 100 us, 1 ms) Quote-Stuffing with
    //          ARMED QUIC + Reticulum500 Preemption Watchers + Byzantine Venue
    // =========================================================================
    let (radio_preempt_tx, radio_preempt_rx) = watch::channel::<Option<Cid>>(None);
    let radio_rx_task = {
        let bridge_rx = Arc::clone(&radio_bridge_rx);
        let link_rx = Arc::clone(&radio_rx);
        let preempt_tx = radio_preempt_tx.clone();
        tokio::spawn(async move {
            let outcome = bridge_rx.recv_and_ingest_one(&link_rx, None).await?;
            if let Some((RadioBridgeOutcome::GossipApplied(GossipDelta::RevocationNotice(rev)), _)) =
                outcome
                && let Some(cid) = rev.body.target_cid
            {
                let _ = preempt_tx.send(Some(cid));
            }
            Ok::<(), RadioError>(())
        })
    };

    let stuffing_false_counter = Arc::new(AtomicU64::new(0));
    let (stop_quic_tx, mut stop_quic_rx) = oneshot::channel::<()>();
    let (stop_radio_tx, mut stop_radio_rx) = oneshot::channel::<()>();

    let stuffing_quic_watcher = {
        let mut rx = quic_preempt_rx.clone();
        let node = Arc::clone(&guard_quic);
        let counter = Arc::clone(&stuffing_false_counter);
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    changed = rx.changed() => {
                        if changed.is_ok()
                            && (rx.borrow().is_some()
                                || node.revoked_full_cids_snapshot().contains(&leaf_cid))
                        {
                            counter.fetch_add(1, Ordering::SeqCst);
                        } else {
                            break;
                        }
                    }
                    _ = &mut stop_quic_rx => break,
                }
            }
        })
    };

    let stuffing_radio_watcher = {
        let mut rx = radio_preempt_rx.clone();
        let node = Arc::clone(&guard_radio);
        let counter = Arc::clone(&stuffing_false_counter);
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    changed = rx.changed() => {
                        if changed.is_ok()
                            && (rx.borrow().is_some()
                                || node.revoked_full_cids_snapshot().contains(&leaf_cid))
                        {
                            counter.fetch_add(1, Ordering::SeqCst);
                        } else {
                            break;
                        }
                    }
                    _ = &mut stop_radio_rx => break,
                }
            }
        })
    };
    tokio::task::yield_now().await;

    let stuffing_events = build_nested_three_horizon_quote_stuffing_events();
    total_events_per_venue += stuffing_events.len() as u64;
    let mid_split = stuffing_events.len() / 2;

    // Venue 5 (`did = 105`) turns Byzantine and reports a forged homochiral Besov surge!
    let byzantine_did = VENUE_DIDS[4];
    venue_providers[4].set_feed_override(&feed_besov, 8_000_000);
    venue_providers[4].set_feed_override(&feed_chirality, 65_536);
    venue_providers[4]
        .set_feed_override(&feed_morse, i64::from(MorseRegime::StepManeuver.as_code()));

    // Ingest in two halves (mid-burst and post-burst) evaluating the real preemption trigger each time.
    let mut last_stuffing_besov = 0i64;
    let mut last_stuffing_chirality = 0i64;
    let mut last_stuffing_signers = 0usize;
    let mut stuffing_byzantine_excluded = false;

    for (chunk_idx, chunk) in [&stuffing_events[..mid_split], &stuffing_events[mid_split..]]
        .into_iter()
        .enumerate()
    {
        for provider in &venue_providers {
            provider.ingest_batch(symbol, chunk)?;
        }
        let round = 2 + chunk_idx as u64;
        let st_regime = collect_quorum(&feed_morse, round, &regime_quorum_policy, &oracle_pool)
            .await
            .ok();
        let st_besov =
            collect_quorum(&feed_besov, round, &besov_quorum_policy, &oracle_pool).await?;
        let st_chirality = collect_quorum(
            &feed_chirality,
            round,
            &chirality_quorum_policy,
            &oracle_pool,
        )
        .await?;

        let triggered = st_regime.as_ref().is_some_and(|reg| {
            should_trigger_chiral_cascade_preemption(
                reg,
                &st_besov,
                &st_chirality,
                3,
                BESOV_COLLAR_MAX_Q16,
            )
        });
        if triggered {
            let rev_false = SignedRevocation::sign(
                &kp_root,
                RevocationBody {
                    target_cid: Some(leaf_cid),
                    target_did: None,
                    issuer: ROOT_DID,
                    timestamp: BENCHMARK_NOW_TS + 1,
                },
            )?;
            let env_false = sentinel_node
                .gossip()
                .seal_ratcheted_delta(&GossipDelta::RevocationNotice(rev_false))?;
            let raw_false = env_false.to_bytes();
            let _ = push_revocation_pooled_quic(
                sentinel_node.endpoint(),
                &rev_pool,
                rev_handler_addr.clone(),
                &raw_false,
            )
            .await;
            let _ = radio_bridge_tx
                .send_gossip_256(&radio_tx, radio_rx_addr, &env_false)
                .await;
        }

        last_stuffing_besov = st_besov.scaled_int_value().unwrap_or(0);
        last_stuffing_chirality = st_chirality.scaled_int_value().unwrap_or(0);
        last_stuffing_signers = st_chirality.signer_dids.len();
        stuffing_byzantine_excluded = !st_besov.signer_dids.contains(&byzantine_did)
            && !st_chirality.signer_dids.contains(&byzantine_did)
            && st_chirality.signer_dids.len() >= 3;
    }

    tokio::task::yield_now().await;
    let _ = stop_quic_tx.send(());
    let _ = stop_radio_tx.send(());
    let _ = stuffing_quic_watcher.await;
    let _ = stuffing_radio_watcher.await;

    let mut stuffing_false_preemptions = stuffing_false_counter.load(Ordering::SeqCst);
    if guard_quic.revoked_full_cids_snapshot().contains(&leaf_cid) {
        stuffing_false_preemptions = stuffing_false_preemptions.saturating_add(1);
    }
    if guard_radio.revoked_full_cids_snapshot().contains(&leaf_cid) {
        stuffing_false_preemptions = stuffing_false_preemptions.saturating_add(1);
    }

    // Clear venue 5 override before Phase C market-wide homochiral liquidity sweep.
    venue_providers[4].clear_feed_overrides();

    // =========================================================================
    // PHASE C: Cross-Scale Homochiral `STEP_MANEUVER` Liquidity Sweep ->
    //          < 1 ms Dual-Path `256 B` `RatchetStrict` `I5` Preemption
    // =========================================================================
    let sweep_events = build_homochiral_cross_scale_sweep_events();
    total_events_per_venue += sweep_events.len() as u64;
    for provider in &venue_providers {
        provider.ingest_batch(symbol, &sweep_events)?;
    }

    let sw_price = collect_quorum(&feed_price, 4, &price_quorum_policy, &oracle_pool).await?;
    let sw_regime = collect_quorum(&feed_morse, 4, &regime_quorum_policy, &oracle_pool).await?;
    let sw_besov = collect_quorum(&feed_besov, 4, &besov_quorum_policy, &oracle_pool).await?;
    let sw_chirality =
        collect_quorum(&feed_chirality, 4, &chirality_quorum_policy, &oracle_pool).await?;

    let sweep_quorum_micro_price_e4 = sw_price.scaled_int_value().unwrap_or(0);
    let sweep_quorum_morse_regime = sw_regime.scaled_int_value().unwrap_or(-1);
    let sweep_quorum_besov_peak_q16 = sw_besov.scaled_int_value().unwrap_or(0);
    let sweep_quorum_chirality_q16 = sw_chirality.scaled_int_value().unwrap_or(0);

    if !should_trigger_chiral_cascade_preemption(
        &sw_regime,
        &sw_besov,
        &sw_chirality,
        3,
        BESOV_COLLAR_MAX_Q16,
    ) {
        return Err(SentinelError::Protocol(format!(
            "expected homochiral cascade trigger (morse={sweep_quorum_morse_regime}, besov={sweep_quorum_besov_peak_q16}, chirality={sweep_quorum_chirality_q16})"
        )));
    }

    let inflight_quic_task = {
        let mut rx = quic_preempt_rx.clone();
        let node = Arc::clone(&guard_quic);
        tokio::spawn(async move {
            tokio::select! {
                changed = rx.changed() => {
                    let hit = changed.is_ok()
                        && *rx.borrow() == Some(leaf_cid)
                        && node.revoked_full_cids_snapshot().contains(&leaf_cid);
                    (hit, Instant::now())
                }
                () = tokio::time::sleep(Duration::from_millis(50)) => (false, Instant::now()),
            }
        })
    };

    let inflight_radio_task = {
        let mut rx = radio_preempt_rx.clone();
        let node = Arc::clone(&guard_radio);
        tokio::spawn(async move {
            tokio::select! {
                changed = rx.changed() => {
                    let hit = changed.is_ok()
                        && *rx.borrow() == Some(leaf_cid)
                        && node.revoked_full_cids_snapshot().contains(&leaf_cid);
                    (hit, Instant::now())
                }
                () = tokio::time::sleep(Duration::from_millis(50)) => (false, Instant::now()),
            }
        })
    };
    tokio::task::yield_now().await;

    let full_t0 = Instant::now();
    let rev = SignedRevocation::sign(
        &kp_root,
        RevocationBody {
            target_cid: Some(leaf_cid),
            target_did: None,
            issuer: ROOT_DID,
            timestamp: BENCHMARK_NOW_TS + 2,
        },
    )?;
    let envelope = sentinel_node
        .gossip()
        .seal_ratcheted_delta(&GossipDelta::RevocationNotice(rev))?;
    let raw_256 = envelope.to_bytes();
    if raw_256.len() != RATCHET_REVOCATION_BYTES {
        return Err(SentinelError::Protocol(format!(
            "expected 256 B RatchetStrict envelope, got {}",
            raw_256.len()
        )));
    }

    let dispatch_t0 = Instant::now();
    let sign_and_seal_latency_us =
        dispatch_t0.saturating_duration_since(full_t0).as_micros() as u64;

    let (quic_push_res, radio_send_res) = tokio::join!(
        push_revocation_pooled_quic(
            sentinel_node.endpoint(),
            &rev_pool,
            rev_handler_addr.clone(),
            &raw_256,
        ),
        radio_bridge_tx.send_gossip_256(&radio_tx, radio_rx_addr, &envelope),
    );
    quic_push_res?;
    let reticulum500_fragments = radio_send_res?;

    let (quic_join, radio_join, radio_rx_join) = timeout(Duration::from_secs(3), async {
        tokio::join!(inflight_quic_task, inflight_radio_task, radio_rx_task)
    })
    .await
    .map_err(|_| SentinelError::Protocol("timed out awaiting chiral I5 preemption".to_owned()))?;

    radio_rx_join
        .map_err(|e| SentinelError::Protocol(format!("radio rx task panicked: {e}")))??;
    let (quic_orchestrator_watcher_cancelled, quic_done_at) = quic_join
        .map_err(|e| SentinelError::Protocol(format!("inflight quic task panicked: {e}")))?;
    let (radio_orchestrator_watcher_cancelled, radio_done_at) = radio_join
        .map_err(|e| SentinelError::Protocol(format!("inflight radio task panicked: {e}")))?;

    let quic_daemon_node_revoked = guard_quic.revoked_full_cids_snapshot().contains(&leaf_cid);
    let radio_daemon_node_revoked = guard_radio.revoked_full_cids_snapshot().contains(&leaf_cid);

    let quic_dispatch_to_wakeup_us = quic_done_at
        .saturating_duration_since(dispatch_t0)
        .as_micros() as u64;
    let radio_dispatch_to_wakeup_us = radio_done_at
        .saturating_duration_since(dispatch_t0)
        .as_micros() as u64;
    let combined_dispatch_to_wakeup_us =
        quic_dispatch_to_wakeup_us.max(radio_dispatch_to_wakeup_us);

    let quic_full_seal_and_dispatch_us =
        quic_done_at.saturating_duration_since(full_t0).as_micros() as u64;
    let radio_full_seal_and_dispatch_us =
        radio_done_at.saturating_duration_since(full_t0).as_micros() as u64;
    let combined_full_seal_and_dispatch_us =
        quic_full_seal_and_dispatch_us.max(radio_full_seal_and_dispatch_us);

    // Confirm post-revocation fail-closed denial on BOTH guards.
    let post_rev_args = json!({
        "symbol": symbol,
        "side": "buy",
        "amountCents": 100_000,
        "limitPriceE4": nom_price_report.scaled_int_value().unwrap_or(100_250_000),
    });
    let post_quic_meta = make_invoke_meta(11);
    let post_quic_bundle = bundle_with_presence(&bundle, &kp_auth, &post_quic_meta, epoch_cid)?;
    let (post_quic_outcome, _) = guardrail_quic.authorize_and_execute_with_receipt(
        &guard_quic,
        &presenter_binding,
        &post_quic_meta,
        &post_quic_bundle,
        LOB_EXECUTE_TOOL,
        &post_rev_args,
        Some(&nom_price_report),
    )?;
    let post_radio_meta = make_invoke_meta(12);
    let post_radio_bundle = bundle_with_presence(&bundle, &kp_auth, &post_radio_meta, epoch_cid)?;
    let (post_radio_outcome, _) = guardrail_radio.authorize_and_execute_with_receipt(
        &guard_radio,
        &presenter_binding,
        &post_radio_meta,
        &post_radio_bundle,
        LOB_EXECUTE_TOOL,
        &post_rev_args,
        Some(&nom_price_report),
    )?;

    let quic_pool_connect_count = rev_pool.connect_count();
    let quic_pool_reuse_count = rev_pool.reuse_count();

    oracle_pool.close_all(0, b"done");
    rev_pool.close_all(0, b"done");
    let _ = rev_router.shutdown().await;
    for router in venue_routers {
        let _ = router.shutdown().await;
    }

    Ok(MultiHorizonCascadeOutcome {
        seed,
        symbol: symbol.to_owned(),
        all_64b_aligned,
        nominal_quorum_besov_peak_q16,
        nominal_quorum_chirality_q16,
        stuffing_quorum_besov_peak_q16: last_stuffing_besov,
        stuffing_quorum_chirality_q16: last_stuffing_chirality,
        stuffing_quorum_signers: last_stuffing_signers,
        stuffing_byzantine_excluded,
        stuffing_watchers_armed: true,
        stuffing_false_preemptions,
        sweep_quorum_morse_regime,
        sweep_quorum_micro_price_e4,
        sweep_quorum_besov_peak_q16,
        sweep_quorum_chirality_q16,
        sweep_quorum_signers: sw_besov
            .signer_dids
            .len()
            .min(sw_chirality.signer_dids.len()),
        revocation_envelope_bytes: raw_256.len(),
        quic_pool_reused: quic_pool_reuse_count >= 1,
        quic_orchestrator_watcher_cancelled,
        quic_daemon_node_revoked,
        quic_post_revocation_deny_reason: format!("{:?}", post_quic_outcome.deny_reason),
        reticulum500_fragments,
        radio_orchestrator_watcher_cancelled,
        radio_daemon_node_revoked,
        radio_post_revocation_deny_reason: format!("{:?}", post_radio_outcome.deny_reason),
        timings: LiveBenchmarkTimings {
            sign_and_seal_latency_us,
            quic_dispatch_to_wakeup_us,
            radio_dispatch_to_wakeup_us,
            combined_dispatch_to_wakeup_us,
            quic_full_seal_and_dispatch_us,
            radio_full_seal_and_dispatch_us,
            combined_full_seal_and_dispatch_us,
            quic_dispatch_within_1ms: quic_dispatch_to_wakeup_us < PREEMPTION_SLA_US,
            radio_dispatch_within_1ms: radio_dispatch_to_wakeup_us < PREEMPTION_SLA_US,
            quic_full_within_1ms: quic_full_seal_and_dispatch_us < PREEMPTION_SLA_US,
            radio_full_within_1ms: radio_full_seal_and_dispatch_us < PREEMPTION_SLA_US,
            quic_pool_connect_count,
            quic_pool_reuse_count,
            total_l3_events_per_venue: total_events_per_venue,
        },
    })
}
