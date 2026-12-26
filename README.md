# aegis-triad-mesh

[![CI](https://github.com/sneed-and-feed/aegis-triad-mesh/actions/workflows/ci.yml/badge.svg)](https://github.com/sneed-and-feed/aegis-triad-mesh/actions/workflows/ci.yml)
[![License: CC0-1.0](https://img.shields.io/badge/License-CC0--1.0-lightgrey.svg)](LICENSE)
[![Rust 2024](https://img.shields.io/badge/Rust-2024_%7C_%23!%5Bforbid(unsafe__code)%5D_Verticals-orange.svg)](Cargo.toml)
[![Cedar 4.15 + cvc5](https://img.shields.io/badge/Cedar_4.15-cvc5_1.3.1_SymCC_Verified-00c853.svg)](policies/)
[![Offline Studio](https://img.shields.io/badge/Studio-HTML5_%2B_WASM_SIMD128_%2B_BLAKE3-00b0ff.svg)](studio/aegis_swarm_studio.html)

**`aegis-triad-mesh`** is a standalone Rust composition workspace uniting the formally verified offline protocol stack of [`daemon-mesh-verify`](https://github.com/sneed-and-feed/daemon-mesh-verify) with the zero-dependency `#![no_std]` bare-metal numerical kernels of [`triad-core`](https://github.com/sneed-and-feed/triad-core), [`stylo`](https://github.com/sneed-and-feed/stylo), and [`lob-triad`](https://github.com/sneed-and-feed/lob-triad).

All three vertical crates (`aegis-stylo-swarm`, `aegis-lob-sentinel`, `aegis-mcp-suite`) enforce `#![forbid(unsafe_code)]` and `BTreeMap`/`BTreeSet`-only determinism, isolating 64-byte-aligned arena glue inside `aegis-triad-bridge`.

---

## Architecture

```mermaid
flowchart TB
    subgraph Kernels["Bare-Metal #![no_std] Triad Kernels"]
        T["triad-core<br/>(894,912 B Arena, SO(16)/SO(6)/SE(2), PathionQ88)"]
        S["stylo<br/>(677,952 B Arena, EO/IR Tracker, 6-DOF GNC)"]
        L["lob-triad<br/>(254,720 B Arena, L3 Book, H_clock/G_act, Morse)"]
    end

    B["aegis-triad-bridge<br/>(Isolated 64B-Aligned Safe Wrapper)"]
    T --> B
    S --> B
    L --> B

    subgraph Mesh["daemon-mesh-verify Protocol & Guardrails"]
        G["mesh-guard (I1-I7 MCP Sidecar, DMR1 Journal)"]
        O["mesh-oracle (K-of-N Byzantine Floor-Median Quorum)"]
        R["mesh-radio (Zero-QUIC LoRa-237 / Reticulum-500 KISS)"]
        I["mesh-iroh (Offline Iroh 1.7, RatchetStrict, AppCedar + cvc5)"]
    end

    B --> V1["aegis-stylo-swarm<br/>Off-Grid EO/IR, LoRa-237 & 6-DOF Moreau GNC"]
    B --> V2["aegis-lob-sentinel<br/>5-Node L3 Spoofing Purification & I5 Preemption"]
    B --> V3["aegis-mcp-suite<br/>Dual-Era 12-Tool Deterministic MCP Server"]

    Mesh --> V1
    Mesh --> V2
    Mesh --> V3

    V1 --> ST["studio/aegis_swarm_studio.html<br/>Single-File Offline HTML5 + WASM SIMD128 + BLAKE3"]
```

---

## Verticals & Verified Benchmarks

### 1. `aegis-stylo-swarm` — Off-Grid Multi-Gimbal EO/IR, LoRa-237 & 6-DOF Moreau GNC
- **Multi-Gimbal Anti-Decoy Oracle (`StyloSwarmObservationProvider`):** Runs three 64-byte-aligned `TrackerStateArena` instances (`677,952 B` each) over `128×128` 240 Hz focal-plane streams (`Scenario 03` symmetric 4-way diagonal crossing through `(64, 64)` with `min_pairwise_px <= 0.413 px` + `Scenario 04` 12-target decoy swarm + `18 px` solar glints), separating active command vehicles (`G_act`: `min_eta_q14 = 16,384 >= 5,000`) from slaved repeater decoys (`Omega_reg`: `max_decoy_eta_q14 = 819 < 5,000`) with honest measured swap counts (`0` swaps on seed 42; `36` S03 / `3` S04 swaps across 30 jittered gimbal runs).
- **Zero-QUIC `MeshtasticLoRa237` Transport:** Pure in-memory `OffGridRadioPeer` (`quic_endpoints_instantiated_total = 0`) carrying `OracleQuorumReport`s, `640 B` `ClassicBle` warm cells (3 LoRa frags), and `256 B` `RatchetStrict` revocations (2 LoRa frags) over `UdpRadioLink` with CRC-16/CCITT-FALSE, deterministic drop recovery (`20` drops recovered, `10` deduped), and `32,320 B` measured KISS wire traffic across 10 seeds.
- **Guarded 6-DOF Terminal RPO GNC:** Gates HCW terminal burns (`R_0 = 500 m -> <= 0.04996 m`, `10/10` soft docks) through `MorseFilteredRangingSensor` (`TPR = 1.000`, `FPR = 0.000` at `40 cm`), `TriadEngine::moreau_contact_se2` (`6,157` clamps, `min delta v_n = 0.0 >= 0`), `AppCedarEngine` (`cvc5` `MonotonicNarrowing` proved), `SessionLeaseLedger` millinewton-second `delta-v` caps, and live in-loop pre-burn `I5` revocation checks (`36,197` checks; mid-flight step-200 `256 B` LoRa revocation halts all `200/200` subsequent burns across `10/10` seeds), sealing a verifiable `580`-entry `DMR1` journal (`results/aegis_e2e_receipts.dmr1`).

### 2. `aegis-lob-sentinel` — Spoofing-Purified `K-of-N` Oracle & Sub-Millisecond `I5` Preemption
- **`LobTriadObservationProvider`:** Wraps a 64-byte-aligned `LOBStateArena` (`254,720 B`) per venue node across 5 live `OracleHandler` nodes, exposing deterministic `ScaledInt` feeds `lob/<sym>/micro-price-e4`, `lob/<sym>/ofi-purified-i64`, and `lob/<sym>/morse-regime` (`0..=3`).
- **Spoofing, Glitch & Byzantine Resilience:** Armed Phase 2 watchers record `0` observed false preemptions under predatory ask-layering (`OFI_raw = -20,000` vs `OFI_purified = +19,800`, `3-of-5` floor-median quorum `19,799`), an L3-ingested 1-tick Morse glitch (`ADD -> CANCEL` `1 µs` later -> `PendingImpulse` -> `GlintRejected`), and a Byzantine venue outlier (`did=105`).
- **`cvc5 1.3.1` SymCC & Sub-Millisecond `I5` Preemption:** Proves strict bidirectional `MonotonicNarrowing` (`sovereign_lob_tightened.cedar => sovereign_lob_exec.cedar`). On a structural `STEP_MANEUVER` liquidity sweep, a `256 B` `RatchetStrict` revocation cancels orchestrator watchers and enforces `DenyReason::RevokedCid` on both guards well under `< 1 ms` in `--release` (`sign+seal = 54 µs`; pooled QUIC `386 µs` dispatch / **`441 µs` full**; `Reticulum500` KISS `380 µs` dispatch / **`434 µs` full**), sealing a verified `DMR1` journal.

### 3. `aegis-mcp-suite` — Deterministic Dual-Era 12-Tool MCP Server
- Exposes **12 live-computed deterministic MCP tools** (`triad_so_skew_step`, `triad_cayley_so16`, `triad_kelvin_mandel_so6`, `triad_moreau_contact_se2`, `triad_morse_gate_1d`, `triad_pathion_q88_mul`, `stylo_track_sequence_y8`, `stylo_gnc_6dof_audit`, `lob_purify_l3_stream`, `lob_morse_regime_audit`, `aegis_verify_formal_invariants`, `aegis_arena_telemetry`) over both MCP `2025-11-25` (`stdio`) and `2026-07-28` (`server/discover` Streamable HTTP).
- Ships with schema-validated `policies/triad_mcp_suite.cedar` (`cvc5` `MonotonicNarrowing` verified) and `policies/mcp-lock.json` pinned via `daemon-mesh guard pin`, with `7/7` E2E tests verifying Invariants `I1–I7` (descriptor tamper quarantine, conservative-top annotations, spend cap & monotonic taint egress, `I7` 3-cycle thrash quarantine & Morse spend deferral, and `DMR1` receipt verification).

### 4. Offline HTML5 + WASM SIMD128 & BLAKE3 Studio (`studio/aegis_swarm_studio.html`)
- Single-file (`67,613 B`), zero-CDN workstation opening directly over `file://` with strict offline CSP (`default-src 'none'; connect-src 'none'`), semantic accessible HTML/CSS, and an inline compiled **`11,408 B` `#![no_std]` `wasm32-unknown-unknown` `+simd128` module** (`164` `0xFD` SIMD128 opcode bytes + pure-Rust BLAKE3-256 verified against official Merkle test vectors).
- Synchronizes 4 interactive panes: (1) EO/IR anti-decoy reticles & 6-DOF Moreau keep-out cone, (2) 16×2 L3 order book spoofing quarantine & Morse gate tape, (3) `237 B` LoRa KISS / `256 B` Ratchet / `640 B` Cell waterfall, and (4) live WASM invariant checks vs. offline formal-proof references + `DMR1` receipt export (`13/13` causal headless Chrome self-tests pass with `0` console/network errors).

---

## Quickstart

**Prerequisites:** Rust stable (`edition = "2024"`). Optional: [`cvc5 1.3.1`](https://github.com/cvc5/cvc5/releases/tag/cvc5-1.3.1) on `PATH` (or `$CVC5`) for live SymCC SMT policy refinement proofs, and `rustup target add wasm32-unknown-unknown` to rebuild the embedded studio WASM binary.

```bash
git clone https://github.com/sneed-and-feed/aegis-triad-mesh.git
cd aegis-triad-mesh

# Run full workspace test suite (24 tests across bridge, MCP suite, LOB sentinel, Stylo swarm)
CVC5="$(command -v cvc5)" SIM_POLICY_REQUIRE_CVC5=1 cargo test --workspace

# Verify <1 ms release I5 flash-crash preemption SLA (8 tests)
CVC5="$(command -v cvc5)" SIM_POLICY_REQUIRE_CVC5=1 cargo test --release -p aegis-lob-sentinel -- --nocapture

# Verify studio WASM kernel BLAKE3-256 & causal tests (2 tests)
cargo test --manifest-path studio/wasm_kernel/Cargo.toml
```

### Deterministic CLI Replays & MCP Sidecar

```bash
# Blueprint 1: 10-seed byte-identical EO/IR + LoRa237 + 6-DOF GNC evaluation
cargo run --release -p aegis-stylo-swarm -- --seed 42 --seeds 10 --out ./tmp_run_a
cargo run --release -p aegis-stylo-swarm -- --seed 42 --seeds 10 --out ./tmp_run_b
diff -qr ./tmp_run_a ./tmp_run_b
diff -qr ./tmp_run_a ./results

# Blueprint 2: 5-node L3 spoofing + <1 ms flash-crash I5 preemption benchmark
cargo run --release -p aegis-lob-sentinel -- --seed 42 --out ./tmp_lob --require-cvc5

# Blueprint 3B: Run the 12-tool deterministic MCP server (stdio or --http 127.0.0.1:8787)
cargo run --release -p aegis-mcp-suite

# Rebuild the single-file offline HTML5 + WASM SIMD128 Studio
bash studio/build_studio_wasm.sh
```

---

## Repository Layout

```text
aegis-triad-mesh/
├── Cargo.toml                           # Standalone Rust 2024 workspace
├── Cargo.lock                           # Pinned reproducible dependency lockfile
├── LICENSE                              # CC0 1.0 Universal (CC0-1.0)
├── policies/
│   ├── stylo_swarm_gnc.cedar            # Blueprint 1: G_act quorum, delta-v lease & Moreau keep-out
│   ├── sovereign_lob_exec.cedar         # Blueprint 2: 3-of-5 purified LOB collar & taint caps
│   ├── sovereign_lob_tightened.cedar    # Blueprint 2: cvc5 SymCC MonotonicNarrowing refinement
│   ├── triad_mcp_suite.cedar            # Blueprint 3B: Descriptor-pinned MCP Cedar 4.15 policy
│   └── mcp-lock.json                    # 12-tool BLAKE3 lockfile pinned via daemon-mesh guard pin
├── crates/
│   ├── aegis-triad-bridge/              # Isolated 64B-aligned safe wrapper around Triad/Stylo/LOB arenas
│   ├── aegis-mcp-suite/                 # Blueprint 3B (#![forbid(unsafe_code)]): Dual-era 12-tool MCP server
│   ├── aegis-lob-sentinel/              # Blueprint 2 (#![forbid(unsafe_code)]): L3 purification & I5 preemption
│   └── aegis-stylo-swarm/               # Blueprint 1 (#![forbid(unsafe_code)]): EO/IR oracle, LoRa237 & 6-DOF GNC
├── studio/
│   ├── aegis_swarm_studio.html          # Single-file offline HTML5 + embedded WASM SIMD128 + BLAKE3 studio
│   ├── template.html                    # Studio source template
│   ├── build_studio_wasm.sh             # Reproducible wasm32 +simd128 builder & bundler
│   └── wasm_kernel/                     # Pure #![no_std] Rust SIMD128 + BLAKE3-256 kernel
└── results/                             # Deterministic 10-seed CSV/JSON/SVG telemetry & DMR1 receipt log
```

---

## License

Dedicated to the public domain under **CC0 1.0 Universal (`CC0-1.0`)** (see [`LICENSE`](LICENSE)).