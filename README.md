# aegis-triad-mesh

[![CI](https://github.com/sneed-and-feed/aegis-triad-mesh/actions/workflows/ci.yml/badge.svg)](https://github.com/sneed-and-feed/aegis-triad-mesh/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/version-v0.2.1-blue.svg)](Cargo.toml)
[![License: CC0-1.0](https://img.shields.io/badge/License-CC0--1.0-lightgrey.svg)](LICENSE)
[![Rust 2024](https://img.shields.io/badge/Rust-2024_%7C_%23!%5Bforbid(unsafe__code)%5D_Verticals-orange.svg)](Cargo.toml)
[![Cedar 4.15 + cvc5](https://img.shields.io/badge/Cedar_4.15-cvc5_1.3.1_SymCC_Verified-00c853.svg)](policies/)
[![Offline Studio](https://img.shields.io/badge/Studio-HTML5_%2B_WASM_SIMD128_%2B_BLAKE3-00b0ff.svg)](studio/aegis_swarm_studio.html)

**`aegis-triad-mesh` (`v0.2.1`)** is a standalone Rust composition workspace uniting the formally verified offline protocol stack of [`daemon-mesh-verify`](https://github.com/sneed-and-feed/daemon-mesh-verify) with the zero-dependency `#![no_std]` bare-metal numerical kernels of [`triad-core`](https://github.com/sneed-and-feed/triad-core), [`stylo`](https://github.com/sneed-and-feed/stylo), and [`lob-triad`](https://github.com/sneed-and-feed/lob-triad).

All three vertical crates (`aegis-stylo-swarm`, `aegis-lob-sentinel`, `aegis-mcp-suite`) and the `aegis-triad-bridge::chiral` kernel enforce `#![forbid(unsafe_code)]` and `BTreeMap`/`BTreeSet`-only determinism, isolating 64-byte-aligned arena glue inside `aegis-triad-bridge`.

---

## Architecture

```mermaid
flowchart TB
    subgraph Kernels["Bare-Metal #![no_std] Triad Kernels"]
        T["triad-core<br/>(894,912 B Arena, SO(16)/SO(6)/SE(2), PathionQ88)"]
        S["stylo<br/>(677,952 B Arena, EO/IR Tracker, 6-DOF GNC)"]
        L["lob-triad<br/>(254,720 B Arena, L3 Book, H_clock/G_act, Morse)"]
    end

    B["aegis-triad-bridge<br/>(64B-Aligned Safe Arenas + #![forbid(unsafe_code)] ChiralDyadicCell64)"]
    T --> B
    S --> B
    L --> B

    subgraph Mesh["daemon-mesh-verify Protocol & Guardrails (v0.2.1)"]
        G["mesh-guard (I1-I7 MCP Sidecar, DyadicBanachGuard, DMR1 Journal)"]
        O["mesh-oracle (K-of-N Byzantine Floor-Median Quorum)"]
        R["mesh-radio (Zero-QUIC LoRa-237 / Reticulum-500 KISS + ChiralAirtimeShaper)"]
        I["mesh-iroh (Offline Iroh 1.7, chiral_dyadic, RatchetStrict, AppCedar + cvc5)"]
    end

    B --> V1["aegis-stylo-swarm<br/>Off-Grid EO/IR, --helical-triad LoRa-237 & 6-DOF Moreau GNC"]
    B --> V2["aegis-lob-sentinel<br/>5-Node Multi-Horizon L3 Purification & <1 ms I5 Preemption"]
    B --> V3["aegis-mcp-suite<br/>Dual-Era 13-Tool Deterministic MCP Server"]

    Mesh --> V1
    Mesh --> V2
    Mesh --> V3

    V1 --> ST["studio/aegis_swarm_studio.html<br/>Single-File Offline HTML5 + WASM SIMD128 + BLAKE3 (14/14 checks)"]
```

---

## Verticals & Verified Benchmarks (`v0.2.1`)

### 0. `aegis-triad-bridge::chiral` — Helical-Toroid Chiral Dyadic Triad Kernel
- **64-Byte-Aligned `#![forbid(unsafe_code)]` Core:** Provides cache-line-aligned `ChiralDyadicCell64` (`64 B`), $\mathbb{T}^2$ toroidal/poloidal phase oscillator `HelicalPhaseT2`, and fixed-capacity `ChiralDyadicArena64` using pure fixed-point integer math (`Q16.16` amplitudes, `Q0.12` rotor/viscosity rates, zero floating-point ops).
- **Constant-Time & Cross-Repo Bit-Exactness:** Eliminates `idiv` from the hot path via constant-time `ct_sdiv_q32` and LLVM `X86CmovConverterPass` barrier hardening (`core::hint::black_box`), verified bit-exact against `daemon-mesh-verify`'s `mesh-iroh::chiral_dyadic` across differential parity tests.

### 1. `aegis-stylo-swarm` — Off-Grid Multi-Gimbal EO/IR, LoRa-237 & 6-DOF Moreau GNC
- **Multi-Gimbal Anti-Decoy Oracle (`StyloSwarmObservationProvider`):** Runs three 64-byte-aligned `TrackerStateArena` instances (`677,952 B` each) over `128×128` 240 Hz focal-plane streams (`Scenario 03` symmetric 4-way diagonal crossing through `(64, 64)` with `min_pairwise_px <= 0.413 px` + `Scenario 04` 12-target decoy swarm + `18 px` solar glints), separating active command vehicles (`G_act`: `min_eta_q14 = 16,384 >= 5,000`) from slaved repeater decoys (`Omega_reg`: `max_decoy_eta_q14 = 819 < 5,000`) with honest measured swap counts (`0` swaps on seed 42; `36` S03 / `3` S04 swaps across 30 jittered gimbal runs).
- **Zero-QUIC `MeshtasticLoRa237` Transport:** Pure in-memory `OffGridRadioPeer` (`quic_endpoints_instantiated_total = 0`) carrying `OracleQuorumReport`s, `640 B` `ClassicBle` warm cells (3 LoRa frags), and `256 B` `RatchetStrict` revocations (2 LoRa frags) over `UdpRadioLink` with CRC-16/CCITT-FALSE, deterministic drop recovery (`20` drops recovered, `10` deduped), and `32,320 B` measured KISS wire traffic across 10 seeds.
- **Guarded 6-DOF Terminal RPO GNC:** Gates HCW terminal burns (`R_0 = 500 m -> <= 0.04996 m`, `10/10` soft docks) through `MorseFilteredRangingSensor` (`TPR = 1.000`, `FPR = 0.000` at `40 cm`), `TriadEngine::moreau_contact_se2` (`6,157` clamps, `min delta v_n = 0.0 >= 0`), `AppCedarEngine` (`cvc5` `MonotonicNarrowing` proved), `SessionLeaseLedger` millinewton-second `delta-v` caps, and live in-loop pre-burn `I5` revocation checks (`36,197` checks; mid-flight step-200 `256 B` LoRa revocation halts all `200/200` subsequent burns across `10/10` seeds), sealing a verifiable `580`-entry `DMR1` journal (`results/aegis_e2e_receipts.dmr1`).
- **Opt-In `--helical-triad` Mode (Zero Golden Drift):** Adds `Scenario05HelicalCorkscrew` line-of-sight chiral decoy separation, Moreau SE(2) terminal thruster chatter Besov damping, and a live zero-QUIC 5-node `MeshtasticLoRa237` `HelicalTorusTopology` + `ChiralAirtimeShaper` contention benchmark (`256 B` `I5` toroidal non-starvation over `640 B` poloidal traffic), while preserving 100% byte-identical `./results` parity for the default 10-seed evaluation (`diff -qr` zero drift).

### 2. `aegis-lob-sentinel` — Multi-Horizon Spoofing-Purified `K-of-N` Oracle & Sub-Millisecond `I5` Preemption
- **`LobTriadObservationProvider` + Multi-Horizon `ChiralDyadicCell64`:** Wraps a 64-byte-aligned `LOBStateArena` (`254,720 B`) and per-venue multi-horizon `ChiralDyadicCell64` across 5 live `OracleHandler` nodes, exposing deterministic `3-of-5` QUIC `ScaledInt` feeds `lob/<sym>/micro-price-e4`, `lob/<sym>/ofi-purified-i64`, `lob/<sym>/morse-regime` (`0..=3`), `lob/<sym>/besov-peak-q16`, and `lob/<sym>/cascade-chirality-q16`.
- **3-Horizon Quote-Stuffing vs. Homochiral Cascade Separation:** Armed Phase 2 watchers record `0` observed false preemptions under predatory ask-layering (`OFI_raw = -20,000` vs `OFI_purified = +19,800`, `3-of-5` floor-median quorum `19,799`), a 1-tick Morse glitch (`ADD -> CANCEL` `1 µs` later -> `PendingImpulse` -> `GlintRejected`), a Byzantine venue outlier (`did=105`), and coordinated 3-horizon quote-stuffing (`cascade-chirality-q16 < 0`, `0` false `I5` preemptions).
- **`cvc5 1.3.1` SymCC Besov Narrowing & Sub-Millisecond `I5` Preemption:** Tightens `policies/sovereign_lob_tightened.cedar` with the discrete Besov $B^0_{\infty,1}$ collar `context.besovPeakQ16 <= 2621440` and proves strict bidirectional `MonotonicNarrowing` (`sovereign_lob_tightened.cedar => sovereign_lob_exec.cedar`) under `cvc5 1.3.1`. On a structural homochiral `STEP_MANEUVER` liquidity sweep (`besov-peak-q16 > 2,621,440`, `cascade-chirality-q16 > 0`), a `256 B` `RatchetStrict` revocation cancels orchestrator watchers and enforces `DenyReason::RevokedCid` on both guards well under `< 1 ms` in `--release` (pooled QUIC & `Reticulum500` KISS), sealing a verified `DMR1` journal.

### 3. `aegis-mcp-suite` — Deterministic Dual-Era 13-Tool MCP Server
- Exposes **13 live-computed deterministic MCP tools** (`triad_so_skew_step`, `triad_cayley_so16`, `triad_kelvin_mandel_so6`, `triad_moreau_contact_se2`, `triad_morse_gate_1d`, `triad_pathion_q88_mul`, `triad_helical_dyadic_step`, `stylo_track_sequence_y8`, `stylo_gnc_6dof_audit`, `lob_purify_l3_stream`, `lob_morse_regime_audit`, `aegis_verify_formal_invariants`, `aegis_arena_telemetry`) over both MCP `2025-11-25` (`stdio`) and `2026-07-28` (`server/discover` Streamable HTTP).
- Ships with schema-validated `policies/triad_mcp_suite.cedar` (`cvc5 1.3.1` `MonotonicNarrowing` verified, explicitly permitting `triad_helical_dyadic_step`) and `policies/mcp-lock.json` pinned across all 13 tools via `daemon-mesh guard pin`, with `8/8` E2E tests verifying Invariants `I1–I7` (descriptor tamper quarantine, conservative-top annotations, spend cap & monotonic taint egress, `I7` 3-cycle thrash quarantine & Morse spend deferral, dual-era bit-identical `triad_helical_dyadic_step`, `DMR1` receipt verification, and cross-repo `aegis-triad-bridge::chiral` vs. `mesh-iroh::chiral_dyadic` differential parity).

### 4. Offline HTML5 + WASM SIMD128 & BLAKE3 Studio (`studio/aegis_swarm_studio.html`)
- Single-file (`76,067 B`), zero-CDN workstation opening directly over `file://` with strict offline CSP (`default-src 'none'; connect-src 'none'`), zero `innerHTML`/`eval` sinks, semantic accessible HTML/CSS, and an inline compiled **`14,893 B` `#![no_std]` `wasm32-unknown-unknown` `+simd128` module** (`241` `0xFD` SIMD128 opcode bytes including SIMD128 `i32x4_abs` Besov reduction in `wasm_chiral_dyadic_besov_step` + pure-Rust BLAKE3-256 verified against official Merkle test vectors).
- Synchronizes interactive EO/IR anti-decoy reticles & 6-DOF Moreau keep-out cone, 16×2 L3 order book spoofing quarantine & Morse gate tape, Chiral Dyadic Besov cascade inspector, `237 B` LoRa KISS / `256 B` Ratchet / `640 B` Cell waterfall, and live WASM invariant checks vs. offline formal-proof references + `DMR1` receipt export (**`14/14`** causal headless Chrome self-tests pass over `file://` with `0` console/network errors; `3/3` `studio/wasm_kernel` unit tests pass).

---

## Quickstart

**Prerequisites:** Rust stable (`edition = "2024"`). Optional: [`cvc5 1.3.1`](https://github.com/cvc5/cvc5/releases/tag/cvc5-1.3.1) on `PATH` (or `$CVC5`) for live SymCC SMT policy refinement proofs, and Rust `1.100.1` + `wasm32-unknown-unknown` (`studio/wasm_kernel/rust-toolchain.toml`) to rebuild the embedded studio WASM binary bit-identically.

```bash
git clone https://github.com/sneed-and-feed/aegis-triad-mesh.git
cd aegis-triad-mesh

# Run full workspace test suite (39 tests across bridge, MCP suite, LOB sentinel, Stylo swarm)
CVC5="$(command -v cvc5)" SIM_POLICY_REQUIRE_CVC5=1 cargo test --locked --workspace

# Verify <1 ms release I5 flash-crash & multi-horizon preemption SLA (10 tests)
CVC5="$(command -v cvc5)" SIM_POLICY_REQUIRE_CVC5=1 cargo test --locked --release -p aegis-lob-sentinel -- --nocapture

# Verify studio WASM kernel BLAKE3-256, chiral Besov & causal tests (3 tests)
cargo test --manifest-path studio/wasm_kernel/Cargo.toml
```

### Deterministic CLI Replays & MCP Sidecar

```bash
# Blueprint 1: 10-seed byte-identical EO/IR + LoRa237 + 6-DOF GNC evaluation (0-diff vs ./results)
cargo run --locked --release -p aegis-stylo-swarm -- --seed 42 --seeds 10 --out ./tmp_run_a
cargo run --locked --release -p aegis-stylo-swarm -- --seed 42 --seeds 10 --out ./tmp_run_b
diff -qr ./tmp_run_a ./tmp_run_b
diff -qr ./tmp_run_a ./results

# Blueprint 1 (opt-in v0.2.1): Scenario 05 helical corkscrew + Moreau Besov damping + 5-node LoRa237 contention
cargo run --locked --release -p aegis-stylo-swarm -- --seed 42 --seeds 10 --helical-triad --out ./tmp_helical

# Blueprint 2: 5-node L3 spoofing + multi-horizon chiral cascade + <1 ms I5 preemption benchmark
cargo run --locked --release -p aegis-lob-sentinel -- --seed 42 --out ./tmp_lob --require-cvc5

# Blueprint 3B: Run the 13-tool deterministic MCP server (stdio or --http 127.0.0.1:8787)
cargo run --locked --release -p aegis-mcp-suite

# Rebuild the single-file offline HTML5 + WASM SIMD128 Studio (pinned Rust 1.100.1)
bash studio/build_studio_wasm.sh
```

---

## Repository Layout

```text
aegis-triad-mesh/
├── Cargo.toml                           # Standalone Rust 2024 workspace (v0.2.1)
├── Cargo.lock                           # Pinned reproducible dependency lockfile
├── LICENSE                              # CC0 1.0 Universal (CC0-1.0)
├── policies/
│   ├── stylo_swarm_gnc.cedar            # Blueprint 1: G_act quorum, delta-v lease & Moreau keep-out
│   ├── sovereign_lob_exec.cedar         # Blueprint 2: 3-of-5 purified LOB collar & taint caps
│   ├── sovereign_lob_tightened.cedar    # Blueprint 2: cvc5 SymCC MonotonicNarrowing + besovPeakQ16 <= 2621440
│   ├── triad_mcp_suite.cedar            # Blueprint 3B: Descriptor-pinned 13-tool MCP Cedar 4.15 policy
│   └── mcp-lock.json                    # 13-tool BLAKE3 lockfile pinned via daemon-mesh guard pin
├── crates/
│   ├── aegis-triad-bridge/              # 64B-aligned safe arenas + #![forbid(unsafe_code)] chiral.rs kernel
│   ├── aegis-mcp-suite/                 # Blueprint 3B (#![forbid(unsafe_code)]): Dual-era 13-tool MCP server
│   ├── aegis-lob-sentinel/              # Blueprint 2 (#![forbid(unsafe_code)]): Multi-horizon L3 & <1 ms I5 preemption
│   └── aegis-stylo-swarm/               # Blueprint 1 (#![forbid(unsafe_code)]): EO/IR, --helical-triad LoRa237 & 6-DOF GNC
├── studio/
│   ├── aegis_swarm_studio.html          # Single-file offline HTML5 + embedded WASM SIMD128 + BLAKE3 studio (14/14 checks)
│   ├── template.html                    # Studio source template (v0.2.1)
│   ├── build_studio_wasm.sh             # Reproducible wasm32 +simd128 builder & bundler
│   └── wasm_kernel/                     # Pure #![no_std] Rust SIMD128 + Besov + BLAKE3-256 kernel (v0.2.1)
└── results/                             # Deterministic 10-seed CSV/JSON/SVG telemetry & DMR1 receipt log
```

---

## License

Dedicated to the public domain under **CC0 1.0 Universal (`CC0-1.0`)** (see [`LICENSE`](LICENSE)).