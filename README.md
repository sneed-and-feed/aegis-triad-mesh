# aegis-triad-mesh

Flagship standalone (`CC0-1.0`) composition workspace unifying **`daemon-mesh-verify` (`v0.2.0` + Horizon 2 `I7`)**, **`triad-core` (`v0.1.2`)**, **`stylo` (`v0.2.2`)**, and **`lob-triad` (`v0.1.2`)** across three end-to-end verticals and a single-file offline HTML5 + WASM SIMD128 studio, without disturbing the zero-dependency `#![no_std]` bare-metal posture of the Triad crates or the `v0.0.9` Gate 0 frozen core of `daemon-mesh-verify`.

## Repository Layout

```text
aegis-triad-mesh/
├── LICENSE                          # CC0-1.0
├── Cargo.toml                       # Solo-buildable Rust workspace (GitHub git deps)
├── .cargo/config.local.toml.example # Optional [patch] overrides for local sibling branches
├── policies/
│   ├── stylo_swarm_gnc.cedar        # Blueprint 1: G_act quorum + delta-v lease + Moreau keep-out
│   ├── sovereign_lob_exec.cedar     # Blueprint 2: 3-of-5 purified LOB collar + spend/taint caps
│   ├── sovereign_lob_tightened.cedar# Blueprint 2: cvc5 SymCC MonotonicNarrowing refinement
│   ├── triad_mcp_suite.cedar        # Blueprint 3B: Descriptor-pinned MCP Cedar 4.15 policy
│   └── mcp-lock.json                # 12-tool lockfile pinned via `daemon-mesh guard pin`
├── crates/
│   ├── aegis-triad-bridge/          # Isolated 64B-aligned wrapper around Triad/Stylo/LOB arenas
│   ├── aegis-mcp-suite/             # Blueprint 3B (#![forbid(unsafe_code)]): Dual-era 12-tool MCP server
│   ├── aegis-lob-sentinel/          # Blueprint 2 (#![forbid(unsafe_code)]): L3 spoofing purification & I5 preemption
│   └── aegis-stylo-swarm/           # Blueprint 1 (#![forbid(unsafe_code)]): Multi-gimbal EO/IR, LoRa237, 6-DOF GNC
├── studio/
│   ├── aegis_swarm_studio.html      # Single-file offline HTML5 + embedded 11,408 B WASM SIMD128 + BLAKE3 studio
│   ├── template.html                # Studio HTML/CSS/JS source (Modern Web Guidance compliant)
│   ├── build_studio_wasm.sh         # Reproducible wasm32-unknown-unknown +simd128 bundler
│   └── wasm_kernel/                 # Pure #![no_std] Rust SIMD128 + BLAKE3-256 WASM kernel
└── results/                         # Deterministic 10-seed CSV/JSON/SVG telemetry & DMR1 receipt log
```

## Building & Testing

### Solo Build (Post-Merge)

Once `feat/aegis-v0.2-blueprints` is merged to `main` across `daemon-mesh-verify`, `triad-core`, `stylo`, and `lob-triad`, `aegis-triad-mesh` builds and tests completely solo with zero sibling repositories:

```bash
git clone https://github.com/sneed-and-feed/aegis-triad-mesh.git
cd aegis-triad-mesh
CVC5="$(command -v cvc5)" SIM_POLICY_REQUIRE_CVC5=1 cargo test --workspace
```

### Pre-Merge Local Development (Sibling Feature Branches)

When testing against local unmerged sibling checkouts under a shared parent directory:

```bash
cp .cargo/config.local.toml.example .cargo/config.toml   # gitignored
CVC5="$(command -v cvc5)" SIM_POLICY_REQUIRE_CVC5=1 cargo test --workspace
CVC5="$(command -v cvc5)" SIM_POLICY_REQUIRE_CVC5=1 cargo test --release -p aegis-lob-sentinel -- --nocapture
```

### Deterministic Replays & Studio

```bash
# Blueprint 1: 10-seed byte-identical EO/IR + LoRa237 + 6-DOF Moreau GNC evaluation
cargo run --release -p aegis-stylo-swarm -- --seed 42 --seeds 10 --out ./tmp_run_a
cargo run --release -p aegis-stylo-swarm -- --seed 42 --seeds 10 --out ./tmp_run_b
diff -qr ./tmp_run_a ./tmp_run_b
diff -qr ./tmp_run_a ./results

# Blueprint 2: 5-node L3 spoofing + <1 ms flash-crash I5 preemption benchmark
cargo run --release -p aegis-lob-sentinel -- --seed 42 --out ./tmp_lob --require-cvc5

# Blueprint 3B: Guarded dual-era MCP server (stdio 2025-11-25 / Streamable HTTP 2026-07-28)
daemon-mesh guard wrap --lock policies/mcp-lock.json --app-policy policies/triad_mcp_suite.cedar -- \
  cargo run --release -p aegis-mcp-suite

# Offline Studio (open directly via file:// with zero network requests)
# Rebuild embedded WASM SIMD128 + BLAKE3 kernel:
bash studio/build_studio_wasm.sh
```

## Audited Verification & Benchmark Summary

All five repositories were audited on `feat/aegis-v0.2-blueprints` (`main` untouched):

| Layer / Engine | Scope | Audited Result |
| :--- | :--- | :--- |
| **Lean `v4.36.0`** | `daemon-mesh-verify/lean`, `{triad-core,stylo,lob-triad}/formalization`, `triad-core/formalization_constructive` | `0` warnings, `0` `sorry`; `34/34` constructive mesh theorems + golfed Triad proofs + `320` byte-identical golden vectors (`sha256: fd245617...`) |
| **Verus `0.2026.12.20`** | `mesh-verus` (frozen), `mesh-verus-v2`, `triad_verus`, `lob_verus` | **`647` verified functions, `0` errors** (`253` + `231` + `97` + `66`), `0` `admit`/`assume`/`external_body`/`unsafe`, `--compile` parity PASS (`72/72` mesh-v2, `320/320` Triad, `3×4,096` LOB churn) |
| **Kani `0.69.0` / CBMC `6.11.0`** | `mesh-{guard,oracle,radio}` v2 + `triad_core_rs`, `darksnail_tracker_rs`, `lob_triad_rs` C-ABI | **`68/68` new harnesses PASS** (`19/19` mesh v2 incl. production `I7` & floor-median + `49/49` covering **`66/66` = 100%** exported Triad/Stylo/LOB C-ABI symbols) |
| **Tamarin `1.12.0` / Maude `3.2`** | `daemon-mesh-verify/tamarin` (Gate 0 frozen) | `23/23` main lemmas verified + `4/4` negative controls falsified |
| **`cvc5 1.3.1` SymCC** | `sim-policy`, `mesh-iroh`, `aegis-{mcp-suite,lob-sentinel,stylo-swarm}` | Non-vacuous `MonotonicNarrowing` + `WideningDetected` proved across all policy pairs (`SIM_POLICY_REQUIRE_CVC5=1`) |
| **Miri + `ct_dudect` + Arena ELF** | `daemon-mesh-verify` + all 3 Triad crates | `0` UB (`98/98` Triad Miri + `sim-core` seeded Miri), `ct_dudect` `\|t\| < 4.5`, `0` heap allocator symbols (`894,912 B` / `677,952 B` / `254,720 B`), `75/75` native `pytest` |
| **Blueprint 1 (`aegis-stylo-swarm`)** | 10-seed EO/IR + LoRa237 + Moreau 6-DOF GNC + WASM Studio | Real 4-way crossing (`min_px <= 0.413 px`; `36` S03 / `3` S04 measured swaps across 30 runs, `0` on seed 42), `G_act >= 16,384` vs `Omega_reg <= 819`, `10/10` soft docks (`<= 0.04996 m`), `6,157` Moreau clamps (`delta v_n >= 0`), `0` QUIC endpoints, `32,320 B` measured KISS wire bytes, live in-loop `I5` step-200 LoRa abort (`0/200` post-revoke burns), `DMR1` `580` entries verified by `daemon-mesh guard verify-log`, headless Chrome `13/13` causal WASM SIMD128+BLAKE3 checks PASS |
| **Blueprint 2 (`aegis-lob-sentinel`)** | 5-node L3 spoofing + flash-crash `I5` preemption | Armed Phase 2 watchers (`0` observed false preemptions), L3-driven 1-tick Morse glitch (`OFI_raw = -20,000` vs `OFI_purified = +19,800`, `3-of-5` quorum `19,799`), `--release` full `sign+seal+dispatch` **`441 us`** QUIC / **`434 us`** `Reticulum500` (`< 1 ms` SLA), `DMR1` `6` entries verified |
| **Blueprint 3B (`aegis-mcp-suite`)** | 12-tool dual-era MCP server (`I1–I7`) | `7/7` E2E PASS (`2025-11-25` stdio + `2026-07-28` Streamable HTTP `server/discover`), `policies/mcp-lock.json` byte-identical to `daemon-mesh guard pin`, `I7` 3-cycle thrash quarantine + Morse spend deferral + `DMR1` verified |

## License

Dedicated to the public domain under [`CC0-1.0`](./LICENSE).