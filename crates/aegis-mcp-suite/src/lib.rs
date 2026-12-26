#![forbid(unsafe_code)]

//! `aegis-mcp-suite` — Blueprint 3B: Dual-Era (`2025-11-25` stdio & `2026-07-28` Streamable HTTP)
//! deterministic Triad/Stylo/LOB MCP server with `mesh-guard` Invariants `I1–I7` pinning.
//!
//! Enforces `#![forbid(unsafe_code)]` and `BTreeMap`/`BTreeSet`-only determinism.

pub mod server;
pub mod tools;

pub const SUITE_VERSION: &str = env!("CARGO_PKG_VERSION");

pub use server::AegisMcpServer;
pub use tools::{
    AEGIS_DEFAULT_SERVER_ID, AEGIS_SERVER_NAME, AEGIS_SERVER_VERSION, AegisMcpEngine, TOOL_NAMES,
    tool_descriptors,
};
