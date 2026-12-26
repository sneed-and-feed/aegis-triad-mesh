// Blueprint 2: Sovereign LOB Execution Policy (`DaemonApp` Cedar 4.15)
//
// Enforces:
// 1. K-of-N (3-of-5) cryptographically verified `mesh-oracle` purified LOB micro-price collar.
// 2. Per-order and cumulative session spend caps.
// 3. Monotonic information-flow taint confinement (`!context.sessionTainted`).
// 4. Explicit transport medium allowlist (`quic`, `reticulum-500`, `mcp-sidecar`).

@id("permit-sovereign-lob-execution")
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
  context.oracleSignerCount >= 3 &&
  context.oracleValue >= 98000000 &&
  context.oracleValue <= 102500000 &&
  context.amountCents > 0 &&
  context.amountCents <= 2500000 &&
  context.sessionSpendCents >= 0 &&
  context.sessionSpendCents <= 10000000 &&
  !context.sessionTainted &&
  (
    context.transportMedium == "quic" ||
    context.transportMedium == "reticulum-500" ||
    context.transportMedium == "mcp-sidecar"
  )
};

@id("forbid-tainted-session-egress")
forbid (
  principal is DaemonApp::Agent,
  action == DaemonApp::Action::"Invoke",
  resource is DaemonApp::Tool
)
when {
  context.sessionTainted
};

@id("forbid-unverified-or-out-of-collar-lob")
forbid (
  principal is DaemonApp::Agent,
  action == DaemonApp::Action::"Invoke",
  resource is DaemonApp::Tool
)
when {
  !context.oracleVerified ||
  context.oracleSignerCount < 3 ||
  context.oracleValue < 98000000 ||
  context.oracleValue > 102500000
};

@id("forbid-over-spend-cap")
forbid (
  principal is DaemonApp::Agent,
  action == DaemonApp::Action::"Invoke",
  resource is DaemonApp::Tool
)
when {
  context.amountCents <= 0 ||
  context.amountCents > 2500000 ||
  context.sessionSpendCents > 10000000
};
