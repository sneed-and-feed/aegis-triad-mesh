// Blueprint 2: Sovereign LOB Strict Tightened Refinement Policy (`DaemonApp` Cedar 4.15)
//
// Strictly narrows `sovereign_lob_exec.cedar` (`child => parent`, verified via cvc5 1.3.1 SymCC):
// 1. Raises oracle quorum requirement from 3-of-5 to 4-of-5 (`oracleSignerCount >= 4`).
// 2. Narrows purified LOB micro-price collar from [98_000_000, 102_500_000] to [99_000_000, 101_500_000].
// 3. Reduces per-order spend cap ($25,000 -> $10,000) and session cap ($100,000 -> $50,000).
// 4. Adds strict session call count cap (`sessionCallCount >= 0 && sessionCallCount < 100`).
// 5. Enforces discrete Besov B^0_{infty,1} surge collar (`besovPeakQ16 in [0, 2621440]`).
// 6. Restricts transport mediums to direct `quic` and `reticulum-500` radio links only.

@id("permit-sovereign-lob-execution-tightened")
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
  context.oracleSignerCount >= 4 &&
  context.oracleValue >= 99000000 &&
  context.oracleValue <= 101500000 &&
  context.amountCents > 0 &&
  context.amountCents <= 1000000 &&
  context.sessionSpendCents >= 0 &&
  context.sessionSpendCents <= 5000000 &&
  context.sessionCallCount >= 0 &&
  context.sessionCallCount < 100 &&
  context.besovPeakQ16 >= 0 &&
  context.besovPeakQ16 <= 2621440 &&
  !context.sessionTainted &&
  (
    context.transportMedium == "quic" ||
    context.transportMedium == "reticulum-500"
  )
};

@id("forbid-tainted-session-egress-tightened")
forbid (
  principal is DaemonApp::Agent,
  action == DaemonApp::Action::"Invoke",
  resource is DaemonApp::Tool
)
when {
  context.sessionTainted
};

@id("forbid-tightened-collar-or-quorum-breach")
forbid (
  principal is DaemonApp::Agent,
  action == DaemonApp::Action::"Invoke",
  resource is DaemonApp::Tool
)
when {
  !context.oracleVerified ||
  context.oracleSignerCount < 4 ||
  context.oracleValue < 99000000 ||
  context.oracleValue > 101500000
};

@id("forbid-tightened-spend-or-call-cap")
forbid (
  principal is DaemonApp::Agent,
  action == DaemonApp::Action::"Invoke",
  resource is DaemonApp::Tool
)
when {
  context.amountCents <= 0 ||
  context.amountCents > 1000000 ||
  context.sessionSpendCents > 5000000 ||
  context.sessionCallCount >= 100
};

@id("forbid-tightened-besov-surge")
forbid (
  principal is DaemonApp::Agent,
  action == DaemonApp::Action::"Invoke",
  resource is DaemonApp::Tool
)
when {
  context.besovPeakQ16 > 2621440
};
