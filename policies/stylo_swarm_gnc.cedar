// Blueprint 1 (`offgrid-stylo-swarm`) DaemonApp Cedar 4.15 Authorization Policy
//
// Enforces:
// 1. G_act Anti-Decoy Oracle Quorum: requires verified K-of-N (`>= 3`) Stylo
//    multi-gimbal oracle quorum with `eta_nonlocal_q14 >= 5000` (separating
//    active causal command vehicles `G_act` from passive `Omega_reg` decoys).
// 2. Affine millinewton-second `delta-v` thruster lease cap: caps single-burn
//    impulse (`amountCents` in mN*s <= 25_000) and cumulative session delta-v
//    budget (`sessionSpendCents` in mN*s <= 15_000_000).
// 3. UWB Morse co-presence attestation (`"uwb-morse-copresent"` in `argValues`).
// 4. Moreau SE(2) keep-out coboundary non-penetration (`argMinInt >= 0`
//    representing `delta_v_n >= 0` mm/s and `"moreau-keepout-safe"` in `argValues`).
// 5. Off-grid zero-QUIC radio transport discipline (`meshtastic-lora-237`,
//    `ble-l2cap-640`, or `reticulum-500`) and taint confinement.

@id("permit-stylo-gnc-thruster-burn")
permit (
  principal is DaemonApp::Agent,
  action == DaemonApp::Action::"Invoke",
  resource is DaemonApp::Tool
)
when {
  context.toolName == "gnc.thruster_burn" &&
  context.tier == "High" &&
  (context.transportMedium == "meshtastic-lora-237" ||
   context.transportMedium == "ble-l2cap-640" ||
   context.transportMedium == "reticulum-500") &&
  context.oracleFeedId == "stylo/swarm/eta-nonlocal-q14" &&
  context.oracleVerified &&
  context.oracleSignerCount >= 3 &&
  context.oracleValue >= 5000 &&
  context.amountCents >= 0 &&
  context.amountCents <= 25000 &&
  context.sessionSpendCents >= 0 &&
  context.sessionSpendCents <= 15000000 &&
  !context.sessionTainted &&
  context.argMinInt >= 0 &&
  context.argValues.contains("uwb-morse-copresent") &&
  context.argValues.contains("moreau-keepout-safe")
};

@id("permit-stylo-readonly-telemetry")
permit (
  principal is DaemonApp::Agent,
  action == DaemonApp::Action::"Invoke",
  resource is DaemonApp::Tool
)
when {
  (context.toolName == "stylo.observe_frame" ||
   context.toolName == "gnc.telemetry") &&
  context.readOnlyHint &&
  !context.destructiveHint
};

@id("forbid-decoy-omega-reg-oracle")
forbid (
  principal is DaemonApp::Agent,
  action == DaemonApp::Action::"Invoke",
  resource is DaemonApp::Tool
)
when {
  context.toolName == "gnc.thruster_burn" &&
  (!context.oracleVerified ||
   context.oracleSignerCount < 3 ||
   context.oracleValue < 5000)
};

@id("forbid-delta-v-lease-exceeded")
forbid (
  principal is DaemonApp::Agent,
  action == DaemonApp::Action::"Invoke",
  resource is DaemonApp::Tool
)
when {
  context.toolName == "gnc.thruster_burn" &&
  (context.amountCents < 0 ||
   context.amountCents > 25000 ||
   context.sessionSpendCents > 15000000)
};

@id("forbid-uwb-morse-copresence-unverified")
forbid (
  principal is DaemonApp::Agent,
  action == DaemonApp::Action::"Invoke",
  resource is DaemonApp::Tool
)
when {
  context.toolName == "gnc.thruster_burn" &&
  !(context.argValues.contains("uwb-morse-copresent"))
};

@id("forbid-moreau-keepout-penetration")
forbid (
  principal is DaemonApp::Agent,
  action == DaemonApp::Action::"Invoke",
  resource is DaemonApp::Tool
)
when {
  context.toolName == "gnc.thruster_burn" &&
  (context.argMinInt < 0 ||
   !(context.argValues.contains("moreau-keepout-safe")))
};

@id("forbid-tainted-thruster-actuation")
forbid (
  principal is DaemonApp::Agent,
  action == DaemonApp::Action::"Invoke",
  resource is DaemonApp::Tool
)
when {
  context.toolName == "gnc.thruster_burn" &&
  context.sessionTainted
};
