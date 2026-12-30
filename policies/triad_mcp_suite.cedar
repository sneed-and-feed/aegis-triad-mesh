// Blueprint 3B: Descriptor-Pinned Cedar 4.15 Application Policy for `aegis-mcp-suite`
// Evaluated under `DaemonApp` schema (`mesh_iroh::EMBEDDED_APP_SCHEMA`) by `mesh-guard`.
//
// Invariants enforced at the application policy layer:
// - I1 (Descriptor Pinning): every invocation MUST carry a non-empty pinned `interfaceCid`.
// - I2 (Total Conservatism): omitted hints resolve to `(readOnly=false, destructive=true,
//   idempotent=false, openWorld=true)` and are rejected by the explicit forbid rules below.
// - I4 (Session Spend & Taint Confinement): pure Triad/Stylo/LOB tools carry zero spend
//   and no open-world network egress; any tainted open-world egress is unconditionally forbidden.

@id("permit-pinned-triad-physics")
permit (
    principal is DaemonApp::Agent,
    action == DaemonApp::Action::"Invoke",
    resource is DaemonApp::Tool
)
when {
    context.interfaceCid != "" &&
    context.readOnlyHint == true &&
    context.destructiveHint == false &&
    context.openWorldHint == false &&
    context.amountCents == 0 &&
    (
        context.toolName == "triad_so_skew_step" ||
        context.toolName == "triad_cayley_so16" ||
        context.toolName == "triad_kelvin_mandel_so6" ||
        context.toolName == "triad_moreau_contact_se2" ||
        context.toolName == "triad_morse_gate_1d" ||
        context.toolName == "triad_pathion_q88_mul" ||
        context.toolName == "triad_helical_dyadic_step"
    )
};

@id("permit-pinned-stylo-tracker-gnc")
permit (
    principal is DaemonApp::Agent,
    action == DaemonApp::Action::"Invoke",
    resource is DaemonApp::Tool
)
when {
    context.interfaceCid != "" &&
    context.readOnlyHint == true &&
    context.destructiveHint == false &&
    context.openWorldHint == false &&
    context.amountCents == 0 &&
    (
        context.toolName == "stylo_track_sequence_y8" ||
        context.toolName == "stylo_gnc_6dof_audit"
    )
};

@id("permit-pinned-lob-forensics")
permit (
    principal is DaemonApp::Agent,
    action == DaemonApp::Action::"Invoke",
    resource is DaemonApp::Tool
)
when {
    context.interfaceCid != "" &&
    context.readOnlyHint == true &&
    context.destructiveHint == false &&
    context.openWorldHint == false &&
    context.amountCents == 0 &&
    (
        context.toolName == "lob_purify_l3_stream" ||
        context.toolName == "lob_morse_regime_audit"
    )
};

@id("permit-pinned-aegis-audit-telemetry")
permit (
    principal is DaemonApp::Agent,
    action == DaemonApp::Action::"Invoke",
    resource is DaemonApp::Tool
)
when {
    context.interfaceCid != "" &&
    context.readOnlyHint == true &&
    context.destructiveHint == false &&
    context.openWorldHint == false &&
    context.amountCents == 0 &&
    (
        context.toolName == "aegis_verify_formal_invariants" ||
        context.toolName == "aegis_arena_telemetry"
    )
};

@id("forbid-unpinned-or-conservative-top")
forbid (
    principal is DaemonApp::Agent,
    action == DaemonApp::Action::"Invoke",
    resource is DaemonApp::Tool
)
when {
    context.interfaceCid == "" ||
    context.destructiveHint == true ||
    context.openWorldHint == true
};

@id("forbid-tainted-open-world-egress")
forbid (
    principal is DaemonApp::Agent,
    action == DaemonApp::Action::"Invoke",
    resource is DaemonApp::Tool
)
when {
    context.sessionTainted == true && context.openWorldHint == true
};

@id("forbid-excessive-session-calls")
forbid (
    principal is DaemonApp::Agent,
    action == DaemonApp::Action::"Invoke",
    resource is DaemonApp::Tool
)
when {
    context.sessionCallCount >= 1000
};
