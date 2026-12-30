//! Deterministic 13-tool Triad/Stylo/LOB MCP catalog and execution engine.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use aegis_triad_bridge::{
    CHIRAL_CELL_ALIGN, CHIRAL_CELL_BYTES, ChiralDyadicCell64, ContactEdgeSpec, ContactNodeSpec,
    HelicalPhaseT2, L3Event, LobAction, LobEngine, LobSide, MorseRegime, StyloTrackerEngine,
    TriadEngine, collect_arena_telemetry, gnc_run_terminal_audit, pathion_q88_mul,
    render_synthetic_y8_frame,
};
use mesh_guard::{
    ContinuityVerdict, CyclicThrashDetector, EffectiveAnnotations, InvocationFingerprint,
    SensitivityLabel, ToolAnnotations, ToolDescriptor, tool_name_cid,
};
use serde_json::{Value, json};
use sim_core::blake3_cid;

/// Default upstream server identifier matching `daemon-mesh guard pin` and `guard wrap`.
pub const AEGIS_DEFAULT_SERVER_ID: &str = "upstream";
pub const AEGIS_SERVER_NAME: &str = "aegis-mcp-suite";
pub const AEGIS_SERVER_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Canonical ordered list of all 13 deterministic MCP tools exposed by `aegis-mcp-suite`.
pub const TOOL_NAMES: [&str; 13] = [
    "triad_so_skew_step",
    "triad_cayley_so16",
    "triad_kelvin_mandel_so6",
    "triad_moreau_contact_se2",
    "triad_morse_gate_1d",
    "triad_pathion_q88_mul",
    "stylo_track_sequence_y8",
    "stylo_gnc_6dof_audit",
    "lob_purify_l3_stream",
    "lob_morse_regime_audit",
    "aegis_verify_formal_invariants",
    "aegis_arena_telemetry",
    "triad_helical_dyadic_step",
];

fn read_only_local_annotations(title: &str) -> ToolAnnotations {
    ToolAnnotations {
        title: Some(title.to_owned()),
        read_only_hint: Some(true),
        destructive_hint: Some(false),
        idempotent_hint: Some(true),
        open_world_hint: Some(false),
    }
}

/// Returns the deterministic catalog of all 13 MCP `ToolDescriptor`s.
#[must_use]
pub fn tool_descriptors() -> Vec<ToolDescriptor> {
    vec![
        ToolDescriptor {
            name: "triad_so_skew_step".to_owned(),
            title: Some("Triad so(C) Skew-Symmetric Step".to_owned()),
            description: "Applies a skew-symmetric bilinear triad step in so(C) with exact spherical retraction (Theorems 2.1-2.3).".to_owned(),
            input_schema: json!({
                "type": "object",
                "required": ["u", "v", "gamma"],
                "properties": {
                    "u": {
                        "type": "array",
                        "description": "Control / driving vector u of length 1..=64.",
                        "items": { "type": "number" },
                        "minItems": 1,
                        "maxItems": 64
                    },
                    "v": {
                        "type": "array",
                        "description": "State vector v matching u's dimension.",
                        "items": { "type": "number" },
                        "minItems": 1,
                        "maxItems": 64
                    },
                    "gamma": {
                        "type": "number",
                        "description": "Step gain scalar gamma."
                    }
                },
                "additionalProperties": false
            }),
            output_schema: None,
            annotations: read_only_local_annotations("Triad so(C) Skew-Symmetric Step"),
            icons: Vec::new(),
        },
        ToolDescriptor {
            name: "triad_cayley_so16".to_owned(),
            title: Some("Triad Exact SO(16) Cayley Rotor".to_owned()),
            description: "Applies an exact Rank-2 Cayley rotor in SO(16) on coordinate plane (uIdx, vIdx) with zero radial drift (Theorem 2.10a).".to_owned(),
            input_schema: json!({
                "type": "object",
                "required": ["uIdx", "vIdx", "alpha", "v"],
                "properties": {
                    "uIdx": { "type": "integer", "minimum": 0, "maximum": 15, "description": "First basis index in 0..16." },
                    "vIdx": { "type": "integer", "minimum": 0, "maximum": 15, "description": "Second distinct basis index in 0..16." },
                    "alpha": { "type": "number", "description": "Cayley rotation parameter alpha." },
                    "v": {
                        "type": "array",
                        "description": "16-element state vector in R^16.",
                        "items": { "type": "number" },
                        "minItems": 16,
                        "maxItems": 16
                    }
                },
                "additionalProperties": false
            }),
            output_schema: None,
            annotations: read_only_local_annotations("Triad Exact SO(16) Cayley Rotor"),
            icons: Vec::new(),
        },
        ToolDescriptor {
            name: "triad_kelvin_mandel_so6".to_owned(),
            title: Some("Triad SO(6) Kelvin-Mandel Stiffness Rotor".to_owned()),
            description: "Rotates a 6x6 symmetric stiffness matrix in Kelvin-Mandel SO(6) notation induced by a 3x3 SO(3) rotation, preserving trace (Theorem 2.7).".to_owned(),
            input_schema: json!({
                "type": "object",
                "required": ["rSo3", "cBase"],
                "properties": {
                    "rSo3": {
                        "type": "array",
                        "description": "Row-major 3x3 rotation matrix in SO(3) (9 floats).",
                        "items": { "type": "number" },
                        "minItems": 9,
                        "maxItems": 9
                    },
                    "cBase": {
                        "type": "array",
                        "description": "Row-major 6x6 Kelvin-Mandel stiffness matrix (36 floats).",
                        "items": { "type": "number" },
                        "minItems": 36,
                        "maxItems": 36
                    }
                },
                "additionalProperties": false
            }),
            output_schema: None,
            annotations: read_only_local_annotations("Triad SO(6) Kelvin-Mandel Stiffness Rotor"),
            icons: Vec::new(),
        },
        ToolDescriptor {
            name: "triad_moreau_contact_se2".to_owned(),
            title: Some("Triad SE(2) Moreau Contact Coboundary Solver".to_owned()),
            description: "Projects candidate ego motion (dx, dy) onto the SE(2) cellular-sheaf unilateral Moreau non-penetration cone (delta_v_n >= 0, Theorem 2.10b).".to_owned(),
            input_schema: json!({
                "type": "object",
                "required": ["nodes", "edges", "egoId", "dx", "dy"],
                "properties": {
                    "nodes": {
                        "type": "array",
                        "description": "Contact graph nodes (1..=64).",
                        "minItems": 1,
                        "maxItems": 64,
                        "items": {
                            "type": "object",
                            "required": ["id", "x", "y"],
                            "properties": {
                                "id": { "type": "integer", "minimum": 0 },
                                "x": { "type": "number" },
                                "y": { "type": "number" },
                                "mass": { "type": "number" },
                                "radius": { "type": "number" },
                                "isFixed": { "type": "boolean" }
                            },
                            "additionalProperties": false
                        }
                    },
                    "edges": {
                        "type": "array",
                        "description": "Directed contact edges (u -> v) with unit normal pointing from u toward v.",
                        "maxItems": 128,
                        "items": {
                            "type": "object",
                            "required": ["u", "v", "normalX", "normalY"],
                            "properties": {
                                "u": { "type": "integer", "minimum": 0 },
                                "v": { "type": "integer", "minimum": 0 },
                                "normalX": { "type": "number" },
                                "normalY": { "type": "number" },
                                "contactDistance": { "type": "number" },
                                "isActive": { "type": "boolean" },
                                "edgeType": { "type": "integer", "minimum": 0, "maximum": 2 }
                            },
                            "additionalProperties": false
                        }
                    },
                    "egoId": { "type": "integer", "minimum": 0, "description": "Node ID of the ego body." },
                    "dx": { "type": "number", "description": "Candidate ego displacement/velocity along X." },
                    "dy": { "type": "number", "description": "Candidate ego displacement/velocity along Y." }
                },
                "additionalProperties": false
            }),
            output_schema: None,
            annotations: read_only_local_annotations("Triad SE(2) Moreau Contact Coboundary Solver"),
            icons: Vec::new(),
        },
        ToolDescriptor {
            name: "triad_morse_gate_1d".to_owned(),
            title: Some("Triad 1D 3-Point Discrete Morse Innovation Gate".to_owned()),
            description: "Evaluates a deterministic 1D sample stream through the 3-point discrete Morse causal deferral gate (0=NOMINAL, 1=PENDING_IMPULSE, 2=STEP_MANEUVER, 3=GLINT_REJECTED).".to_owned(),
            input_schema: json!({
                "type": "object",
                "required": ["samples"],
                "properties": {
                    "variance": { "type": "number", "description": "Optional baseline innovation variance (default 1.0)." },
                    "chi2Threshold": { "type": "number", "description": "Optional chi-square threshold (default 10.828)." },
                    "tauRefNs": { "type": "integer", "minimum": 1, "description": "Optional reference inter-arrival time in nanoseconds." },
                    "samples": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 512,
                        "description": "Ordered sequence of {observation, deltaTNs} scalar observations.",
                        "items": {
                            "type": "object",
                            "required": ["observation", "deltaTNs"],
                            "properties": {
                                "observation": { "type": "number" },
                                "deltaTNs": { "type": "integer", "minimum": 0 }
                            },
                            "additionalProperties": false
                        }
                    }
                },
                "additionalProperties": false
            }),
            output_schema: None,
            annotations: read_only_local_annotations("Triad 1D 3-Point Discrete Morse Innovation Gate"),
            icons: Vec::new(),
        },
        ToolDescriptor {
            name: "triad_pathion_q88_mul".to_owned(),
            title: Some("Triad 32D Pathion Q8.8 Fixed-Point Multiplication".to_owned()),
            description: "Multiplies two 32D Cayley-Dickson PathionQ88 fixed-point vectors and cross-checks table vs. recursive parity.".to_owned(),
            input_schema: json!({
                "type": "object",
                "required": ["a", "b"],
                "properties": {
                    "a": {
                        "description": "32 signed Q8.8 lanes as either a 32-int array or compact string ('idx:val,...' sparse or 32 CSV ints).",
                        "oneOf": [
                            { "type": "string", "minLength": 1 },
                            {
                                "type": "array",
                                "items": { "type": "integer", "minimum": -32768, "maximum": 32767 },
                                "minItems": 32,
                                "maxItems": 32
                            }
                        ]
                    },
                    "b": {
                        "description": "32 signed Q8.8 lanes as either a 32-int array or compact string ('idx:val,...' sparse or 32 CSV ints).",
                        "oneOf": [
                            { "type": "string", "minLength": 1 },
                            {
                                "type": "array",
                                "items": { "type": "integer", "minimum": -32768, "maximum": 32767 },
                                "minItems": 32,
                                "maxItems": 32
                            }
                        ]
                    },
                    "saturating": {
                        "type": "boolean",
                        "description": "Use saturating narrowing (true, default) or wrapping narrowing (false)."
                    }
                },
                "additionalProperties": false
            }),
            output_schema: None,
            annotations: read_only_local_annotations("Triad 32D Pathion Q8.8 Fixed-Point Multiplication"),
            icons: Vec::new(),
        },
        ToolDescriptor {
            name: "stylo_track_sequence_y8".to_owned(),
            title: Some("Stylo Y8 Focal-Plane Sequence Tracker".to_owned()),
            description: "Runs deterministic 64B-aligned TrackerStateArena (677,952 B) over a 128x128 Y8 focal-plane sequence, returning tracks, G_act vs Omega_reg causal ratios, and BLAKE3 state digests.".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "scenario": {
                        "type": "string",
                        "enum": ["single_target", "crossing_4way", "decoy_swarm"],
                        "description": "Built-in deterministic synthetic Y8 sequence preset (used when frames is omitted)."
                    },
                    "numFrames": {
                        "type": "integer",
                        "minimum": 2,
                        "maximum": 32,
                        "description": "Number of frames to synthesize for preset scenarios (default 6)."
                    },
                    "dt": {
                        "type": "number",
                        "description": "Inter-frame time step in seconds (default 1/240)."
                    },
                    "width": {
                        "type": "integer",
                        "minimum": 16,
                        "maximum": 128,
                        "description": "Frame width in pixels (default 128)."
                    },
                    "height": {
                        "type": "integer",
                        "minimum": 16,
                        "maximum": 128,
                        "description": "Frame height in pixels (default 128)."
                    },
                    "frames": {
                        "type": "array",
                        "maxItems": 32,
                        "description": "Optional explicit blob-list frames rendered deterministically to Y8.",
                        "items": {
                            "type": "object",
                            "required": ["blobs"],
                            "properties": {
                                "blobs": {
                                    "type": "array",
                                    "maxItems": 24,
                                    "items": {
                                        "type": "object",
                                        "required": ["cx", "cy"],
                                        "properties": {
                                            "cx": { "type": "number" },
                                            "cy": { "type": "number" },
                                            "sigma": { "type": "number" },
                                            "peak": { "type": "integer", "minimum": 1, "maximum": 255 }
                                        },
                                        "additionalProperties": false
                                    }
                                }
                            },
                            "additionalProperties": false
                        }
                    }
                },
                "additionalProperties": false
            }),
            output_schema: None,
            annotations: read_only_local_annotations("Stylo Y8 Focal-Plane Sequence Tracker"),
            icons: Vec::new(),
        },
        ToolDescriptor {
            name: "stylo_gnc_6dof_audit".to_owned(),
            title: Some("Stylo 6-DOF HCW Terminal RPO GNC Audit".to_owned()),
            description: "Executes a zero-weight closed-loop 6-DOF Hill-Clohessy-Wiltshire terminal rendezvous & docking audit with discrete Morse optical glint rejection.".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "initialRangeM": { "type": "number", "description": "Initial relative range in meters (default 500.0)." },
                    "dt": { "type": "number", "description": "RK4 integration time step in seconds (default 0.05)." },
                    "maxDurationS": { "type": "number", "description": "Maximum simulation duration in seconds (default 180.0)." },
                    "targetImpulseTimeS": { "type": "number", "description": "Time of target evasive burn in seconds (default 15.0)." },
                    "targetImpulseDv": {
                        "type": "array",
                        "description": "Target evasive delta-v vector [vx, vy, vz] in m/s (default [0, 0.25, 0]).",
                        "items": { "type": "number" },
                        "minItems": 3,
                        "maxItems": 3
                    },
                    "glintSteps": {
                        "type": "array",
                        "description": "Deterministic step indices at which 18 px specular solar glints are injected.",
                        "items": { "type": "integer", "minimum": 0 },
                        "maxItems": 64
                    }
                },
                "additionalProperties": false
            }),
            output_schema: None,
            annotations: read_only_local_annotations("Stylo 6-DOF HCW Terminal RPO GNC Audit"),
            icons: Vec::new(),
        },
        ToolDescriptor {
            name: "lob_purify_l3_stream".to_owned(),
            title: Some("LOB L3 Order-Book Spoofing Purification".to_owned()),
            description: "Ingests Level-3 ADD/CANCEL/REPLACE/EXECUTE events into the 64B-aligned LOBStateArena (254,720 B) and returns Cont-Stoikov micro-price, OFI_raw vs OFI_purified, and H_clock quote-flicker quarantine metrics.".to_owned(),
            input_schema: json!({
                "type": "object",
                "required": ["events"],
                "properties": {
                    "events": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 1024,
                        "description": "Ordered L3 order book events.",
                        "items": {
                            "type": "object",
                            "required": ["action", "orderId", "side", "price", "volume", "timestampNs"],
                            "properties": {
                                "action": { "type": "string", "enum": ["ADD", "CANCEL", "REPLACE", "EXECUTE"] },
                                "orderId": { "type": "integer", "minimum": 1 },
                                "side": { "type": "string", "enum": ["BID", "ASK"] },
                                "price": { "type": "integer", "minimum": 1 },
                                "volume": { "type": "integer", "minimum": 0 },
                                "timestampNs": { "type": "integer", "minimum": 0 }
                            },
                            "additionalProperties": false
                        }
                    }
                },
                "additionalProperties": false
            }),
            output_schema: None,
            annotations: read_only_local_annotations("LOB L3 Order-Book Spoofing Purification"),
            icons: Vec::new(),
        },
        ToolDescriptor {
            name: "lob_morse_regime_audit".to_owned(),
            title: Some("LOB 3-Point Discrete Morse Regime Audit".to_owned()),
            description: "Audits a price series through LOBStateArena's 3-point discrete Morse impulse gate, classifying 0=NOMINAL, 1=PENDING_IMPULSE, 2=STEP_MANEUVER, and 3=GLINT_REJECTED.".to_owned(),
            input_schema: json!({
                "type": "object",
                "required": ["samples"],
                "properties": {
                    "variance": { "type": "number", "description": "Optional innovation variance (default 0.01)." },
                    "chi2Threshold": { "type": "number", "description": "Optional chi-square threshold (default 10.828)." },
                    "tauRefNs": { "type": "integer", "minimum": 1, "description": "Optional reference inter-arrival time in ns." },
                    "samples": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 512,
                        "items": {
                            "type": "object",
                            "required": ["midPrice", "deltaTNs"],
                            "properties": {
                                "midPrice": { "type": "number" },
                                "deltaTNs": { "type": "integer", "minimum": 0 }
                            },
                            "additionalProperties": false
                        }
                    }
                },
                "additionalProperties": false
            }),
            output_schema: None,
            annotations: read_only_local_annotations("LOB 3-Point Discrete Morse Regime Audit"),
            icons: Vec::new(),
        },
        ToolDescriptor {
            name: "aegis_verify_formal_invariants".to_owned(),
            title: Some("Aegis Cross-Kernel Formal Invariant Self-Audit".to_owned()),
            description: "Executes a deterministic self-verification suite across Triad arenas (64B layout, PathionQ88 parity, SO(6) trace conservation, SE(2) Moreau non-penetration) and mesh-guard invariants (I2 conservative top, I4 sensitivity lattice, I7 cyclic thrash).".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "scope": {
                        "type": "string",
                        "enum": ["all", "triad", "guard"],
                        "description": "Subset of invariants to verify (default: all)."
                    }
                },
                "additionalProperties": false
            }),
            output_schema: None,
            annotations: read_only_local_annotations("Aegis Cross-Kernel Formal Invariant Self-Audit"),
            icons: Vec::new(),
        },
        ToolDescriptor {
            name: "aegis_arena_telemetry".to_owned(),
            title: Some("Aegis Triad Arena SRAM Telemetry".to_owned()),
            description: "Returns deterministic 64B-aligned SRAM footprint telemetry across TriadUniversalArena (894,912 B), TrackerStateArena (677,952 B), and LOBStateArena (254,720 B) plus cumulative invocation counts.".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
            output_schema: None,
            annotations: read_only_local_annotations("Aegis Triad Arena SRAM Telemetry"),
            icons: Vec::new(),
        },
        ToolDescriptor {
            name: "triad_helical_dyadic_step".to_owned(),
            title: Some("Triad Helical Chiral Dyadic Besov Step".to_owned()),
            description: "Executes a hardware-constant-time, zero-float 8-shell Littlewood-Paley chiral dyadic cascade step normed in discrete Besov B^s_{infty,1} Banach space and coupled to a branchless T^2 helical phase oscillator.".to_owned(),
            input_schema: json!({
                "type": "object",
                "required": ["uPlus", "uMinus", "nuBaseQ12", "besovCap"],
                "properties": {
                    "uPlus": {
                        "type": "array",
                        "description": "8 signed Q16.16 homochiral dyadic shell amplitudes in [-2147483648, 2147483647].",
                        "items": { "type": "integer", "minimum": -2147483648, "maximum": 2147483647 },
                        "minItems": 8,
                        "maxItems": 8
                    },
                    "uMinus": {
                        "type": "array",
                        "description": "8 signed Q16.16 heterochiral dyadic shell amplitudes in [-2147483648, 2147483647].",
                        "items": { "type": "integer", "minimum": -2147483648, "maximum": 2147483647 },
                        "minItems": 8,
                        "maxItems": 8
                    },
                    "nuBaseQ12": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 4096,
                        "description": "Base Q0.12 viscous damping rate in 0..=4096."
                    },
                    "besovCap": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Discrete Besov B^0_{infty,1} surge viscosity threshold."
                    },
                    "pitchQ12": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 4096,
                        "description": "Optional explicit Q0.12 helical cascade pitch in 0..=4096 (derived from HelicalPhaseT2 when omitted)."
                    },
                    "thetaTor": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 65535,
                        "description": "Optional initial toroidal phase angle on T^2 in 0..=65535 (default 0)."
                    },
                    "thetaPol": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 65535,
                        "description": "Optional initial poloidal phase angle on T^2 in 0..=65535 (default 0)."
                    },
                    "pStep": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 65535,
                        "description": "Optional per-step toroidal winding increment in 0..=65535 (default 0)."
                    },
                    "qStep": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 65535,
                        "description": "Optional per-step poloidal winding increment in 0..=65535 (default 0)."
                    },
                    "steps": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 64,
                        "description": "Optional number of chiral dyadic steps to execute in 1..=64 (default 1)."
                    }
                },
                "additionalProperties": false
            }),
            output_schema: None,
            annotations: read_only_local_annotations("Triad Helical Chiral Dyadic Besov Step"),
            icons: Vec::new(),
        },
    ]
}

/// Thread-safe, deterministic execution engine backing all 13 Aegis MCP tools.
#[derive(Debug)]
pub struct AegisMcpEngine {
    triad: Mutex<TriadEngine>,
    tracker: Mutex<StyloTrackerEngine>,
    lob: Mutex<LobEngine>,
    total_invocations: AtomicU64,
}

impl Default for AegisMcpEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl AegisMcpEngine {
    /// Allocates all three 64-byte aligned Triad arenas on the heap.
    #[must_use]
    pub fn new() -> Self {
        Self {
            triad: Mutex::new(TriadEngine::new()),
            tracker: Mutex::new(StyloTrackerEngine::new()),
            lob: Mutex::new(LobEngine::new()),
            total_invocations: AtomicU64::new(0),
        }
    }

    /// Executes one of the 13 deterministic MCP tools with validated JSON arguments.
    pub fn call_tool(&self, name: &str, args: &Value) -> Result<Value, String> {
        self.total_invocations.fetch_add(1, Ordering::SeqCst);
        match name {
            "triad_so_skew_step" => self.exec_triad_so_skew_step(args),
            "triad_cayley_so16" => self.exec_triad_cayley_so16(args),
            "triad_kelvin_mandel_so6" => self.exec_triad_kelvin_mandel_so6(args),
            "triad_moreau_contact_se2" => self.exec_triad_moreau_contact_se2(args),
            "triad_morse_gate_1d" => self.exec_triad_morse_gate_1d(args),
            "triad_pathion_q88_mul" => self.exec_triad_pathion_q88_mul(args),
            "stylo_track_sequence_y8" => self.exec_stylo_track_sequence_y8(args),
            "stylo_gnc_6dof_audit" => self.exec_stylo_gnc_6dof_audit(args),
            "lob_purify_l3_stream" => self.exec_lob_purify_l3_stream(args),
            "lob_morse_regime_audit" => self.exec_lob_morse_regime_audit(args),
            "aegis_verify_formal_invariants" => self.exec_verify_formal_invariants(args),
            "aegis_arena_telemetry" => self.exec_arena_telemetry(),
            "triad_helical_dyadic_step" => self.exec_triad_helical_dyadic_step(args),
            other => Err(format!("unknown tool '{other}'")),
        }
    }

    fn exec_triad_so_skew_step(&self, args: &Value) -> Result<Value, String> {
        let u = parse_f32_vec(args, "u")?;
        let v = parse_f32_vec(args, "v")?;
        let gamma = parse_f32(args, "gamma")?;
        let mut triad = self.triad.lock().map_err(|_| "triad lock poisoned")?;
        triad.reset();
        let res = triad
            .so_skew_step(&u, &v, gamma)
            .map_err(|e| e.to_string())?;
        serde_json::to_value(res).map_err(|e| e.to_string())
    }

    fn exec_triad_cayley_so16(&self, args: &Value) -> Result<Value, String> {
        let u_idx = parse_u64(args, "uIdx")? as u32;
        let v_idx = parse_u64(args, "vIdx")? as u32;
        let alpha = parse_f32(args, "alpha")?;
        let v_vec = parse_f32_vec(args, "v")?;
        let v_arr: [f32; 16] = v_vec
            .try_into()
            .map_err(|_| "v must contain exactly 16 numbers".to_owned())?;
        let mut triad = self.triad.lock().map_err(|_| "triad lock poisoned")?;
        triad.reset();
        let res = triad
            .cayley_so16(u_idx, v_idx, alpha, &v_arr)
            .map_err(|e| e.to_string())?;
        serde_json::to_value(res).map_err(|e| e.to_string())
    }

    fn exec_triad_kelvin_mandel_so6(&self, args: &Value) -> Result<Value, String> {
        let r_vec = parse_f32_vec(args, "rSo3")?;
        let c_vec = parse_f32_vec(args, "cBase")?;
        let r_arr: [f32; 9] = r_vec
            .try_into()
            .map_err(|_| "rSo3 must contain exactly 9 numbers".to_owned())?;
        let c_arr: [f32; 36] = c_vec
            .try_into()
            .map_err(|_| "cBase must contain exactly 36 numbers".to_owned())?;
        let mut triad = self.triad.lock().map_err(|_| "triad lock poisoned")?;
        triad.reset();
        let res = triad
            .kelvin_mandel_so6(&r_arr, &c_arr)
            .map_err(|e| e.to_string())?;
        serde_json::to_value(res).map_err(|e| e.to_string())
    }

    fn exec_triad_moreau_contact_se2(&self, args: &Value) -> Result<Value, String> {
        let ego_id = parse_u64(args, "egoId")? as u32;
        let dx = parse_f32(args, "dx")?;
        let dy = parse_f32(args, "dy")?;
        let nodes_val = args
            .get("nodes")
            .and_then(Value::as_array)
            .ok_or_else(|| "missing array 'nodes'".to_owned())?;
        let mut nodes = Vec::with_capacity(nodes_val.len());
        for n in nodes_val {
            nodes.push(ContactNodeSpec {
                id: parse_u64(n, "id")? as u32,
                x: parse_f32(n, "x")?,
                y: parse_f32(n, "y")?,
                mass: n.get("mass").and_then(Value::as_f64).unwrap_or(1.0) as f32,
                radius: n.get("radius").and_then(Value::as_f64).unwrap_or(0.5) as f32,
                is_fixed: n.get("isFixed").and_then(Value::as_bool).unwrap_or(false),
                ..ContactNodeSpec::default()
            });
        }
        let edges_val = args
            .get("edges")
            .and_then(Value::as_array)
            .ok_or_else(|| "missing array 'edges'".to_owned())?;
        let mut edges = Vec::with_capacity(edges_val.len());
        for e in edges_val {
            edges.push(ContactEdgeSpec {
                u: parse_u64(e, "u")? as u32,
                v: parse_u64(e, "v")? as u32,
                normal_x: parse_f32(e, "normalX")?,
                normal_y: parse_f32(e, "normalY")?,
                contact_distance: e
                    .get("contactDistance")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0) as f32,
                is_active: e.get("isActive").and_then(Value::as_bool).unwrap_or(true),
                edge_type: e.get("edgeType").and_then(Value::as_u64).unwrap_or(0) as u32,
            });
        }
        let mut triad = self.triad.lock().map_err(|_| "triad lock poisoned")?;
        triad.reset();
        let res = triad
            .moreau_contact_se2(&nodes, &edges, ego_id, dx, dy)
            .map_err(|e| e.to_string())?;
        serde_json::to_value(res).map_err(|e| e.to_string())
    }

    fn exec_triad_morse_gate_1d(&self, args: &Value) -> Result<Value, String> {
        let variance = args.get("variance").and_then(Value::as_f64).unwrap_or(1.0) as f32;
        let chi2 = args
            .get("chi2Threshold")
            .and_then(Value::as_f64)
            .unwrap_or(10.828) as f32;
        let tau_ref_ns = args
            .get("tauRefNs")
            .and_then(Value::as_u64)
            .unwrap_or(1_000_000_000);
        let samples = args
            .get("samples")
            .and_then(Value::as_array)
            .ok_or_else(|| "missing array 'samples'".to_owned())?;

        let mut triad = self.triad.lock().map_err(|_| "triad lock poisoned")?;
        triad.reset();
        triad
            .set_morse_params(variance, chi2, tau_ref_ns)
            .map_err(|e| e.to_string())?;
        let mut results = Vec::with_capacity(samples.len());
        for s in samples {
            let obs = parse_f32(s, "observation")?;
            let dt_ns = parse_u64(s, "deltaTNs")?;
            let r = triad.morse_gate_1d(obs, dt_ns).map_err(|e| e.to_string())?;
            results.push(r);
        }
        let last = results.last().cloned();
        Ok(json!({
            "count": results.len(),
            "results": results,
            "finalStatus": last
        }))
    }

    fn exec_triad_pathion_q88_mul(&self, args: &Value) -> Result<Value, String> {
        let a = parse_i16_32(args, "a")?;
        let b = parse_i16_32(args, "b")?;
        let saturating = args
            .get("saturating")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let res = pathion_q88_mul(&a, &b, saturating);
        serde_json::to_value(res).map_err(|e| e.to_string())
    }

    fn exec_stylo_track_sequence_y8(&self, args: &Value) -> Result<Value, String> {
        let width = args.get("width").and_then(Value::as_u64).unwrap_or(128) as usize;
        let height = args.get("height").and_then(Value::as_u64).unwrap_or(128) as usize;
        let dt = args
            .get("dt")
            .and_then(Value::as_f64)
            .unwrap_or(1.0 / 240.0) as f32;

        let frames: Vec<Vec<u8>> = if let Some(frame_specs) =
            args.get("frames").and_then(Value::as_array)
        {
            let mut out = Vec::with_capacity(frame_specs.len());
            for fs in frame_specs {
                let blobs_arr = fs
                    .get("blobs")
                    .and_then(Value::as_array)
                    .ok_or_else(|| "each frame requires 'blobs' array".to_owned())?;
                let mut blobs = Vec::with_capacity(blobs_arr.len());
                for b in blobs_arr {
                    let cx = parse_f32(b, "cx")?;
                    let cy = parse_f32(b, "cy")?;
                    let sigma = b.get("sigma").and_then(Value::as_f64).unwrap_or(2.0) as f32;
                    let peak = b.get("peak").and_then(Value::as_u64).unwrap_or(240) as u8;
                    blobs.push((cx, cy, sigma, peak));
                }
                out.push(render_synthetic_y8_frame(width, height, &blobs));
            }
            out
        } else {
            let scenario = args
                .get("scenario")
                .and_then(Value::as_str)
                .unwrap_or("single_target");
            let num_frames = args.get("numFrames").and_then(Value::as_u64).unwrap_or(6) as usize;
            synthesize_stylo_scenario(scenario, num_frames, width, height)
        };

        let mut tracker = self.tracker.lock().map_err(|_| "tracker lock poisoned")?;
        tracker.reset();
        let reports = tracker
            .track_sequence_y8(&frames, height, width, dt)
            .map_err(|e| e.to_string())?;
        let final_report = reports.last().cloned();
        Ok(json!({
            "framesProcessed": reports.len(),
            "width": width,
            "height": height,
            "finalFrame": final_report,
            "frames": reports
        }))
    }

    fn exec_stylo_gnc_6dof_audit(&self, args: &Value) -> Result<Value, String> {
        let initial_range_m = args
            .get("initialRangeM")
            .and_then(Value::as_f64)
            .unwrap_or(500.0);
        let dt = args.get("dt").and_then(Value::as_f64).unwrap_or(0.05);
        let max_duration_s = args
            .get("maxDurationS")
            .and_then(Value::as_f64)
            .unwrap_or(180.0);
        let target_impulse_time_s = args
            .get("targetImpulseTimeS")
            .and_then(Value::as_f64)
            .unwrap_or(15.0);
        let dv = if let Some(arr) = args.get("targetImpulseDv").and_then(Value::as_array) {
            if arr.len() != 3 {
                return Err("targetImpulseDv must have exactly 3 numbers".to_owned());
            }
            [
                arr[0].as_f64().ok_or("targetImpulseDv[0] not a number")?,
                arr[1].as_f64().ok_or("targetImpulseDv[1] not a number")?,
                arr[2].as_f64().ok_or("targetImpulseDv[2] not a number")?,
            ]
        } else {
            [0.0, 0.25, 0.0]
        };
        let glint_steps: Vec<usize> =
            if let Some(arr) = args.get("glintSteps").and_then(Value::as_array) {
                arr.iter()
                    .map(|v| v.as_u64().map(|n| n as usize))
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| "glintSteps must contain non-negative integers".to_owned())?
            } else {
                vec![40, 120, 260, 480]
            };

        let summary = gnc_run_terminal_audit(
            initial_range_m,
            dt,
            max_duration_s,
            target_impulse_time_s,
            dv,
            &glint_steps,
        )
        .map_err(|e| e.to_string())?;
        serde_json::to_value(summary).map_err(|e| e.to_string())
    }

    fn exec_lob_purify_l3_stream(&self, args: &Value) -> Result<Value, String> {
        let events_val = args
            .get("events")
            .and_then(Value::as_array)
            .ok_or_else(|| "missing array 'events'".to_owned())?;
        let mut events = Vec::with_capacity(events_val.len());
        for ev in events_val {
            let action = match ev.get("action").and_then(Value::as_str) {
                Some("ADD") => LobAction::Add,
                Some("CANCEL") => LobAction::Cancel,
                Some("REPLACE") => LobAction::Replace,
                Some("EXECUTE") => LobAction::Execute,
                _ => return Err("event.action must be ADD|CANCEL|REPLACE|EXECUTE".to_owned()),
            };
            let side = match ev.get("side").and_then(Value::as_str) {
                Some("BID") => LobSide::Bid,
                Some("ASK") => LobSide::Ask,
                _ => return Err("event.side must be BID|ASK".to_owned()),
            };
            events.push(L3Event {
                action,
                order_id: parse_u64(ev, "orderId")?,
                side,
                price: parse_u64(ev, "price")? as u32,
                volume: parse_u64(ev, "volume")? as u32,
                timestamp_ns: parse_u64(ev, "timestampNs")?,
            });
        }
        let mut lob = self.lob.lock().map_err(|_| "lob lock poisoned")?;
        lob.reset();
        let snap = lob.process_batch(&events).map_err(|e| e.to_string())?;
        serde_json::to_value(snap).map_err(|e| e.to_string())
    }

    fn exec_lob_morse_regime_audit(&self, args: &Value) -> Result<Value, String> {
        let variance = args.get("variance").and_then(Value::as_f64).unwrap_or(0.01) as f32;
        let chi2 = args
            .get("chi2Threshold")
            .and_then(Value::as_f64)
            .unwrap_or(10.828) as f32;
        let tau_ref_ns = args
            .get("tauRefNs")
            .and_then(Value::as_u64)
            .unwrap_or(1_000_000_000);
        let samples = args
            .get("samples")
            .and_then(Value::as_array)
            .ok_or_else(|| "missing array 'samples'".to_owned())?;

        let mut lob = self.lob.lock().map_err(|_| "lob lock poisoned")?;
        lob.reset();
        lob.set_morse_params(variance, chi2, tau_ref_ns)
            .map_err(|e| e.to_string())?;
        let mut results = Vec::with_capacity(samples.len());
        for s in samples {
            let mid = parse_f32(s, "midPrice")?;
            let dt_ns = parse_u64(s, "deltaTNs")?;
            let r = lob.step_morse_gate(mid, dt_ns).map_err(|e| e.to_string())?;
            results.push(r);
        }
        let final_regime = results.last().map_or(MorseRegime::Nominal, |r| r.regime);
        let total_glints = results.last().map_or(0, |r| r.total_glints);
        let total_steps = results.last().map_or(0, |r| r.total_steps);
        Ok(json!({
            "sampleCount": results.len(),
            "finalRegime": final_regime,
            "finalStatusCode": final_regime.as_code(),
            "totalGlints": total_glints,
            "totalSteps": total_steps,
            "results": results
        }))
    }

    fn exec_verify_formal_invariants(&self, args: &Value) -> Result<Value, String> {
        let scope = args.get("scope").and_then(Value::as_str).unwrap_or("all");
        let mut checks: BTreeMap<String, bool> = BTreeMap::new();

        if scope == "all" || scope == "triad" {
            let triad = self.triad.lock().map_err(|_| "triad lock poisoned")?;
            let tracker = self.tracker.lock().map_err(|_| "tracker lock poisoned")?;
            let lob = self.lob.lock().map_err(|_| "lob lock poisoned")?;
            let telem = collect_arena_telemetry(&triad, &tracker, &lob);
            checks.insert(
                "triad_arena_layout_64b".to_owned(),
                telem.triad_arena_bytes == 894_912
                    && telem.tracker_arena_bytes == 677_952
                    && telem.lob_arena_bytes == 254_720
                    && telem.all_64b_aligned,
            );
            drop(lob);
            drop(tracker);
            drop(triad);

            let mut a = [0i16; 32];
            let mut b = [0i16; 32];
            a[0] = 256;
            a[5] = 192;
            a[19] = -64;
            b[0] = 256;
            b[11] = 128;
            b[31] = -96;
            let pm = pathion_q88_mul(&a, &b, true);
            checks.insert(
                "pathion_q88_recursive_parity".to_owned(),
                pm.recursive_parity_exact,
            );

            let mut t_check = TriadEngine::new();
            let theta = 0.6f32;
            let r_so3 = [
                theta.cos(),
                -theta.sin(),
                0.0,
                theta.sin(),
                theta.cos(),
                0.0,
                0.0,
                0.0,
                1.0,
            ];
            let mut c_base = [0.0f32; 36];
            for i in 0..6 {
                c_base[i * 6 + i] = 15.0 + (i as f32) * 2.5;
            }
            let km = t_check
                .kelvin_mandel_so6(&r_so3, &c_base)
                .map_err(|e| e.to_string())?;
            checks.insert(
                "kelvin_mandel_so6_trace_conserved".to_owned(),
                km.trace_residual <= 1.0e-4,
            );

            let nodes = vec![
                ContactNodeSpec {
                    id: 0,
                    x: 0.0,
                    y: 0.0,
                    ..ContactNodeSpec::default()
                },
                ContactNodeSpec {
                    id: 1,
                    x: 1.0,
                    y: 0.0,
                    is_fixed: true,
                    ..ContactNodeSpec::default()
                },
            ];
            let edges = vec![ContactEdgeSpec {
                u: 0,
                v: 1,
                normal_x: 1.0,
                normal_y: 0.0,
                contact_distance: 0.0,
                is_active: true,
                edge_type: 0,
            }];
            let mc = t_check
                .moreau_contact_se2(&nodes, &edges, 0, 3.0, 1.0)
                .map_err(|e| e.to_string())?;
            checks.insert(
                "moreau_se2_unilateral_non_penetration".to_owned(),
                mc.clamped && mc.min_normal_velocity >= -1.0e-5,
            );

            // Chiral dyadic 64B layout, corner Cayley SO(2) L^2 preservation,
            // negative-lane viscous decay to ZERO, and Besov surge contraction.
            let layout_ok = core::mem::size_of::<ChiralDyadicCell64>() == CHIRAL_CELL_BYTES
                && core::mem::align_of::<ChiralDyadicCell64>() == CHIRAL_CELL_ALIGN;
            let (cx0, cy0) = ChiralDyadicCell64::cayley_so2_q12(0, i32::MIN, 4096);
            let e0_before = (i32::MIN as i128) * (i32::MIN as i128);
            let e0_after = (cx0 as i128) * (cx0 as i128) + (cy0 as i128) * (cy0 as i128);
            let (cx1, cy1) = ChiralDyadicCell64::cayley_so2_q12(i32::MIN, i32::MIN, 1697);
            let e1_before = 2 * ((i32::MIN as i128) * (i32::MIN as i128));
            let e1_after = (cx1 as i128) * (cx1 as i128) + (cy1 as i128) * (cy1 as i128);
            let corners_ok = e0_after <= e0_before && e1_after <= e1_before;

            let mut neg_cell = ChiralDyadicCell64 {
                u_plus: [-1; 8],
                u_minus: [-1; 8],
            };
            neg_cell.viscous_damp(1);
            let neg_decay_ok = neg_cell == ChiralDyadicCell64::ZERO;

            let mut surge_cell = ChiralDyadicCell64 {
                u_plus: [
                    120_000, -80_000, 50_000, -30_000, 20_000, -10_000, 5_000, -1,
                ],
                u_minus: [
                    -90_000, 70_000, -60_000, 40_000, -25_000, 15_000, -8_000, -1,
                ],
            };
            let initial_besov = surge_cell.besov_peak_norm(0);
            let mut prev_l2 = surge_cell.l2_energy_u128();
            let mut l2_monotone = true;
            let mut phase = HelicalPhaseT2::new(8_192, 0);
            for _ in 0..8 {
                surge_cell.step(32, 100_000, phase.pitch_q12());
                phase.advance(2_048, 1_024);
                let cur_l2 = surge_cell.l2_energy_u128();
                if cur_l2 > prev_l2 {
                    l2_monotone = false;
                }
                prev_l2 = cur_l2;
            }
            let besov_contracted = surge_cell.besov_peak_norm(0) < initial_besov;
            checks.insert(
                "chiral_dyadic_l2_and_besov_decay".to_owned(),
                layout_ok && corners_ok && neg_decay_ok && l2_monotone && besov_contracted,
            );
        }

        if scope == "all" || scope == "guard" {
            // I2 conservative top: omitted annotations resolve to (false, true, false, true)
            let top = ToolAnnotations::default().resolve_conservative();
            let expected_top = EffectiveAnnotations {
                read_only: false,
                destructive: true,
                idempotent: false,
                open_world: true,
            };
            checks.insert("guard_i2_conservative_top".to_owned(), top == expected_top);

            // I4 sensitivity lattice monotonicity & absorption
            let mono_ok = SensitivityLabel::Public.join(SensitivityLabel::Public)
                == SensitivityLabel::Public
                && SensitivityLabel::Public.join(SensitivityLabel::Sensitive)
                    == SensitivityLabel::Sensitive
                && SensitivityLabel::Sensitive.join(SensitivityLabel::Public)
                    == SensitivityLabel::Sensitive
                && SensitivityLabel::Sensitive.join(SensitivityLabel::Sensitive)
                    == SensitivityLabel::Sensitive;
            checks.insert("guard_i4_sensitivity_lattice".to_owned(), mono_ok);

            // I7 cyclic thrash detector soundness for period-2 loop A -> B -> A -> B -> A -> B
            let mut det = CyclicThrashDetector::new(2);
            let fp_a = InvocationFingerprint::new(
                tool_name_cid("upstream", "a"),
                blake3_cid(b"test", b"a"),
                false,
            );
            let fp_b = InvocationFingerprint::new(
                tool_name_cid("upstream", "b"),
                blake3_cid(b"test", b"b"),
                false,
            );
            let mut blocked_on_sixth = false;
            for (idx, fp) in [fp_a, fp_b, fp_a, fp_b, fp_a, fp_b].iter().enumerate() {
                let v = det.observe(*fp);
                if idx == 5 {
                    blocked_on_sixth = matches!(
                        v,
                        ContinuityVerdict::CyclicThrash {
                            period_k: 2,
                            cycle_count: 3
                        }
                    );
                }
            }
            checks.insert(
                "guard_i7_cyclic_thrash_soundness".to_owned(),
                blocked_on_sixth,
            );
        }

        let all_passed = checks.values().all(|&v| v);
        Ok(json!({
            "scope": scope,
            "allPassed": all_passed,
            "passedCount": checks.values().filter(|&&v| v).count(),
            "totalChecks": checks.len(),
            "checks": checks
        }))
    }

    fn exec_arena_telemetry(&self) -> Result<Value, String> {
        let triad = self.triad.lock().map_err(|_| "triad lock poisoned")?;
        let tracker = self.tracker.lock().map_err(|_| "tracker lock poisoned")?;
        let lob = self.lob.lock().map_err(|_| "lob lock poisoned")?;
        let report = collect_arena_telemetry(&triad, &tracker, &lob);
        let triad_snap = triad.telemetry();
        let lob_snap = lob.snapshot();
        Ok(json!({
            "serverName": AEGIS_SERVER_NAME,
            "serverVersion": AEGIS_SERVER_VERSION,
            "toolCount": TOOL_NAMES.len(),
            "totalInvocations": self.total_invocations.load(Ordering::SeqCst),
            "arenaTelemetry": report,
            "triadTelemetry": triad_snap,
            "lobTelemetry": lob_snap
        }))
    }

    fn exec_triad_helical_dyadic_step(&self, args: &Value) -> Result<Value, String> {
        let u_plus = parse_i32_8(args, "uPlus")?;
        let u_minus = parse_i32_8(args, "uMinus")?;
        let nu_base_q12 = parse_u16_bounded(args, "nuBaseQ12", 0, 4096)?;
        let besov_cap = parse_u64(args, "besovCap")?;
        let explicit_pitch = parse_optional_u16_bounded(args, "pitchQ12", 0, 4096)?;
        let theta_tor = parse_optional_u16_bounded(args, "thetaTor", 0, u16::MAX)?.unwrap_or(0);
        let theta_pol = parse_optional_u16_bounded(args, "thetaPol", 0, u16::MAX)?.unwrap_or(0);
        let p_step = parse_optional_u16_bounded(args, "pStep", 0, u16::MAX)?.unwrap_or(0);
        let q_step = parse_optional_u16_bounded(args, "qStep", 0, u16::MAX)?.unwrap_or(0);
        let steps = parse_optional_u32_bounded(args, "steps", 1, 64)?.unwrap_or(1);

        let mut cell = ChiralDyadicCell64 { u_plus, u_minus };
        let mut phase = HelicalPhaseT2::new(theta_tor, theta_pol);
        let l2_before = cell.l2_energy_u128();

        for _ in 0..steps {
            let step_pitch = explicit_pitch.unwrap_or_else(|| phase.pitch_q12());
            cell.step(nu_base_q12, besov_cap, step_pitch);
            phase.advance(p_step, q_step);
        }

        let l2_after = cell.l2_energy_u128();
        let final_pitch_q12 = explicit_pitch.unwrap_or_else(|| phase.pitch_q12());

        Ok(json!({
            "uPlus": cell.u_plus,
            "uMinus": cell.u_minus,
            "besovPeakNorm0": cell.besov_peak_norm(0),
            "besovPeakNorm1": cell.besov_peak_norm(1),
            "l2EnergyBefore": l2_before.to_string(),
            "l2EnergyAfter": l2_after.to_string(),
            "l2NonIncreasing": l2_after <= l2_before,
            "chiralityIndexQ16": cell.chirality_index_q16(),
            "homochiralNorm": cell.homochiral_norm(),
            "heterochiralNorm": cell.heterochiral_norm(),
            "finalThetaTor": phase.theta_tor,
            "finalThetaPol": phase.theta_pol,
            "finalPitchQ12": final_pitch_q12,
            "stepsExecuted": steps,
            "cellSizeBytes": CHIRAL_CELL_BYTES,
            "cellAlignBytes": CHIRAL_CELL_ALIGN
        }))
    }
}

fn synthesize_stylo_scenario(
    scenario: &str,
    num_frames: usize,
    width: usize,
    height: usize,
) -> Vec<Vec<u8>> {
    let mut frames = Vec::with_capacity(num_frames);
    for k in 0..num_frames {
        let kf = k as f32;
        let blobs: Vec<(f32, f32, f32, u8)> = match scenario {
            "crossing_4way" => vec![
                (30.0 + kf * 3.0, 30.0 + kf * 3.0, 2.0, 240),
                (90.0 - kf * 3.0, 30.0 + kf * 3.0, 2.0, 240),
                (30.0 + kf * 3.0, 90.0 - kf * 3.0, 2.0, 240),
                (90.0 - kf * 3.0, 90.0 - kf * 3.0, 2.0, 240),
            ],
            "decoy_swarm" => {
                let mut v = vec![(24.0 + kf * 4.0, 64.0, 2.2, 250)];
                // Periodic strobing decoys
                if k % 2 == 0 {
                    v.push((80.0, 40.0, 1.8, 220));
                    v.push((84.0, 88.0, 1.8, 220));
                }
                v
            }
            _ => vec![(32.0 + kf * 2.5, 48.0 + kf * 1.2, 2.0, 240)],
        };
        frames.push(render_synthetic_y8_frame(width, height, &blobs));
    }
    frames
}

fn parse_f32(obj: &Value, key: &str) -> Result<f32, String> {
    let val = obj
        .get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| format!("missing finite number '{key}'"))?;
    if !val.is_finite() {
        return Err(format!("non-finite number '{key}'"));
    }
    Ok(val as f32)
}

fn parse_u64(obj: &Value, key: &str) -> Result<u64, String> {
    obj.get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("missing non-negative integer '{key}'"))
}

fn parse_f32_vec(obj: &Value, key: &str) -> Result<Vec<f32>, String> {
    let arr = obj
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("missing array '{key}'"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let v = item
            .as_f64()
            .ok_or_else(|| format!("{key}[{idx}] must be a number"))?;
        if !v.is_finite() {
            return Err(format!("{key}[{idx}] must be finite"));
        }
        out.push(v as f32);
    }
    Ok(out)
}

fn parse_i16_32(obj: &Value, key: &str) -> Result<[i16; 32], String> {
    let val = obj
        .get(key)
        .ok_or_else(|| format!("missing field '{key}'"))?;
    if let Some(s) = val.as_str() {
        let mut out = [0i16; 32];
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(format!("{key} string must not be empty"));
        }
        if trimmed.contains(':') {
            for token in trimmed.split(',') {
                let pair = token.trim();
                if pair.is_empty() {
                    continue;
                }
                let (idx_s, val_s) = pair
                    .split_once(':')
                    .ok_or_else(|| format!("{key} sparse token '{pair}' must be 'idx:val'"))?;
                let idx: usize = idx_s
                    .trim()
                    .parse()
                    .map_err(|_| format!("{key} invalid sparse index '{idx_s}'"))?;
                if idx >= 32 {
                    return Err(format!("{key} sparse index {idx} out of 0..32"));
                }
                let lane: i16 = val_s
                    .trim()
                    .parse()
                    .map_err(|_| format!("{key} invalid i16 value '{val_s}'"))?;
                out[idx] = lane;
            }
            return Ok(out);
        }
        let parts: Vec<&str> = trimmed.split(',').collect();
        if parts.len() != 32 {
            return Err(format!(
                "{key} CSV string must have 32 lanes (got {})",
                parts.len()
            ));
        }
        for (idx, p) in parts.iter().enumerate() {
            out[idx] = p
                .trim()
                .parse::<i16>()
                .map_err(|_| format!("{key}[{idx}] invalid i16 '{p}'"))?;
        }
        return Ok(out);
    }
    let arr = val
        .as_array()
        .ok_or_else(|| format!("'{key}' must be a 32-int array or compact string"))?;
    if arr.len() != 32 {
        return Err(format!("{key} must contain exactly 32 integers"));
    }
    let mut out = [0i16; 32];
    for (idx, item) in arr.iter().enumerate() {
        let v = item
            .as_i64()
            .ok_or_else(|| format!("{key}[{idx}] must be an integer"))?;
        out[idx] = i16::try_from(v).map_err(|_| format!("{key}[{idx}] out of i16 range: {v}"))?;
    }
    Ok(out)
}

fn parse_i32_8(obj: &Value, key: &str) -> Result<[i32; 8], String> {
    let arr = obj
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("missing array '{key}'"))?;
    if arr.len() != 8 {
        return Err(format!("{key} must contain exactly 8 integers"));
    }
    let mut out = [0i32; 8];
    for (idx, item) in arr.iter().enumerate() {
        let v = item
            .as_i64()
            .ok_or_else(|| format!("{key}[{idx}] must be an integer"))?;
        out[idx] = i32::try_from(v).map_err(|_| format!("{key}[{idx}] out of i32 range: {v}"))?;
    }
    Ok(out)
}

fn parse_u16_bounded(obj: &Value, key: &str, min: u16, max: u16) -> Result<u16, String> {
    let v = parse_u64(obj, key)?;
    let narrowed = u16::try_from(v).map_err(|_| format!("'{key}' out of u16 range: {v}"))?;
    if narrowed < min || narrowed > max {
        return Err(format!("'{key}' must be in {min}..={max} (got {narrowed})"));
    }
    Ok(narrowed)
}

fn parse_optional_u16_bounded(
    obj: &Value,
    key: &str,
    min: u16,
    max: u16,
) -> Result<Option<u16>, String> {
    let Some(val) = obj.get(key) else {
        return Ok(None);
    };
    let v = val
        .as_u64()
        .ok_or_else(|| format!("'{key}' must be a non-negative integer"))?;
    let narrowed = u16::try_from(v).map_err(|_| format!("'{key}' out of u16 range: {v}"))?;
    if narrowed < min || narrowed > max {
        return Err(format!("'{key}' must be in {min}..={max} (got {narrowed})"));
    }
    Ok(Some(narrowed))
}

fn parse_optional_u32_bounded(
    obj: &Value,
    key: &str,
    min: u32,
    max: u32,
) -> Result<Option<u32>, String> {
    let Some(val) = obj.get(key) else {
        return Ok(None);
    };
    let v = val
        .as_u64()
        .ok_or_else(|| format!("'{key}' must be a non-negative integer"))?;
    let narrowed = u32::try_from(v).map_err(|_| format!("'{key}' out of u32 range: {v}"))?;
    if narrowed < min || narrowed > max {
        return Err(format!("'{key}' must be in {min}..={max} (got {narrowed})"));
    }
    Ok(Some(narrowed))
}
