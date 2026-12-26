//! Sovereign LOB Cedar 4.15 policy loading, validation, and automated `cvc5 1.3.1` SymCC
//! monotonic refinement verification (`mesh_iroh::app_policy::symcc_refinement`).

use std::path::{Path, PathBuf};

use mesh_iroh::app_policy::symcc_refinement::{
    RefinementVerdict, cvc5_available, verify_monotonic_refinement,
};
use mesh_iroh::{AppCedarEngine, AppPolicyError};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Default filename for the baseline Sovereign LOB execution policy.
pub const SOVEREIGN_LOB_EXEC_POLICY_FILE: &str = "sovereign_lob_exec.cedar";

/// Default filename for the strict tightened Sovereign LOB refinement policy.
pub const SOVEREIGN_LOB_TIGHTENED_POLICY_FILE: &str = "sovereign_lob_tightened.cedar";

/// Environment variable requiring live `cvc5` SMT verification (fail-closed if solver missing).
pub const ENV_SIM_POLICY_REQUIRE_CVC5: &str = "SIM_POLICY_REQUIRE_CVC5";

/// Errors surfaced while loading or verifying Sovereign LOB Cedar policies.
#[derive(Debug, Error)]
pub enum LobPolicyError {
    #[error("application Cedar policy error: {0}")]
    AppPolicy(#[from] AppPolicyError),
    #[error(
        "cvc5 SMT solver is required ({ENV_SIM_POLICY_REQUIRE_CVC5}=1) but was unavailable on $CVC5 / PATH"
    )]
    Cvc5RequiredButUnavailable,
    #[error("refinement check failed: expected MonotonicNarrowing, got {0:?}")]
    NotMonotonicNarrowing(RefinementVerdict),
    #[error("strictness check failed: parent policy unexpectedly implied tightened child ({0:?})")]
    NotStrictlyNarrower(RefinementVerdict),
}

/// Deterministic proof receipt for the Sovereign LOB SymCC refinement check.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PolicyRefinementProof {
    pub parent_policy_file: String,
    pub child_policy_file: String,
    pub forward_verdict: RefinementVerdict,
    pub reverse_verdict: RefinementVerdict,
    pub strict_monotonic_narrowing: bool,
    pub cvc5_executed: bool,
}

/// Resolve a policy file inside the `aegis-triad-mesh` workspace's `policies/` directory
/// without using any hardcoded relative parent traversal strings.
#[must_use]
pub fn workspace_policy_path(filename: &str) -> PathBuf {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    if let Some(workspace_root) = manifest_dir.ancestors().nth(2) {
        let candidate = workspace_root.join("policies").join(filename);
        if candidate.is_file() {
            return candidate;
        }
    }
    PathBuf::from("policies").join(filename)
}

/// Return `true` when `SIM_POLICY_REQUIRE_CVC5=1` is set in the environment.
#[must_use]
pub fn sim_policy_require_cvc5() -> bool {
    std::env::var(ENV_SIM_POLICY_REQUIRE_CVC5)
        .map(|v| v.trim() == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

/// Load and strictly validate the baseline Sovereign LOB execution policy (`sovereign_lob_exec.cedar`).
pub fn load_exec_policy(path: Option<&Path>) -> Result<AppCedarEngine, LobPolicyError> {
    let resolved = path
        .map(Path::to_path_buf)
        .unwrap_or_else(|| workspace_policy_path(SOVEREIGN_LOB_EXEC_POLICY_FILE));
    Ok(AppCedarEngine::from_file(&resolved)?)
}

/// Load and strictly validate the tightened Sovereign LOB refinement policy
/// (`sovereign_lob_tightened.cedar`).
pub fn load_tightened_policy(path: Option<&Path>) -> Result<AppCedarEngine, LobPolicyError> {
    let resolved = path
        .map(Path::to_path_buf)
        .unwrap_or_else(|| workspace_policy_path(SOVEREIGN_LOB_TIGHTENED_POLICY_FILE));
    Ok(AppCedarEngine::from_file(&resolved)?)
}

/// Verify via `mesh_iroh::app_policy::symcc_refinement` (backed by `cvc5 1.3.1`) that:
/// 1. `child => parent` (`RefinementVerdict::MonotonicNarrowing`), AND
/// 2. `!(parent => child)` (`RefinementVerdict::WideningDetected`), proving strict narrowing.
///
/// If `require_cvc5` is `true` (or `SIM_POLICY_REQUIRE_CVC5=1`), fails closed when `cvc5`
/// is unavailable.
pub fn verify_sovereign_lob_refinement(
    parent_path: Option<&Path>,
    child_path: Option<&Path>,
    require_cvc5: bool,
) -> Result<PolicyRefinementProof, LobPolicyError> {
    let parent_resolved = parent_path
        .map(Path::to_path_buf)
        .unwrap_or_else(|| workspace_policy_path(SOVEREIGN_LOB_EXEC_POLICY_FILE));
    let child_resolved = child_path
        .map(Path::to_path_buf)
        .unwrap_or_else(|| workspace_policy_path(SOVEREIGN_LOB_TIGHTENED_POLICY_FILE));

    let parent = AppCedarEngine::from_file(&parent_resolved)?;
    let child = AppCedarEngine::from_file(&child_resolved)?;

    let enforce_solver = require_cvc5 || sim_policy_require_cvc5();
    if enforce_solver && !cvc5_available() {
        return Err(LobPolicyError::Cvc5RequiredButUnavailable);
    }

    let forward_verdict = verify_monotonic_refinement(&parent, &child)?;
    let reverse_verdict = verify_monotonic_refinement(&child, &parent)?;

    let cvc5_executed = forward_verdict != RefinementVerdict::SolverUnavailable
        && reverse_verdict != RefinementVerdict::SolverUnavailable;

    if enforce_solver && !cvc5_executed {
        return Err(LobPolicyError::Cvc5RequiredButUnavailable);
    }

    if cvc5_executed {
        if forward_verdict != RefinementVerdict::MonotonicNarrowing {
            return Err(LobPolicyError::NotMonotonicNarrowing(forward_verdict));
        }
        if reverse_verdict != RefinementVerdict::WideningDetected {
            return Err(LobPolicyError::NotStrictlyNarrower(reverse_verdict));
        }
    }

    let parent_name = parent_resolved
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(SOVEREIGN_LOB_EXEC_POLICY_FILE)
        .to_owned();
    let child_name = child_resolved
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(SOVEREIGN_LOB_TIGHTENED_POLICY_FILE)
        .to_owned();

    Ok(PolicyRefinementProof {
        parent_policy_file: parent_name,
        child_policy_file: child_name,
        forward_verdict,
        reverse_verdict,
        strict_monotonic_narrowing: forward_verdict == RefinementVerdict::MonotonicNarrowing
            && reverse_verdict == RefinementVerdict::WideningDetected,
        cvc5_executed,
    })
}
