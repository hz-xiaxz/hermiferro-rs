//! Explicit engine selection shared by the CLI and the JSON/binary C ABI.
use crate::general::{GeneralSettings, GeneralSolution};
use crate::{CanonicalProblem, Error, Result};
use serde::Deserialize;
use serde_json::Value;

#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Engine {
    #[default]
    Ipm,
}

/// Solver options shared by the CLI and JSON/binary C ABI.
///
/// Leaving `block_schur` as `None` enables block-Schur KKT elimination
/// (with automatic fallback to direct QDLDL on non-Gram models).
#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SolveOptions {
    pub engine: Engine,
    pub tolerance: f64,
    pub max_iterations: usize,
    pub seconds: f64,
    pub chordal_decomposition: bool,
    pub block_schur: Option<bool>,
    pub num_threads: usize,
    pub block_schur_bytes: Option<usize>,
    pub verbose: bool,
    /// Relative threshold below which equality coefficients are left out of
    /// the IPM model (see `GeneralSettings::drop_tolerance`); 0 disables.
    pub drop_tolerance: f64,
}

impl Default for SolveOptions {
    fn default() -> Self {
        let defaults = GeneralSettings::default();
        Self {
            engine: Engine::Ipm,
            tolerance: defaults.tolerance,
            max_iterations: defaults.max_iterations,
            seconds: defaults.seconds,
            chordal_decomposition: false,
            block_schur: None,
            num_threads: 1,
            block_schur_bytes: None,
            verbose: false,
            drop_tolerance: defaults.drop_tolerance,
        }
    }
}

fn solve_typed(problem: &CanonicalProblem, options: &SolveOptions) -> Result<GeneralSolution> {
    if options.num_threads == 0 {
        return Err(Error::new("num_threads must be positive"));
    }
    match options.engine {
        Engine::Ipm => {
            let block_schur = options.block_schur.unwrap_or(true);
            if options.block_schur_bytes.is_some() && !block_schur {
                return Err(Error::new(
                    "block_schur_bytes requires the ipm engine with block_schur enabled",
                ));
            }
            let settings = GeneralSettings {
                tolerance: options.tolerance,
                max_iterations: options.max_iterations,
                seconds: options.seconds,
                chordal_decomposition: options.chordal_decomposition,
                block_schur,
                num_threads: options.num_threads,
                block_schur_bytes: options.block_schur_bytes,
                verbose: options.verbose,
                drop_tolerance: options.drop_tolerance,
            };
            crate::general::solve(problem, &settings)
        }
    }
}

/// Solve with the explicitly selected engine. There is no automatic engine fallback.
pub fn solve(problem: &CanonicalProblem, options: &SolveOptions) -> Result<Value> {
    let output = solve_typed(problem, options)?;
    serde_json::to_value(&output).map_err(|e| Error::new(e.to_string()))
}

/// Solve and serialize directly to JSON without building an intermediate DOM value.
pub fn solve_to_json_string(problem: &CanonicalProblem, options: &SolveOptions) -> Result<String> {
    let output = solve_typed(problem, options)?;
    serde_json::to_string(&output).map_err(|e| Error::new(e.to_string()))
}

/// Binary-ABI response: compact metadata JSON plus raw primal/slack/dual vectors.
#[cfg(feature = "ffi")]
pub(crate) struct BinarySolveParts {
    pub(crate) meta_json: String,
    pub(crate) x: Vec<f64>,
    pub(crate) s: Vec<f64>,
    pub(crate) z: Vec<f64>,
}

/// Solve and separate large primal/slack/dual vectors from JSON metadata.
#[cfg(feature = "ffi")]
pub(crate) fn solve_binary_parts(
    problem: &CanonicalProblem,
    options: &SolveOptions,
) -> Result<BinarySolveParts> {
    let mut output = solve_typed(problem, options)?;
    let x = std::mem::take(&mut output.x);
    let s = std::mem::take(&mut output.s);
    let z = std::mem::take(&mut output.z);
    let meta_json = serde_json::to_string(&output).map_err(|e| Error::new(e.to_string()))?;
    Ok(BinarySolveParts { meta_json, x, s, z })
}
