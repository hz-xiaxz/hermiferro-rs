use hermiferro::CanonicalProblem;
use hermiferro::engine::{self, Engine, SolveOptions};
use serde_json::json;
use std::path::PathBuf;

const HELP: &str = concat!(
    "hermiferro ",
    env!("CARGO_PKG_VERSION"),
    ": native real and Hermitian semidefinite solver

USAGE:
  hermiferro inspect PATH...
  hermiferro export PATH
  hermiferro solve PATH [OPTIONS]
  hermiferro --help | --version

COMMANDS:
  inspect  Validate inputs and print one JSON summary per path.
  export   Write the exact numerical block-PSD equality conversion as JSON.
  solve    Write a solution/status JSON object in original input coordinates.

SOLVE OPTIONS:
  --engine NAME         ipm (default).
  --tolerance N         Internal residual tolerance (default: 1e-9).
  --seconds N           Time checked between iterations (default: 30).
  --max-iterations N    Solver iteration limit (default: 200).
  --block-schur BOOL    Use block Schur for eligible ipm Gram models (default: true).
  --block-schur-mib N   Dense Schur allocation limit in MiB (default: 512).
  --threads N           CPU thread budget for ipm cone and Schur operations (default: 1).
  --verbose BOOL        Print per-iteration IPM progress to stderr (default: false).

A returned iteration_limit/time_limit or numerical termination status exits 0;
inspect the JSON status field.
Malformed or unsupported input, setup errors, and invalid options exit 1.
Limits do not replace an external process time/memory supervisor.
"
);

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let command = args.next().ok_or(
        "usage: hermiferro inspect PATH... | export PATH | solve PATH [--engine NAME --tolerance N --seconds N --max-iterations N]",
    )?;
    if command == "--help" || command == "-h" {
        if args.next().is_some() {
            return Err("help takes no arguments".into());
        }
        print!("{HELP}");
        return Ok(());
    }
    if command == "--version" || command == "-V" {
        if args.next().is_some() {
            return Err("version takes no arguments".into());
        }
        println!("hermiferro {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    let remaining: Vec<_> = args.collect();
    if matches!(command.to_str(), Some("solve" | "inspect" | "export"))
        && remaining.len() == 1
        && (remaining[0] == "--help" || remaining[0] == "-h")
    {
        print!("{HELP}");
        return Ok(());
    }
    let mut args = remaining.into_iter();
    if command == "solve" {
        let path = args.next().ok_or("solve requires an input path")?;
        let mut settings = SolveOptions::default();
        while let Some(flag) = args.next() {
            let value = args.next().ok_or("solver option requires a value")?;
            let value = value.to_str().ok_or("solver option value must be UTF-8")?;
            match flag.to_str() {
                Some("--engine") => {
                    settings.engine = match value {
                        "ipm" => Engine::Ipm,
                        _ => {
                            return Err("engine must be ipm".into());
                        }
                    }
                }
                Some("--chordal") => settings.chordal_decomposition = value.parse()?,
                Some("--block-schur") => settings.block_schur = Some(value.parse()?),
                Some("--threads") => settings.num_threads = value.parse()?,
                Some("--tolerance") => settings.tolerance = value.parse()?,
                Some("--seconds") => settings.seconds = value.parse()?,
                Some("--max-iterations") => settings.max_iterations = value.parse()?,
                Some("--verbose") => settings.verbose = value.parse()?,
                Some("--block-schur-mib") => {
                    settings.block_schur_bytes = Some(
                        value
                            .parse::<usize>()?
                            .checked_mul(1024 * 1024)
                            .ok_or("Schur byte limit overflow")?,
                    )
                }
                _ => return Err("unknown solver option".into()),
            }
        }
        hermiferro::prof::start();
        let problem = CanonicalProblem::read_without_document(PathBuf::from(path))?;
        hermiferro::prof::mark("read_done");
        let solution = engine::solve_to_json_string(&problem, &settings)?;
        hermiferro::prof::mark("solve_done");
        println!("{solution}");
        hermiferro::prof::mark("write_done");
        return Ok(());
    }
    let paths: Vec<PathBuf> = args.map(PathBuf::from).collect();
    if command == "export" {
        if paths.len() != 1 {
            return Err("export requires exactly one input path".into());
        }
        let problem = CanonicalProblem::read_without_document(&paths[0])?;
        println!("{}", serde_json::to_string(&problem.to_block_psd()?)?);
    } else if command == "inspect" {
        if paths.is_empty() {
            return Err("inspect requires at least one input path".into());
        }
        // Validate all paths before producing partial stdout.
        let summaries: Vec<_> = paths
            .iter()
            .map(|path| {
                let p = CanonicalProblem::read_without_document(path)?;
                let form = p.to_block_psd()?;
                Ok(
                    json!({"path":path.to_string_lossy(),"variables":p.c.len(),"canonical_rows":p.b.len(),
                "equality_rows":p.zero_rows,"equality_nnz":form.b_matrix.value.len(),
                "canonical_nnz":p.a.value.len(),"blocks":form.blocks,
                "objective_offset":form.objective_offset,
                "source_objective_sign":form.source_objective_sign,"conversion":"exact-block-psd"}),
                )
            })
            .collect::<hermiferro::Result<_>>()?;
        for summary in summaries {
            println!("{summary}");
        }
    } else {
        return Err(
            "usage: hermiferro inspect PATH... | export PATH | solve PATH [OPTIONS]".into(),
        );
    }
    Ok(())
}

#[cfg(feature = "memtrack")]
#[global_allocator]
static TRACK: hermiferro::prof::TrackingAlloc = hermiferro::prof::TrackingAlloc;

// memtrack wraps the system allocator, so it wins when both features are on.
#[cfg(all(feature = "mimalloc", not(feature = "memtrack")))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() {
    if let Err(error) = run() {
        eprintln!("hermiferro: {error}");
        std::process::exit(1);
    }
}
