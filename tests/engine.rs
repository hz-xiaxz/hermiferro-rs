use hermiferro::{
    CanonicalProblem,
    engine::{self, Engine, SolveOptions},
};
const INPUT: &str = include_str!("../examples/fixtures/trace-2x2.json");

#[test]
fn engine_selection_is_explicit_and_inapplicable_limits_are_rejected() {
    let p = CanonicalProblem::from_json(INPUT).unwrap();
    let result = engine::solve(&p, &SolveOptions::default()).unwrap();
    assert_eq!(result["engine"], "hermiferro-ipm");
    assert_eq!(result["kkt_backend"], "block-schur");
    assert_eq!(result["status"], "solved");
    for json in [
        r#"{"engine":"unknown"}"#,
        r#"{"engine":"specialized"}"#,
        r#"{"engine":"ipm","engine":"projection"}"#,
        r#"{"max_schur_bytes":512}"#,
    ] {
        assert!(serde_json::from_str::<SolveOptions>(json).is_err());
    }
    let mut options = SolveOptions {
        engine: Engine::Ipm,
        block_schur: Some(false),
        block_schur_bytes: Some(512),
        ..Default::default()
    };
    assert!(
        engine::solve(&p, &options)
            .unwrap_err()
            .to_string()
            .contains("block_schur_bytes")
    );
    options.block_schur_bytes = None;
    let parsed: SolveOptions = serde_json::from_str(r#"{"drop_tolerance":1e-14}"#).unwrap();
    assert_eq!(parsed.drop_tolerance, 1e-14);
    assert_eq!(engine::solve(&p, &parsed).unwrap()["status"], "solved");
    options.chordal_decomposition = true;
    assert!(
        engine::solve(&p, &options)
            .unwrap_err()
            .to_string()
            .contains("chordal_decomposition")
    );
}

#[test]
fn ipm_engine_supports_both_block_schur_and_direct_qdldl() {
    let p = CanonicalProblem::from_json(INPUT).unwrap();
    for (block_schur, expected_kkt) in [(Some(true), "block-schur"), (Some(false), "qdldl")] {
        let options = SolveOptions {
            engine: Engine::Ipm,
            block_schur,
            ..Default::default()
        };
        let result = engine::solve(&p, &options).unwrap();
        assert_eq!(result["engine"], "hermiferro-ipm");
        assert_eq!(result["kkt_backend"], expected_kkt);
        assert_eq!(result["status"], "solved");
        assert!(
            (result["internal_errors"]["primal_objective"]
                .as_f64()
                .unwrap()
                - 2.)
                .abs()
                < 1e-8
        );
    }
}
