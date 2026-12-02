use hermiferro::{CanonicalProblem, SparseCoo, general::*};
fn problem(
    b: Vec<f64>,
    c: Vec<f64>,
    blocks: Vec<i64>,
    zero_rows: usize,
    entries: &[(usize, usize, f64)],
) -> CanonicalProblem {
    CanonicalProblem {
        a: SparseCoo {
            shape: [b.len(), c.len()],
            row: entries.iter().map(|x| x.0).collect(),
            col: entries.iter().map(|x| x.1).collect(),
            value: entries.iter().map(|x| x.2).collect(),
        },
        b,
        c,
        blocks,
        hermitian_blocks: Vec::new(),
        soc_blocks: Vec::new(),
        zero_rows,
        objective_offset: 7.0,
        source_objective_sign: 1,
        original_document: serde_json::Value::Null,
    }
}
#[test]
fn affine_psd_free_variable_and_fixed_diagonals() {
    let p = problem(
        vec![1., 0., 1.],
        vec![1.],
        vec![2],
        0,
        &[(1, 0, -std::f64::consts::SQRT_2)],
    );
    assert!(p.to_block_psd().is_err());
    let s = solve(&p, &GeneralSettings::default()).unwrap();
    assert_eq!(s.status, "solved", "{s:?}");
    assert!((s.x[0] + 1.).abs() < 1e-7);
    assert!((s.primal_objective.unwrap() - 6.).abs() < 1e-7);
}
#[test]
fn overlapping_equalities_and_nonnegative_cone() {
    let p = problem(
        vec![2., 0., 0.],
        vec![1., 0.],
        vec![-1],
        2,
        &[(0, 0, 1.), (0, 1, 1.), (1, 0, 1.), (1, 1, -1.), (2, 0, -1.)],
    );
    let s = solve(&p, &GeneralSettings::default()).unwrap();
    assert_eq!(s.status, "solved", "{s:?}");
    assert!((s.x[0] - 1.).abs() < 1e-8);
}
#[test]
fn certificates_and_negative_controls() {
    let p = problem(
        vec![-1., 0.],
        vec![0.],
        vec![-2],
        0,
        &[(0, 0, -1.), (1, 0, 1.)],
    );
    let s = solve(&p, &GeneralSettings::default()).unwrap();
    assert_eq!(s.status, "primal_infeasible", "{s:?}");
    assert_eq!(s.solution_kind, "primal_infeasibility_certificate");
    assert!(s.primal_objective.is_none());
    assert!(s.x.is_empty());
    assert!(
        check_primal_infeasibility(&p, &[0., 1.])
            .unwrap()
            .normalization
            > 0.5
    );
    assert!(check_primal_infeasibility(&p, &[1., 0.]).unwrap().affine > 0.5);
    assert!(check_primal_infeasibility(&p, &[1., -1.]).unwrap().cone > 0.1);
    let p = problem(vec![0.], vec![-1.], vec![-1], 0, &[(0, 0, -1.)]);
    let s = solve(&p, &GeneralSettings::default()).unwrap();
    assert_eq!(s.status, "dual_infeasible", "{s:?}");
    assert_eq!(s.solution_kind, "dual_infeasibility_certificate");
    assert!(s.dual_objective.is_none());
    assert!(s.z.is_empty());
    assert!(
        check_dual_infeasibility(&p, &[-1.], &[-1.])
            .unwrap()
            .normalization
            > 1.
    );
    assert!(check_dual_infeasibility(&p, &[1.], &[0.]).unwrap().affine > 0.5);
    assert!(check_dual_infeasibility(&p, &[1.], &[-1.]).unwrap().cone > 0.1);
}
#[test]
fn limits_and_invalid_settings() {
    let p = problem(
        vec![1., 0., 1.],
        vec![1.],
        vec![2],
        0,
        &[(1, 0, -std::f64::consts::SQRT_2)],
    );
    assert_eq!(GeneralSettings::default().num_threads, 1);
    assert!(
        solve(
            &p,
            &GeneralSettings {
                num_threads: 0,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert_eq!(
        solve(
            &p,
            &GeneralSettings {
                max_iterations: 1,
                ..Default::default()
            }
        )
        .unwrap()
        .status,
        "iteration_limit"
    );
    assert_eq!(
        solve(
            &p,
            &GeneralSettings {
                seconds: 1e-12,
                ..Default::default()
            }
        )
        .unwrap()
        .status,
        "time_limit"
    );
    for tolerance in [0., -1., 1., f64::NAN, f64::INFINITY] {
        assert!(
            solve(
                &p,
                &GeneralSettings {
                    tolerance,
                    ..Default::default()
                }
            )
            .is_err()
        );
    }
    assert!(
        solve(
            &p,
            &GeneralSettings {
                max_iterations: usize::MAX,
                ..Default::default()
            }
        )
        .is_err()
    );
}

#[test]
fn convergence_veto_continues_same_iterate_and_counts_iteration_limit() {
    use hermiferro::ipm::{
        CandidateCheck, ConeSpec, CscMatrix, IpmSettings, IpmSolution, IpmSolver, IpmStatus,
    };

    let new_solver = |max_iter| {
        IpmSolver::new(
            &[-1.0],
            &CscMatrix::new_from_triplets(1, 1, vec![0], vec![0], vec![1.0]),
            &[1.0],
            &[ConeSpec::Nonnegative(1)],
            IpmSettings {
                max_iter,
                verbose: false,
                ..Default::default()
            },
        )
        .unwrap()
    };
    let mut baseline = new_solver(80);
    baseline.solve();
    assert_eq!(baseline.solution.status, IpmStatus::Solved);
    let first = baseline.solution.iterations;
    // Validate the original problem minimize -x subject to x + s = 1,
    // s >= 0. Measure complementarity alongside both affine equations.
    let original_error = |point: &IpmSolution| {
        let x = point.x[0];
        let slack = point.s[0];
        let dual = point.z[0];
        [
            (x + slack - 1.0).abs(),
            (dual - 1.0).abs(),
            (x - dual).abs(),
            (slack * dual).abs(),
            -slack,
            -dual,
        ]
        .into_iter()
        .fold(0.0, f64::max)
    };
    let first_error = original_error(&baseline.solution);
    assert!(first_error > 0.0 && first_error < 1e-7);
    let original_tolerance = first_error / 2.0;

    let mut calls = 0;
    let mut checked = new_solver(80);
    checked.solve_with_candidate_check(|candidate| {
        calls += 1;
        assert_eq!(candidate.status, IpmStatus::Solved);
        assert!((candidate.x[0] - 1.0).abs() < 1e-7);
        if original_error(candidate) > original_tolerance {
            assert_eq!(candidate.iterations, first);
            CandidateCheck::Continue
        } else {
            CandidateCheck::Accept
        }
    });
    assert_eq!(calls, 2);
    assert_eq!(checked.solution.status, IpmStatus::Solved);
    assert_eq!(checked.solution.iterations, first + 1);
    assert!(original_error(&checked.solution) <= original_tolerance);

    let mut limited = new_solver(first);
    limited.solve_with_candidate_check(|candidate| {
        assert!(original_error(candidate) > original_tolerance);
        CandidateCheck::Continue
    });
    assert_eq!(limited.solution.status, IpmStatus::MaxIterations);
    assert_eq!(limited.solution.iterations, first);

    let mut early = IpmSolver::new(
        &[-1.0],
        &CscMatrix::new_from_triplets(1, 1, vec![0], vec![0], vec![1.0]),
        &[1.0],
        &[ConeSpec::Nonnegative(1)],
        IpmSettings {
            tol_gap_abs: 1e-12,
            tol_gap_rel: 1e-12,
            tol_feas: 1e-12,
            candidate_check_tol: Some(1e-6),
            max_iter: 80,
            verbose: false,
            ..Default::default()
        },
    )
    .unwrap();
    let mut early_calls = 0usize;
    early.solve_with_candidate_check(|candidate| {
        early_calls += 1;
        assert_eq!(candidate.status, IpmStatus::Solved);
        if early_calls == 1 {
            CandidateCheck::Continue
        } else {
            CandidateCheck::Accept
        }
    });
    assert_eq!(early.solution.status, IpmStatus::Solved);
    assert_eq!(early_calls, 2);
}

#[test]
fn infeasibility_candidate_veto_preserves_the_iteration_limit() {
    use hermiferro::ipm::{CandidateCheck, ConeSpec, CscMatrix, IpmSettings, IpmSolver, IpmStatus};

    for (a, b, cost, infeasible_status) in [
        (
            vec![1.0, -1.0],
            vec![0.0, -1.0],
            0.0,
            IpmStatus::PrimalInfeasible,
        ),
        (vec![-1.0], vec![0.0], -1.0, IpmStatus::DualInfeasible),
    ] {
        let a =
            CscMatrix::new_from_triplets(b.len(), 1, (0..b.len()).collect(), vec![0; b.len()], a);
        let new_solver = |max_iter| {
            IpmSolver::new(
                &[cost],
                &a,
                &b,
                &[ConeSpec::Nonnegative(b.len())],
                IpmSettings {
                    max_iter,
                    verbose: false,
                    ..Default::default()
                },
            )
            .unwrap()
        };
        let mut baseline = new_solver(80);
        baseline.solve();
        assert_eq!(baseline.solution.status, infeasible_status);

        let mut limited = new_solver(baseline.solution.iterations);
        let mut called = false;
        limited.solve_with_candidate_check(|candidate| {
            assert_eq!(candidate.status, infeasible_status);
            called = true;
            CandidateCheck::Continue
        });
        assert!(called);
        assert_eq!(limited.solution.status, IpmStatus::MaxIterations);
        assert_eq!(limited.solution.iterations, baseline.solution.iterations);
    }
}

#[test]
fn mixed_psd_blocks_and_chordal_rejection() {
    // The order-three block is [[1,x,0],[x,1,0],[0,0,2]].
    // A nonnegative row and an order-two block follow in canonical order.
    let p = problem(
        vec![1., 0., 1., 0., 0., 2., 2., 1.5, 0., 1.5],
        vec![1.],
        vec![3, -1, 2],
        0,
        &[
            (1, 0, -std::f64::consts::SQRT_2),
            (6, 0, -1.),
            (8, 0, -std::f64::consts::SQRT_2),
        ],
    );
    let result = solve(&p, &GeneralSettings::default()).unwrap();
    assert_eq!(result.status, "solved", "{result:?}");
    assert_eq!(result.x.len(), 1);
    assert_eq!(result.s.len(), 10);
    assert_eq!(result.z.len(), 10);
    assert!((result.x[0] + 1.).abs() < 1e-8);
    for row in 0..10 {
        let ax: f64 =
            p.a.row
                .iter()
                .zip(&p.a.col)
                .zip(&p.a.value)
                .filter(|((r, _), _)| **r == row)
                .map(|((_, c), a)| a * result.x[*c])
                .sum();
        assert!((ax + result.s[row] - p.b[row]).abs() < 1e-8);
    }
    assert!(result.primal_cone_violation.unwrap() <= 1e-9);
    assert!(result.dual_cone_violation.unwrap() <= 1e-9);
    let errors = result.internal_errors.unwrap();
    assert!(
        errors.primal_affine <= 1e-9
            && errors.dual_affine <= 1e-9
            && errors.relative_gap <= 1e-9
            && errors.complementarity <= 1e-9
    );
    assert!(
        solve(
            &p,
            &GeneralSettings {
                chordal_decomposition: true,
                ..Default::default()
            }
        )
        .is_err()
    );
}

#[test]
fn real_psd_retry_uses_the_original_iteration_budget() {
    let p = CanonicalProblem::from_json(include_str!("fixtures/nctssos-general-5.json")).unwrap();
    let settings = GeneralSettings {
        max_iterations: 11,
        ..Default::default()
    };
    let result = solve(&p, &settings).unwrap();
    assert!(result.iterations <= settings.max_iterations);
    if result
        .diagnostics
        .iter()
        .any(|line| line.starts_with("Real PSD QDLDL retry ") && line.contains(" did not produce "))
    {
        assert!(matches!(
            result.status.as_str(),
            "almost_solved" | "insufficient_progress" | "validation_failed"
        ));
        assert_eq!(result.iterations, settings.max_iterations);
    }
}

#[test]
fn nctssos_original_data_regressions() {
    for (input, expected_objective) in [
        (include_str!("fixtures/nctssos-general-5.json"), -1.0),
        (include_str!("fixtures/nctssos-general-6.json"), 1.0),
        (include_str!("fixtures/nctssos-general-14.json"), -5.0),
    ] {
        let p = CanonicalProblem::from_json(input).unwrap();
        let result = solve(&p, &GeneralSettings::default()).unwrap();
        assert_eq!(
            result.status, "solved",
            "target={expected_objective}, upstream={}, diag={:?}, errors={:?}",
            result.upstream_status, result.diagnostics, result.internal_errors
        );
        assert_eq!(result.requested_tolerance, 1e-9);
        assert_eq!(result.optimizer_tolerance, 0.1 * result.requested_tolerance);
        assert!((result.primal_objective.unwrap() - expected_objective).abs() <= 1e-8);
        assert!((result.dual_objective.unwrap() - expected_objective).abs() <= 1e-8);
        assert!(result.primal_cone_violation.unwrap() <= 1e-9);
        assert!(result.dual_cone_violation.unwrap() <= 1e-9);
        let r = result.internal_errors.unwrap();
        for residual in [
            r.primal_affine,
            r.dual_affine,
            r.relative_gap,
            r.complementarity,
        ] {
            assert!(
                residual.is_finite() && residual <= 1e-9,
                "residual={residual}"
            );
        }
    }
}

#[test]
fn block_schur_preserves_gram_feasibility_near_boundary() {
    // Frozen NCTSSoS input, SHA-256:
    // 1cdac16367546536a689a8f3b5f46d382ca0be793da17e530a01895c6732cad9.
    // Reapplying Hs after the HSD direction combination lost feasibility and
    // returned AlmostSolved despite a negligible objective gap.
    let p =
        CanonicalProblem::from_json(include_str!("fixtures/nctssos-pauli-8-antiunitary-ts.json"))
            .unwrap();
    for num_threads in [1, 4] {
        let settings = GeneralSettings {
            num_threads,
            tolerance: 1e-10,
            block_schur: true,
            ..GeneralSettings::default()
        };
        let result = solve(&p, &settings).unwrap();
        assert_eq!(result.status, "solved", "{:?}", result.internal_errors);
        assert_eq!(result.kkt_backend, "block-schur");
        assert!(result.primal_cone_violation.unwrap() <= 1e-10);
        assert!(result.dual_cone_violation.unwrap() <= 1e-10);
        let residuals = result.internal_errors.unwrap();
        for residual in [
            residuals.primal_affine,
            residuals.dual_affine,
            residuals.relative_gap,
            residuals.complementarity,
        ] {
            assert!(residual.is_finite() && residual <= 1e-10, "{residual}");
        }
        assert!((result.primal_objective.unwrap() - 6.96).abs() <= 1e-9);
        assert!((result.dual_objective.unwrap() - 6.96).abs() <= 1e-9);
    }
}

#[test]
fn large_certificate_coordinate_cannot_hide_negative_eigenvalue() {
    let p = problem(vec![-1., 0., 0., 0., 0., 0.], vec![0.], vec![3], 0, &[]);
    // b'z=-1 and A'z=0, but this diagonal PSD candidate has eigenvalue -1.
    let errors = check_primal_infeasibility(&p, &[1., 0., 1e20, 0., 0., -1.]).unwrap();
    assert_eq!(errors.normalization, 0.0);
    assert_eq!(errors.affine, 0.0);
    assert_eq!(errors.cone, 1.0);
}

#[test]
fn exact_equality_reduction_restores_points_and_certificates() {
    // Unsorted COO, signed zeros, opposite rows, and a vacuous row.
    let p = problem(
        vec![2., -2., 2., -0.],
        vec![1.],
        vec![],
        4,
        &[(2, 0, 1.), (0, 0, 1.), (3, 0, -0.), (1, 0, -1.)],
    );
    let r = solve(&p, &GeneralSettings::default()).unwrap();
    assert_eq!(r.status, "solved", "{r:?}");
    assert_eq!(r.equality_rows_removed, 3);
    assert!((r.x[0] - 2.).abs() < 1e-9);
    assert_eq!(r.s, vec![0.; 4]);
    assert_eq!(&r.z[1..], &[0., 0., 0.]);
    // Contradictory identical left sides with different right sides stay.
    let p = problem(
        vec![0., -0., 1., -1.],
        vec![0.],
        vec![],
        4,
        &[(3, 0, -1.), (1, 0, -1.), (2, 0, 1.), (0, 0, 1.)],
    );
    let r = solve(&p, &GeneralSettings::default()).unwrap();
    assert_eq!(r.status, "primal_infeasible", "{r:?}");
    assert_eq!(r.equality_rows_removed, 2);
    assert_eq!(r.z[1], 0.);
    assert_eq!(r.z[3], 0.);
    let e = check_primal_infeasibility(&p, &r.z).unwrap();
    assert!(e.affine <= 1e-9 && e.cone <= 1e-9 && e.normalization <= 1e-9);
    // All equality rows vanish, leaving an unconstrained recession direction.
    let p = problem(vec![0., -0.], vec![-1.], vec![], 2, &[(1, 0, -0.)]);
    let r = solve(&p, &GeneralSettings::default()).unwrap();
    assert_eq!(r.status, "dual_infeasible", "{r:?}");
    assert_eq!(r.equality_rows_removed, 2);
    assert_eq!(r.s, vec![0.; 2]);
    let e = check_dual_infeasibility(&p, &r.x, &r.s).unwrap();
    assert!(e.affine <= 1e-9 && e.cone <= 1e-9 && e.normalization <= 1e-9);
    // Empty reduced constraints and a zero objective remain a valid point model.
    let p = problem(vec![0.], vec![0.], vec![], 1, &[]);
    let r = solve(&p, &GeneralSettings::default()).unwrap();
    assert_eq!(r.status, "solved", "{r:?}");
    assert_eq!(r.equality_rows_removed, 1);
}

#[test]
fn near_duplicate_equality_is_not_removed() {
    // A one-ULP coefficient change must survive the exact-only reduction.
    let next = f64::from_bits(1.0_f64.to_bits() + 1);
    let p = problem(
        vec![1., next],
        vec![0.],
        vec![],
        2,
        &[(0, 0, 1.), (1, 0, next)],
    );
    let r = solve(&p, &GeneralSettings::default()).unwrap();
    assert_eq!(r.equality_rows_removed, 0);
    assert_eq!(r.status, "solved", "{r:?}");
}

// Raw upper-triangle variables [X11, X12, X22] and the exact -D selector.
fn gram_two(equalities: &[([f64; 3], f64)], objective: [f64; 3]) -> CanonicalProblem {
    let eq = equalities.len();
    let mut b: Vec<_> = equalities.iter().map(|(_, rhs)| *rhs).collect();
    b.extend([0.; 3]);
    let mut entries = Vec::new();
    for (row, (coefficients, _)) in equalities.iter().enumerate() {
        for (col, &value) in coefficients.iter().enumerate() {
            if value != 0. {
                entries.push((row, col, value));
            }
        }
    }
    entries.extend([
        (eq, 0, -1.),
        (eq + 1, 1, -std::f64::consts::SQRT_2),
        (eq + 2, 2, -1.),
    ]);
    let mut p = problem(b, objective.to_vec(), vec![2], eq, &entries);
    p.objective_offset = 0.;
    p
}
fn block_settings() -> GeneralSettings {
    GeneralSettings {
        block_schur: true,
        ..Default::default()
    }
}
fn assert_checked_point(p: &CanonicalProblem, result: &GeneralSolution) {
    assert_eq!(result.status, "solved", "{result:?}");
    assert_eq!(result.kkt_backend, "block-schur");
    let expected_schur_backend = if cfg!(feature = "native-lapack") {
        if cfg!(target_os = "macos") {
            "accelerate-lp64-dpotrf+dpotrs"
        } else {
            "openblas-lp64-dpotrf+dpotrs"
        }
    } else {
        "colmat-0.34.0"
    };
    assert_eq!(
        result.schur_backend.as_deref(),
        Some(expected_schur_backend)
    );
    assert!(result.primal_cone_violation.unwrap() <= 1e-9);
    assert!(result.dual_cone_violation.unwrap() <= 1e-9);
    let e = result.internal_errors.as_ref().unwrap();
    assert!(
        e.primal_affine <= 1e-9
            && e.dual_affine <= 1e-9
            && e.relative_gap <= 1e-9
            && e.complementarity <= 1e-9,
        "{result:?}"
    );
    for row in 0..p.b.len() {
        let ax: f64 =
            p.a.row
                .iter()
                .zip(&p.a.col)
                .zip(&p.a.value)
                .filter(|((r, _), _)| **r == row)
                .map(|((_, c), a)| a * result.x[*c])
                .sum();
        assert!((ax + result.s[row] - p.b[row]).abs() < 1e-7);
    }
}

#[test]
fn real_schur_resolves_a_rank_one_optimum_at_tight_tolerance() {
    // Minimize <vv',X> with tr(X)=1 for v=(1,2). The unique solution
    // is the projector onto (2,-1) and has objective zero.
    let p = gram_two(&[([1.0, 0.0, 1.0], 1.0)], [1.0, 4.0, 4.0]);
    let settings = GeneralSettings {
        tolerance: 1e-10,
        ..block_settings()
    };
    let result = solve(&p, &settings).unwrap();
    assert_checked_point(&p, &result);
    assert!(result.primal_objective.unwrap().abs() <= 1e-10);
    for (&x, want) in result.x.iter().zip([0.8, -0.4, 0.2]) {
        assert!((x - want).abs() < 2e-6);
    }
}

#[test]
fn block_schur_trace_and_boundary_optima() {
    for (p, objective) in [
        (gram_two(&[([1., 0., 1.], 1.)], [1., 0., 1.]), 1.),
        (gram_two(&[([1., 0., 0.], 1.)], [0., 0., 1.]), 0.),
    ] {
        let result = solve(&p, &block_settings()).unwrap();
        assert_checked_point(&p, &result);
        assert!((result.primal_objective.unwrap() - objective).abs() < 1e-8);
        assert!((result.dual_objective.unwrap() - objective).abs() < 1e-8);
    }
}

#[test]
fn block_schur_infeasible_and_unbounded_certificates() {
    let p = gram_two(&[([1., 0., 0.], -1.)], [0., 0., 1.]);
    let result = solve(&p, &block_settings()).unwrap();
    assert_eq!(result.kkt_backend, "block-schur");
    assert_eq!(result.status, "primal_infeasible", "{result:?}");
    assert_eq!(result.solution_kind, "primal_infeasibility_certificate");
    let e = check_primal_infeasibility(&p, &result.z).unwrap();
    assert!(e.affine <= 1e-9 && e.cone <= 1e-9 && e.normalization <= 1e-9);
    let p = gram_two(&[([1., 0., 0.], 1.)], [0., 0., -1.]);
    let result = solve(&p, &block_settings()).unwrap();
    assert_eq!(result.kkt_backend, "block-schur");
    assert_eq!(result.status, "dual_infeasible", "{result:?}");
    assert_eq!(result.solution_kind, "dual_infeasibility_certificate");
    let e = check_dual_infeasibility(&p, &result.x, &result.s).unwrap();
    assert!(e.affine <= 1e-9 && e.cone <= 1e-9 && e.normalization <= 1e-9);
}

#[test]
fn block_schur_without_equalities() {
    let p = gram_two(&[], [1., 0., 1.]);
    let result = solve(&p, &block_settings()).unwrap();
    assert_checked_point(&p, &result);
    assert!(result.primal_objective.unwrap().abs() < 1e-8);
    let p = gram_two(&[], [0., 0., -1.]);
    let result = solve(&p, &block_settings()).unwrap();
    assert_eq!(result.kkt_backend, "block-schur");
    assert_eq!(result.status, "dual_infeasible", "{result:?}");
    let e = check_dual_infeasibility(&p, &result.x, &result.s).unwrap();
    assert!(e.affine <= 1e-9 && e.cone <= 1e-9 && e.normalization <= 1e-9);
}

#[test]
fn block_schur_falls_back_for_affine_offsets() {
    // This has fixed PSD diagonal offsets and one free off-diagonal variable.
    let affine = problem(
        vec![1., 0., 1.],
        vec![1.],
        vec![2],
        0,
        &[(1, 0, -std::f64::consts::SQRT_2)],
    );
    let result = solve(&affine, &block_settings()).unwrap();
    assert_eq!(result.status, "solved", "{result:?}");
    assert_ne!(result.kkt_backend, "block-schur");
    assert_eq!(result.schur_backend, None);
    assert!(
        serde_json::to_value(&result)
            .unwrap()
            .get("schur_backend")
            .is_none()
    );
    assert!((result.primal_objective.unwrap() - 6.).abs() < 1e-8);
}

// Gram model in cone coordinates: s = x for every coordinate, so equality
// rows act directly on (svec or Hermitian-packed) cone entries.
fn gram_model(
    blocks: Vec<i64>,
    hermitian_blocks: Vec<usize>,
    equalities: &[(&[(usize, f64)], f64)],
    c: Vec<f64>,
) -> CanonicalProblem {
    let (eq, n) = (equalities.len(), c.len());
    let mut b: Vec<_> = equalities.iter().map(|(_, rhs)| *rhs).collect();
    b.extend(std::iter::repeat_n(0., n));
    let mut entries = Vec::new();
    for (row, (terms, _)) in equalities.iter().enumerate() {
        entries.extend(terms.iter().map(|&(col, value)| (row, col, value)));
    }
    entries.extend((0..n).map(|j| (eq + j, j, -1.)));
    let mut p = problem(b, c, blocks, eq, &entries);
    p.hermitian_blocks = hermitian_blocks;
    p.objective_offset = 0.;
    p
}

fn assert_matches_qdldl(p: &CanonicalProblem, rows_removed: usize) {
    let schur = solve(p, &block_settings()).unwrap();
    assert_checked_point(p, &schur);
    assert_eq!(schur.equality_rows_removed, rows_removed);
    let generic = solve(
        p,
        &GeneralSettings {
            block_schur: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(generic.status, "solved", "{generic:?}");
    assert_eq!(generic.kkt_backend, "qdldl");
    let (a, b) = (
        schur.primal_objective.unwrap(),
        generic.primal_objective.unwrap(),
    );
    assert!((a - b).abs() < 1e-7 * (1. + b.abs()), "{a} != {b}");
}

#[test]
fn block_schur_accepts_overlapping_supports() {
    let p = gram_two(&[([1., 0., 1.], 2.), ([1., 0., 0.], 1.)], [0., 0., 1.]);
    let result = solve(&p, &block_settings()).unwrap();
    assert_checked_point(&p, &result);
    assert!((result.primal_objective.unwrap() - 1.).abs() < 1e-8);

    // Real PSD blocks of order 3 and 2 plus a diagonal block. Rows share
    // coordinates within and across blocks, as moment-form Gram models do.
    let rows: [(&[(usize, f64)], f64); 5] = [
        (&[(0, 1.), (6, 1.), (9, 1.)], 2.),
        (&[(0, 1.), (2, 1.), (8, 1.)], 3.),
        (&[(1, 1.), (9, 1.), (10, -1.)], 0.4),
        (&[(5, 1.), (4, 1.), (8, 1.)], 1.5),
        (&[(3, 1.), (7, 1.), (10, 1.)], 0.2),
    ];
    let c = vec![1., 0.3, 1., 0., 0., 1., 1., -0.2, 1., 1., 0.5];
    assert_matches_qdldl(&gram_model(vec![3, 2, -2], vec![], &rows, c.clone()), 0);

    // A dependent row (the sum of rows 0 and 1) is removed before block Schur.
    let sum: &[(usize, f64)] = &[(0, 2.), (2, 1.), (6, 1.), (8, 1.), (9, 1.)];
    let mut dependent = rows.to_vec();
    dependent.push((sum, 5.));
    assert_matches_qdldl(&gram_model(vec![3, 2, -2], vec![], &dependent, c), 1);
}

#[test]
fn unverifiable_dependent_overlapping_rows_fall_back_to_qdldl() {
    // Row 2 is m * row 0 + row 1 with a multiplier that has no small rational
    // form, so the exact rank reduction cannot verify the dependency.
    let m = std::f64::consts::PI / 10.;
    let row2 = [(0, m + 1.), (2, 1.), (6, m), (8, 1.), (9, m)];
    let rows: [(&[(usize, f64)], f64); 3] = [
        (&[(0, 1.), (6, 1.), (9, 1.)], 2.),
        (&[(0, 1.), (2, 1.), (8, 1.)], 3.),
        (&row2, m * 2. + 3.),
    ];
    let c = vec![1., 0.3, 1., 0., 0., 1., 1., -0.2, 1., 1., 0.5];
    let p = gram_model(vec![3, 2, -2], vec![], &rows, c);
    let result = solve(&p, &block_settings()).unwrap();
    assert_eq!(result.kkt_backend, "qdldl", "{result:?}");
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.starts_with("Real block-Schur fallback (could not verify dependent")),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn badly_scaled_overlapping_rows_keep_the_qr_conditioning_guard() {
    // Row 1 is scaled by 1e-9. Row scaling alone would make these rows look
    // well conditioned; the unscaled rank checks must still reject them.
    let rows: [(&[(usize, f64)], f64); 2] = [
        (&[(0, 1.), (6, 1.), (9, 1.)], 2.),
        (&[(0, 1e-9), (2, 1e-9), (8, 1e-9)], 3e-9),
    ];
    let c = vec![1., 0.3, 1., 0., 0., 1., 1., -0.2, 1., 1., 0.5];
    let p = gram_model(vec![3, 2, -2], vec![], &rows, c);
    let result = solve(&p, &block_settings()).unwrap();
    assert_eq!(result.kkt_backend, "qdldl", "{result:?}");
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d
                == "Real block-Schur fallback (equality QR found an ill-conditioned row basis)"),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn rank_check_time_counts_against_the_time_limit() {
    let rows: [(&[(usize, f64)], f64); 2] = [
        (&[(0, 1.), (6, 1.), (9, 1.)], 2.),
        (&[(0, 1.), (2, 1.), (8, 1.)], 3.),
    ];
    let c = vec![1., 0.3, 1., 0., 0., 1., 1., -0.2, 1., 1., 0.5];
    let p = gram_model(vec![3, 2, -2], vec![], &rows, c);
    let settings = GeneralSettings {
        seconds: 1e-9,
        ..block_settings()
    };
    // The rank check exhausts the budget, so the fallback must not start a
    // fresh IPM, which would return a point after hitting its own limit.
    let result = solve(&p, &settings).unwrap();
    assert_eq!(result.status, "time_limit", "{result:?}");
    assert_eq!(result.solution_kind, "none", "{result:?}");
    assert_eq!(result.iterations, 0);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d
                == "Real block-Schur fallback (equality rank reduction reached the time limit)"),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn hermitian_block_schur_accepts_overlapping_mixed_supports() {
    // Hermitian [H00, sqrt2 Re H01, sqrt2 Im H01, H11], real [Y00, sqrt2 Y01,
    // Y11] and one orthant coordinate, all shared by several rows.
    let rows: [(&[(usize, f64)], f64); 4] = [
        (&[(0, 1.), (4, 1.), (7, 1.)], 2.),
        (&[(3, 1.), (4, 1.), (6, 1.)], 3.),
        (&[(1, 1.), (7, 1.), (5, 1.)], 0.3),
        (&[(2, 1.), (6, 1.)], 1.2),
    ];
    let c = vec![1., 0., 0.3, 1., 1., 0., 1., 1.];
    assert_matches_qdldl(&gram_model(vec![2, 2, -1], vec![0], &rows, c), 0);
}

/// Minimize 1 - X[0,0] on the trace-one spectrahedron.
fn trace_one_psd(side: usize) -> CanonicalProblem {
    let width = side * (side + 1) / 2;
    let mut b = vec![0.0; 1 + width];
    b[0] = 1.0;
    let mut c = vec![0.0; width];
    let mut entries = Vec::new();
    for j in 0..side {
        for i in 0..=j {
            let k = j * (j + 1) / 2 + i;
            if i == j {
                entries.push((0, k, 1.0));
                c[k] = f64::from(j != 0);
            }
            let scale = if i == j {
                1.0
            } else {
                std::f64::consts::SQRT_2
            };
            entries.push((1 + k, k, -scale));
        }
    }
    let mut p = problem(b, c, vec![side as i64], 1, &entries);
    p.objective_offset = 0.0;
    p
}

#[test]
fn real_schur_continues_after_scaled_solution_fails_complementarity() {
    let p = trace_one_psd(48);
    let tolerance = 1e-7;
    let result = solve(
        &p,
        &GeneralSettings {
            tolerance,
            ..block_settings()
        },
    )
    .unwrap();
    assert_eq!(result.kkt_backend, "block-schur");
    assert!(
        result
            .diagnostics
            .iter()
            .any(|s| s.contains("rejected the first native candidate"))
    );
    assert_eq!(result.status, "solved");
    assert!(result.internal_errors.unwrap().complementarity <= tolerance);
    assert!(result.primal_objective.unwrap().abs() <= tolerance);
}

#[test]
fn large_real_psd_solutions_agree_across_thread_budgets() {
    let p = trace_one_psd(64);
    let mut objectives = Vec::new();
    for num_threads in [1, 4] {
        let s = solve(
            &p,
            &GeneralSettings {
                tolerance: 1e-7,
                num_threads,
                ..block_settings()
            },
        )
        .unwrap();
        assert_eq!(s.kkt_backend, "block-schur");
        assert_eq!(s.status, "solved");
        assert!((s.x[0] - 1.0).abs() <= 1e-6);
        objectives.push(s.primal_objective.unwrap());
    }
    assert!((objectives[0] - objectives[1]).abs() < 1e-7);
}
