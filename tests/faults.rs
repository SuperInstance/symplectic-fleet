#![allow(clippy::needless_range_loop)]
use symplectic_fleet::integrator::{compute_volume_change, integrate};
use symplectic_fleet::noether::rotation_symmetry;
use symplectic_fleet::symplectic::pfaffian;
use symplectic_fleet::*;

#[test]
fn pfaffian_squares_to_the_determinant_and_keeps_its_sign() {
    let j = SymplecticForm::new(2).matrix();
    assert_eq!(pfaffian(&j), -1.0);
    let mut x = 3u64;
    for _ in 0..500 {
        let n = 2 * (1 + (x % 4) as usize);
        let mut a = vec![vec![0.0; n]; n];
        for i in 0..n {
            for k in i + 1..n {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                a[i][k] = ((x >> 33) % 7) as f64 - 3.0;
                a[k][i] = -a[i][k];
            }
        }
        // Expansion along the first row, the textbook definition.
        fn slow(a: &[Vec<f64>], ids: &[usize]) -> f64 {
            if ids.is_empty() {
                return 1.0;
            }
            (1..ids.len())
                .map(|j| {
                    let rest: Vec<usize> =
                        (1..ids.len()).filter(|&k| k != j).map(|k| ids[k]).collect();
                    let sign = if j % 2 == 1 { 1.0 } else { -1.0 };
                    sign * a[ids[0]][ids[j]] * slow(a, &rest)
                })
                .sum()
        }
        let want = slow(&a, &(0..n).collect::<Vec<_>>());
        assert!(
            (pfaffian(&a) - want).abs() < 1e-6 * (1.0 + want.abs()),
            "{a:?} {want}"
        );
    }
}

#[test]
fn bilinearity_holds_for_the_bracket() {
    let point = PhasePoint::new(vec![1.0, 2.0], vec![3.0, 4.0]);
    assert!(PoissonBracket::new(2).verify_bilinearity(2.0, 3.0, &point));
}

#[test]
fn volume_is_computed_not_assumed() {
    // A time step far past the stability limit, four degrees of freedom.
    let h = Hamiltonian::harmonic(&[1.0; 4], &[1.0; 4]);
    let p = PhasePoint::new(vec![1.0; 4], vec![0.5; 4]);
    let cfg = IntegratorConfig::new(0.01, 10, IntegrationMethod::StormerVerlet);
    let v = compute_volume_change(&h, &p, &cfg);
    assert!((v - 1.0).abs() < 1e-6, "{v}");
    let big = PhasePoint::new(vec![1.0; 65], vec![0.5; 65]);
    let h = Hamiltonian::harmonic(&[1.0; 65], &[1.0; 65]);
    assert!(compute_volume_change(&h, &big, &cfg).is_nan());
}

#[test]
fn nan_is_never_a_pass() {
    let nan = vec![vec![f64::NAN; 2]; 2];
    assert!(!SymplecticForm::new(1).is_symplectic_matrix(&nan));
    let h = Hamiltonian::harmonic(&[1.0], &[1.0]);
    let bad = PhasePoint::new(vec![f64::NAN], vec![0.0]);
    assert!(h
        .verify_energy_conservation(&[bad.clone(), bad.clone()])
        .is_nan());
    assert!(h.verify_energy_conservation(&[]).is_nan());
    let cfg = IntegratorConfig::new(0.01, 5, IntegrationMethod::StormerVerlet);
    assert!(integrate(&h, &bad, &cfg).is_err());
}

#[test]
fn impossible_input_does_not_panic() {
    let cfg = IntegratorConfig::new(0.01, usize::MAX, IntegrationMethod::StormerVerlet);
    let h = Hamiltonian::harmonic(&[1.0], &[1.0]);
    let p = PhasePoint::new(vec![1.0], vec![0.0]);
    assert!(integrate(&h, &p, &cfg).is_err());
    let cfg = IntegratorConfig::new(100.0, 5, IntegrationMethod::ImplicitMidpoint);
    assert!(integrate(&h, &p, &cfg).is_err());
    let cfg = IntegratorConfig::new(0.01, 5, IntegrationMethod::StormerVerlet);
    let short = Hamiltonian::harmonic(&[1.0], &[]);
    assert!(integrate(&short, &p, &cfg).is_err());
}

#[test]
fn rotation_is_a_symmetry_only_for_equal_masses() {
    let point = PhasePoint::new(vec![1.0, 2.0], vec![3.0, -1.0]);
    let sym = rotation_symmetry(2, 0, 1).unwrap();
    let equal = Hamiltonian::harmonic(&[2.0, 2.0], &[5.0, 5.0]);
    assert!(sym.preserves_hamiltonian(&equal, &point));
    let unequal = Hamiltonian::harmonic(&[1.0, 3.0], &[5.0, 5.0]);
    assert!(!sym.preserves_hamiltonian(&unequal, &point));
}

#[test]
fn a_singular_system_has_no_solution_whatever_the_rounding_leaves() {
    use symplectic_fleet::symplectic::{gaussian_elimination, matrix_inverse};
    // Third row = first + second.
    let a = vec![
        vec![1.0, 2.0, 3.0],
        vec![4.0, 5.0, 6.0],
        vec![5.0, 7.0, 9.0],
    ];
    assert!(gaussian_elimination(&a, &[1.0, 0.0, 0.0]).is_none());
    assert!(matrix_inverse(&a).is_none());
    // Very different column sizes are not singularity.
    let d = vec![vec![1e20, 0.0], vec![0.0, 1.0]];
    assert!(matrix_inverse(&d).is_some());
}
