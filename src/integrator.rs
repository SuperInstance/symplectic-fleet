//! # Symplectic Integrators
//!
//! Standard numerical integrators (RK4, Euler) do not preserve the symplectic form,
//! leading to artificial energy drift over long times. Symplectic integrators preserve
//! the symplectic structure exactly, giving bounded energy error for all time.
//!
//! Implemented methods:
//! - **Störmer-Verlet** (leapfrog): 2nd-order, time-reversible, symplectic.
//!   Splits H = T(p) + V(q) and alternates half-steps.
//! - **Implicit midpoint**: 2nd-order, symplectic, energy-preserving for quadratic H.
//!
//! For separable Hamiltonians H(q,p) = T(p) + V(q):
//!   Verlet: p_{n+½} = p_n - (h/2)∂V/∂q(q_n)
//!           q_{n+1} = q_n + h ∂T/∂p(p_{n+½})
//!           p_{n+1} = p_{n+½} - (h/2)∂V/∂q(q_{n+1})

use crate::hamiltonian::Hamiltonian;
use crate::IntegrationError;

/// Most numbers one trajectory may hold.
const MAX_VALUES: usize = 4_000_000;
/// Largest system whose flow Jacobian is computed.
const MAX_JACOBIAN_DOF: usize = 64;
use crate::symplectic::PhasePoint;
use crate::symplectic::SymplecticForm;
use serde::{Deserialize, Serialize};

/// Available symplectic integration methods.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub enum IntegrationMethod {
    /// Störmer-Verlet (leapfrog): 2nd-order symplectic.
    StormerVerlet,
    /// Implicit midpoint rule: 2nd-order symplectic.
    ImplicitMidpoint,
}

/// Configuration for a symplectic integrator.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IntegratorConfig {
    /// Time step size h.
    pub dt: f64,
    /// Number of integration steps.
    pub steps: usize,
    /// Integration method.
    pub method: IntegrationMethod,
}

impl IntegratorConfig {
    /// Create a new integrator configuration.
    pub fn new(dt: f64, steps: usize, method: IntegrationMethod) -> Self {
        Self { dt, steps, method }
    }
}

/// Integrate Hamilton's equations from an initial condition.
/// Returns the full trajectory as a vector of phase points.
pub fn integrate(
    h: &Hamiltonian,
    initial: &PhasePoint,
    config: &IntegratorConfig,
) -> Result<Vec<PhasePoint>, IntegrationError> {
    let n = initial.dof();
    if !initial.is_valid(n) || !config.dt.is_finite() {
        return Err(IntegrationError::BadInput);
    }
    if config.steps.saturating_add(1).saturating_mul(2 * n.max(1)) > MAX_VALUES {
        return Err(IntegrationError::TooLong);
    }
    if !h.energy(initial).is_finite() {
        return Err(IntegrationError::BadInput);
    }
    let trajectory = match config.method {
        IntegrationMethod::StormerVerlet => stormer_verlet(h, initial, config.dt, config.steps),
        IntegrationMethod::ImplicitMidpoint => {
            implicit_midpoint(h, initial, config.dt, config.steps)?
        }
    };
    if trajectory.iter().any(|p| !p.is_valid(n)) {
        return Err(IntegrationError::Diverged);
    }
    Ok(trajectory)
}

/// Störmer-Verlet (leapfrog) symplectic integrator.
fn stormer_verlet(h: &Hamiltonian, initial: &PhasePoint, dt: f64, steps: usize) -> Vec<PhasePoint> {
    let n = initial.dof();
    let mut trajectory = Vec::with_capacity(steps + 1);
    let mut q = initial.q.clone();
    let mut p = initial.p.clone();
    trajectory.push(PhasePoint::new(q.clone(), p.clone()));

    for _ in 0..steps {
        let pt = PhasePoint::new(q.clone(), p.clone());

        // Half-step in p: p_{n+½} = p_n - (dt/2) ∂V/∂q(q_n)
        let neg_grad_v = h.neg_grad_q(&pt);
        for i in 0..n {
            p[i] += (dt / 2.0) * neg_grad_v[i];
        }

        // Full step in q: q_{n+1} = q_n + dt ∂T/∂p(p_{n+½})
        let pt_half = PhasePoint::new(q.clone(), p.clone());
        let grad_t = h.grad_p(&pt_half);
        for i in 0..n {
            q[i] += dt * grad_t[i];
        }

        // Half-step in p: p_{n+1} = p_{n+½} - (dt/2) ∂V/∂q(q_{n+1})
        let pt_new = PhasePoint::new(q.clone(), p.clone());
        let neg_grad_v2 = h.neg_grad_q(&pt_new);
        for i in 0..n {
            p[i] += (dt / 2.0) * neg_grad_v2[i];
        }

        trajectory.push(PhasePoint::new(q.clone(), p.clone()));
    }

    trajectory
}

/// Implicit midpoint symplectic integrator.
/// Solves: z_{n+1} = z_n + h J ∇H((z_n + z_{n+1})/2) by fixed-point iteration.
fn implicit_midpoint(
    h: &Hamiltonian,
    initial: &PhasePoint,
    dt: f64,
    steps: usize,
) -> Result<Vec<PhasePoint>, IntegrationError> {
    let max_iter = 100;
    let mut trajectory = Vec::with_capacity(steps + 1);
    let mut now = initial.clone();
    trajectory.push(now.clone());

    for _ in 0..steps {
        let mut next = now.clone();
        let mut converged = false;
        for _ in 0..max_iter {
            let mid = now.add(&next).scale(0.5);
            let (dqdt, dpdt) = h.equations_of_motion(&mid);
            let guess = PhasePoint::new(
                now.q.iter().zip(&dqdt).map(|(x, d)| x + dt * d).collect(),
                now.p.iter().zip(&dpdt).map(|(x, d)| x + dt * d).collect(),
            );
            let change = guess.add(&next.scale(-1.0)).norm();
            next = guess;
            if change.is_finite() && change <= 1e-12 * (1.0 + next.norm()) {
                converged = true;
                break;
            }
        }
        if !converged {
            return Err(IntegrationError::NoConvergence);
        }
        now = next;
        trajectory.push(now.clone());
    }

    Ok(trajectory)
}

/// The Jacobian of the flow over the whole run, by central differences.
fn flow_jacobian(
    h: &Hamiltonian,
    initial: &PhasePoint,
    config: &IntegratorConfig,
) -> Option<Vec<Vec<f64>>> {
    let n = initial.dof();
    if n == 0 || n > MAX_JACOBIAN_DOF || !initial.is_valid(n) {
        return None;
    }
    let base: Vec<f64> = initial.to_vec();
    let mut jacobian = vec![vec![0.0; 2 * n]; 2 * n];
    for i in 0..2 * n {
        let eps = 1e-5 * base[i].abs().max(1.0);
        let end = |shift: f64| {
            let mut x = base.clone();
            x[i] += shift;
            let start = PhasePoint::from_vec(&x)?;
            integrate(h, &start, config).ok()?.pop().map(|p| p.to_vec())
        };
        let (plus, minus) = (end(eps)?, end(-eps)?);
        for j in 0..2 * n {
            jacobian[j][i] = (plus[j] - minus[j]) / (2.0 * eps);
        }
    }
    Some(jacobian)
}

/// Whether the numerically estimated flow Jacobian satisfies `MᵀJM = J` to 1e-6.
/// `false` also when it could not be computed.
pub fn verify_symplecticity(
    h: &Hamiltonian,
    initial: &PhasePoint,
    config: &IntegratorConfig,
) -> bool {
    flow_jacobian(h, initial, config)
        .is_some_and(|m| SymplecticForm::new(initial.dof()).is_symplectic_matrix(&m))
}

/// Determinant of the numerically estimated flow Jacobian (1 for a volume
/// preserving flow). NaN when it could not be computed, including for more than
/// 64 degrees of freedom.
pub fn compute_volume_change(
    h: &Hamiltonian,
    initial: &PhasePoint,
    config: &IntegratorConfig,
) -> f64 {
    flow_jacobian(h, initial, config).map_or(f64::NAN, |m| crate::symplectic::determinant(&m))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_verlet_energy_conservation_harmonic() {
        let h = Hamiltonian::harmonic(&[1.0, 1.0], &[1.0, 1.0]);
        let pt = PhasePoint::new(vec![1.0, 0.0], vec![0.0, 1.0]);
        let cfg = IntegratorConfig::new(0.01, 10000, IntegrationMethod::StormerVerlet);
        let traj = integrate(&h, &pt, &cfg).unwrap();
        let max_dev = h.verify_energy_conservation(&traj);
        // Verlet is symplectic: energy oscillates but doesn't drift
        // Error is O(h²) per step, but bounded globally
        assert!(max_dev < 1e-3, "Energy deviation too large: {}", max_dev);
    }

    #[test]
    fn test_verlet_energy_conservation_many_steps() {
        let h = Hamiltonian::harmonic(&[1.0], &[4.0]);
        let pt = PhasePoint::new(vec![1.0], vec![0.0]);
        // Run for many periods; ω = 2, period ≈ π
        let cfg = IntegratorConfig::new(0.001, 100000, IntegrationMethod::StormerVerlet);
        let traj = integrate(&h, &pt, &cfg).unwrap();
        let max_dev = h.verify_energy_conservation(&traj);
        assert!(max_dev < 0.01, "Long-term energy drift: {}", max_dev);
    }

    #[test]
    fn test_implicit_midpoint_energy_conservation() {
        let h = Hamiltonian::harmonic(&[1.0], &[1.0]);
        let pt = PhasePoint::new(vec![1.0], vec![0.0]);
        let cfg = IntegratorConfig::new(0.01, 5000, IntegrationMethod::ImplicitMidpoint);
        let traj = integrate(&h, &pt, &cfg).unwrap();
        let max_dev = h.verify_energy_conservation(&traj);
        assert!(
            max_dev < 1e-3,
            "Implicit midpoint energy deviation: {}",
            max_dev
        );
    }

    #[test]
    fn test_verlet_preserves_symplectic_form() {
        let h = Hamiltonian::harmonic(&[1.0], &[1.0]);
        let pt = PhasePoint::new(vec![1.0], vec![0.0]);
        let cfg = IntegratorConfig::new(0.01, 10, IntegrationMethod::StormerVerlet);
        let symplectic = verify_symplecticity(&h, &pt, &cfg);
        assert!(symplectic, "Verlet should preserve symplectic form");
    }

    #[test]
    fn test_implicit_midpoint_preserves_symplectic_form() {
        let h = Hamiltonian::harmonic(&[1.0], &[1.0]);
        let pt = PhasePoint::new(vec![1.0], vec![0.0]);
        let cfg = IntegratorConfig::new(0.01, 10, IntegrationMethod::ImplicitMidpoint);
        let symplectic = verify_symplecticity(&h, &pt, &cfg);
        assert!(
            symplectic,
            "Implicit midpoint should preserve symplectic form"
        );
    }

    #[test]
    fn test_free_particle_straight_line() {
        let h = Hamiltonian::free(&[1.0]);
        let pt = PhasePoint::new(vec![0.0], vec![1.0]);
        let cfg = IntegratorConfig::new(0.1, 10, IntegrationMethod::StormerVerlet);
        let traj = integrate(&h, &pt, &cfg).unwrap();
        let final_pt = traj.last().unwrap();
        // q = v*t = 1.0, p unchanged = 1.0
        assert!((final_pt.q[0] - 1.0).abs() < 1e-10);
        assert!((final_pt.p[0] - 1.0).abs() < 1e-10);
    }
}
