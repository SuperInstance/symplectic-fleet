//! # Hamiltonian Dynamics
//!
//! The fleet Hamiltonian H(q, p) governs evolution via Hamilton's equations:
//!   dq/dt =  ∂H/∂p   (velocity from momentum)
//!   dp/dt = -∂H/∂q   (force from configuration)
//!
//! Energy H is conserved along trajectories.

use crate::symplectic::PhasePoint;
use serde::{Deserialize, Serialize};

/// The type of Hamiltonian potential V(q).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum Potential {
    /// V(q) = 0 — free particle.
    Zero,
    /// V(q) = Σ ½ kᵢ qᵢ² — harmonic, with stiffnesses k.
    Harmonic { stiffnesses: Vec<f64> },
    /// V(q) = Σ ½ kᵢ (qᵢ - cᵢ)² — harmonic about center c.
    ShiftedHarmonic {
        stiffnesses: Vec<f64>,
        centers: Vec<f64>,
    },
}

impl Potential {
    /// Evaluate V(q).
    pub fn eval(&self, q: &[f64]) -> f64 {
        if !self.fits(q.len()) {
            return f64::NAN;
        }
        match self {
            Potential::Zero => 0.0,
            Potential::Harmonic { stiffnesses } => q
                .iter()
                .zip(stiffnesses)
                .map(|(qi, ki)| 0.5 * ki * qi * qi)
                .sum(),
            Potential::ShiftedHarmonic {
                stiffnesses,
                centers,
            } => q
                .iter()
                .zip(stiffnesses)
                .zip(centers)
                .map(|((qi, ki), ci)| 0.5 * ki * (qi - ci).powi(2))
                .sum(),
        }
    }

    /// The parameter lists have one entry per degree of freedom.
    fn fits(&self, n: usize) -> bool {
        match self {
            Potential::Zero => true,
            Potential::Harmonic { stiffnesses } => stiffnesses.len() == n,
            Potential::ShiftedHarmonic {
                stiffnesses,
                centers,
            } => stiffnesses.len() == n && centers.len() == n,
        }
    }

    /// Compute -∂V/∂q using central finite differences.
    pub fn neg_grad(&self, q: &[f64]) -> Vec<f64> {
        if !self.fits(q.len()) {
            return vec![f64::NAN; q.len()];
        }
        match self {
            Potential::Zero => vec![0.0; q.len()],
            Potential::Harmonic { stiffnesses } => {
                q.iter().zip(stiffnesses).map(|(qi, ki)| -ki * qi).collect()
            }
            Potential::ShiftedHarmonic {
                stiffnesses,
                centers,
            } => q
                .iter()
                .zip(stiffnesses)
                .zip(centers)
                .map(|((qi, ki), ci)| -ki * (qi - ci))
                .collect(),
        }
    }
}

/// The type of kinetic energy T(p).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum Kinetic {
    /// T(p) = Σ pᵢ²/(2mᵢ) — standard, with masses m.
    Standard { masses: Vec<f64> },
    /// T(p) = Σ pᵢ²/2 — unit masses.
    UnitMass,
}

impl Kinetic {
    /// Evaluate T(p).
    pub fn eval(&self, p: &[f64]) -> f64 {
        p.iter()
            .zip(self.grad(p))
            .map(|(pi, vi)| 0.5 * pi * vi)
            .sum()
    }

    /// Compute ∂T/∂p using central finite differences.
    /// The velocities `∂T/∂p`; NaN unless there is one positive finite mass per
    /// momentum.
    pub fn grad(&self, p: &[f64]) -> Vec<f64> {
        match self {
            Kinetic::Standard { masses } if masses.len() == p.len() => p
                .iter()
                .zip(masses)
                .map(|(pi, mi)| {
                    if mi.is_finite() && *mi > 0.0 {
                        pi / mi
                    } else {
                        f64::NAN
                    }
                })
                .collect(),
            Kinetic::Standard { .. } => vec![f64::NAN; p.len()],
            Kinetic::UnitMass => p.to_vec(),
        }
    }
}

/// A fleet Hamiltonian H(q, p) = T(p) + V(q).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Hamiltonian {
    /// Potential energy V(q).
    pub potential: Potential,
    /// Kinetic energy T(p).
    pub kinetic: Kinetic,
}

impl Hamiltonian {
    /// Create a new separable Hamiltonian.
    pub fn new(potential: Potential, kinetic: Kinetic) -> Self {
        Self { potential, kinetic }
    }

    /// Evaluate H(q, p) = V(q) + T(p).
    pub fn energy(&self, point: &PhasePoint) -> f64 {
        self.potential.eval(&point.q) + self.kinetic.eval(&point.p)
    }

    /// Compute ∂H/∂p = ∂T/∂p.
    pub fn grad_p(&self, point: &PhasePoint) -> Vec<f64> {
        self.kinetic.grad(&point.p)
    }

    /// Compute -∂H/∂q = -∂V/∂q.
    pub fn neg_grad_q(&self, point: &PhasePoint) -> Vec<f64> {
        self.potential.neg_grad(&point.q)
    }

    /// Hamilton's equations: returns (dq/dt, dp/dt).
    pub fn equations_of_motion(&self, point: &PhasePoint) -> (Vec<f64>, Vec<f64>) {
        (self.grad_p(point), self.neg_grad_q(point))
    }

    /// Verify energy conservation along a trajectory.
    /// Returns max relative energy deviation from initial.
    pub fn verify_energy_conservation(&self, trajectory: &[PhasePoint]) -> f64 {
        max_drift(trajectory, |p| self.energy(p))
    }

    /// Free-particle Hamiltonian: H = Σ pᵢ²/(2m).
    pub fn free(masses: &[f64]) -> Self {
        Self::new(
            Potential::Zero,
            Kinetic::Standard {
                masses: masses.to_vec(),
            },
        )
    }

    /// Harmonic oscillator: H = Σ pᵢ²/(2m) + Σ ½k qᵢ².
    pub fn harmonic(masses: &[f64], stiffnesses: &[f64]) -> Self {
        Self::new(
            Potential::Harmonic {
                stiffnesses: stiffnesses.to_vec(),
            },
            Kinetic::Standard {
                masses: masses.to_vec(),
            },
        )
    }
}

/// Largest change of `value` from its first value: relative, or absolute when the
/// first value is zero. NaN for fewer than two points or any non-finite value.
pub(crate) fn max_drift(trajectory: &[PhasePoint], value: impl Fn(&PhasePoint) -> f64) -> f64 {
    if trajectory.len() < 2 {
        return f64::NAN;
    }
    let first = value(&trajectory[0]);
    let scale = if first.abs() < 1e-15 { 1.0 } else { first };
    let mut worst = 0.0_f64;
    for point in trajectory {
        let now = value(point);
        if !now.is_finite() || !first.is_finite() {
            return f64::NAN;
        }
        worst = worst.max(((now - first) / scale).abs());
    }
    worst
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_harmonic_energy() {
        let h = Hamiltonian::harmonic(&[1.0, 1.0], &[1.0, 1.0]);
        let pt = PhasePoint::new(vec![1.0, 0.0], vec![0.0, 1.0]);
        assert!((h.energy(&pt) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_equations_of_motion_harmonic() {
        let h = Hamiltonian::harmonic(&[1.0, 1.0], &[1.0, 1.0]);
        let pt = PhasePoint::new(vec![1.0, 0.0], vec![0.0, 1.0]);
        let (dqdt, dpdt) = h.equations_of_motion(&pt);
        assert!((dqdt[0] - 0.0).abs() < 1e-5);
        assert!((dqdt[1] - 1.0).abs() < 1e-5);
        assert!((dpdt[0] - (-1.0)).abs() < 1e-5);
        assert!((dpdt[1] - 0.0).abs() < 1e-5);
    }

    #[test]
    fn test_free_particle_zero_force() {
        let h = Hamiltonian::free(&[1.0, 1.0]);
        let pt = PhasePoint::new(vec![0.0, 0.0], vec![3.0, 4.0]);
        let (_, dpdt) = h.equations_of_motion(&pt);
        for dp in &dpdt {
            assert!(dp.abs() < 1e-6);
        }
    }

    #[test]
    fn test_grad_p_accuracy() {
        let h = Hamiltonian::free(&[1.0, 1.0, 1.0]);
        let pt = PhasePoint::new(vec![0.0; 3], vec![2.0, 3.0, 5.0]);
        let grad = h.grad_p(&pt);
        assert!((grad[0] - 2.0).abs() < 1e-5);
        assert!((grad[1] - 3.0).abs() < 1e-5);
        assert!((grad[2] - 5.0).abs() < 1e-5);
    }
}
