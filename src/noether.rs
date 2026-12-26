//! # Noether's Theorem
//!
//! Every continuous symmetry of the Hamiltonian corresponds to a conserved quantity.
//! If a transformation Φₛ: (q, p) → (Q, P) leaves H invariant for all s,
//! then I(q, p) = p · (∂Q/∂s)|_{s=0} is conserved.

use crate::hamiltonian::Hamiltonian;
use crate::symplectic::PhasePoint;
use serde::Serialize;
use std::sync::Arc;

/// A continuous symmetry: a one-parameter family of phase space transformations.
#[derive(Clone)]
pub struct Symmetry {
    /// Human-readable name of the symmetry.
    pub name: String,
    /// Generator of the transformation: returns (dq/ds, dp/ds).
    pub generator: Arc<dyn Fn(&PhasePoint) -> PhasePoint + Send + Sync>,
}

impl std::fmt::Debug for Symmetry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Symmetry")
            .field("name", &self.name)
            .finish()
    }
}

impl Serialize for Symmetry {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.name)
    }
}

impl Symmetry {
    /// Create a named symmetry from its generator.
    pub fn new<F>(name: &str, generator: F) -> Self
    where
        F: Fn(&PhasePoint) -> PhasePoint + Send + Sync + 'static,
    {
        Self {
            name: name.to_string(),
            generator: Arc::new(generator),
        }
    }

    /// Apply the symmetry transformation at parameter value s.
    pub fn transform(&self, point: &PhasePoint, s: f64) -> PhasePoint {
        let g = (self.generator)(point);
        if !g.is_valid(point.dof()) {
            return PhasePoint::new(vec![f64::NAN; point.dof()], vec![f64::NAN; point.dof()]);
        }
        PhasePoint::new(
            point
                .q
                .iter()
                .zip(&g.q)
                .map(|(qi, gi)| qi + s * gi)
                .collect(),
            point
                .p
                .iter()
                .zip(&g.p)
                .map(|(pi, gi)| pi + s * gi)
                .collect(),
        )
    }

    /// Whether `H` is unchanged to first order along the generator at `point`.
    /// One point is evidence, not proof, of a symmetry.
    pub fn preserves_hamiltonian(&self, h: &Hamiltonian, point: &PhasePoint) -> bool {
        let n = point.dof();
        let g = (self.generator)(point);
        if !point.is_valid(n) || !g.is_valid(n) || !h.energy(point).is_finite() {
            return false;
        }
        // dH/ds = Σ ∂H/∂q·g_q + ∂H/∂p·g_p
        let (velocity, force) = h.equations_of_motion(point);
        let terms = force
            .iter()
            .zip(&g.q)
            .map(|(f, x)| -f * x)
            .chain(velocity.iter().zip(&g.p).map(|(v, x)| v * x));
        let (sum, size) = terms.fold((0.0_f64, 0.0_f64), |(s, a), t| (s + t, a + t.abs()));
        size.is_finite() && sum.abs() <= 1e-9 * size
    }
}

/// A Noether pair: a symmetry and its corresponding conserved quantity.
#[derive(Clone)]
pub struct NoetherPair {
    /// The continuous symmetry.
    pub symmetry: Symmetry,
    /// The conserved quantity I(q, p).
    pub conserved_quantity: Arc<dyn Fn(&PhasePoint) -> f64 + Send + Sync>,
}

impl std::fmt::Debug for NoetherPair {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NoetherPair")
            .field("symmetry", &self.symmetry)
            .finish()
    }
}

impl Serialize for NoetherPair {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.symmetry.name)
    }
}

impl NoetherPair {
    /// Create a new Noether pair.
    pub fn new<F, G>(name: &str, generator: F, conserved: G) -> Self
    where
        F: Fn(&PhasePoint) -> PhasePoint + Send + Sync + 'static,
        G: Fn(&PhasePoint) -> f64 + Send + Sync + 'static,
    {
        Self {
            symmetry: Symmetry::new(name, generator),
            conserved_quantity: Arc::new(conserved),
        }
    }

    /// Evaluate the conserved quantity.
    pub fn evaluate(&self, point: &PhasePoint) -> f64 {
        (self.conserved_quantity)(point)
    }

    /// Verify conservation along a trajectory.
    pub fn verify_conservation(&self, trajectory: &[PhasePoint]) -> f64 {
        crate::hamiltonian::max_drift(trajectory, |p| self.evaluate(p))
    }

    /// Automatically compute the Noether conserved quantity from a symmetry.
    /// The conserved quantity is I(q, p) = Σᵢ pᵢ · ξᵢ(q) where ξ is the
    /// configuration-space part of the generator.
    pub fn compute_noether_pair(symmetry: Symmetry, _h: &Hamiltonian) -> Self {
        let gen_fn = symmetry.generator.clone();
        let conserved = move |point: &PhasePoint| -> f64 {
            let g = gen_fn(point);
            if g.q.len() != point.p.len() {
                return f64::NAN;
            }
            point.p.iter().zip(&g.q).map(|(pi, gi)| pi * gi).sum()
        };
        Self {
            symmetry,
            conserved_quantity: Arc::new(conserved),
        }
    }
}

/// Translation of `q[axis]`; `None` if `axis` is not below `dim`.
pub fn translation_symmetry(dim: usize, axis: usize) -> Option<Symmetry> {
    (axis < dim).then(|| {
        Symmetry::new(&format!("translation_q{axis}"), move |_: &PhasePoint| {
            let mut dq = vec![0.0; dim];
            dq[axis] = 1.0;
            PhasePoint::new(dq, vec![0.0; dim])
        })
    })
}

/// Rotation in the `(i, j)` plane, turning positions and momenta together.
/// `None` unless `i` and `j` differ and are below `dim`.
pub fn rotation_symmetry(dim: usize, i: usize, j: usize) -> Option<Symmetry> {
    (i < dim && j < dim && i != j).then(|| {
        Symmetry::new(&format!("rotation_q{i}_q{j}"), move |point: &PhasePoint| {
            if !point.is_valid(dim) {
                return PhasePoint::new(Vec::new(), Vec::new());
            }
            let mut dq = vec![0.0; dim];
            let mut dp = vec![0.0; dim];
            dq[i] = -point.q[j];
            dq[j] = point.q[i];
            dp[i] = -point.p[j];
            dp[j] = point.p[i];
            PhasePoint::new(dq, dp)
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrator::{integrate, IntegrationMethod, IntegratorConfig};

    #[test]
    fn test_translation_preserves_free_hamiltonian() {
        let h = Hamiltonian::free(&[1.0, 1.0]);
        let sym = translation_symmetry(2, 0).unwrap();
        let pt = PhasePoint::new(vec![1.0, 2.0], vec![3.0, 4.0]);
        assert!(sym.preserves_hamiltonian(&h, &pt));
    }

    #[test]
    fn test_momentum_conserved_free_particle() {
        let h = Hamiltonian::free(&[1.0, 1.0]);
        let pt = PhasePoint::new(vec![0.0, 0.0], vec![3.0, 4.0]);
        let cfg = IntegratorConfig::new(0.01, 1000, IntegrationMethod::StormerVerlet);
        let traj = integrate(&h, &pt, &cfg).unwrap();
        let p_total_0: f64 = traj[0].p.iter().sum();
        let p_total_end: f64 = traj.last().unwrap().p.iter().sum();
        assert!((p_total_0 - p_total_end).abs() < 1e-6);
    }

    #[test]
    fn test_rotation_symmetry_angular_momentum() {
        let h = Hamiltonian::harmonic(&[1.0, 1.0], &[1.0, 1.0]);
        let pt = PhasePoint::new(vec![1.0, 0.0], vec![0.0, 1.0]);
        let sym = rotation_symmetry(2, 0, 1).unwrap();
        assert!(sym.preserves_hamiltonian(&h, &pt));

        let compute_l = |p: &PhasePoint| p.q[0] * p.p[1] - p.q[1] * p.p[0];
        let l0 = compute_l(&pt);
        assert!((l0 - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_noether_pair_conservation() {
        let h = Hamiltonian::harmonic(&[1.0, 1.0], &[1.0, 1.0]);
        let pt = PhasePoint::new(vec![1.0, 0.0], vec![0.0, 1.0]);
        let pair = NoetherPair::new(
            "angular_momentum_01",
            |pt: &PhasePoint| PhasePoint::new(vec![-pt.q[1], pt.q[0]], vec![0.0, 0.0]),
            |pt: &PhasePoint| pt.q[0] * pt.p[1] - pt.q[1] * pt.p[0],
        );
        assert!((pair.evaluate(&pt) - 1.0).abs() < 1e-10);

        let cfg = IntegratorConfig::new(0.01, 1000, IntegrationMethod::StormerVerlet);
        let traj = integrate(&h, &pt, &cfg).unwrap();
        let max_dev = pair.verify_conservation(&traj);
        assert!(max_dev < 1e-4, "Angular momentum deviation: {}", max_dev);
    }

    #[test]
    fn test_auto_noether_computation() {
        let h = Hamiltonian::free(&[1.0, 1.0]);
        let sym = translation_symmetry(2, 0).unwrap();
        let pair = NoetherPair::compute_noether_pair(sym, &h);
        let pt = PhasePoint::new(vec![1.0, 2.0], vec![5.0, 3.0]);
        assert!((pair.evaluate(&pt) - 5.0).abs() < 1e-10);
    }
}
