//! # Symplectic Form and Linear Algebra
//!
//! The symplectic form ω is the fundamental structure of a symplectic manifold.
//! In Darboux coordinates, ω = Σ dqᵢ ∧ dpᵢ, represented as the block matrix J = [[0, I], [-I, 0]].
//!
//! Properties verified:
//! - Antisymmetry: ω(u, v) = -ω(v, u)
//! - Non-degeneracy: ω(u, v) = 0 for all v ⟹ u = 0
//! - Bilinearity
//! - Closedness (dω = 0, automatic in the canonical case)

use serde::{Deserialize, Serialize};

/// A point in 2n-dimensional phase space (q, p).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PhasePoint {
    pub q: Vec<f64>,
    pub p: Vec<f64>,
}

impl PhasePoint {
    /// Create a new phase point from configuration q and momentum p.
    pub fn new(q: Vec<f64>, p: Vec<f64>) -> Self {
        Self { q, p }
    }

    /// The number of degrees of freedom (half the phase space dimension).
    pub fn dof(&self) -> usize {
        self.q.len()
    }

    /// Total phase space dimension (2n).
    pub fn dim(&self) -> usize {
        2 * self.dof()
    }

    /// Concatenate into a single 2n-vector: [q₁,...,qₙ, p₁,...,pₙ].
    pub fn to_vec(&self) -> Vec<f64> {
        self.q.iter().chain(self.p.iter()).copied().collect()
    }

    /// Construct from a 2n-vector.
    pub fn from_vec(v: &[f64]) -> Option<Self> {
        if v.len() % 2 == 1 {
            return None;
        }
        let n = v.len() / 2;
        Some(Self {
            q: v[..n].to_vec(),
            p: v[n..].to_vec(),
        })
    }

    /// Add two phase points component-wise.
    pub fn add(&self, other: &PhasePoint) -> PhasePoint {
        PhasePoint {
            q: self.q.iter().zip(&other.q).map(|(a, b)| a + b).collect(),
            p: self.p.iter().zip(&other.p).map(|(a, b)| a + b).collect(),
        }
    }

    /// Scale a phase point by a scalar.
    pub fn scale(&self, s: f64) -> PhasePoint {
        PhasePoint {
            q: self.q.iter().map(|x| x * s).collect(),
            p: self.p.iter().map(|x| x * s).collect(),
        }
    }

    /// Euclidean inner product in phase space.
    /// `q` and `p` have length `n` and every entry is finite.
    pub fn is_valid(&self, n: usize) -> bool {
        self.q.len() == n
            && self.p.len() == n
            && self.q.iter().chain(&self.p).all(|x| x.is_finite())
    }

    pub fn dot(&self, other: &PhasePoint) -> f64 {
        self.q
            .iter()
            .zip(&other.q)
            .chain(self.p.iter().zip(&other.p))
            .map(|(a, b)| a * b)
            .sum()
    }

    /// Euclidean norm.
    pub fn norm(&self) -> f64 {
        self.dot(self).sqrt()
    }
}

/// The canonical symplectic form ω on a 2n-dimensional phase space.
///
/// In Darboux coordinates: ω(u, v) = uᵀJv where J = [[0, Iₙ], [-Iₙ, 0]].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SymplecticForm {
    /// Number of degrees of freedom n (phase space is 2n-dimensional).
    pub dimension: usize,
}

impl SymplecticForm {
    /// Create the canonical symplectic form on 2n-dimensional phase space.
    pub fn new(dimension: usize) -> Self {
        Self { dimension }
    }

    /// Apply ω to two phase vectors: ω(u, v) = uᵀJv.
    ///
    /// In component form: Σᵢ (u_qᵢ v_pᵢ - u_pᵢ v_qᵢ).
    pub fn apply(&self, u: &PhasePoint, v: &PhasePoint) -> f64 {
        if !u.is_valid(self.dimension) || !v.is_valid(self.dimension) {
            return f64::NAN;
        }
        let mut result = 0.0;
        for i in 0..self.dimension {
            result += u.q[i] * v.p[i] - u.p[i] * v.q[i];
        }
        result
    }

    /// Verify antisymmetry: ω(u, v) = -ω(v, u).
    pub fn verify_antisymmetry(&self, u: &PhasePoint, v: &PhasePoint) -> bool {
        let uv = self.apply(u, v);
        let vu = self.apply(v, u);
        (uv + vu).abs() < 1e-12
    }

    /// Verify non-degeneracy: if ω(u, v) = 0 for all v, then u = 0.
    /// We check against the standard basis vectors.
    pub fn verify_nondegeneracy(&self, u: &PhasePoint) -> bool {
        if u.norm() < 1e-12 {
            return true; // zero vector trivially satisfies the condition
        }
        // For each basis vector eᵢ, check that ω(u, eᵢ) is nonzero for some i
        let mut all_zero = true;
        for i in 0..self.dimension {
            // Basis vector for qᵢ
            let mut eq = vec![0.0; self.dimension];
            let ep = vec![0.0; self.dimension];
            eq[i] = 1.0;
            let e_q = PhasePoint::new(eq, ep);
            if self.apply(u, &e_q).abs() > 1e-12 {
                all_zero = false;
                break;
            }
            // Basis vector for pᵢ
            let eq2 = vec![0.0; self.dimension];
            let mut ep2 = vec![0.0; self.dimension];
            ep2[i] = 1.0;
            let e_p = PhasePoint::new(eq2, ep2);
            if self.apply(u, &e_p).abs() > 1e-12 {
                all_zero = false;
                break;
            }
        }
        !all_zero
    }

    /// Verify bilinearity: ω(αu + βv, w) = αω(u,w) + βω(v,w).
    pub fn verify_bilinearity(
        &self,
        u: &PhasePoint,
        v: &PhasePoint,
        w: &PhasePoint,
        alpha: f64,
        beta: f64,
    ) -> bool {
        let lhs = self.apply(&u.scale(alpha).add(&v.scale(beta)), w);
        let rhs = alpha * self.apply(u, w) + beta * self.apply(v, w);
        (lhs - rhs).abs() <= 1e-10 * (1.0 + lhs.abs() + rhs.abs())
    }

    /// Build the full 2n × 2n matrix representation J of the symplectic form.
    pub fn matrix(&self) -> Vec<Vec<f64>> {
        let n = self.dimension;
        let d = 2 * n;
        let mut mat = vec![vec![0.0; d]; d];
        for i in 0..n {
            mat[i][n + i] = 1.0;
            mat[n + i][i] = -1.0;
        }
        mat
    }

    /// Check if a 2n × 2n matrix M satisfies MᵀJM = J (symplectic condition).
    pub fn is_symplectic_matrix(&self, m: &[Vec<f64>]) -> bool {
        let n = self.dimension;
        // Check the shape before building anything of that size.
        if m.len() != n.saturating_mul(2)
            || m.iter()
                .any(|row| row.len() != m.len() || row.iter().any(|x| !x.is_finite()))
        {
            return false;
        }
        for a in 0..2 * n {
            for b in 0..2 * n {
                // (MᵀJM)[a][b] = ω(column a, column b)
                let got: f64 = (0..n)
                    .map(|i| m[i][a] * m[n + i][b] - m[n + i][a] * m[i][b])
                    .sum();
                let want = if a < n && b == a + n {
                    1.0
                } else if b < n && a == b + n {
                    -1.0
                } else {
                    0.0
                };
                // NaN and infinity must fail.
                if !matches!(
                    (got - want).abs().partial_cmp(&1e-6),
                    Some(std::cmp::Ordering::Less)
                ) {
                    return false;
                }
            }
        }
        true
    }
}

/// True for a matrix with every row of length `cols`.
fn rows_of(a: &[Vec<f64>], cols: usize) -> bool {
    a.iter().all(|row| row.len() == cols)
}

/// Matrix product; `None` if the shapes do not match.
pub fn mat_mul(a: &[Vec<f64>], b: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let cols = b.first()?.len();
    if !rows_of(a, b.len()) || !rows_of(b, cols) {
        return None;
    }
    Some(
        a.iter()
            .map(|row| {
                (0..cols)
                    .map(|j| row.iter().zip(b).map(|(x, r)| x * r[j]).sum())
                    .collect()
            })
            .collect(),
    )
}

/// Transpose; `None` if the rows differ in length.
pub fn mat_transpose(a: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let cols = a.first().map_or(0, Vec::len);
    rows_of(a, cols).then(|| {
        (0..cols)
            .map(|j| a.iter().map(|row| row[j]).collect())
            .collect()
    })
}

/// Forward elimination with partial pivoting on the first `n` columns.
/// Returns the sign of the row permutation, or `None` for a column with no pivot.
fn eliminate(m: &mut [Vec<f64>]) -> Option<f64> {
    let n = m.len();
    let mut sign = 1.0;
    for col in 0..n {
        let max_row = (col..n).max_by(|&x, &y| m[x][col].abs().total_cmp(&m[y][col].abs()))?;
        if m[max_row][col] == 0.0 {
            return None;
        }
        if max_row != col {
            m.swap(col, max_row);
            sign = -sign;
        }
        for row in col + 1..n {
            let factor = m[row][col] / m[col][col];
            for j in col..m[row].len() {
                m[row][j] -= factor * m[col][j];
            }
        }
    }
    Some(sign)
}

fn finite(a: &[Vec<f64>]) -> bool {
    a.iter().flatten().all(|x| x.is_finite())
}

/// Solve `a x = b`. `None` for a shape mismatch, non-finite values or a matrix
/// singular to working precision. A nearly singular matrix can still give a
/// (poor) answer.
pub fn gaussian_elimination(a: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
    let n = a.len();
    if b.len() != n || !rows_of(a, n) || !finite(a) || b.iter().any(|x| !x.is_finite()) {
        return None;
    }
    let mut aug: Vec<Vec<f64>> = a.to_vec();
    for (row, &value) in aug.iter_mut().zip(b) {
        row.push(value);
    }
    eliminate(&mut aug)?;
    // A pivot that is only rounding error, relative to its own column, means
    // the matrix is singular to working precision.
    for i in 0..n {
        let scale = a.iter().fold(0.0f64, |s, row| s.max(row[i].abs()));
        if aug[i][i].abs() <= n as f64 * f64::EPSILON * scale {
            return None;
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let known: f64 = (i + 1..n).map(|j| aug[i][j] * x[j]).sum();
        x[i] = (aug[i][n] - known) / aug[i][i];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

/// Determinant by elimination; NaN if `a` is not square and finite.
pub fn determinant(a: &[Vec<f64>]) -> f64 {
    if !rows_of(a, a.len()) || !finite(a) {
        return f64::NAN;
    }
    let mut m = a.to_vec();
    match eliminate(&mut m) {
        Some(sign) => (0..a.len()).fold(sign, |det, i| det * m[i][i]),
        None => 0.0,
    }
}

/// Inverse; `None` under the same conditions as [`gaussian_elimination`].
pub fn matrix_inverse(a: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let n = a.len();
    let columns = (0..n)
        .map(|i| {
            let mut unit = vec![0.0; n];
            unit[i] = 1.0;
            gaussian_elimination(a, &unit)
        })
        .collect::<Option<Vec<_>>>()?;
    mat_transpose(&columns)
}

/// Pfaffian of a skew-symmetric matrix (only the upper triangle is read), by
/// skew-symmetric elimination. NaN if `a` is not square, of odd size or not
/// finite.
pub fn pfaffian(a: &[Vec<f64>]) -> f64 {
    let n = a.len();
    if n % 2 == 1 || !rows_of(a, n) || !finite(a) {
        return f64::NAN;
    }
    let mut m = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in i + 1..n {
            m[i][j] = a[i][j];
            m[j][i] = -a[i][j];
        }
    }
    let mut result = 1.0;
    for k in (0..n).step_by(2) {
        let pivot_at = (k + 1..n).fold(k + 1, |best, j| {
            if m[k][j].abs() > m[k][best].abs() {
                j
            } else {
                best
            }
        });
        if m[k][pivot_at] == 0.0 {
            return 0.0;
        }
        if pivot_at != k + 1 {
            m.swap(k + 1, pivot_at);
            for row in &mut m {
                row.swap(k + 1, pivot_at);
            }
            result = -result;
        }
        let pivot = m[k][k + 1];
        result *= pivot;
        for i in k + 2..n {
            for j in k + 2..n {
                m[i][j] += (m[i][k] * m[k + 1][j] - m[i][k + 1] * m[k][j]) / pivot;
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_symplectic_form_antisymmetry() {
        let omega = SymplecticForm::new(3);
        let u = PhasePoint::new(vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]);
        let v = PhasePoint::new(vec![7.0, 8.0, 9.0], vec![10.0, 11.0, 12.0]);
        assert!(omega.verify_antisymmetry(&u, &v));
    }

    #[test]
    fn test_symplectic_form_nondegeneracy() {
        let omega = SymplecticForm::new(2);
        let u = PhasePoint::new(vec![1.0, 0.0], vec![0.0, 0.0]);
        assert!(omega.verify_nondegeneracy(&u));
    }

    #[test]
    fn test_symplectic_form_bilinearity() {
        let omega = SymplecticForm::new(2);
        let u = PhasePoint::new(vec![1.0, 2.0], vec![3.0, 4.0]);
        let v = PhasePoint::new(vec![5.0, 6.0], vec![7.0, 8.0]);
        let w = PhasePoint::new(vec![9.0, 10.0], vec![11.0, 12.0]);
        assert!(omega.verify_bilinearity(&u, &v, &w, 2.5, -1.3));
    }

    #[test]
    fn test_symplectic_form_value() {
        let omega = SymplecticForm::new(2);
        let u = PhasePoint::new(vec![1.0, 0.0], vec![0.0, 1.0]);
        let v = PhasePoint::new(vec![0.0, 1.0], vec![1.0, 0.0]);
        // ω(u,v) = 1*1 - 0*0 + 0*0 - 1*1 = 1 - 1 = 0
        assert!((omega.apply(&u, &v)).abs() < 1e-12);
    }

    #[test]
    fn test_symplectic_matrix_is_symplectic() {
        let omega = SymplecticForm::new(2);
        let j = omega.matrix();
        assert!(omega.is_symplectic_matrix(&j));
    }

    #[test]
    fn test_gaussian_elimination() {
        let a = vec![vec![2.0, 1.0], vec![5.0, 3.0]];
        let b = vec![4.0, 7.0];
        let x = gaussian_elimination(&a, &b).unwrap();
        assert!((x[0] - 5.0).abs() < 1e-10);
        assert!((x[1] - (-6.0)).abs() < 1e-10);
    }

    #[test]
    fn test_determinant_symplectic_matrix() {
        let omega = SymplecticForm::new(3);
        let j = omega.matrix();
        let det = determinant(&j);
        assert!((det - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_matrix_inverse_symplectic() {
        let omega = SymplecticForm::new(2);
        let j = omega.matrix();
        let inv = matrix_inverse(&j).unwrap();
        // J⁻¹ = -J
        for i in 0..4 {
            for k in 0..4 {
                assert!((inv[i][k] - (-j[i][k])).abs() < 1e-10);
            }
        }
    }
}
