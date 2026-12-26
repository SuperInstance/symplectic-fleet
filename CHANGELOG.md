# Changelog

## 0.2.0

Breaking:

- `integrate` returns `Result`; implicit midpoint that does not converge is an error.
- `translation_symmetry`, `rotation_symmetry`, `LiePoissonStructure::new`, `PhasePoint::from_vec` and the matrix helpers return `Option`.
- `preserves_hamiltonian` no longer takes a step size; it tests the first derivative of H.
- `rotation_symmetry` now turns momenta along with positions.
- `Deserialize` is removed from `CanonicalTransformation`, `Symmetry` and `NoetherPair`: it silently replaced the functions with stand-ins.

Fixed:

- `pfaffian` had the wrong sign past a zero entry and took exponential time.
- `verify_bilinearity` rejected a correct bracket.
- `compute_volume_change` returned 1.0 without computing above three degrees of freedom; it now returns NaN when it cannot compute.
- NaN passed `is_symplectic_matrix` and the drift checks.
- Gradients are exact instead of finite differences.
- Mismatched sizes are refused instead of panicking or being cut short.
