/// Why a trajectory could not be computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntegrationError {
    /// Sizes do not match, a value is not finite, or a mass is not positive.
    BadInput,
    /// The trajectory would be too large to hold.
    TooLong,
    /// The implicit midpoint iteration did not converge; use a smaller `dt`.
    NoConvergence,
    /// The trajectory left the range of finite numbers.
    Diverged,
}

impl std::fmt::Display for IntegrationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::BadInput => "bad input",
            Self::TooLong => "trajectory too long",
            Self::NoConvergence => "implicit midpoint did not converge",
            Self::Diverged => "trajectory diverged",
        })
    }
}

impl std::error::Error for IntegrationError {}
