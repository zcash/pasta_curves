//! The addition chains of the square-root exponentiation, one per field and
//! shared by every extension.
//!
//! Each is the chain of the field's scalar `pow_by_t_minus1_over2`, which
//! computes `u^((t - 1) / 2)` where `p - 1 = 2^32 t`. The tests check the
//! exponent that each chain computes against the modulus.

ext_gate! { attr_without allow(dead_code);
    /// An addition chain for `u^e`: starting from `u`, each `(n, k)` step squares
    /// `n` times and multiplies by `u^k`, for `k` in {1, 3, 7, 9, 11, 13}; then
    /// `final_squarings` squarings end it. Only the extensions and the tests
    /// read it.
    pub(crate) struct Chain {
        /// The `(squarings, power)` steps.
        pub(crate) steps: &'static [(u32, u32)],
        /// The squarings after the last step.
        pub(crate) final_squarings: u32,
    }
}

/// The chain of `Fp`'s `pow_by_t_minus1_over2`.
pub(crate) const FP: Chain = Chain {
    steps: &[
        (129, 1),
        (7, 9),
        (7, 13),
        (4, 3),
        (6, 7),
        (3, 7),
        (10, 9),
        (5, 9),
        (4, 9),
        (3, 7),
        (4, 9),
        (5, 3),
        (4, 7),
        (4, 3),
        (6, 9),
        (5, 13),
        (4, 3),
        (7, 7),
        (3, 3),
    ],
    final_squarings: 1,
};

/// The chain of `Fq`'s `pow_by_t_minus1_over2`.
pub(crate) const FQ: Chain = Chain {
    steps: &[
        (129, 1),
        (7, 9),
        (7, 13),
        (4, 3),
        (6, 7),
        (3, 7),
        (10, 9),
        (4, 9),
        (5, 9),
        (5, 9),
        (3, 9),
        (4, 11),
        (4, 11),
        (5, 3),
        (4, 1),
        (5, 3),
        (4, 7),
        (5, 11),
        (3, 1),
    ],
    final_squarings: 4,
};

#[cfg(test)]
mod tests;
