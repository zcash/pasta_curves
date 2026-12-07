//! The square-root exponentiation on AVX2: the shared chain over this
//! extension's arithmetic.

use super::Avx2;
use crate::ext::PastaField;

/// [`crate::ext::sqrt_chain`] on AVX2, for `N = 4 * G` field elements.
pub(crate) fn sqrt_chain<F: PastaField, const G: usize, const N: usize>(u: &[F; N]) -> [[F; N]; 5] {
    crate::ext::sqrt_chain::<Avx2, F, G, N>(u)
}

#[cfg(test)]
mod tests;
