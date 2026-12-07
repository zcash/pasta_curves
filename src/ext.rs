//! Field arithmetic on instruction-set extensions that hold several field
//! elements per register.
//!
//! Each extension has one submodule, under its architecture's
//! (`x86_64::avx2`), compiled only when the build enables that extension for
//! the whole binary (for AVX2, `-C target-feature=+avx2` or a `-C target-cpu`
//! that implies it). Builds without it keep the scalar code.

#[cfg(all(
    feature = "asm",
    feature = "sqrt-table",
    target_arch = "x86_64",
    target_feature = "avx2",
    not(pasta_curves_noasm)
))]
mod sqrt;
#[cfg(all(
    feature = "asm",
    feature = "sqrt-table",
    target_arch = "x86_64",
    target_feature = "avx2",
    not(pasta_curves_noasm)
))]
pub(crate) mod x86_64;
#[cfg(all(
    feature = "asm",
    feature = "sqrt-table",
    target_arch = "x86_64",
    target_feature = "avx2",
    not(pasta_curves_noasm)
))]
pub(crate) use sqrt::sqrt_chain;
// The chains are tested in every build, with or without an extension.
#[cfg(any(
    test,
    all(
        feature = "asm",
        feature = "sqrt-table",
        target_arch = "x86_64",
        target_feature = "avx2",
        not(pasta_curves_noasm)
    )
))]
pub(crate) mod chain;

/// A Pasta field, as the extensions see it.
#[cfg(all(
    feature = "asm",
    feature = "sqrt-table",
    target_arch = "x86_64",
    target_feature = "avx2",
    not(pasta_curves_noasm)
))]
pub(crate) trait PastaField: ff::PrimeField {
    /// The modulus, as little-endian 64-bit limbs.
    const MODULUS_LIMBS: [u64; 4];
    /// The addition chain of `(t - 1) / 2`, where `p - 1 = 2^32 t`: see
    /// [`sqrt_chain`].
    const SQRT_CHAIN: chain::Chain;
    /// Canonical Montgomery limbs (`a * 2^256 mod p`).
    fn limbs(&self) -> [u64; 4];
    /// Builds an element from Montgomery limbs below `2p`.
    fn from_limbs_lazy(limbs: [u64; 4]) -> Self;
}

/// The lane-wise Montgomery arithmetic of one extension.
///
/// A vector holds [`Self::LANES`] field elements in the extension's own
/// representation, in Montgomery form with `R' = 2^RADIX_BITS`. Everything
/// the extensions share, such as [`sqrt_chain`], is written once over this
/// trait.
#[cfg(all(
    feature = "asm",
    feature = "sqrt-table",
    target_arch = "x86_64",
    target_feature = "avx2",
    not(pasta_curves_noasm)
))]
pub(crate) trait Vectors {
    /// Field elements per vector.
    const LANES: usize;
    /// `k` in the Montgomery radix `R' = 2^k`; at least 256.
    const RADIX_BITS: u32;
    /// One vector of [`Self::LANES`] field elements.
    type Vector: Copy;
    /// Loads [`Self::LANES`] little-endian integers below `2p`.
    fn pack(x: &[[u64; 4]]) -> Self::Vector;
    /// Loads the same integer below `2p` into every lane.
    fn splat(x: &[u64; 4]) -> Self::Vector;
    /// Stores the lanes as little-endian integers, each below `2p`.
    fn unpack(v: &Self::Vector, out: &mut [[u64; 4]]);
    /// Lane-wise Montgomery product modulo `F`'s modulus, below `2p` for
    /// inputs below `2p`.
    fn mul<F: PastaField>(a: &Self::Vector, b: &Self::Vector) -> Self::Vector;
    /// Lane-wise Montgomery square, with the bounds of [`Self::mul`].
    fn square<F: PastaField>(a: &Self::Vector) -> Self::Vector;
}
