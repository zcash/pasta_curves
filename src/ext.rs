//! Field arithmetic on instruction-set extensions that hold several field
//! elements per register.
//!
//! Each extension has one directory, under its architecture's and named after
//! its target feature (`x86_64/avx2`). It is compiled only when the build
//! enables that feature for the whole binary (for AVX2,
//! `-C target-feature=+avx2`, or a `-C target-cpu` that implies it). The
//! compiler then assumes the extension everywhere, so nothing checks
//! for it at run time. `--cfg pasta_curves_noasm` turns every extension off,
//! and builds without one keep the scalar code. The extensions serve the
//! square root, so they also need `sqrt-table`.
//!
//! This file is the one place that names the extensions: it gates each of
//! them, selects the one in use, and defines `if_ext!` and `if_not_ext!`
//! for the code that differs with and without one. Everything the extensions
//! share is written once here: the addition chains (`chain`), the fields'
//! side (`PastaField`), and the square-root driver over the lane-wise
//! arithmetic that each extension provides (`Vectors`).

/// The one gate of the vector extensions: applies `#[cfg(...)]` (`yes`), its
/// complement (`no`), or an attribute only without an extension
/// (`attr_without`), to what follows.
///
/// The condition is the extensions' gates, each a `target_arch` and a
/// `target_feature`; with a second extension it becomes an `any(...)` of them.
/// Every extension also needs `sqrt-table`, and `--cfg pasta_curves_noasm`
/// turns them all off. The extensions' module declarations below repeat the
/// condition as plain attributes; keep the three in step.
macro_rules! ext_gate {
    (@with ($($gate:tt)*) yes $($tokens:tt)*) => {
        #[cfg($($gate)*)]
        $($tokens)*
    };
    (@with ($($gate:tt)*) no $($tokens:tt)*) => {
        #[cfg(not($($gate)*))]
        $($tokens)*
    };
    (@with ($($gate:tt)*) attr_without $attr:meta; $($tokens:tt)*) => {
        #[cfg_attr(not($($gate)*), $attr)]
        $($tokens)*
    };
    ($($tokens:tt)*) => {
        ext_gate! {
            @with (all(
                feature = "sqrt-table",
                not(pasta_curves_noasm),
                target_arch = "x86_64",
                target_feature = "avx2"
            ))
            $($tokens)*
        }
    };
}

/// Declares items, or a block of statements written in an extra pair of
/// braces (`if_ext! {{ ... }}`), only when a vector extension is in use.
macro_rules! if_ext {
    ({ $($block:tt)* }) => {
        ext_gate! { yes { $($block)* } }
    };
    ($($item:item)*) => {
        $( ext_gate! { yes $item } )*
    };
}

/// Declares items, or a block of statements, only when no vector extension is
/// in use: the complement of `if_ext!`.
macro_rules! if_not_ext {
    ({ $($block:tt)* }) => {
        ext_gate! { no { $($block)* } }
    };
    ($($item:item)*) => {
        $( ext_gate! { no $item } )*
    };
}

// The extensions, one module per architecture, and the shared square-root
// chain. They are declared with plain `#[cfg]` attributes rather than inside
// `if_ext!`, because rustfmt and cargo-mutants find a module's file only
// through a declaration they can see: inside a macro, `cargo fmt` would never
// format them. The condition is `ext_gate!`'s; with a second extension, each
// architecture module gets that extension's gate.
#[cfg(all(
    feature = "sqrt-table",
    not(pasta_curves_noasm),
    target_arch = "x86_64",
    target_feature = "avx2"
))]
mod sqrt;
#[cfg(all(
    feature = "sqrt-table",
    not(pasta_curves_noasm),
    target_arch = "x86_64",
    target_feature = "avx2"
))]
mod x86_64;

#[cfg(feature = "sqrt-table")]
pub(crate) mod chain;
#[cfg(feature = "sqrt-table")]
use crate::limbs::Limbs;
#[cfg(feature = "sqrt-table")]
mod fields;
#[cfg(all(test, feature = "sqrt-table"))]
mod tests;

if_ext! {
    // The extension in use. When several are enabled, the widest comes first.
    use x86_64::avx2::Avx2 as Selected;

    /// Field elements per vector of the extension in use.
    pub(crate) const LANES: usize = <Selected as Vectors>::LANES;
}

if_not_ext! {
    /// Field elements per vector: 1, without a vector extension.
    #[cfg(feature = "sqrt-table")]
    pub(crate) const LANES: usize = 1;
}

/// The square-root exponentiation of `K` field elements on the extension in
/// use: `[uv, x0, x1, x2, x3]`, where `v = u^((t-1)/2)`, `x3 = uv * v`, and
/// `x2`, `x1`, `x0` are `x3` squared 8, 16 and 24 times.
///
/// `None` without an extension, or when `K` is not one or two vectors.
#[cfg(feature = "sqrt-table")]
#[inline]
pub(crate) fn sqrt_chain<F, const K: usize>(u: &[F; K]) -> Option<[[F; K]; 5]>
where
    F: PastaField,
{
    if_ext! {{
        // Through the concrete sizes, so that the driver's check of `N` holds.
        const TWO: usize = 2 * LANES;
        if K == LANES {
            let u: &[F; LANES] = u[..].try_into().unwrap();
            let out = <Selected as Sqrt>::sqrt_chain::<F, 1, LANES>(u);
            return Some(out.map(|v| core::array::from_fn(|k| v[k])));
        }
        if K == TWO {
            let u: &[F; TWO] = u[..].try_into().unwrap();
            let out = <Selected as Sqrt>::sqrt_chain::<F, 2, TWO>(u);
            return Some(out.map(|v| core::array::from_fn(|k| v[k])));
        }
    }}
    if_not_ext! {{
        let _ = u;
    }}
    None
}

#[cfg(feature = "sqrt-table")]
ext_gate! { attr_without allow(dead_code);
    /// A Pasta field, as the extensions see it. Only the extensions read it, so
    /// it is unused without one.
    pub(crate) trait PastaField
    where
        Self: ff::PrimeField,
    {
        /// The modulus, as little-endian 64-bit limbs.
        const MODULUS_LIMBS: Limbs;
        /// The addition chain of `(t - 1) / 2`, where `p - 1 = 2^32 t`.
        const SQRT_CHAIN: chain::Chain;
        /// Canonical Montgomery limbs (`a * 2^256 mod p`).
        fn limbs(&self) -> Limbs;
        /// Builds an element from Montgomery limbs below `2p`.
        fn from_limbs_lazy(limbs: Limbs) -> Self;
    }
}

if_ext! {
    /// The lane-wise Montgomery arithmetic of one extension.
    ///
    /// A vector holds [`Self::LANES`] field elements in the extension's own
    /// representation, in Montgomery form with `R' = 2^RADIX_BITS`. Everything
    /// the extensions share, such as [`Sqrt::sqrt_chain`], is written once over
    /// this trait.
    pub(crate) trait Vectors {
        /// Field elements per vector.
        const LANES: usize;
        /// `k` in the Montgomery radix `R' = 2^k`; at least 256.
        const RADIX_BITS: u32;
        /// One vector of [`Self::LANES`] field elements.
        type Vector: Copy;
        /// Loads `x`, exactly [`Self::LANES`] little-endian integers below `2p`.
        fn pack(x: &[Limbs]) -> Self::Vector;
        /// Loads the same integer below `2p` into every lane.
        fn splat(x: &Limbs) -> Self::Vector;
        /// Stores the lanes in `out`, exactly [`Self::LANES`] of them, as
        /// little-endian integers, each below `2p`.
        fn unpack(v: &Self::Vector, out: &mut [Limbs]);
        /// Lane-wise Montgomery product modulo `F`'s modulus, below `2p` for
        /// inputs below `2p`.
        fn mul<F>(a: &Self::Vector, b: &Self::Vector) -> Self::Vector
        where
            F: PastaField;
        /// Lane-wise Montgomery square, with the bounds of [`Self::mul`].
        fn square<F>(a: &Self::Vector) -> Self::Vector
        where
            F: PastaField;
    }

    /// The square-root exponentiation on one extension.
    ///
    /// The provided method runs the chain shared by every extension over the
    /// extension's [`Vectors`]; an extension may override it with its own.
    pub(crate) trait Sqrt
    where
        Self: Vectors + Sized,
    {
        /// The square-root exponentiation of `N = G * LANES` field elements:
        /// `[uv, x0, x1, x2, x3]`, where `v = u^((t-1)/2)`, `x3 = uv * v`, and
        /// `x2`, `x1`, `x0` are `x3` squared 8, 16 and 24 times, the inputs
        /// of the table-driven square-root finish.
        fn sqrt_chain<F, const G: usize, const N: usize>(u: &[F; N]) -> [[F; N]; 5]
        where
            F: PastaField,
        {
            sqrt::sqrt_chain::<Self, F, G, N>(u)
        }
    }
}
