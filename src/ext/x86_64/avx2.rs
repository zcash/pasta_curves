//! Four-way AVX2 arithmetic for the Pasta fields.
//!
//! [`crate::pallas::Affine::batch_from_bytes_vartime`] spends nearly all of its time in
//! one square root per point, a chain of about 250 squarings. A scalar chain
//! already saturates the x86 multiplier, so this module runs four chains in one
//! set of AVX2 registers instead.
//!
//! # Availability
//!
//! This module is compiled only when AVX2 is enabled for the whole build
//! (`-C target-feature=+avx2`, or a `-C target-cpu` that implies it), as
//! [`crate::ext`] describes. Builds without it, such as generic x86-64
//! releases, keep the scalar interleaved decoding.
//!
//! # Arithmetic
//!
//! Elements are held in radix 2^29 (nine limbs), one element per 64-bit lane,
//! in Montgomery form with `R' = 2^261`. Both Pasta moduli are `1 mod 2^32`,
//! so the Montgomery factor of each reduction round is a negation, and in
//! radix 2^29 they have limb 0 equal to 1, limbs 5 to 7 zero, and limb 8 equal
//! to 2^22 (checked by [`lanes::pasta_limbs29`]).
//!
//! Bounds:
//! - Inputs below `2p` give a product below `4p^2`, and the Montgomery result
//!   `(t + Q p) / R'` is below `4p^2 / R' + p < 1.04 p`, so values stay below
//!   `2p` with no conditional subtractions; callers canonicalize once at the
//!   end.
//! - Output limbs 0 to 7 are below 2^29 and limb 8 is below 2^23, so every
//!   input limb fits the 32-bit operands of `vpmuludq` (doubled limbs in `sqr`
//!   are below 2^30).
//! - A column accumulates at most nine products below 2^60 (doubled cross
//!   products), five reduction terms below 2^58, and a carry below 2^35, so it
//!   stays below 2^64.
//!
//! The value of each lane is identical to the scalar Montgomery arithmetic's
//! after conversion; `batch_from_bytes_vartime` is tested against `from_bytes`.
//!
//! The module has one submodule per operation: [`lanes`] holds the
//! representation, [`mul`] and [`square`] the Montgomery arithmetic, and
//! [`sqrt`] runs the square-root chain shared by every extension
//! ([`crate::ext::Sqrt`]) over them.

// The crate denies unsafe code by default. The intrinsics are `unsafe fn`, and
// every use of them here is justified by the gate of this module: AVX2 is
// enabled for the whole build.
#![allow(unsafe_code)]

mod lanes;
mod mul;
mod sqrt;
mod square;

use crate::ext::{PastaField, Vectors};
use crate::limbs::Limbs;

/// The AVX2 extension: four field elements per vector, in radix 2^29.
pub(crate) struct Avx2;

impl Vectors for Avx2 {
    const LANES: usize = lanes::LANES;
    const RADIX_BITS: u32 = lanes::BITS as u32 * lanes::L as u32;
    type Vector = lanes::V;

    fn pack(x: &[Limbs]) -> lanes::V {
        debug_assert_eq!(x.len(), Self::LANES, "one vector's worth of elements");
        lanes::pack(&core::array::from_fn(|k| x[k]))
    }

    fn splat(x: &Limbs) -> lanes::V {
        lanes::pack(&[*x; lanes::LANES])
    }

    fn unpack(v: &lanes::V, out: &mut [Limbs]) {
        debug_assert_eq!(out.len(), Self::LANES, "one vector's worth of elements");
        out.copy_from_slice(&lanes::unpack(v));
    }

    fn mul<F>(a: &lanes::V, b: &lanes::V) -> lanes::V
    where
        F: PastaField,
    {
        mul::mul::<F>(a, b)
    }

    fn square<F>(a: &lanes::V) -> lanes::V
    where
        F: PastaField,
    {
        square::sqr::<F>(a)
    }
}

#[cfg(test)]
mod tests;
