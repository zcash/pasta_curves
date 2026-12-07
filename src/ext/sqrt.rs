//! The square-root exponentiation, written once for every extension.

use super::{PastaField, Vectors};
use crate::arithmetic::SQRT_TABLE_DIGIT_BITS;
use crate::limbs::Limbs;

/// The square-root exponentiation of `N = G * B::LANES` field elements, in `G`
/// vectors of extension `B`.
///
/// Runs the addition chain of `F` (see [`PastaField::SQRT_CHAIN`]) from `u`.
///
/// Returns `[uv, x0, x1, x2, x3]`, where `v = u^((t-1)/2)`, `x3 = uv * v`, and
/// `x2`, `x1`, `x0` are `x3` squared 8, 16 and 24 times: the inputs of the
/// table-driven square-root finish.
pub(crate) fn sqrt_chain<B, F, const G: usize, const N: usize>(u: &[F; N]) -> [[F; N]; 5]
where
    B: Vectors,
    F: PastaField,
{
    const { assert!(N == G * B::LANES) };
    const { assert!(B::RADIX_BITS >= 256) };
    let lanes = B::LANES;

    // Into the R' domain and back. A Montgomery product by the integer c maps
    // x R to x R c / R', so c = R'^2 / R goes in and c = R comes out. As
    // integers below p, these are the Montgomery limbs of the elements
    // R'^2 / R^2 = 2^(2k - 512) and 1.
    let c_in = B::splat(
        &F::from(2)
            .pow_vartime([u64::from(2 * B::RADIX_BITS - 512)])
            .limbs(),
    );
    let c_out = B::splat(&F::ONE.limbs());

    let mul = |a: &[B::Vector; G], b: &[B::Vector; G]| -> [B::Vector; G] {
        core::array::from_fn(|g| B::mul::<F>(&a[g], &b[g]))
    };
    // Square the G vectors in turn on every round, so that their dependency
    // chains interleave.
    let sqr_n = |a: &[B::Vector; G], n: u32| -> [B::Vector; G] {
        let mut t = *a;
        for _ in 0..n {
            for v in t.iter_mut() {
                *v = B::square::<F>(v);
            }
        }
        t
    };

    let limbs: [Limbs; N] = core::array::from_fn(|k| u[k].limbs());
    let x: [B::Vector; G] =
        core::array::from_fn(|g| B::mul::<F>(&B::pack(&limbs[g * lanes..(g + 1) * lanes]), &c_in));

    let x2 = sqr_n(&x, 1);
    let x3 = mul(&x2, &x);
    let x7 = mul(&sqr_n(&x3, 1), &x);
    let x9 = mul(&x7, &x2);
    let x11 = mul(&x9, &x2);
    let x13 = mul(&x11, &x2);
    let mut acc = x;
    for &(n, e) in F::SQRT_CHAIN.steps {
        let by = match e {
            1 => &x,
            3 => &x3,
            7 => &x7,
            9 => &x9,
            11 => &x11,
            13 => &x13,
            _ => unreachable!("addition-chain step multiplies by an unsupported power"),
        };
        acc = mul(&sqr_n(&acc, n), by);
    }
    let v = sqr_n(&acc, F::SQRT_CHAIN.final_squarings);

    let uv = mul(&x, &v);
    let x3 = mul(&uv, &v);
    let x2 = sqr_n(&x3, SQRT_TABLE_DIGIT_BITS);
    let x1 = sqr_n(&x2, SQRT_TABLE_DIGIT_BITS);
    let x0 = sqr_n(&x1, SQRT_TABLE_DIGIT_BITS);

    [uv, x0, x1, x2, x3].map(|values| {
        let mut out: [Limbs; N] = [[0; 4]; N];
        for (g, value) in values.iter().enumerate() {
            B::unpack(
                &B::mul::<F>(value, &c_out),
                &mut out[g * lanes..(g + 1) * lanes],
            );
        }
        out.map(F::from_limbs_lazy)
    })
}
