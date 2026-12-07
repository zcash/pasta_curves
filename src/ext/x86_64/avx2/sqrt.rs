//! The square-root exponentiation chain.

use super::lanes::{Lanes, pack, unpack};
use super::mul::{mul, mul_g};
use super::square::sqr_n;
use crate::arithmetic::SqrtTableHelpers;

/// The square-root exponentiation of `4G` field elements.
///
/// `u` holds canonical Montgomery limbs (`a * 2^256 mod p`). `steps` and
/// `final_squarings` describe the field's addition chain for `(t - 1) / 2`:
/// starting from `u`, each `(n, e)` squares `n` times and multiplies by
/// `u^e`, for `e` in {1, 3, 7, 9, 11, 13}. `c_in` is `2^266 mod p` and
/// `c_out` is `2^256 mod p`, as integers; they move values into and out of the
/// `R'` domain.
///
/// Returns, as Montgomery limbs below `2p`, `[uv, x0, x1, x2, x3]` where
/// `v = u^((t-1)/2)`, `x3 = uv * v`, and `x2`, `x1`, `x0` are `x3` squared 8,
/// 16 and 24 times: the inputs of the table-driven square-root finish.
pub(crate) fn sqrt_chain<
    const P0: u64,
    const P1: u64,
    const P2: u64,
    const P3: u64,
    const G: usize,
>(
    u: &Lanes<G>,
    c_in: &[u64; 4],
    c_out: &[u64; 4],
    steps: &[(u32, u32)],
    final_squarings: u32,
) -> [Lanes<G>; 5] {
    let c_in = pack(&[*c_in; 4]);
    let c_out = pack(&[*c_out; 4]);
    let mut x = [c_in; G];
    for (x, u) in x.iter_mut().zip(u) {
        *x = mul::<P0, P1, P2, P3>(&pack(u), &c_in);
    }

    let x2 = sqr_n::<P0, P1, P2, P3, G>(&x, 1);
    let x3 = mul_g::<P0, P1, P2, P3, G>(&x2, &x);
    let x7 = mul_g::<P0, P1, P2, P3, G>(&sqr_n::<P0, P1, P2, P3, G>(&x3, 1), &x);
    let x9 = mul_g::<P0, P1, P2, P3, G>(&x7, &x2);
    let x11 = mul_g::<P0, P1, P2, P3, G>(&x9, &x2);
    let x13 = mul_g::<P0, P1, P2, P3, G>(&x11, &x2);
    let mut acc = x;
    for &(n, e) in steps {
        let by = match e {
            1 => &x,
            3 => &x3,
            7 => &x7,
            9 => &x9,
            11 => &x11,
            13 => &x13,
            _ => unreachable!("addition-chain step multiplies by an unsupported power"),
        };
        acc = mul_g::<P0, P1, P2, P3, G>(&sqr_n::<P0, P1, P2, P3, G>(&acc, n), by);
    }
    let v = sqr_n::<P0, P1, P2, P3, G>(&acc, final_squarings);

    let uv = mul_g::<P0, P1, P2, P3, G>(&x, &v);
    let x3 = mul_g::<P0, P1, P2, P3, G>(&uv, &v);
    let x2 = sqr_n::<P0, P1, P2, P3, G>(&x3, 8);
    let x1 = sqr_n::<P0, P1, P2, P3, G>(&x2, 8);
    let x0 = sqr_n::<P0, P1, P2, P3, G>(&x1, 8);

    let mut out = [[[[0u64; 4]; 4]; G]; 5];
    for (out, values) in out.iter_mut().zip([&uv, &x0, &x1, &x2, &x3]) {
        for (out, value) in out.iter_mut().zip(values) {
            *out = unpack(&mul::<P0, P1, P2, P3>(value, &c_out));
        }
    }
    out
}

/// A Pasta field whose square-root exponentiation can run in [`sqrt_chain`].
pub(crate) trait Avx2Chain: SqrtTableHelpers {
    /// Canonical Montgomery limbs (`a * 2^256 mod p`).
    fn limbs(&self) -> [u64; 4];
    /// Builds an element from Montgomery limbs below `2p`.
    fn from_limbs_lazy(limbs: [u64; 4]) -> Self;
    /// [`sqrt_chain`] for this field's modulus and addition chain.
    fn sqrt_chain<const G: usize>(u: &Lanes<G>) -> [Lanes<G>; 5];
}

#[cfg(test)]
mod tests;
