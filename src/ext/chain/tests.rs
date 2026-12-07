use super::{Chain, FP, FQ};
use crate::limbs::Limbs;

/// `2 * a` on 256-bit little-endian integers, which must not overflow.
fn double(a: Limbs) -> Limbs {
    assert_eq!(a[3] >> 63, 0, "the exponent overflows");
    core::array::from_fn(|i| (a[i] << 1) | if i > 0 { a[i - 1] >> 63 } else { 0 })
}

/// `a + k` on 256-bit little-endian integers, which must not overflow.
fn add_small(a: Limbs, k: u64) -> Limbs {
    let mut out = a;
    let mut carry = k;
    for limb in out.iter_mut() {
        let (sum, overflow) = limb.overflowing_add(carry);
        *limb = sum;
        carry = overflow.into();
    }
    assert_eq!(carry, 0, "the exponent overflows");
    out
}

/// The exponent that `chain` computes: each squaring doubles it, and each
/// product by `u^k` adds `k`.
fn exponent(chain: &Chain) -> Limbs {
    let mut e = [1, 0, 0, 0];
    for &(n, k) in chain.steps {
        assert!([1, 3, 7, 9, 11, 13].contains(&k), "unsupported power {k}");
        e = add_small((0..n).fold(e, |e, _| double(e)), k.into());
    }
    (0..chain.final_squarings).fold(e, |e, _| double(e))
}

/// `(t - 1) / 2`, where `p - 1 = 2^32 t`: the 256-bit `p >> 33`, since `p` is
/// `1 mod 2^32` and `t` is odd.
fn t_minus1_over2(p: Limbs) -> Limbs {
    assert_eq!(
        p[0] & 0x1_ffff_ffff,
        0x1_0000_0001,
        "p - 1 is not 2^32 times an odd t"
    );
    core::array::from_fn(|i| (p[i] >> 33) | if i < 3 { p[i + 1] << 31 } else { 0 })
}

#[test]
fn chains_compute_t_minus1_over2() {
    assert_eq!(
        exponent(&FP),
        t_minus1_over2(crate::fields::fp::MODULUS.0),
        "Fp"
    );
    assert_eq!(
        exponent(&FQ),
        t_minus1_over2(crate::fields::fq::MODULUS.0),
        "Fq"
    );
}
