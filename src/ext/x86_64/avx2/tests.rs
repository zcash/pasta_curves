//! Helpers shared by the tests of the operations: the inputs that stress the
//! arithmetic at the limits of its documented bounds (anywhere below `2p`,
//! including the limb pattern that maximizes every column sum, which random
//! inputs essentially never produce), the strategies that draw such inputs and
//! lane permutations for the property tests, and the check of a vector result.
//! The tests here establish the module's documented bounds for every input, by
//! computing the worst cases.

use core::arch::x86_64::*;
use ff::Field;
use proptest::prelude::*;
use std::{vec, vec::Vec};
use subtle::ConstantTimeEq;

use super::lanes::{BITS, L, LANES, MASK, V, pasta_limbs29, to29, unpack};
use crate::limbs::Limbs;

pub(super) const P_PALLAS: Limbs = [0x992d30ed00000001, 0x224698fc094cf91b, 0, 1 << 62];
pub(super) const P_VESTA: Limbs = [0x8c46eb2100000001, 0x224698fc0994a8dd, 0, 1 << 62];

pub(super) fn add(a: &Limbs, b: &Limbs) -> Limbs {
    let mut out = [0; 4];
    let mut carry = 0u128;
    for i in 0..4 {
        let t = a[i] as u128 + b[i] as u128 + carry;
        out[i] = t as u64;
        carry = t >> 64;
    }
    assert_eq!(carry, 0);
    out
}

pub(super) fn sub(a: &Limbs, b: &Limbs) -> Limbs {
    let mut out = [0; 4];
    let mut borrow = 0i128;
    for i in 0..4 {
        let t = a[i] as i128 - b[i] as i128 - borrow;
        out[i] = t as u64;
        borrow = (t < 0) as i128;
    }
    assert_eq!(borrow, 0);
    out
}

pub(super) fn lt(a: &Limbs, b: &Limbs) -> bool {
    (0..4)
        .rev()
        .find(|&i| a[i] != b[i])
        .is_some_and(|i| a[i] < b[i])
}

pub(super) fn pow2(k: usize) -> Limbs {
    let mut out = [0; 4];
    out[k / 64] = 1 << (k % 64);
    out
}

/// Integers below `2p` that stress the column sums and the `2p` bound.
pub(super) fn edge_values(p: &Limbs) -> Vec<Limbs> {
    let one = [1, 0, 0, 0];
    let two_p = add(p, p);
    let mut v = vec![
        [0; 4],
        one,
        sub(p, &one),
        *p,
        add(p, &one),
        sub(&two_p, &one),
        sub(&two_p, &[2, 0, 0, 0]),
    ];
    // Limbs 0 to 7 all at 2^29 - 1 under each top limb up to the largest
    // that stays below 2p: the maximal column sums.
    let low_ones = sub(&pow2(232), &one);
    for top in [0u64, 1, (1 << 22) - 1, 1 << 22, (1 << 23) - 1] {
        let x = add(&low_ones, &[0, 0, 0, top << 40]);
        if lt(&x, &two_p) {
            v.push(x);
        }
    }
    for k in (0..255).step_by(17) {
        if lt(&pow2(k), p) {
            v.push(sub(&two_p, &add(&pow2(k), &one)));
            v.push(sub(p, &pow2(k)));
        }
    }
    v
}

/// The radix-2^29 limbs of `v`, unnormalized as `mul` and `sqr` leave them.
pub(super) fn raw_limbs(v: &V) -> [[u64; LANES]; L] {
    let mut out = [[0u64; LANES]; L];
    for (dst, src) in out.iter_mut().zip(&v.0) {
        // SAFETY: AVX2 is enabled for the whole build; this stores exactly the 32 bytes of
        // `dst`.
        unsafe { _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, *src) };
    }
    out
}

/// Checks a `mul` or `sqr` result: every limb within its bound, every lane
/// below `2p`, and each lane equal to `expected` once read as an `R'`-domain
/// residue by `int`.
pub(super) fn check<F, I>(out: &V, expected: &[F; LANES], p: &Limbs, int: I)
where
    F: Field + ConstantTimeEq,
    I: Fn(Limbs) -> F,
{
    let two_p = add(p, p);
    let raw = raw_limbs(out);
    for lane in 0..LANES {
        for (i, limb) in raw.iter().enumerate() {
            let bound = if i + 1 < L { 1 << BITS } else { 1 << 23 };
            assert!(limb[lane] < bound, "limb {i} out of range");
        }
    }
    let ints = unpack(out);
    for lane in 0..LANES {
        assert!(lt(&ints[lane], &two_p), "result not below 2p");
        assert!(bool::from(int(ints[lane]).ct_eq(&expected[lane])));
    }
}

/// The edge values of `p` in vectors of four, the last one padded by repetition.
pub(super) fn edge_vectors(p: &Limbs) -> Vec<[Limbs; LANES]> {
    edge_values(p)
        .chunks(4)
        .map(|c| core::array::from_fn(|k| c[k % c.len()]))
        .collect()
}

/// The integer whose radix-2^29 limbs are `low` (limbs 0 to 7) and `top` (limb 8).
fn from_limbs29(low: &[u64; 8], top: u64) -> Limbs {
    let mut out: Limbs = [0; 4];
    for (i, &limb) in low.iter().chain([&top]).enumerate() {
        let bit = i * BITS as usize;
        let (w, s) = (bit / 64, bit % 64);
        out[w] |= limb << s;
        if s + BITS as usize > 64 && w + 1 < 4 {
            out[w + 1] |= limb >> (64 - s);
        }
    }
    out
}

/// Integers below `2p`, the inputs `mul` and `sqr` accept: uniform ones, ones
/// built from extreme radix-2^29 limbs (which give the largest column sums),
/// and the edge values.
pub(super) fn below_2p(p: Limbs) -> BoxedStrategy<Limbs> {
    let two_p = add(&p, &p);
    // Every candidate is below 4p, so one subtraction brings it below 2p.
    let fold = move |x: Limbs| if lt(&x, &two_p) { x } else { sub(&x, &two_p) };
    let limb = prop_oneof![Just(0), Just(1), Just(MASK - 1), Just(MASK), 0..=MASK];
    let top = prop_oneof![
        Just(0),
        Just(1 << 22),
        Just((1 << 23) - 1),
        Just(1 << 23),
        0..=1u64 << 23
    ];
    prop_oneof![
        any::<Limbs>().prop_map(fold),
        (proptest::array::uniform8(limb), top)
            .prop_map(move |(low, top)| fold(from_limbs29(&low, top))),
        proptest::sample::select(edge_values(&p)),
    ]
    .boxed()
}

/// Vectors of four integers below `2p`.
pub(super) fn vector_below_2p(p: Limbs) -> impl Strategy<Value = [Limbs; LANES]> {
    proptest::array::uniform4(below_2p(p))
}

/// Permutations of the lanes.
pub(super) fn lane_permutation() -> impl Strategy<Value = [usize; LANES]> {
    Just((0..LANES).collect::<Vec<_>>())
        .prop_shuffle()
        .prop_map(|p| core::array::from_fn(|k| p[k]))
}

/// The lanes of `x` reordered by `perm`: lane `k` of the result is lane
/// `perm[k]` of `x`.
pub(super) fn permute<T>(x: &[T; LANES], perm: &[usize; LANES]) -> [T; LANES]
where
    T: Copy,
{
    core::array::from_fn(|k| x[perm[k]])
}

/// The largest radix-2^29 limbs of an input below `2p`: limbs 0 to 7 below
/// 2^29, and limb 8 at most that of `2p - 1`.
fn max_input_limbs(p: &Limbs) -> [u64; L] {
    let top = to29(&sub(&add(p, p), &[1, 0, 0, 0]))[L - 1];
    core::array::from_fn(|i| if i + 1 < L { MASK } else { top })
}

/// The largest sum that any column of a Montgomery product reaches, for two
/// inputs below `2p`: the products of the largest limbs, the reduction terms
/// of the largest digits against `p`'s limbs (the top one is the shift by
/// 22), the digit itself in the columns that compute one (`p`'s limb 0 is
/// 1), and the largest carry. `sqr` sums the same products, with the cross
/// ones doubled instead of added twice, so the bound covers it too.
fn max_column_sum(p: &Limbs) -> u128 {
    let a = max_input_limbs(p).map(u128::from);
    let p29 = pasta_limbs29(p).map(u128::from);
    let digit = u128::from(MASK);
    let (mut carry, mut worst) = (0u128, 0u128);
    for c in 0..2 * L - 1 {
        let pairs = |i: usize| c.checked_sub(i).filter(|&j| j < L).map(|j| (i, j));
        let mut col = carry;
        col += (0..L)
            .filter_map(pairs)
            .map(|(i, j)| a[i] * a[j])
            .sum::<u128>();
        col += (1..L)
            .filter_map(pairs)
            .map(|(j, _)| digit * p29[j])
            .sum::<u128>();
        if c < L {
            col += digit;
        }
        worst = worst.max(col);
        carry = col >> BITS;
    }
    worst
}

/// `k x` for a 256-bit `x`, as a 320-bit little-endian integer.
fn mul_small(x: &Limbs, k: u64) -> [u64; 5] {
    let mut out = [0; 5];
    let mut carry = 0u128;
    for i in 0..4 {
        let t = u128::from(x[i]) * u128::from(k) + carry;
        out[i] = t as u64;
        carry = t >> 64;
    }
    out[4] = carry as u64;
    out
}

/// `a <= b` for 320-bit little-endian integers.
fn le(a: &[u64; 5], b: &[u64; 5]) -> bool {
    (0..5)
        .rev()
        .find(|&i| a[i] != b[i])
        .is_none_or(|i| a[i] < b[i])
}

#[test]
fn column_sums_fit_in_64_bits() {
    for p in [P_PALLAS, P_VESTA] {
        assert!(max_column_sum(&p) < 1 << 64);
        // `vpmuludq` multiplies the low 32 bits of each lane: every input limb,
        // doubled in `sqr`, every digit and every limb of `p` must fit.
        assert!(max_input_limbs(&p).iter().all(|&limb| 2 * limb < 1 << 32));
        assert!(pasta_limbs29(&p).iter().all(|&limb| limb < 1 << 32));
    }
}

#[test]
fn montgomery_results_stay_below_1_04_p() {
    for p in [P_PALLAS, P_VESTA] {
        // A result is (t + Q p) / R' with t < 4p^2 and Q < R', so it is below
        // 4p^2 / R' + p, which is at most 1.04 p when 100 p <= R' = 2^261.
        let r_prime = [0, 0, 0, 0, 1 << (BITS as usize * L - 256)];
        let hundred_p = mul_small(&p, 100);
        assert!(le(&hundred_p, &r_prime));
        // 1.04 p < 2^255, as 104 p < 100 * 2^255 = 50 * 2^256: a result keeps
        // limb 8 below 2^23, the bound that the column sums assume for an
        // input, so the bounds hold again at every step of a chain.
        let hundred_four_p = mul_small(&p, 104);
        assert!(hundred_four_p[4] < 50);
        assert!(to29(&p)[L - 1] < 1 << 23);
    }
}

/// `pack` takes exactly one vector's worth of elements: a longer slice would
/// otherwise lose its extra elements without a trace.
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "one vector's worth of elements")]
fn pack_rejects_more_than_a_vector() {
    use crate::ext::Vectors;
    super::Avx2::pack(&[[0; 4]; LANES + 1]);
}
