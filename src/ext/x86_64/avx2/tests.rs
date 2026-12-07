//! Helpers shared by the tests of the operations: the inputs that stress the
//! arithmetic at the limits of its documented bounds (anywhere below `2p`,
//! including the limb pattern that maximizes every column sum, which random
//! inputs essentially never produce), the strategies that draw such inputs and
//! lane permutations for the property tests, and the check of a vector result.

use core::arch::x86_64::*;
use ff::Field;
use proptest::prelude::*;
use std::{vec, vec::Vec};
use subtle::ConstantTimeEq;

use super::lanes::{BITS, L, MASK, V, unpack};

pub(super) const P_PALLAS: [u64; 4] = [0x992d30ed00000001, 0x224698fc094cf91b, 0, 1 << 62];
pub(super) const P_VESTA: [u64; 4] = [0x8c46eb2100000001, 0x224698fc0994a8dd, 0, 1 << 62];

pub(super) fn add(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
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

pub(super) fn sub(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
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

pub(super) fn lt(a: &[u64; 4], b: &[u64; 4]) -> bool {
    (0..4)
        .rev()
        .find(|&i| a[i] != b[i])
        .is_some_and(|i| a[i] < b[i])
}

pub(super) fn pow2(k: usize) -> [u64; 4] {
    let mut out = [0; 4];
    out[k / 64] = 1 << (k % 64);
    out
}

/// Integers below `2p` that stress the column sums and the `2p` bound.
pub(super) fn edge_values(p: &[u64; 4]) -> Vec<[u64; 4]> {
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
pub(super) fn raw_limbs(v: &V) -> [[u64; 4]; L] {
    let mut out = [[0u64; 4]; L];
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
pub(super) fn check<F: Field + ConstantTimeEq>(
    out: &V,
    expected: &[F; 4],
    p: &[u64; 4],
    int: impl Fn([u64; 4]) -> F,
) {
    let two_p = add(p, p);
    let raw = raw_limbs(out);
    for lane in 0..4 {
        for (i, limb) in raw.iter().enumerate() {
            let bound = if i + 1 < L { 1 << BITS } else { 1 << 23 };
            assert!(limb[lane] < bound, "limb {i} out of range");
        }
    }
    let ints = unpack(out);
    for lane in 0..4 {
        assert!(lt(&ints[lane], &two_p), "result not below 2p");
        assert!(bool::from(int(ints[lane]).ct_eq(&expected[lane])));
    }
}

/// The edge values of `p` in vectors of four, the last one padded by repetition.
pub(super) fn edge_vectors(p: &[u64; 4]) -> Vec<[[u64; 4]; 4]> {
    edge_values(p)
        .chunks(4)
        .map(|c| core::array::from_fn(|k| c[k % c.len()]))
        .collect()
}

/// The integer whose radix-2^29 limbs are `low` (limbs 0 to 7) and `top` (limb 8).
fn from_limbs29(low: &[u64; 8], top: u64) -> [u64; 4] {
    let mut out = [0u64; 4];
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
pub(super) fn below_2p(p: [u64; 4]) -> BoxedStrategy<[u64; 4]> {
    let two_p = add(&p, &p);
    // Every candidate is below 4p, so one subtraction brings it below 2p.
    let fold = move |x: [u64; 4]| if lt(&x, &two_p) { x } else { sub(&x, &two_p) };
    let limb = prop_oneof![Just(0), Just(1), Just(MASK - 1), Just(MASK), 0..=MASK];
    let top = prop_oneof![
        Just(0),
        Just(1 << 22),
        Just((1 << 23) - 1),
        Just(1 << 23),
        0..=1u64 << 23
    ];
    prop_oneof![
        any::<[u64; 4]>().prop_map(fold),
        (proptest::array::uniform8(limb), top)
            .prop_map(move |(low, top)| fold(from_limbs29(&low, top))),
        proptest::sample::select(edge_values(&p)),
    ]
    .boxed()
}

/// Vectors of four integers below `2p`.
pub(super) fn vector_below_2p(p: [u64; 4]) -> impl Strategy<Value = [[u64; 4]; 4]> {
    proptest::array::uniform4(below_2p(p))
}

/// Permutations of the four lanes.
pub(super) fn lane_permutation() -> impl Strategy<Value = [usize; 4]> {
    Just(vec![0, 1, 2, 3])
        .prop_shuffle()
        .prop_map(|p| [p[0], p[1], p[2], p[3]])
}

/// The lanes of `x` reordered by `perm`: lane `k` of the result is lane
/// `perm[k]` of `x`.
pub(super) fn permute<T: Copy>(x: &[T; 4], perm: &[usize; 4]) -> [T; 4] {
    core::array::from_fn(|k| x[perm[k]])
}
