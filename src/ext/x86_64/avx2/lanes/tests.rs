use proptest::prelude::*;
use std::{vec, vec::Vec};

use super::super::tests::{P_PALLAS, P_VESTA, edge_values, pow2, raw_limbs, sub};
use super::{BITS, L, LANES, pack, unpack};
use crate::limbs::Limbs;

/// `pack` splits any 256-bit integer into limbs that `unpack` accepts, limbs 0
/// to 7 below 2^29 and limb 8, the top 24 bits, below 2^24, and `unpack`
/// gives the integer back.
fn round_trip(x: [Limbs; LANES]) {
    let v = pack(&x);
    let top_bits = 256 - BITS as usize * (L - 1);
    for (i, lanes) in raw_limbs(&v).iter().enumerate() {
        let bound = if i + 1 < L { 1 << BITS } else { 1 << top_bits };
        assert!(
            lanes.iter().all(|&limb| limb < bound),
            "limb {i} out of range"
        );
    }
    assert_eq!(unpack(&v), x);
}

/// Zero, one and the largest 256-bit integer; 2^k and 2^k - 1 for every bit
/// position k, which puts a boundary on every limb and word edge; and the
/// moduli's edge values.
#[test]
fn round_trip_extremes() {
    let one = [1, 0, 0, 0];
    let mut values: Vec<Limbs> = vec![[0; 4], one, [u64::MAX; 4]];
    for k in 0..256 {
        values.push(pow2(k));
        values.push(sub(&pow2(k), &one));
    }
    values.extend(edge_values(&P_PALLAS));
    values.extend(edge_values(&P_VESTA));
    for chunk in values.chunks(LANES) {
        round_trip(core::array::from_fn(|k| chunk[k % chunk.len()]));
    }
}

proptest::proptest! {
    #[test]
    fn round_trip_random(x in any::<[Limbs; LANES]>()) {
        round_trip(x);
    }
}
