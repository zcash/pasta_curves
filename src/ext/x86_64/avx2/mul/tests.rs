use ff::Field;
use subtle::ConstantTimeEq;

use super::super::lanes::{LANES, pack};
use super::super::tests::{
    P_PALLAS, P_VESTA, check, edge_vectors, lane_permutation, permute, raw_limbs, vector_below_2p,
};
use super::mul;
use crate::ext::PastaField;
use crate::limbs::Limbs;

macro_rules! mul_tests {
    ($name:ident, $field:ty, $p:expr) => {
        #[test]
        fn $name() {
            type F = $field;
            const P: Limbs = $p;
            // Interprets an integer below 2p as an R'-domain residue, as the
            // arithmetic does.
            let int = |x: Limbs| F::from_raw(x);
            let r_prime_inv = F::from(2).pow_vartime([261]).invert().unwrap();
            let edges = edge_vectors(&P);
            for a in &edges {
                let va = pack(a);
                for b in &edges {
                    let m = mul::<F>(&va, &pack(b));
                    let expected = core::array::from_fn(|k| int(a[k]) * int(b[k]) * r_prime_inv);
                    check(&m, &expected, &P, int);
                }
            }
        }
    };
}

mul_tests!(pallas_base_edges, crate::Fp, P_PALLAS);
mul_tests!(vesta_base_edges, crate::Fq, P_VESTA);

/// `mul` on one pair of vectors: each lane is the Montgomery product modulo `p`,
/// with every limb in its bound and the value below `2p`.
fn mul_law<F>(p: &Limbs, int: fn(Limbs) -> F, a: [Limbs; LANES], b: [Limbs; LANES])
where
    F: PastaField + ConstantTimeEq,
{
    let r_prime_inv = F::from(2).pow_vartime([261]).invert().unwrap();
    let m = mul::<F>(&pack(&a), &pack(&b));
    let expected = core::array::from_fn(|k| int(a[k]) * int(b[k]) * r_prime_inv);
    check(&m, &expected, p, int);
}

proptest::proptest! {
    #[test]
    fn pallas_base_random(a in vector_below_2p(P_PALLAS), b in vector_below_2p(P_PALLAS)) {
        mul_law(&P_PALLAS, crate::Fp::from_raw, a, b);
    }

    #[test]
    fn vesta_base_random(a in vector_below_2p(P_VESTA), b in vector_below_2p(P_VESTA)) {
        mul_law(&P_VESTA, crate::Fq::from_raw, a, b);
    }
}

/// The lanes of `mul` are independent: permuting the lanes of both inputs
/// permutes the lanes of the result, limb for limb.
fn mul_lanes_independent<F>(a: [Limbs; LANES], b: [Limbs; LANES], perm: [usize; LANES])
where
    F: PastaField,
{
    let m = raw_limbs(&mul::<F>(&pack(&a), &pack(&b)));
    let permuted = raw_limbs(&mul::<F>(
        &pack(&permute(&a, &perm)),
        &pack(&permute(&b, &perm)),
    ));
    assert_eq!(permuted, m.map(|limb| permute(&limb, &perm)));
}

proptest::proptest! {
    #[test]
    fn pallas_base_lanes_independent(
        a in vector_below_2p(P_PALLAS),
        b in vector_below_2p(P_PALLAS),
        perm in lane_permutation(),
    ) {
        mul_lanes_independent::<crate::Fp>(a, b, perm);
    }

    #[test]
    fn vesta_base_lanes_independent(
        a in vector_below_2p(P_VESTA),
        b in vector_below_2p(P_VESTA),
        perm in lane_permutation(),
    ) {
        mul_lanes_independent::<crate::Fq>(a, b, perm);
    }
}
