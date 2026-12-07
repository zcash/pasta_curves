use ff::Field;

use super::super::lanes::{LANES, pack};
use super::super::mul::mul;
use super::super::tests::{
    P_PALLAS, P_VESTA, check, edge_vectors, lane_permutation, permute, raw_limbs, vector_below_2p,
};
use super::sqr;
use crate::ext::PastaField;
use crate::limbs::Limbs;

macro_rules! square_tests {
    ($name:ident, $field:ty, $p:expr) => {
        #[test]
        fn $name() {
            type F = $field;
            const P: Limbs = $p;
            // Interprets an integer below 2p as an R'-domain residue, as the
            // arithmetic does.
            let int = |x: Limbs| F::from_raw(x);
            let r_prime_inv = F::from(2).pow_vartime([261]).invert().unwrap();
            for a in edge_vectors(&P) {
                let sq = sqr::<F>(&pack(&a));
                let expected = core::array::from_fn(|k| int(a[k]).square() * r_prime_inv);
                check(&sq, &expected, &P, int);
            }
        }
    };
}

square_tests!(pallas_base_edges, crate::Fp, P_PALLAS);
square_tests!(vesta_base_edges, crate::Fq, P_VESTA);

/// `sqr` reduces the same product as `mul` of a vector by itself, with the
/// same digits, so the two agree limb for limb, before any normalization: a
/// difference is a mistake in the doubled cross products that only `sqr` has.
fn square_is_mul<F>(a: [Limbs; LANES])
where
    F: PastaField,
{
    let va = pack(&a);
    assert_eq!(raw_limbs(&sqr::<F>(&va)), raw_limbs(&mul::<F>(&va, &va)));
}

proptest::proptest! {
    #[test]
    fn pallas_base_square_is_mul(a in vector_below_2p(P_PALLAS)) {
        square_is_mul::<crate::Fp>(a);
    }

    #[test]
    fn vesta_base_square_is_mul(a in vector_below_2p(P_VESTA)) {
        square_is_mul::<crate::Fq>(a);
    }
}

/// The lanes of `sqr` are independent: permuting the lanes of the input
/// permutes the lanes of the result, limb for limb.
fn square_lanes_independent<F>(a: [Limbs; LANES], perm: [usize; LANES])
where
    F: PastaField,
{
    let sq = raw_limbs(&sqr::<F>(&pack(&a)));
    let permuted = raw_limbs(&sqr::<F>(&pack(&permute(&a, &perm))));
    assert_eq!(permuted, sq.map(|limb| permute(&limb, &perm)));
}

proptest::proptest! {
    #[test]
    fn pallas_base_lanes_independent(a in vector_below_2p(P_PALLAS), perm in lane_permutation()) {
        square_lanes_independent::<crate::Fp>(a, perm);
    }

    #[test]
    fn vesta_base_lanes_independent(a in vector_below_2p(P_VESTA), perm in lane_permutation()) {
        square_lanes_independent::<crate::Fq>(a, perm);
    }
}
