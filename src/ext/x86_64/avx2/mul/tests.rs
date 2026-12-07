use ff::Field;
use subtle::ConstantTimeEq;

use super::super::lanes::pack;
use super::super::tests::{P_PALLAS, P_VESTA, check, edge_vectors, vector_below_2p};
use super::mul;
use crate::ext::PastaField;

macro_rules! mul_tests {
    ($name:ident, $field:ty, $p:expr) => {
        #[test]
        fn $name() {
            type F = $field;
            const P: [u64; 4] = $p;
            // Interprets an integer below 2p as an R'-domain residue, as the
            // arithmetic does.
            let int = |x: [u64; 4]| F::from_raw(x);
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
fn mul_law<F: PastaField + ConstantTimeEq>(
    p: &[u64; 4],
    int: fn([u64; 4]) -> F,
    a: [[u64; 4]; 4],
    b: [[u64; 4]; 4],
) {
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
