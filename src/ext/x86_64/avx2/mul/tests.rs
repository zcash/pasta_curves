use ff::Field;

use super::super::lanes::pack;
use super::super::tests::{P_PALLAS, P_VESTA, check, edge_vectors};
use super::mul;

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
                    let m = mul::<{ P[0] }, { P[1] }, { P[2] }, { P[3] }>(&va, &pack(b));
                    let expected = core::array::from_fn(|k| int(a[k]) * int(b[k]) * r_prime_inv);
                    check(&m, &expected, &P, int);
                }
            }
        }
    };
}

mul_tests!(pallas_base_edges, crate::Fp, P_PALLAS);
mul_tests!(vesta_base_edges, crate::Fq, P_VESTA);
