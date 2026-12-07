use ff::Field;
use std::vec::Vec;
use subtle::ConstantTimeEq;

use super::super::tests::{P_PALLAS, P_VESTA, edge_values, lt};
use crate::ext::PastaField;

macro_rules! sqrt_tests {
    ($name:ident, $field:ty, $p:expr) => {
        #[test]
        fn $name() {
            type F = $field;
            const P: [u64; 4] = $p;
            let edges = edge_values(&P);

            // Any value below 2p is normalized to its canonical residue.
            let r_inv = F::from(2).pow_vartime([256]).invert().unwrap();
            for &value in &edges {
                let canonical = F::from_limbs_lazy(value);
                assert!(lt(&canonical.limbs(), &P));
                assert_eq!(canonical, F::from_raw(value) * r_inv);
            }

            // The chain runs on AVX2 for one and two vectors, and not otherwise.
            let u = [F::ONE; 8];
            assert!(crate::ext::sqrt_chain(&u).is_some());
            assert!(crate::ext::sqrt_chain::<F, 4>(&[F::ONE; 4]).is_some());
            assert!(crate::ext::sqrt_chain::<F, 3>(&[F::ONE; 3]).is_none());

            // The square roots against the scalar ones, on extreme canonical
            // Montgomery limbs, in two vectors and in one.
            let canonical: Vec<[u64; 4]> = edges.into_iter().filter(|x| lt(x, &P)).collect();
            for us in canonical.chunks(8) {
                let u: [F; 8] = core::array::from_fn(|k| F::from_limbs_lazy(us[k % us.len()]));
                let four: [F; 4] = core::array::from_fn(|k| u[k]);
                let got = F::sqrt_alt_lanes(&u)
                    .into_iter()
                    .chain(F::sqrt_alt_lanes(&four));
                for (u, (is_square, root)) in u.iter().chain(&four).zip(got) {
                    let (want_square, want_root) = u.sqrt_alt();
                    assert_eq!(bool::from(is_square), bool::from(want_square));
                    assert!(bool::from(root.ct_eq(&want_root)));
                }
            }
        }
    };
}

sqrt_tests!(pallas_base_edges, crate::Fp, P_PALLAS);
sqrt_tests!(vesta_base_edges, crate::Fq, P_VESTA);
