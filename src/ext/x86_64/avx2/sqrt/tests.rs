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

            // The whole chain against the scalar square root, on extreme
            // canonical Montgomery limbs.
            let canonical: Vec<[u64; 4]> = edges.into_iter().filter(|x| lt(x, &P)).collect();
            for us in canonical.chunks(8) {
                let u: [F; 8] = core::array::from_fn(|k| F::from_limbs_lazy(us[k % us.len()]));
                let got = F::sqrt_alt_avx2::<2, 8>(&u);
                let portable = F::sqrt_alt_lanes(&u);
                for (index, (u, (is_square, root))) in u.iter().zip(got).enumerate() {
                    let (want_square, want_root) = u.sqrt_alt();
                    assert_eq!(bool::from(is_square), bool::from(want_square));
                    assert!(bool::from(root.ct_eq(&want_root)));
                    assert_eq!(bool::from(portable[index].0), bool::from(want_square));
                    assert!(bool::from(portable[index].1.ct_eq(&want_root)));
                }
            }
        }
    };
}

sqrt_tests!(pallas_base_edges, crate::Fp, P_PALLAS);
sqrt_tests!(vesta_base_edges, crate::Fq, P_VESTA);
