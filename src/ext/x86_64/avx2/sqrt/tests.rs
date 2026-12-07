use ff::Field;
use std::vec::Vec;
use subtle::ConstantTimeEq;

use proptest::prelude::*;

use super::super::lanes::LANES;
use super::super::tests::{P_PALLAS, P_VESTA, below_2p, edge_values, lt};
use crate::arithmetic::{SQRT_TABLE_DIGIT_BITS, SqrtTableHelpers};
use crate::ext::PastaField;
use crate::limbs::Limbs;

macro_rules! sqrt_tests {
    ($name:ident, $field:ty, $p:expr) => {
        #[test]
        fn $name() {
            type F = $field;
            const P: Limbs = $p;
            let edges = edge_values(&P);

            // Any value below 2p is normalized to its canonical residue.
            let r_inv = F::from(2).pow_vartime([256]).invert().unwrap();
            for &value in &edges {
                let canonical = F::from_limbs_lazy(value);
                assert!(lt(&canonical.limbs(), &P));
                assert_eq!(canonical, F::from_raw(value) * r_inv);
            }

            // The chain runs on AVX2 for one and two vectors, and not otherwise.
            assert!(crate::ext::sqrt_chain(&[F::ONE; 2 * LANES]).is_some());
            assert!(crate::ext::sqrt_chain(&[F::ONE; LANES]).is_some());
            assert!(crate::ext::sqrt_chain(&[F::ONE; LANES - 1]).is_none());

            // The square roots against the scalar ones, on extreme canonical
            // Montgomery limbs, in two vectors and in one.
            let canonical: Vec<Limbs> = edges.into_iter().filter(|x| lt(x, &P)).collect();
            for us in canonical.chunks(2 * LANES) {
                let u: [F; 2 * LANES] =
                    core::array::from_fn(|k| F::from_limbs_lazy(us[k % us.len()]));
                let one_vector: [F; LANES] = core::array::from_fn(|k| u[k]);
                let got = F::sqrt_alt_lanes(&u)
                    .into_iter()
                    .chain(F::sqrt_alt_lanes(&one_vector));
                for (u, (is_square, root)) in u.iter().chain(&one_vector).zip(got) {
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

/// Field elements: uniform ones, and ones whose Montgomery limbs are any
/// value below `2p` once normalized, which reaches the limbs near `p`.
fn element<F>(p: Limbs, from_u512: fn([u64; 8]) -> F) -> BoxedStrategy<F>
where
    F: PastaField,
{
    prop_oneof![
        any::<[u64; 8]>().prop_map(from_u512),
        below_2p(p).prop_map(F::from_limbs_lazy),
    ]
    .boxed()
}

/// The square-root exponentiation of `K` elements on AVX2 gives exactly the
/// scalar chain's `[uv, x0, x1, x2, x3]`.
fn chain_matches_scalar<F, const K: usize>(u: [F; K])
where
    F: PastaField + SqrtTableHelpers,
{
    let sqr_n = |x: F, n: u32| (0..n).fold(x, |x, _| x.square());
    let expected: [[F; K]; 5] = {
        let v = u.map(|u| u.pow_by_t_minus1_over2());
        let uv: [F; K] = core::array::from_fn(|k| u[k] * v[k]);
        let x3: [F; K] = core::array::from_fn(|k| uv[k] * v[k]);
        let x2 = x3.map(|x| sqr_n(x, SQRT_TABLE_DIGIT_BITS));
        let x1 = x2.map(|x| sqr_n(x, SQRT_TABLE_DIGIT_BITS));
        let x0 = x1.map(|x| sqr_n(x, SQRT_TABLE_DIGIT_BITS));
        [uv, x0, x1, x2, x3]
    };
    assert_eq!(crate::ext::sqrt_chain(&u), Some(expected));
}

proptest! {
    #[test]
    fn pallas_base_chain_random(
        u in proptest::array::uniform8(element(P_PALLAS, crate::Fp::from_u512)),
    ) {
        chain_matches_scalar(u);
        chain_matches_scalar::<_, LANES>(core::array::from_fn(|k| u[k]));
    }

    #[test]
    fn vesta_base_chain_random(
        u in proptest::array::uniform8(element(P_VESTA, crate::Fq::from_u512)),
    ) {
        chain_matches_scalar(u);
        chain_matches_scalar::<_, LANES>(core::array::from_fn(|k| u[k]));
    }
}
