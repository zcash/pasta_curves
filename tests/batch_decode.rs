#![cfg(feature = "alloc")]

use ff::{Field, PrimeField};
use group::{Curve, Group};
use pasta_curves::{arithmetic::CurveAffine, pallas, vesta};
use proptest::prelude::*;
use rand::{Rng, SeedableRng};
use rand_xorshift::XorShiftRng;

fn check<C>()
where
    C: CurveAffine<Repr = [u8; 32]>,
{
    let mut rng = XorShiftRng::from_seed([19; 16]);
    let mut encodings = vec![[0; 32], [255; 32]];
    let mut signed_zero = [0; 32];
    signed_zero[31] = 128;
    encodings.push(signed_zero);
    let max_canonical = (-C::Base::ONE).to_repr();
    let mut boundary: [u8; 32] = max_canonical.as_ref().try_into().unwrap();
    // Both Pasta moduli end in 0x01, so these low-byte increments cannot carry.
    assert_eq!(boundary[0], 0);
    for _ in 0..3 {
        encodings.push(boundary);
        let mut signed = boundary;
        signed[31] |= 128;
        encodings.push(signed);
        boundary[0] += 1;
    }
    for _ in 0..257 {
        encodings.push(C::CurveExt::random(&mut rng).to_affine().to_bytes());
        let mut bytes = [0u8; 32];
        rng.fill_bytes(&mut bytes);
        encodings.push(bytes);
    }
    // Every tail width, identity, noncanonical x, nonsquare x and both sign bits.
    for len in 0..=encodings.len() {
        let actual = C::batch_decode_vartime(&encodings[..len]);
        let expected = encodings[..len]
            .iter()
            .map(|bytes| Option::<C>::from(C::from_bytes(bytes)))
            .collect::<Vec<_>>();
        assert_eq!(actual, expected, "batch length {len}");
    }
}

#[test]
fn batch_decode_matches_scalar_pallas_and_vesta() {
    check::<pallas::Affine>();
    check::<vesta::Affine>();
}

/// Encodings that reach every decoding outcome: valid points of either sign,
/// random bytes (mostly noncanonical or nonsquare x), the identity and its
/// signed twin, all ones, and the largest canonical x and the two above it,
/// with either sign.
fn encoding<C>() -> BoxedStrategy<[u8; 32]>
where
    C: CurveAffine<Repr = [u8; 32]>,
{
    let mut specials = vec![[0; 32], [255; 32]];
    let mut signed_zero = [0; 32];
    signed_zero[31] = 128;
    specials.push(signed_zero);
    let max_canonical = (-C::Base::ONE).to_repr();
    let mut boundary: [u8; 32] = max_canonical.as_ref().try_into().unwrap();
    for _ in 0..3 {
        specials.push(boundary);
        let mut signed = boundary;
        signed[31] |= 128;
        specials.push(signed);
        // Both Pasta moduli end in 0x01, so these low-byte increments cannot carry.
        boundary[0] += 1;
    }
    prop_oneof![
        any::<[u8; 16]>().prop_map(|mut seed| {
            // XorShift needs a nonzero seed.
            seed[0] |= 1;
            C::CurveExt::random(&mut XorShiftRng::from_seed(seed))
                .to_affine()
                .to_bytes()
        }),
        any::<[u8; 32]>(),
        proptest::sample::select(specials),
    ]
    .boxed()
}

/// Each encoding of a batch decodes as `from_bytes` decodes it alone.
fn matches_from_bytes<C>(encodings: Vec<[u8; 32]>)
where
    C: CurveAffine<Repr = [u8; 32]>,
{
    let expected: Vec<Option<C>> = encodings
        .iter()
        .map(|bytes| Option::<C>::from(C::from_bytes(bytes)))
        .collect();
    assert_eq!(C::batch_decode_vartime(&encodings), expected);
}

/// Batches decode independently: decoding `a` followed by `b` gives the
/// results for `a` followed by those for `b`. Up to 19 encodings each, so the
/// concatenation crosses the decoder's chunk boundaries and every remainder
/// size it pads, on both sides.
fn concatenation<C>(a: Vec<[u8; 32]>, b: Vec<[u8; 32]>)
where
    C: CurveAffine<Repr = [u8; 32]>,
{
    let ab: Vec<[u8; 32]> = a.iter().chain(&b).copied().collect();
    let mut expected = C::batch_decode_vartime(&a);
    expected.extend(C::batch_decode_vartime(&b));
    assert_eq!(C::batch_decode_vartime(&ab), expected);
}

proptest! {
    #[test]
    fn batch_decode_matches_from_bytes_pallas(
        encodings in proptest::collection::vec(encoding::<pallas::Affine>(), 0..40),
    ) {
        matches_from_bytes::<pallas::Affine>(encodings);
    }

    #[test]
    fn batch_decode_matches_from_bytes_vesta(
        encodings in proptest::collection::vec(encoding::<vesta::Affine>(), 0..40),
    ) {
        matches_from_bytes::<vesta::Affine>(encodings);
    }

    #[test]
    fn batch_decode_concatenates_pallas(
        a in proptest::collection::vec(encoding::<pallas::Affine>(), 0..20),
        b in proptest::collection::vec(encoding::<pallas::Affine>(), 0..20),
    ) {
        concatenation::<pallas::Affine>(a, b);
    }

    #[test]
    fn batch_decode_concatenates_vesta(
        a in proptest::collection::vec(encoding::<vesta::Affine>(), 0..20),
        b in proptest::collection::vec(encoding::<vesta::Affine>(), 0..20),
    ) {
        concatenation::<vesta::Affine>(a, b);
    }
}
