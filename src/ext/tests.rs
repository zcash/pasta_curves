//! Tests of the dispatch to the extension in use, in every build, with or
//! without an extension.

use super::{LANES, PastaField, sqrt_chain};

/// `sqrt_chain` takes `K` elements exactly when an extension is in use and
/// they fill one or two of its vectors.
fn takes<F, const K: usize>()
where
    F: PastaField,
{
    let taken = sqrt_chain(&[F::ONE; K]).is_some();
    assert_eq!(
        taken,
        LANES > 1 && (K == LANES || K == 2 * LANES),
        "K = {K}"
    );
}

macro_rules! takes_each {
    ($field:ty; $($k:literal)*) => {
        $( takes::<$field, $k>(); )*
    };
}

#[test]
fn sqrt_chain_takes_one_or_two_vectors() {
    takes_each!(crate::Fp; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16);
    takes_each!(crate::Fq; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16);
}
