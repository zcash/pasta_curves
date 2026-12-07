//! Benchmarks for decoding compressed points: `batch_decode_vartime`, against
//! `from_bytes` on each encoding alone, at batch sizes that reach each of the
//! batch decoder's paths. On a build with a vector extension (for AVX2,
//! `-C target-feature=+avx2`), sizes from 3 reach the extension's square roots;
//! `from_bytes` never does, so it is the comparison's control.

use criterion::{BenchmarkId, Criterion, Throughput, black_box, criterion_group, criterion_main};
use group::{Curve, Group};
use pasta_curves::arithmetic::CurveAffine;
use pasta_curves::{pallas, vesta};
use rand::SeedableRng;
use rand_xorshift::XorShiftRng;

/// 1 and 2 stay scalar; 3 is padded to one vector of 4, 4 is one vector, 5 and
/// 7 are padded to two, 8 is two; the rest measure throughput.
const SIZES: &[usize] = &[1, 2, 3, 4, 5, 7, 8, 16, 256, 4096];

fn decode<C>(c: &mut Criterion, name: &str)
where
    C: CurveAffine<Repr = [u8; 32]>,
{
    let mut rng = XorShiftRng::from_seed([0x5a; 16]);
    let all: Vec<[u8; 32]> = (0..*SIZES.last().unwrap())
        .map(|_| C::CurveExt::random(&mut rng).to_affine().to_bytes())
        .collect();
    let mut group = c.benchmark_group(format!("decode/{name}"));
    for &n in SIZES {
        let encodings = &all[..n];
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(
            BenchmarkId::new("batch_decode_vartime", n),
            encodings,
            |b, e| b.iter(|| C::batch_decode_vartime(black_box(e))),
        );
        group.bench_with_input(BenchmarkId::new("from_bytes", n), encodings, |b, e| {
            b.iter(|| {
                black_box(e)
                    .iter()
                    .map(|bytes| Option::<C>::from(C::from_bytes(bytes)))
                    .collect::<Vec<_>>()
            })
        });
    }
    group.finish();
}

fn benches(c: &mut Criterion) {
    decode::<pallas::Affine>(c, "Pallas");
    decode::<vesta::Affine>(c, "Vesta");
}

criterion_group!(decode_benches, benches);
criterion_main!(decode_benches);
