//! The representation: four field elements per vector, in radix 2^29.

use core::arch::x86_64::*;

use crate::limbs::Limbs;

/// Field elements per vector: AVX2's 256-bit registers hold four 64-bit
/// lanes.
pub(super) const LANES: usize = 4;
pub(super) const L: usize = 9;
pub(super) const BITS: i32 = 29;
pub(super) const MASK: u64 = (1 << BITS) - 1;

/// Four field elements, limb-major.
#[derive(Clone, Copy)]
pub(crate) struct V(pub(super) [__m256i; L]);

/// Converts a little-endian 256-bit integer to radix 2^29.
pub(super) const fn to29(x: &Limbs) -> [u64; L] {
    let mut out = [0u64; L];
    let mut i = 0;
    while i < L {
        let bit = i * BITS as usize;
        let (w, s) = (bit / 64, bit % 64);
        let mut v = x[w] >> s;
        if s + BITS as usize > 64 && w + 1 < 4 {
            v |= x[w + 1] << (64 - s);
        }
        out[i] = v & MASK;
        i += 1;
    }
    out
}

/// Converts a Pasta modulus to radix 2^29, checking the sparse shape that `mul` and `sqr`
/// assume.
pub(super) const fn pasta_limbs29(p: &Limbs) -> [u64; L] {
    let l = to29(p);
    assert!(l[0] == 1 && l[5] == 0 && l[6] == 0 && l[7] == 0 && l[8] == 1 << 22);
    l
}

/// Packs one vector of little-endian 256-bit integers, each below `2p` (the
/// inputs that `mul` and `sqr` accept).
#[inline]
pub(super) fn pack(x: &[Limbs; LANES]) -> V {
    // SAFETY: AVX2 is enabled for the whole build, as this module requires; lane
    // bounds are documented above.
    unsafe {
        let l = [to29(&x[0]), to29(&x[1]), to29(&x[2]), to29(&x[3])];
        let mut v = [_mm256_setzero_si256(); L];
        for (i, limb) in v.iter_mut().enumerate() {
            *limb = _mm256_set_epi64x(
                l[3][i] as i64,
                l[2][i] as i64,
                l[1][i] as i64,
                l[0][i] as i64,
            );
        }
        V(v)
    }
}

/// Unpacks four integers; limbs 0 to 7 must be below 2^29 (as `pack`, `mul`
/// and `sqr` leave them).
#[inline]
pub(super) fn unpack(v: &V) -> [Limbs; LANES] {
    let mut limbs = [[0u64; LANES]; L];
    for (dst, src) in limbs.iter_mut().zip(&v.0) {
        // SAFETY: AVX2 is enabled for the whole build, as this module requires; this
        // stores exactly the 32 bytes of the `[u64; LANES]` behind `dst`.
        unsafe { _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, *src) };
    }
    let mut out: [Limbs; LANES] = [[0; 4]; LANES];
    for (lane, out) in out.iter_mut().enumerate() {
        for (i, limb) in limbs.iter().enumerate() {
            let bit = i * BITS as usize;
            let (w, s) = (bit / 64, bit % 64);
            let x = limb[lane];
            out[w] |= x << s;
            if s + BITS as usize > 64 && w + 1 < 4 {
                out[w + 1] |= x >> (64 - s);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests;
