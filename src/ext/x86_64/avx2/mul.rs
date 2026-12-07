//! Lane-wise Montgomery multiplication.

use core::arch::x86_64::*;

use super::lanes::{BITS, L, MASK, V, pasta_limbs29};

/// Lane-wise Montgomery product.
#[inline]
pub(super) fn mul<const P0: u64, const P1: u64, const P2: u64, const P3: u64>(a: &V, b: &V) -> V {
    // SAFETY: AVX2 is enabled for the whole build, as this module requires; lane
    // bounds are documented above.
    unsafe {
        let p = const { pasta_limbs29(&[P0, P1, P2, P3]) };
        {
            let mask = _mm256_set1_epi64x(MASK as i64);
            let zero = _mm256_setzero_si256();
            let p1 = _mm256_set1_epi64x(p[1] as i64);
            let p2 = _mm256_set1_epi64x(p[2] as i64);
            let p3 = _mm256_set1_epi64x(p[3] as i64);
            let p4 = _mm256_set1_epi64x(p[4] as i64);
            let a = &a.0;
            let b = &b.0;
            let mut q = [zero; L];
            let mut out = [zero; L];
            let mut carry = zero;
            let col = _mm256_add_epi64(_mm256_mul_epu32(a[0], b[0]), carry);
            q[0] = _mm256_and_si256(_mm256_sub_epi64(zero, col), mask);
            carry = _mm256_srli_epi64::<BITS>(_mm256_add_epi64(col, q[0]));
            let col = _mm256_add_epi64(
                _mm256_add_epi64(_mm256_mul_epu32(a[0], b[1]), _mm256_mul_epu32(a[1], b[0])),
                _mm256_add_epi64(_mm256_mul_epu32(q[0], p1), carry),
            );
            q[1] = _mm256_and_si256(_mm256_sub_epi64(zero, col), mask);
            carry = _mm256_srli_epi64::<BITS>(_mm256_add_epi64(col, q[1]));
            let col = _mm256_add_epi64(
                _mm256_add_epi64(
                    _mm256_add_epi64(_mm256_mul_epu32(a[0], b[2]), _mm256_mul_epu32(a[1], b[1])),
                    _mm256_add_epi64(_mm256_mul_epu32(a[2], b[0]), _mm256_mul_epu32(q[0], p2)),
                ),
                _mm256_add_epi64(_mm256_mul_epu32(q[1], p1), carry),
            );
            q[2] = _mm256_and_si256(_mm256_sub_epi64(zero, col), mask);
            carry = _mm256_srli_epi64::<BITS>(_mm256_add_epi64(col, q[2]));
            let col = _mm256_add_epi64(
                _mm256_add_epi64(
                    _mm256_add_epi64(_mm256_mul_epu32(a[0], b[3]), _mm256_mul_epu32(a[1], b[2])),
                    _mm256_add_epi64(_mm256_mul_epu32(a[2], b[1]), _mm256_mul_epu32(a[3], b[0])),
                ),
                _mm256_add_epi64(
                    _mm256_add_epi64(_mm256_mul_epu32(q[0], p3), _mm256_mul_epu32(q[1], p2)),
                    _mm256_add_epi64(_mm256_mul_epu32(q[2], p1), carry),
                ),
            );
            q[3] = _mm256_and_si256(_mm256_sub_epi64(zero, col), mask);
            carry = _mm256_srli_epi64::<BITS>(_mm256_add_epi64(col, q[3]));
            let col = _mm256_add_epi64(
                _mm256_add_epi64(
                    _mm256_add_epi64(
                        _mm256_add_epi64(
                            _mm256_mul_epu32(a[0], b[4]),
                            _mm256_mul_epu32(a[1], b[3]),
                        ),
                        _mm256_add_epi64(
                            _mm256_mul_epu32(a[2], b[2]),
                            _mm256_mul_epu32(a[3], b[1]),
                        ),
                    ),
                    _mm256_add_epi64(
                        _mm256_add_epi64(_mm256_mul_epu32(a[4], b[0]), _mm256_mul_epu32(q[0], p4)),
                        _mm256_add_epi64(_mm256_mul_epu32(q[1], p3), _mm256_mul_epu32(q[2], p2)),
                    ),
                ),
                _mm256_add_epi64(_mm256_mul_epu32(q[3], p1), carry),
            );
            q[4] = _mm256_and_si256(_mm256_sub_epi64(zero, col), mask);
            carry = _mm256_srli_epi64::<BITS>(_mm256_add_epi64(col, q[4]));
            let col = _mm256_add_epi64(
                _mm256_add_epi64(
                    _mm256_add_epi64(
                        _mm256_add_epi64(
                            _mm256_mul_epu32(a[0], b[5]),
                            _mm256_mul_epu32(a[1], b[4]),
                        ),
                        _mm256_add_epi64(
                            _mm256_mul_epu32(a[2], b[3]),
                            _mm256_mul_epu32(a[3], b[2]),
                        ),
                    ),
                    _mm256_add_epi64(
                        _mm256_add_epi64(
                            _mm256_mul_epu32(a[4], b[1]),
                            _mm256_mul_epu32(a[5], b[0]),
                        ),
                        _mm256_add_epi64(_mm256_mul_epu32(q[1], p4), _mm256_mul_epu32(q[2], p3)),
                    ),
                ),
                _mm256_add_epi64(
                    _mm256_add_epi64(_mm256_mul_epu32(q[3], p2), _mm256_mul_epu32(q[4], p1)),
                    carry,
                ),
            );
            q[5] = _mm256_and_si256(_mm256_sub_epi64(zero, col), mask);
            carry = _mm256_srli_epi64::<BITS>(_mm256_add_epi64(col, q[5]));
            let col = _mm256_add_epi64(
                _mm256_add_epi64(
                    _mm256_add_epi64(
                        _mm256_add_epi64(
                            _mm256_mul_epu32(a[0], b[6]),
                            _mm256_mul_epu32(a[1], b[5]),
                        ),
                        _mm256_add_epi64(
                            _mm256_mul_epu32(a[2], b[4]),
                            _mm256_mul_epu32(a[3], b[3]),
                        ),
                    ),
                    _mm256_add_epi64(
                        _mm256_add_epi64(
                            _mm256_mul_epu32(a[4], b[2]),
                            _mm256_mul_epu32(a[5], b[1]),
                        ),
                        _mm256_add_epi64(_mm256_mul_epu32(a[6], b[0]), _mm256_mul_epu32(q[2], p4)),
                    ),
                ),
                _mm256_add_epi64(
                    _mm256_add_epi64(_mm256_mul_epu32(q[3], p3), _mm256_mul_epu32(q[4], p2)),
                    _mm256_add_epi64(_mm256_mul_epu32(q[5], p1), carry),
                ),
            );
            q[6] = _mm256_and_si256(_mm256_sub_epi64(zero, col), mask);
            carry = _mm256_srli_epi64::<BITS>(_mm256_add_epi64(col, q[6]));
            let col = _mm256_add_epi64(
                _mm256_add_epi64(
                    _mm256_add_epi64(
                        _mm256_add_epi64(
                            _mm256_mul_epu32(a[0], b[7]),
                            _mm256_mul_epu32(a[1], b[6]),
                        ),
                        _mm256_add_epi64(
                            _mm256_mul_epu32(a[2], b[5]),
                            _mm256_mul_epu32(a[3], b[4]),
                        ),
                    ),
                    _mm256_add_epi64(
                        _mm256_add_epi64(
                            _mm256_mul_epu32(a[4], b[3]),
                            _mm256_mul_epu32(a[5], b[2]),
                        ),
                        _mm256_add_epi64(
                            _mm256_mul_epu32(a[6], b[1]),
                            _mm256_mul_epu32(a[7], b[0]),
                        ),
                    ),
                ),
                _mm256_add_epi64(
                    _mm256_add_epi64(
                        _mm256_add_epi64(_mm256_mul_epu32(q[3], p4), _mm256_mul_epu32(q[4], p3)),
                        _mm256_add_epi64(_mm256_mul_epu32(q[5], p2), _mm256_mul_epu32(q[6], p1)),
                    ),
                    carry,
                ),
            );
            q[7] = _mm256_and_si256(_mm256_sub_epi64(zero, col), mask);
            carry = _mm256_srli_epi64::<BITS>(_mm256_add_epi64(col, q[7]));
            let col = _mm256_add_epi64(
                _mm256_add_epi64(
                    _mm256_add_epi64(
                        _mm256_add_epi64(
                            _mm256_mul_epu32(a[0], b[8]),
                            _mm256_mul_epu32(a[1], b[7]),
                        ),
                        _mm256_add_epi64(
                            _mm256_mul_epu32(a[2], b[6]),
                            _mm256_mul_epu32(a[3], b[5]),
                        ),
                    ),
                    _mm256_add_epi64(
                        _mm256_add_epi64(
                            _mm256_mul_epu32(a[4], b[4]),
                            _mm256_mul_epu32(a[5], b[3]),
                        ),
                        _mm256_add_epi64(
                            _mm256_mul_epu32(a[6], b[2]),
                            _mm256_mul_epu32(a[7], b[1]),
                        ),
                    ),
                ),
                _mm256_add_epi64(
                    _mm256_add_epi64(
                        _mm256_add_epi64(
                            _mm256_mul_epu32(a[8], b[0]),
                            _mm256_slli_epi64::<22>(q[0]),
                        ),
                        _mm256_add_epi64(_mm256_mul_epu32(q[4], p4), _mm256_mul_epu32(q[5], p3)),
                    ),
                    _mm256_add_epi64(
                        _mm256_add_epi64(_mm256_mul_epu32(q[6], p2), _mm256_mul_epu32(q[7], p1)),
                        carry,
                    ),
                ),
            );
            q[8] = _mm256_and_si256(_mm256_sub_epi64(zero, col), mask);
            carry = _mm256_srli_epi64::<BITS>(_mm256_add_epi64(col, q[8]));
            let col = _mm256_add_epi64(
                _mm256_add_epi64(
                    _mm256_add_epi64(
                        _mm256_add_epi64(
                            _mm256_mul_epu32(a[1], b[8]),
                            _mm256_mul_epu32(a[2], b[7]),
                        ),
                        _mm256_add_epi64(
                            _mm256_mul_epu32(a[3], b[6]),
                            _mm256_mul_epu32(a[4], b[5]),
                        ),
                    ),
                    _mm256_add_epi64(
                        _mm256_add_epi64(
                            _mm256_mul_epu32(a[5], b[4]),
                            _mm256_mul_epu32(a[6], b[3]),
                        ),
                        _mm256_add_epi64(
                            _mm256_mul_epu32(a[7], b[2]),
                            _mm256_mul_epu32(a[8], b[1]),
                        ),
                    ),
                ),
                _mm256_add_epi64(
                    _mm256_add_epi64(
                        _mm256_add_epi64(_mm256_slli_epi64::<22>(q[1]), _mm256_mul_epu32(q[5], p4)),
                        _mm256_add_epi64(_mm256_mul_epu32(q[6], p3), _mm256_mul_epu32(q[7], p2)),
                    ),
                    _mm256_add_epi64(_mm256_mul_epu32(q[8], p1), carry),
                ),
            );
            out[0] = _mm256_and_si256(col, mask);
            carry = _mm256_srli_epi64::<BITS>(col);
            let col = _mm256_add_epi64(
                _mm256_add_epi64(
                    _mm256_add_epi64(
                        _mm256_add_epi64(
                            _mm256_mul_epu32(a[2], b[8]),
                            _mm256_mul_epu32(a[3], b[7]),
                        ),
                        _mm256_add_epi64(
                            _mm256_mul_epu32(a[4], b[6]),
                            _mm256_mul_epu32(a[5], b[5]),
                        ),
                    ),
                    _mm256_add_epi64(
                        _mm256_add_epi64(
                            _mm256_mul_epu32(a[6], b[4]),
                            _mm256_mul_epu32(a[7], b[3]),
                        ),
                        _mm256_add_epi64(
                            _mm256_mul_epu32(a[8], b[2]),
                            _mm256_slli_epi64::<22>(q[2]),
                        ),
                    ),
                ),
                _mm256_add_epi64(
                    _mm256_add_epi64(_mm256_mul_epu32(q[6], p4), _mm256_mul_epu32(q[7], p3)),
                    _mm256_add_epi64(_mm256_mul_epu32(q[8], p2), carry),
                ),
            );
            out[1] = _mm256_and_si256(col, mask);
            carry = _mm256_srli_epi64::<BITS>(col);
            let col = _mm256_add_epi64(
                _mm256_add_epi64(
                    _mm256_add_epi64(
                        _mm256_add_epi64(
                            _mm256_mul_epu32(a[3], b[8]),
                            _mm256_mul_epu32(a[4], b[7]),
                        ),
                        _mm256_add_epi64(
                            _mm256_mul_epu32(a[5], b[6]),
                            _mm256_mul_epu32(a[6], b[5]),
                        ),
                    ),
                    _mm256_add_epi64(
                        _mm256_add_epi64(
                            _mm256_mul_epu32(a[7], b[4]),
                            _mm256_mul_epu32(a[8], b[3]),
                        ),
                        _mm256_add_epi64(_mm256_slli_epi64::<22>(q[3]), _mm256_mul_epu32(q[7], p4)),
                    ),
                ),
                _mm256_add_epi64(_mm256_mul_epu32(q[8], p3), carry),
            );
            out[2] = _mm256_and_si256(col, mask);
            carry = _mm256_srli_epi64::<BITS>(col);
            let col = _mm256_add_epi64(
                _mm256_add_epi64(
                    _mm256_add_epi64(_mm256_mul_epu32(a[4], b[8]), _mm256_mul_epu32(a[5], b[7])),
                    _mm256_add_epi64(_mm256_mul_epu32(a[6], b[6]), _mm256_mul_epu32(a[7], b[5])),
                ),
                _mm256_add_epi64(
                    _mm256_add_epi64(_mm256_mul_epu32(a[8], b[4]), _mm256_slli_epi64::<22>(q[4])),
                    _mm256_add_epi64(_mm256_mul_epu32(q[8], p4), carry),
                ),
            );
            out[3] = _mm256_and_si256(col, mask);
            carry = _mm256_srli_epi64::<BITS>(col);
            let col = _mm256_add_epi64(
                _mm256_add_epi64(
                    _mm256_add_epi64(_mm256_mul_epu32(a[5], b[8]), _mm256_mul_epu32(a[6], b[7])),
                    _mm256_add_epi64(_mm256_mul_epu32(a[7], b[6]), _mm256_mul_epu32(a[8], b[5])),
                ),
                _mm256_add_epi64(_mm256_slli_epi64::<22>(q[5]), carry),
            );
            out[4] = _mm256_and_si256(col, mask);
            carry = _mm256_srli_epi64::<BITS>(col);
            let col = _mm256_add_epi64(
                _mm256_add_epi64(
                    _mm256_add_epi64(_mm256_mul_epu32(a[6], b[8]), _mm256_mul_epu32(a[7], b[7])),
                    _mm256_add_epi64(_mm256_mul_epu32(a[8], b[6]), _mm256_slli_epi64::<22>(q[6])),
                ),
                carry,
            );
            out[5] = _mm256_and_si256(col, mask);
            carry = _mm256_srli_epi64::<BITS>(col);
            let col = _mm256_add_epi64(
                _mm256_add_epi64(_mm256_mul_epu32(a[7], b[8]), _mm256_mul_epu32(a[8], b[7])),
                _mm256_add_epi64(_mm256_slli_epi64::<22>(q[7]), carry),
            );
            out[6] = _mm256_and_si256(col, mask);
            carry = _mm256_srli_epi64::<BITS>(col);
            let col = _mm256_add_epi64(
                _mm256_add_epi64(_mm256_mul_epu32(a[8], b[8]), _mm256_slli_epi64::<22>(q[8])),
                carry,
            );
            out[7] = _mm256_and_si256(col, mask);
            carry = _mm256_srli_epi64::<BITS>(col);
            out[8] = carry;
            V(out)
        }
    }
}

/// Lane-wise products over `G` vectors.
#[inline]
pub(super) fn mul_g<const P0: u64, const P1: u64, const P2: u64, const P3: u64, const G: usize>(
    a: &[V; G],
    b: &[V; G],
) -> [V; G] {
    let mut t = *a;
    for (t, b) in t.iter_mut().zip(b) {
        *t = mul::<P0, P1, P2, P3>(t, b);
    }
    t
}

#[cfg(test)]
mod tests;
