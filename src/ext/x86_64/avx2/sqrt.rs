//! The square-root exponentiation on AVX2: the chain shared by every
//! extension, over this extension's arithmetic.

use super::Avx2;
use crate::ext::Sqrt;

impl Sqrt for Avx2 {}

#[cfg(test)]
mod tests;
