//! Field arithmetic on instruction-set extensions that hold several field
//! elements per register.
//!
//! Each extension has one submodule, under its architecture's
//! (`x86_64::avx2`), compiled only when the build enables that extension for
//! the whole binary (for AVX2, `-C target-feature=+avx2` or a `-C target-cpu`
//! that implies it). Builds without it keep the scalar code.

#[cfg(all(
    feature = "asm",
    feature = "sqrt-table",
    target_arch = "x86_64",
    target_feature = "avx2",
    not(pasta_curves_noasm)
))]
pub(crate) mod x86_64;
