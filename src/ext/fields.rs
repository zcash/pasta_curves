//! The Pasta fields' side of the extensions.

use super::{PastaField, chain};
use crate::fields::{fp, fq};
use crate::{Fp, Fq};

impl PastaField for Fp {
    const MODULUS_LIMBS: [u64; 4] = fp::MODULUS.0;
    const SQRT_CHAIN: chain::Chain = chain::FP;

    fn limbs(&self) -> [u64; 4] {
        self.0
    }

    fn from_limbs_lazy(limbs: [u64; 4]) -> Self {
        // The extensions' output is below 2p, so one eager subtraction normalizes it.
        // Use the portable operation: assembly requires canonical inputs.
        Fp(limbs).sub_portable(&fp::MODULUS)
    }
}

impl PastaField for Fq {
    const MODULUS_LIMBS: [u64; 4] = fq::MODULUS.0;
    const SQRT_CHAIN: chain::Chain = chain::FQ;

    fn limbs(&self) -> [u64; 4] {
        self.0
    }

    fn from_limbs_lazy(limbs: [u64; 4]) -> Self {
        // The extensions' output is below 2p, so one eager subtraction normalizes it.
        // Use the portable operation: assembly requires canonical inputs.
        Fq(limbs).sub_portable(&fq::MODULUS)
    }
}
