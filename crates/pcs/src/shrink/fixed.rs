//! A transcript whose challenges are a fixed stream, for the zero-knowledge
//! tests (feature `zk-test-hooks`): observations are ignored, every sample is
//! the next draw of a generator seeded by [`set_fixed_seed`], grinding is
//! free.  Two proofs of one statement under it meet the same challenges
//! whatever their witnesses.  It is no Fiat–Shamir transcript: nothing that
//! proves anything real may use it.

use core::sync::atomic::{AtomicU64, Ordering};

use p3_challenger::{CanObserve, CanSample, CanSampleBits, FieldChallenger, GrindingChallenger};
use p3_field::{BasedVectorSpace, PrimeCharacteristicRing, PrimeField64};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::compact::{Challenge, Digest, Val};

static SEED: AtomicU64 = AtomicU64::new(0x5eed);

/// Set the seed every new [`FixedChallenger`] starts from.
pub fn set_fixed_seed(seed: u64) {
    SEED.store(seed, Ordering::SeqCst);
}

/// See the module documentation.
#[derive(Clone, Debug)]
pub struct FixedChallenger {
    rng: StdRng,
}

impl FixedChallenger {
    #[must_use]
    pub fn new() -> Self {
        Self { rng: StdRng::seed_from_u64(SEED.load(Ordering::SeqCst)) }
    }
}

impl Default for FixedChallenger {
    fn default() -> Self {
        Self::new()
    }
}

impl CanObserve<Val> for FixedChallenger {
    fn observe(&mut self, _value: Val) {}
}

impl CanObserve<p3_symmetric::Hash<Val, u8, 32>> for FixedChallenger {
    fn observe(&mut self, _value: p3_symmetric::Hash<Val, u8, 32>) {}
}

impl CanObserve<&p3_symmetric::MerkleCap<Val, Digest>> for FixedChallenger {
    fn observe(&mut self, _cap: &p3_symmetric::MerkleCap<Val, Digest>) {}
}

impl CanObserve<p3_symmetric::MerkleCap<Val, Digest>> for FixedChallenger {
    fn observe(&mut self, _cap: p3_symmetric::MerkleCap<Val, Digest>) {}
}

impl CanSample<Val> for FixedChallenger {
    fn sample(&mut self) -> Val {
        Val::from_u64(self.rng.gen_range(0..Val::ORDER_U64))
    }
}

impl CanSample<Challenge> for FixedChallenger {
    fn sample(&mut self) -> Challenge {
        Challenge::from_basis_coefficients_fn(|_| CanSample::<Val>::sample(self))
    }
}

impl CanSampleBits<usize> for FixedChallenger {
    fn sample_bits(&mut self, bits: usize) -> usize {
        assert!(bits <= 32, "a word carries at most 32 bits");
        (self.rng.gen::<u64>() & ((1u64 << bits) - 1)) as usize
    }
}

impl GrindingChallenger for FixedChallenger {
    type Witness = Val;

    fn grind(&mut self, _bits: usize) -> Val {
        Val::ZERO
    }

    fn check_witness(&mut self, _bits: usize, _witness: Val) -> bool {
        true
    }
}

impl FieldChallenger<Val> for FixedChallenger {}
