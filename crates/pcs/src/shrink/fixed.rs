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

/// One draw of a recorded transcript.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Draw {
    /// A base-field sample.
    Val(Val),
    /// An extension-field sample.
    Ext(Challenge),
    /// `sample_bits(bits)` and its value.
    Bits(usize, usize),
}

static TAPE: std::sync::Mutex<Vec<Draw>> = std::sync::Mutex::new(Vec::new());
static REPLAY: std::sync::Mutex<(Vec<Draw>, usize)> = std::sync::Mutex::new((Vec::new(), 0));

fn lock<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The draws every [`RecordingChallenger`] made since the last call, in
/// order (one tape for the process: record one proof at a time).
pub fn take_recording() -> Vec<Draw> {
    core::mem::take(&mut *lock(&TAPE))
}

/// Make every [`ReplayChallenger`] serve `tape` from its start.
pub fn start_replay(tape: Vec<Draw>) {
    *lock(&REPLAY) = (tape, 0);
}

/// How many draws of the replayed tape were served, and its length.
pub fn replay_progress() -> (usize, usize) {
    let r = lock(&REPLAY);
    (r.1, r.0.len())
}

/// The suite's real transcript ([`CompactChallenger`]) that also records
/// every challenge it draws (not the grinding probes) for a
/// [`ReplayChallenger`]: a proof under it is a real Fiat–Shamir proof, which
/// the production ring verifies.  Test-only.
#[derive(Clone, Debug)]
pub struct RecordingChallenger<S: super::HashSuite> {
    inner: super::CompactChallenger<S>,
}

impl<S: super::HashSuite> RecordingChallenger<S> {
    #[must_use]
    pub fn new() -> Self {
        Self { inner: super::CompactChallenger::<S>::new() }
    }
}

impl<S: super::HashSuite> Default for RecordingChallenger<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: super::HashSuite> CanObserve<Val> for RecordingChallenger<S> {
    fn observe(&mut self, value: Val) {
        self.inner.observe(value);
    }
}

impl<S: super::HashSuite> CanObserve<p3_symmetric::Hash<Val, u8, 32>> for RecordingChallenger<S> {
    fn observe(&mut self, value: p3_symmetric::Hash<Val, u8, 32>) {
        self.inner.observe(value);
    }
}

impl<S: super::HashSuite> CanObserve<&p3_symmetric::MerkleCap<Val, Digest>>
    for RecordingChallenger<S>
{
    fn observe(&mut self, cap: &p3_symmetric::MerkleCap<Val, Digest>) {
        self.inner.observe(cap);
    }
}

impl<S: super::HashSuite> CanObserve<p3_symmetric::MerkleCap<Val, Digest>>
    for RecordingChallenger<S>
{
    fn observe(&mut self, cap: p3_symmetric::MerkleCap<Val, Digest>) {
        self.inner.observe(cap);
    }
}

impl<S: super::HashSuite> CanSample<Val> for RecordingChallenger<S> {
    fn sample(&mut self) -> Val {
        let v: Val = self.inner.sample();
        lock(&TAPE).push(Draw::Val(v));
        v
    }
}

impl<S: super::HashSuite> CanSample<Challenge> for RecordingChallenger<S> {
    fn sample(&mut self) -> Challenge {
        let v: Challenge = self.inner.sample();
        lock(&TAPE).push(Draw::Ext(v));
        v
    }
}

impl<S: super::HashSuite> CanSampleBits<usize> for RecordingChallenger<S> {
    fn sample_bits(&mut self, bits: usize) -> usize {
        let v = self.inner.sample_bits(bits);
        lock(&TAPE).push(Draw::Bits(bits, v));
        v
    }
}

impl<S: super::HashSuite> GrindingChallenger for RecordingChallenger<S> {
    type Witness = Val;

    fn grind(&mut self, bits: usize) -> Val {
        self.inner.grind(bits)
    }

    fn check_witness(&mut self, bits: usize, witness: Val) -> bool {
        self.inner.check_witness(bits, witness)
    }
}

impl<S: super::HashSuite> FieldChallenger<Val> for RecordingChallenger<S> {}

/// A transcript that serves the draws of a recorded one in order
/// ([`start_replay`]), whatever it observes, so the prover can be re-run on
/// other inputs under the challenges of a recorded proof; grinding is free.
/// Every clone shares the one tape and position.  Test-only: no Fiat–Shamir
/// transcript.
#[derive(Clone, Debug, Default)]
pub struct ReplayChallenger;

impl ReplayChallenger {
    #[must_use]
    pub fn new() -> Self {
        Self
    }

    fn next(what: &str) -> Draw {
        let mut r = lock(&REPLAY);
        let at = r.1;
        let draw = *r.0.get(at).unwrap_or_else(|| panic!("replay: {what} past the tape's {at} draws"));
        r.1 += 1;
        draw
    }
}

impl CanObserve<Val> for ReplayChallenger {
    fn observe(&mut self, _value: Val) {}
}

impl CanObserve<p3_symmetric::Hash<Val, u8, 32>> for ReplayChallenger {
    fn observe(&mut self, _value: p3_symmetric::Hash<Val, u8, 32>) {}
}

impl CanObserve<&p3_symmetric::MerkleCap<Val, Digest>> for ReplayChallenger {
    fn observe(&mut self, _cap: &p3_symmetric::MerkleCap<Val, Digest>) {}
}

impl CanObserve<p3_symmetric::MerkleCap<Val, Digest>> for ReplayChallenger {
    fn observe(&mut self, _cap: p3_symmetric::MerkleCap<Val, Digest>) {}
}

impl CanSample<Val> for ReplayChallenger {
    fn sample(&mut self) -> Val {
        match Self::next("a base sample") {
            Draw::Val(v) => v,
            other => panic!("replay: a base sample where the tape has {other:?}"),
        }
    }
}

impl CanSample<Challenge> for ReplayChallenger {
    fn sample(&mut self) -> Challenge {
        match Self::next("an extension sample") {
            Draw::Ext(v) => v,
            other => panic!("replay: an extension sample where the tape has {other:?}"),
        }
    }
}

impl CanSampleBits<usize> for ReplayChallenger {
    fn sample_bits(&mut self, bits: usize) -> usize {
        match Self::next("a bits sample") {
            Draw::Bits(b, v) if b == bits => v,
            other => panic!("replay: sample_bits({bits}) where the tape has {other:?}"),
        }
    }
}

impl GrindingChallenger for ReplayChallenger {
    type Witness = Val;

    fn grind(&mut self, _bits: usize) -> Val {
        Val::ZERO
    }

    fn check_witness(&mut self, _bits: usize, _witness: Val) -> bool {
        true
    }
}

impl FieldChallenger<Val> for ReplayChallenger {}

/// The Poseidon2 rings' commitments (eight-felt roots), ignored by the fixed
/// and replayed transcripts as every other observation is.
macro_rules! ignore_p2_observations {
    ($t:ty) => {
        impl<const N: usize> CanObserve<[Val; N]> for $t {
            fn observe(&mut self, _values: [Val; N]) {}
        }
        impl<const N: usize> CanObserve<p3_symmetric::Hash<Val, Val, N>> for $t {
            fn observe(&mut self, _value: p3_symmetric::Hash<Val, Val, N>) {}
        }
        impl<const N: usize> CanObserve<&p3_symmetric::MerkleCap<Val, [Val; N]>> for $t {
            fn observe(&mut self, _cap: &p3_symmetric::MerkleCap<Val, [Val; N]>) {}
        }
        impl<const N: usize> CanObserve<p3_symmetric::MerkleCap<Val, [Val; N]>> for $t {
            fn observe(&mut self, _cap: p3_symmetric::MerkleCap<Val, [Val; N]>) {}
        }
    };
}
ignore_p2_observations!(FixedChallenger);
ignore_p2_observations!(ReplayChallenger);

/// The zk Poseidon2 ring's real transcript ([`crate::zk_p2::ZkPoseidon2Challenger`])
/// that also records every challenge it draws, as [`RecordingChallenger`]
/// does for a suite's.  Test-only.
#[derive(Clone, Debug, Default)]
pub struct RecordingP2Challenger {
    inner: crate::zk_p2::ZkPoseidon2Challenger,
}

impl RecordingP2Challenger {
    #[must_use]
    pub fn new() -> Self {
        Self { inner: crate::zk_p2::ZkPoseidon2Challenger::new() }
    }
}

impl CanObserve<Val> for RecordingP2Challenger {
    fn observe(&mut self, value: Val) {
        self.inner.observe(value);
    }
}

impl<const N: usize> CanObserve<[Val; N]> for RecordingP2Challenger {
    fn observe(&mut self, values: [Val; N]) {
        self.inner.observe(values);
    }
}

impl<const N: usize> CanObserve<p3_symmetric::Hash<Val, Val, N>> for RecordingP2Challenger {
    fn observe(&mut self, value: p3_symmetric::Hash<Val, Val, N>) {
        self.inner.observe(value);
    }
}

impl<const N: usize> CanObserve<&p3_symmetric::MerkleCap<Val, [Val; N]>> for RecordingP2Challenger {
    fn observe(&mut self, cap: &p3_symmetric::MerkleCap<Val, [Val; N]>) {
        self.inner.observe(cap);
    }
}

impl<const N: usize> CanObserve<p3_symmetric::MerkleCap<Val, [Val; N]>> for RecordingP2Challenger {
    fn observe(&mut self, cap: p3_symmetric::MerkleCap<Val, [Val; N]>) {
        self.inner.observe(cap);
    }
}

impl CanSample<Val> for RecordingP2Challenger {
    fn sample(&mut self) -> Val {
        let v: Val = self.inner.sample();
        lock(&TAPE).push(Draw::Val(v));
        v
    }
}

impl CanSample<Challenge> for RecordingP2Challenger {
    fn sample(&mut self) -> Challenge {
        let v: Challenge = self.inner.sample();
        lock(&TAPE).push(Draw::Ext(v));
        v
    }
}

impl CanSampleBits<usize> for RecordingP2Challenger {
    fn sample_bits(&mut self, bits: usize) -> usize {
        let v = self.inner.sample_bits(bits);
        lock(&TAPE).push(Draw::Bits(bits, v));
        v
    }
}

impl GrindingChallenger for RecordingP2Challenger {
    type Witness = Val;

    fn grind(&mut self, bits: usize) -> Val {
        self.inner.grind(bits)
    }

    fn check_witness(&mut self, bits: usize, witness: Val) -> bool {
        self.inner.check_witness(bits, witness)
    }
}

impl FieldChallenger<Val> for RecordingP2Challenger {}
